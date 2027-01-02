//! Interpret only model control tokens as markup. A literal string
//! like "[TOOL_CALLS]" never opens a tool. Calls are emitted atomically.
use crate::{
    prompt::{Choice, Prompt},
    sample::Sampler,
};
use anyhow::{Context, Result, bail, ensure};
use moeon_core::{
    engine::{Scores, Trial},
    token::*,
};
use serde_json::{Value, json};

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Answer,
    Thinking,
    Name,
    Args,
    Between,
}
// A proposal never constrains the decoder. A previous argument can have
// different keys, values or whitespace. The target checks every token.
const HISTORY_SCAN: usize = 16_384;
const ARG_PREVIEW: usize = 12;

struct Field {
    key: String,
    prefix: String,
    items: Vec<Field>,
}

// Follow one array of objects, e.g. a batch of file edits. A missing
// or unsupported type simply ends this sequence of proposals.
fn required_fields(schema: &Value, descend: bool) -> Vec<Field> {
    (0..6)
        .map_while(|i| {
            let key = schema["required"][i].as_str()?;
            if key.is_empty() || key.len() > 96 {
                return None;
            }
            let field = &schema["properties"][key];
            let mut items = Vec::new();
            let kind = field["type"].as_str()?;
            let suffix = match kind {
                "string" => "\"",
                "array" => {
                    if descend && field["items"]["type"] == "object" {
                        items = required_fields(&field["items"], false);
                    }
                    "["
                }
                "object" => "{",
                "integer" | "number" | "boolean" => "",
                _ => return None,
            };
            let mut prefix = format!("{}: {}", serde_json::to_string(key).ok()?, suffix);
            if let Some(first) = items.first() {
                prefix.push('{');
                prefix.push_str(&first.prefix);
            }
            Some(Field {
                key: key.to_owned(),
                prefix,
                items,
            })
        })
        .collect()
}

fn argument_opening(fields: &[Field]) -> Option<String> {
    Some(format!("{{{}", fields.first()?.prefix))
}

// Record only offsets inside this request. A named tool choice can end
// the prompt with ARGS and no argument text yet.
fn recent_arguments(prompt: &[u32]) -> Vec<usize> {
    prompt
        .iter()
        .enumerate()
        .rev()
        .take(HISTORY_SCAN)
        .filter_map(|(i, &t)| {
            (t == ARGS && prompt.get(i + 1).is_some_and(|&v| v >= TEXT)).then_some(i)
        })
        .collect()
}

// Only inspect a short, completed call from this request. A read
// followed by an edit often uses the same path under the same key.
fn last_arguments(tok: &Tokenizer, prompt: &[u32], recent: &[usize]) -> Option<Value> {
    let at = *recent.first()?;
    let tail = &prompt[at + 1..];
    let len = tail.iter().take(81).position(|&id| id < TEXT)?;
    let bytes = tail[..len]
        .iter()
        .flat_map(|&id| tok.bytes(id).iter().copied())
        .collect::<Vec<_>>();
    serde_json::from_slice(&bytes).ok()
}

fn next_opening(fields: &[Field], previous: &Value) -> Option<String> {
    let first = fields.first()?;
    let value = previous.get(&first.key)?.as_str()?;
    if !first.prefix.ends_with('"')
        || !first.items.is_empty()
        || value.is_empty()
        || value.len() > 192
    {
        return None;
    }
    let second = fields.get(1)?;
    let mut prefix = argument_opening(fields)?;
    // The string opening already includes a quote. Escape the value
    // again, since this template can differ from the original call.
    prefix.push_str(serde_json::to_string(value).ok()?.strip_prefix('"')?);
    prefix.push_str(", ");
    prefix.push_str(&second.prefix);
    Some(prefix)
}

fn argument_guess(prompt: &[u32], recent: &[usize], name: &[u32], opening: Vec<u32>) -> Vec<u32> {
    let mut shared = None;
    for &at in recent {
        let following = &prompt[at + 1..];
        if at > name.len()
            && prompt[at - name.len() - 1] == CALL
            && &prompt[at - name.len()..at] == name
        {
            // Prefer a previous call to the same function.
            shared = Some(following);
            break;
        }
        // A read and an edit can have the same first field.
        if shared.is_none() && !opening.is_empty() && following.starts_with(&opening) {
            shared = Some(following);
        }
    }
    if let Some(span) = shared {
        span.iter()
            .copied()
            .take(ARG_PREVIEW)
            .take_while(|&v| v >= TEXT)
            .collect()
    } else {
        opening
    }
}

struct Opening {
    name: String,
    ids: Vec<u32>,
    fields: Vec<Field>,
}

// Complete the unfinished object up to the last comma. This keeps
// commas in values and optional or reordered fields from spuriously
// starting a proposal. Limit parsing work on large generated files.
fn next_field(body: &[u8], fields: &[Field]) -> Option<String> {
    if body.len() > 4096 || (fields.len() < 2 && fields.first()?.items.is_empty()) {
        return None;
    }
    let start = body.len().saturating_sub(96);
    let comma = start + body[start..].iter().rposition(|&b| b == b',')?;
    let suffix = std::str::from_utf8(&body[comma + 1..]).ok()?;
    if !suffix.is_empty()
        && (!suffix.starts_with(' ')
            || suffix
                .as_bytes()
                .get(1)
                .is_some_and(|b| !matches!(b, b'"' | b'{')))
    {
        return None;
    }
    let mut finished = body[..comma].to_owned();
    let another = finished.last() == Some(&b'}');
    finished.push(b'}');
    let key = if let Ok(done) = serde_json::from_slice::<Value>(&finished) {
        next_key(&done, fields, false)?
    } else {
        if another {
            finished.pop();
        }
        finished.extend_from_slice(b"]}");
        let obj = serde_json::from_slice::<Value>(&finished).ok()?;
        let array = fields
            .iter()
            .find(|f| !f.items.is_empty() && obj[&f.key].is_array())?;
        let item = obj[&array.key].as_array()?.last()?;
        let mut key = next_key(item, &array.items, another)?;
        // An edit often preserves the indentation and the beginning
        // of a line. Only try this for a matching old/new field pair.
        if !another
            && let [old, new] = array.items.as_slice()
            && let Some(suffix) = old.key.strip_prefix("old")
            && new.key.strip_prefix("new") == Some(suffix)
            && key.ends_with('"')
            && let Some(value) = item[&old.key].as_str()
        {
            let quoted = serde_json::to_string(&value.chars().take(96).collect::<String>()).ok()?;
            key.push_str(quoted.strip_prefix('"')?.strip_suffix('"')?);
        }
        key
    };
    key.strip_prefix(suffix)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
}

fn next_key(done: &Value, fields: &[Field], another: bool) -> Option<String> {
    let n = done.as_object()?.len();
    if n == 0 || !fields.get(..n)?.iter().all(|f| done.get(&f.key).is_some()) {
        return None;
    }
    if another {
        return (n == fields.len()).then(|| format!(" {{{}", fields[0].prefix));
    }
    Some(format!(" {}", fields.get(n)?.prefix))
}

pub struct Decoder {
    openings: Vec<Opening>,
    argument_offset: Option<usize>,

    mode: Mode,
    names: Vec<(String, Vec<u32>)>,
    name_prefix: Vec<u32>,
    current: String,
    arg_bytes: Vec<u8>,
    calls: Vec<Value>,
    content: String,
    reasoning: String,
    pending: Vec<u8>,
    stop: Vec<String>,
    can_think: bool,
    parallel: bool,
    sampler: Sampler,
    request: u64,
    pub count: usize,
    pub reason_count: usize,
    pub finish: Option<&'static str>,
}

pub(crate) fn stop_strings(value: &Value) -> Result<Vec<String>> {
    if value.is_null() {
        return Ok(vec![]);
    }
    let list = if let Some(one) = value.as_str() {
        vec![one.to_owned()]
    } else {
        value
            .as_array()
            .context("invalid stop")?
            .iter()
            .map(|s| s.as_str().map(str::to_owned).context("invalid stop string"))
            .collect::<Result<Vec<_>>>()?
    };
    ensure!(
        list.len() <= 16 && list.iter().all(|s| !s.is_empty() && s.len() <= 2048),
        "invalid stop list"
    );
    Ok(list)
}

pub(crate) fn split_output(
    pending: &mut Vec<u8>,
    stops: &[String],
    finalize: bool,
) -> (String, bool) {
    let mut matched = None;
    let mut keep = 0;
    for s in stops {
        let token = s.as_bytes();
        if let Some(i) = pending.windows(token.len()).position(|w| w == token) {
            matched = Some(matched.map_or(i, |n: usize| n.min(i)));
        }
        if !finalize {
            let max = pending.len().min(token.len() - 1);
            for k in (keep + 1..=max).rev() {
                if pending.ends_with(&token[..k]) {
                    keep = k;
                    break;
                }
            }
        }
    }
    let mut take = matched.unwrap_or(pending.len() - keep);
    if !finalize
        && matched.is_none()
        && let Err(e) = std::str::from_utf8(&pending[..take])
        && e.error_len().is_none()
    {
        take = e.valid_up_to();
    }
    let text = String::from_utf8_lossy(&pending[..take]).into_owned();
    pending.drain(..take);
    if matched.is_some() {
        pending.clear();
    }
    (text, matched.is_some())
}
impl Decoder {
    pub fn new(
        body: &Value,
        p: &Prompt,
        tok: &Tokenizer,
        id: u64,
        sampler: Sampler,
    ) -> Result<Self> {
        let mut mode = Mode::Answer;
        let mut names = vec![];

        let mut openings = Vec::new();
        let mut current = String::new();
        if p.choice != Choice::None {
            for n in &p.names {
                names.push((n.clone(), tok.encode(n)));
            }
        }
        match &p.choice {
            Choice::Named(n) => {
                mode = Mode::Args;
                current = n.clone();
                names.retain(|(s, _)| s == n);
            }
            Choice::Required => mode = Mode::Name,
            _ => (),
        }

        // Seeded requests use one expert implementation for all draws.
        // An unseeded hybrid sample keeps its existing proposal schedule.
        if sampler.can_adapt()
            && !names.is_empty()
            && body["moeon_lookup"] != false
            && body["moeon_speculation"] != false
            && std::env::var("MOEON_TOOL_DRAFT").as_deref() == Ok("1")
        {
            let recent = recent_arguments(&p.ids);
            let previous = last_arguments(tok, &p.ids, &recent);
            // Keep the first field for standalone hybrid calls. Extra
            // guesses can change expert placement in later requests.
            // Expand the schema in tool loops and when editing a file.
            let follow = sampler.gpu_only() || !recent.is_empty() || !p.sources.is_empty();
            for item in body["tools"].as_array().into_iter().flatten() {
                let f = &item["function"];
                if let Some((name, ids)) = names
                    .iter()
                    .find(|(name, _)| f["name"].as_str() == Some(name.as_str()))
                {
                    let fields = required_fields(&f["parameters"], follow);
                    let Some(prefix) = argument_opening(&fields) else {
                        continue;
                    };
                    let guess = if let Some(opening) =
                        previous.as_ref().and_then(|v| next_opening(&fields, v))
                    {
                        let mut guess = tok.encode(&opening);
                        guess.truncate(48);
                        guess
                    } else {
                        argument_guess(&p.ids, &recent, ids, tok.encode(&prefix))
                    };
                    openings.push(Opening {
                        name: name.clone(),
                        ids: guess,
                        fields: if follow { fields } else { Vec::new() },
                    });
                }
            }
        }
        Ok(Self {
            openings,
            argument_offset: Some(0),
            mode,
            names,
            current,
            name_prefix: vec![],
            arg_bytes: vec![],
            calls: vec![],
            content: String::new(),
            reasoning: String::new(),
            pending: vec![],
            stop: stop_strings(&body["stop"])?,
            can_think: p.effort.is_some(),
            parallel: body["parallel_tool_calls"].as_bool().unwrap_or(true),
            sampler,
            request: id,
            count: 0,
            reason_count: 0,
            finish: None,
        })
    }
    fn follow_argument(&mut self, id: u32) {
        self.argument_offset = self.argument_offset.and_then(|n| {
            self.openings
                .iter()
                .find(|t| t.name == self.current)
                .and_then(|t| (t.ids.get(n) == Some(&id)).then_some(n + 1))
        });
    }
    pub fn tool_draft(&self) -> bool {
        !self.openings.is_empty()
    }

    /// Common part of the permitted names, optionally followed by
    /// the beginning of a proposed argument. No user choice is forced.
    pub fn tool_suffix(&self, limit: usize, with_args: bool) -> Vec<u32> {
        if with_args
            && self.mode == Mode::Args
            && limit > 0
            && let Some(n) = self.argument_offset
            && let Some(t) = self.openings.iter().find(|t| t.name == self.current)
        {
            return t.ids.iter().skip(n).take(limit).copied().collect();
        }
        if self.mode != Mode::Name || limit == 0 {
            return vec![];
        }
        let mut options = self
            .names
            .iter()
            .filter(|(_, name)| name.starts_with(&self.name_prefix))
            .map(|(_, ids)| ids[self.name_prefix.len()..].iter().copied().chain([ARGS]));
        let Some(first) = options.next() else {
            return vec![];
        };
        let mut out = first.take(limit).collect::<Vec<_>>();
        for option in options {
            let common = out
                .iter()
                .copied()
                .zip(option)
                .take_while(|(a, b)| a == b)
                .count();
            out.truncate(common);
            if out.is_empty() {
                break;
            }
        }
        if with_args
            && out.last() == Some(&ARGS)
            && out.len() < limit
            && let Some((name, _)) = self
                .names
                .iter()
                .find(|(_, s)| s.starts_with(&self.name_prefix))
            && let Some(t) = self.openings.iter().find(|t| &t.name == name)
        {
            out.extend(t.ids.iter().take(limit - out.len()));
        }
        out
    }
    pub fn next_key(&self, tok: &Tokenizer, limit: usize) -> Vec<u32> {
        if self.mode == Mode::Args
            && limit >= 2
            && let Some(t) = self.openings.iter().find(|t| t.name == self.current)
            && let Some(key) = next_field(&self.arg_bytes, &t.fields)
        {
            let mut ids = tok.encode(&key);
            if ids.len() >= 2 {
                ids.truncate(limit);
                return ids;
            }
        }
        Vec::new()
    }
    pub fn in_arguments(&self) -> bool {
        self.mode == Mode::Args
    }
    pub fn greedy(&self) -> bool {
        self.sampler.greedy()
    }
    pub fn compact(&self) -> bool {
        self.sampler.greedy() && self.mode != Mode::Name
    }
    pub fn sample_window(&self) -> Option<f32> {
        (!self.sampler.greedy()).then(|| self.sampler.window())
    }
    pub fn sample(&mut self, logits: &Scores, backup: Option<(&Trial<'_>, usize)>) -> Result<u32> {
        let mut controls = vec![];
        let text = match self.mode {
            Mode::Thinking => {
                controls.push(END_THINK);
                true
            }
            Mode::Answer => {
                controls.push(EOS);
                if self.count == 0 && self.can_think {
                    controls.push(THINK);
                }
                if !self.names.is_empty() {
                    controls.push(CALL);
                }
                true
            }
            Mode::Name => {
                for (_, ids) in &self.names {
                    if ids.starts_with(&self.name_prefix) {
                        let next = ids.get(self.name_prefix.len()).copied().unwrap_or(ARGS);
                        if !controls.contains(&next) {
                            controls.push(next);
                        }
                    }
                }
                ensure!(!controls.is_empty(), "no tool name continuation");
                false
            }
            Mode::Args => true,
            Mode::Between => {
                controls.extend([EOS, CALL]);
                false
            }
        };
        // The entire masked distribution can be a single name token,
        // even one outside the shortlist. Sample it without a download.
        if !text && let [token] = controls[..] {
            return Ok(self.sampler.only(token));
        }
        match logits {
            Scores::All(row) => return Ok(self.sampler.pick(row, text, &controls)),
            Scores::Filtered(row) => {
                if let Some(token) = self.sampler.pick_filtered(row, text, &controls) {
                    return Ok(token);
                }
            }
            Scores::Greedy(_) => {
                ensure!(self.greedy(), "dense scores needed for this sampler");
                if self.mode != Mode::Name {
                    return logits.greedy(text, &controls);
                }
            }
        }
        // A restricted name may include arbitrary text IDs. Download
        // this row when the reduced scores cannot settle the choice.
        let (trial, i) = backup.context("missing dense trial")?;
        Ok(self.sampler.pick(&trial.dense(i)?, text, &controls))
    }
    fn text(&mut self, finalize: bool) -> Option<Value> {
        let thinking = self.mode == Mode::Thinking;
        let stops = if thinking { &[][..] } else { &self.stop };
        let (chunk, end) = split_output(&mut self.pending, stops, finalize);
        if end {
            self.finish = Some("stop");
        }
        if chunk.is_empty() {
            return None;
        }
        if thinking {
            self.reasoning.push_str(&chunk);
            Some(json!({"reasoning_content":chunk}))
        } else {
            self.content.push_str(&chunk);
            Some(json!({"content":chunk}))
        }
    }
    fn call(&mut self, complete: &str) -> Result<Value> {
        let fields: Value = serde_json::from_str(complete)?;
        ensure!(fields.is_object(), "tool arguments must be a JSON object");
        let index = self.calls.len();
        let mut call = json!({"id":format!("call_{:x}_{index}",self.request),"type":"function",
            "function":{"name":self.current,"arguments":complete}});
        self.calls.push(call.clone());
        call["index"] = json!(index);
        self.current.clear();
        self.arg_bytes.clear();
        if self.parallel {
            self.mode = Mode::Between;
        } else {
            self.finish = Some("tool_calls");
        }
        Ok(json!({"tool_calls":[call]}))
    }
    pub fn accept(&mut self, id: u32, tok: &Tokenizer) -> Result<Option<Value>> {
        self.count += 1;
        if self.mode == Mode::Thinking {
            self.reason_count += 1;
        }
        match id {
            EOS => {
                self.finish = Some(if self.calls.is_empty() {
                    "stop"
                } else {
                    "tool_calls"
                });
                return Ok(self.text(true));
            }
            THINK => {
                self.mode = Mode::Thinking;
                return Ok(None);
            }
            END_THINK => {
                let delta = self.text(true);
                self.mode = Mode::Answer;
                return Ok(delta);
            }
            CALL => {
                let delta = self.text(true);
                self.name_prefix.clear();
                self.mode = Mode::Name;
                return Ok(delta);
            }
            ARGS => {
                self.current = self
                    .names
                    .iter()
                    .find(|(_, t)| *t == self.name_prefix)
                    .context("unlisted tool")?
                    .0
                    .clone();
                self.argument_offset = Some(0);
                self.mode = Mode::Args;
                return Ok(None);
            }
            _ => (),
        }
        let bytes = tok.bytes(id);
        match self.mode {
            Mode::Name => self.name_prefix.push(id),
            Mode::Args => {
                self.follow_argument(id);
                self.arg_bytes.extend_from_slice(bytes);
                if bytes.contains(&b'}') {
                    match serde_json::from_slice::<Value>(&self.arg_bytes) {
                        Err(e) if e.is_eof() => (),
                        Err(e) => bail!("malformed function arguments: {e}"),
                        Ok(obj) => {
                            ensure!(obj.is_object(), "tool arguments must be an object");
                            let arg = std::str::from_utf8(&self.arg_bytes)?.trim().to_owned();
                            return Ok(Some(self.call(&arg)?));
                        }
                    }
                }
            }
            Mode::Between => bail!("unexpected content after tool call"),
            Mode::Thinking | Mode::Answer => {
                self.pending.extend_from_slice(bytes);
                return Ok(self.text(false));
            }
        }
        Ok(None)
    }
    pub fn cap(&mut self) -> Option<Value> {
        if self.finish.is_none() {
            self.finish = Some(if self.mode == Mode::Between {
                "tool_calls"
            } else {
                "length"
            });
            self.text(true)
        } else {
            None
        }
    }
    pub fn message(&self) -> Value {
        let mut m = json!({"role":"assistant","content":self.content});
        if !self.reasoning.is_empty() {
            m["reasoning_content"] = json!(self.reasoning);
        }
        if !self.calls.is_empty() {
            m["tool_calls"] = json!(self.calls);
            if self.content.is_empty() {
                m["content"] = Value::Null;
            }
        }
        m
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schema_draft_escapes_keys_and_skips_missing_or_untyped_arguments() {
        let argument_opening =
            |f: &Value| argument_opening(&required_fields(&f["parameters"], true));
        let mut f =
            json!({"parameters":{"required":["a\"b"],"properties":{"a\"b":{"type":"string"}}}});
        assert_eq!(argument_opening(&f).unwrap(), r#"{"a\"b": ""#);
        f["parameters"]["properties"]["a\"b"]["type"] = json!("integer");
        assert_eq!(argument_opening(&f).unwrap(), r#"{"a\"b": "#);
        f["parameters"]["properties"]["a\"b"] = json!({});
        assert_eq!(argument_opening(&f), None);
        assert!(argument_opening(&json!({})).is_none());
    }
    #[test]
    fn suggest_a_reused_string_then_begin_the_next_field() {
        let next_opening =
            |f: &Value, v: &Value| next_opening(&required_fields(&f["parameters"], true), v);
        let f = json!({"parameters":{
            "properties":{"path":{"type":"string"},"content":{"type":"string"}},
            "required":["path","content"]
        }});
        let previous = json!({"path":"src/雪\"\\folder.rs","other":"omitted"});
        assert_eq!(
            next_opening(&f, &previous).as_deref(),
            Some(r#"{"path": "src/雪\"\\folder.rs", "content": ""#)
        );
        for p in [
            json!({"path":""}),
            json!({"path":3}),
            json!({"x":"path"}),
            json!({"path":"a".repeat(193)}),
        ] {
            assert!(next_opening(&f, &p).is_none());
        }
        let mut single = f.clone();
        single["parameters"]["required"] = json!(["path"]);
        assert!(next_opening(&single, &previous).is_none());
        let mut number = f;
        number["parameters"]["properties"]["path"]["type"] = json!("number");
        assert!(next_opening(&number, &previous).is_none());
    }

    #[test]
    fn only_draft_keys_after_completed_fields() {
        let fields = required_fields(
            &json!({"required":["path","before","after"],
            "properties":{"path":{"type":"string"},"before":{"type":"string"},"after":{"type":"string"}}}),
            true,
        );
        let predict = |s: &str| next_field(s.as_bytes(), &fields);
        assert_eq!(
            predict(r#"{"path":"a,b","#).as_deref(),
            Some(r#" "before": ""#)
        );
        assert_eq!(
            predict(r#"{"path":"a,b", "be"#).as_deref(),
            Some(r#"fore": ""#)
        );
        assert!(predict(r#"{"path":"a","before":"x", "#).is_some());
        for body in [
            r#"{"path":"a,"#,
            r#"{"path":{"nested":1,"#,
            r#"{"other":1,"#,
            r#"{"path":1, "x"#,
        ] {
            assert_eq!(predict(body), None);
        }
        assert_eq!(predict(&" ".repeat(4097)), None);
    }

    #[test]
    fn nested_items_only_resume_after_complete_values() {
        let p = json!({"required":["path","edits"],"properties":{
            "path":{"type":"string"},
            "edits":{"type":"array","items":{"type":"object","required":["oldText","newText"],
                "properties":{"oldText":{"type":"string"},"newText":{"type":"string"}}}}
        }});
        let fields = required_fields(&p, true);
        assert_eq!(
            next_opening(&fields, &json!({"path":"x"})).as_deref(),
            Some(r#"{"path": "x", "edits": [{"oldText": ""#)
        );
        let next = |s: &str| next_field(s.as_bytes(), &fields);
        assert_eq!(
            next(r#"{"path":"x","edits":[{"oldText":"a,b", "new"#).as_deref(),
            Some(r#"Text": "a,b"#)
        );
        assert_eq!(
            next(r#"{"path":"x","edits":[{"oldText":"a","newText":"b"}, "#).as_deref(),
            Some(r#"{"oldText": ""#)
        );
        assert_eq!(
            next(r#"{"path":"x","edits":[{"oldText":"\"雪\n", "newText": ""#).as_deref(),
            Some(r#"\"雪\n"#)
        );
        let long = "雪".repeat(220);
        let input = format!(r#"{{"path":"x","edits":[{{"oldText":"{long}", "newText": ""#);
        assert_eq!(next(&input), Some("雪".repeat(96)));
        for s in [
            r#"{"path":"x","edits":[{"oldText":"a,"#,
            r#"{"path":"x","edits":[{"unknown":"a","#,
            r#"{"path":"x","other":[{"oldText":"a","#,
            r#"{"path":"x","edits":[{"oldText":"a"}, "#,
        ] {
            assert_eq!(next(s), None);
        }
    }

    #[test]
    fn argument_guesses_use_only_the_local_transcript() {
        let p = [
            CALL, 1211, ARGS, 1200, 1203, EOS, CALL, 1212, ARGS, 1200, 1204, CALL, 1211, ARGS,
        ];
        let recent = recent_arguments(&p);
        assert_eq!(recent, vec![8, 2]);
        assert_eq!(
            argument_guess(&p, &recent, &[1211], vec![1200]),
            vec![1200, 1203]
        );
        assert_eq!(
            argument_guess(&p, &recent, &[1222], vec![1200]),
            vec![1200, 1204]
        );
        assert_eq!(argument_guess(&p, &recent, &[1222], vec![1201]), vec![1201]);
        assert_eq!(argument_guess(&[], &[], &[1211], vec![1200]), vec![1200]);
    }
    #[test]
    fn argument_copy_is_bounded() {
        let mut p = vec![CALL, 1211, ARGS];
        p.extend([1200; 32]);
        assert_eq!(
            argument_guess(&p, &recent_arguments(&p), &[1211], vec![]).len(),
            ARG_PREVIEW
        );
        p.extend(std::iter::repeat_n(1299, HISTORY_SCAN));
        assert!(recent_arguments(&p).is_empty());
    }

    #[test]
    fn proposals_respect_name_ambiguity_and_stop_on_divergence() {
        let mut d = Decoder {
            openings: vec![Opening {
                name: "read".into(),
                ids: vec![1401, 1402, 1403],
                fields: vec![],
            }],
            argument_offset: Some(0),
            mode: Mode::Name,
            names: vec![
                ("read".into(), vec![1201, 1202]),
                ("run".into(), vec![1201, 1203]),
            ],
            name_prefix: vec![],
            current: String::new(),
            arg_bytes: vec![],
            calls: vec![],
            content: String::new(),
            reasoning: String::new(),
            pending: vec![],
            stop: vec![],
            can_think: false,
            parallel: false,
            sampler: Sampler::parse(&json!({})).unwrap(),
            request: 0,
            count: 0,
            reason_count: 0,
            finish: None,
        };
        assert_eq!(d.tool_suffix(6, true), vec![1201]);
        let compact = Scores::Greedy(Box::new([0.; 66]));
        assert_eq!(d.sample(&compact, None).unwrap(), 1201);
        d.name_prefix = vec![1201];
        // Two legal continuations need the scores of the masked IDs.
        assert!(d.sample(&compact, None).is_err());
        let mut scores = vec![0.; 1204];
        scores[1203] = 1.;
        assert_eq!(d.sample(&Scores::All(scores), None).unwrap(), 1203);
        d.name_prefix = vec![1201, 1202];
        assert_eq!(d.sample(&compact, None).unwrap(), ARGS);
        assert_eq!(d.tool_suffix(3, true), vec![ARGS, 1401, 1402]);
        assert_eq!(d.tool_suffix(3, false), vec![ARGS]);
        d.mode = Mode::Args;
        d.current = "read".into();
        assert_eq!(d.tool_suffix(0, true), Vec::<u32>::new());
        assert_eq!(d.tool_suffix(2, true), vec![1401, 1402]);
        d.follow_argument(1401);
        assert_eq!(d.tool_suffix(2, true), vec![1402, 1403]);
        d.follow_argument(1302);
        d.follow_argument(1402);
        assert!(d.tool_suffix(3, true).is_empty());
    }
    #[test]
    fn stop_crosses_tokens() {
        let stops = vec!["<end>".to_owned()];
        let mut pending = b"hello<e".to_vec();
        assert_eq!(
            split_output(&mut pending, &stops, false),
            ("hello".into(), false)
        );
        pending.extend_from_slice(b"nd>oops");
        assert_eq!(
            split_output(&mut pending, &stops, false),
            (String::new(), true)
        );
        assert!(pending.is_empty());
    }
    #[test]
    fn preserve_partial_utf8() {
        let mut bytes = vec![0xe2];
        assert_eq!(split_output(&mut bytes, &[], false).0, "");
        bytes.extend([0x82, 0xac]);
        assert_eq!(split_output(&mut bytes, &[], false).0, "€");
    }
}
