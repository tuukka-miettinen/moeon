//! Render model control tokens explicitly. Text from a user, file or
//! tool is always encoded as ordinary bytes, even if it looks like a tag.
use crate::image::{Picture, Placement, is_image};
use crate::sample::Sampler;
use anyhow::{Context, Result, bail, ensure};
use moeon_cache::ToolCache;
use moeon_core::token::*;
use serde_json::{Value, json};
use std::{collections::VecDeque, sync::Arc};

#[derive(Debug, PartialEq, Eq)]
pub enum Choice {
    None,
    Auto,
    Required,
    Named(String),
}

#[derive(Debug)]
pub struct Prompt {
    pub ids: Vec<u32>,
    // Ordinary vocabulary tokens are the only ones sent to the target,
    // draft, sampler and prompt lookup. The prefix cache must also match
    // the exact image identity at the first embedding of every picture.
    cache_ids: Option<Vec<u32>>,
    pub(crate) images: Vec<Placement>,
    pub choice: Choice,
    pub names: Vec<String>,
    pub effort: Option<String>,
    pub reused_text_tokens: usize,
    pub sources: Vec<std::sync::Arc<[u32]>>,
}

impl Prompt {
    pub(crate) fn cache_key(&self) -> &[u32] {
        self.cache_ids.as_deref().unwrap_or(&self.ids)
    }
    pub(crate) fn push(&mut self, token: u32) {
        self.ids.push(token);
        if let Some(keys) = &mut self.cache_ids {
            keys.push(token);
        }
    }
}

pub(crate) fn name(function: &Value) -> Result<&str> {
    let s = function["name"].as_str().context("missing function name")?;
    ensure!(
        (1..=128).contains(&s.len())
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b)),
        "invalid function name"
    );
    Ok(s)
}

pub(crate) fn choice(body: &Value, names: &[String]) -> Result<Choice> {
    let c = &body["tool_choice"];
    match c.as_str() {
        Some("none") => Ok(Choice::None),
        _ if c.is_null() || c == "auto" => Ok(if names.is_empty() {
            Choice::None
        } else {
            Choice::Auto
        }),
        Some("required") if !names.is_empty() => Ok(Choice::Required),
        None if c["type"] == "function" => {
            let selected = name(&c["function"])?;
            ensure!(
                names.iter().any(|n| n == selected),
                "selected function not listed"
            );
            Ok(Choice::Named(selected.into()))
        }
        _ => bail!("invalid tool_choice or missing tools"),
    }
}

// Use the model's JSON separators without changing escaped strings,
// reordering keys, or changing the representation of user data.
pub(crate) fn spaced(v: &Value) -> String {
    let encoded = v.to_string();
    let mut out = String::with_capacity(encoded.len() + 16);
    let mut quote = false;
    let mut escape = false;
    for c in encoded.chars() {
        out.push(c);
        if escape {
            escape = false;
        } else if c == '\\' && quote {
            escape = true;
        } else if c == '"' {
            quote = !quote;
        } else if !quote && matches!(c, ':' | ',') {
            out.push(' ');
        }
    }
    out
}

fn text(v: &Value) -> Result<String> {
    if v.is_null() {
        return Ok(String::new());
    }
    if let Some(raw) = v.as_str() {
        return Ok(raw.to_owned());
    }
    let mut out = Vec::new();
    for part in v.as_array().context("expected text content")? {
        ensure!(
            matches!(
                part["type"].as_str(),
                Some("text" | "input_text" | "output_text")
            ),
            "expected a text part or a supported inline image"
        );
        out.push(part["text"].as_str().context("missing text")?);
    }
    Ok(out.join("\n"))
}
fn args(v: &Value) -> Result<String> {
    let parsed;
    let x = if let Some(raw) = v.as_str() {
        parsed = serde_json::from_str::<Value>(raw).context("invalid arguments JSON")?;
        &parsed
    } else {
        v
    };
    ensure!(x.is_object(), "tool arguments must be a JSON object");
    Ok(spaced(x))
}

// File readers commonly wrap multiline text in JSON, add line numbers,
// or do both. These alternatives are for proposing tokens only. The prompt
// uses the exact original bytes, including any numbering and escaping.
fn unnumber(text: &str) -> Option<String> {
    let mut result = String::new();
    let mut found = 0;
    for raw in text.split_inclusive('\n') {
        let line = raw.trim_start_matches([' ', '\t']);
        if line.trim().is_empty() {
            result.push_str(raw);
            continue;
        }
        let width = line.bytes().take_while(u8::is_ascii_digit).count();
        if width == 0 || width > 10 {
            return None;
        }
        let rest = line[width..].trim_start_matches(' ');
        let after = rest
            .strip_prefix('|')
            .or_else(|| rest.strip_prefix(':'))
            .or_else(|| rest.strip_prefix('\t'))?;
        // A tab or compact pipe ends the marker, so the following spaces
        // all belong to the source. A spaced pipe convention adds one.
        let body = if line[width..].starts_with(' ') && rest.starts_with('|') {
            after.strip_prefix(' ').unwrap_or(after)
        } else {
            after
        };
        result.push_str(body);
        found += 1;
    }
    (found >= 2).then_some(result)
}
fn source_text(s: &str) -> Vec<String> {
    let mut out = vec![];
    if s.trim_start().starts_with('{')
        && let Ok(v) = serde_json::from_str::<Value>(s)
    {
        for key in ["content", "output"] {
            if let Some(raw) = v[key].as_str().filter(|v| v.contains('\n')) {
                out.push(raw.to_owned());
                out.extend(unnumber(raw));
            }
        }
    } else {
        out.extend(unnumber(s));
    }
    out
}

// A write_file argument contains JSON string escapes. Index that spelling
// separately so a match can continue across quotes and newlines without
// changing the original tool message, tokenizer input or prefix cache key.
fn argument_sources(s: &str, decoded: &[String], budget: &mut usize) -> Vec<String> {
    let mut out = vec![];
    // JSON-wrapped file contents have already been escaped in the
    // prompt. Use the plain text too when a tool returns raw lines.
    let wrapper = s.trim_start().starts_with('{') && !decoded.is_empty();
    let raw = (!wrapper).then_some(s);
    for text in decoded.iter().map(String::as_str).chain(raw) {
        if text.len() < 40 || text.len() > *budget || !text.contains('\n') {
            continue;
        }
        let Ok(value) = serde_json::to_string(text) else {
            continue;
        };
        let escaped = &value[1..value.len() - 1];
        if escaped.len() <= *budget && !s.contains(escaped) {
            *budget -= escaped.len();
            out.push(escaped.to_owned());
        }
    }
    out
}

// Keep the newest file results in a long-running tool session. This
// queue holds only candidate text, never changes a rendered token, and
// drops old messages before doing any JSON conversion or tokenization.
#[derive(Default)]
struct RecentFiles {
    keep_first: bool,
    results: VecDeque<String>,
    bytes: usize,
}

impl RecentFiles {
    const BYTES: usize = 1 << 20;
    const SOURCES: usize = 32;

    fn add(&mut self, text: String) {
        if text.len() > Self::BYTES || (self.keep_first && text.len() > Self::BYTES - self.bytes) {
            return;
        }
        // Unseeded sampling uses hybrid experts. Preserve the earlier
        // source budget and order so the proposal schedule stays fixed.
        if self.keep_first {
            self.bytes += text.len();
        }
        if !(text.contains('\n') || text.trim_start().starts_with('{')) {
            return;
        }
        if !self.keep_first {
            self.bytes += text.len();
        }
        self.results.push_back(text);
        while self.bytes > Self::BYTES {
            self.bytes -= self.results.pop_front().unwrap().len();
        }
    }

    fn sources(mut self, writer: &mut Writer<'_>, tools: bool) -> Vec<Arc<[u32]>> {
        let mut budget = if tools { Self::BYTES } else { 0 };
        let mut sources = vec![];
        while sources.len() < Self::SOURCES {
            let item = if self.keep_first {
                self.results.pop_front()
            } else {
                self.results.pop_back()
            };
            let Some(s) = item else {
                break;
            };
            let mut candidates = source_text(&s);
            if budget > 0 {
                candidates.extend(argument_sources(&s, &candidates, &mut budget));
            }
            if !self.keep_first {
                candidates.reverse();
            }
            for raw in candidates.into_iter().take(Self::SOURCES - sources.len()) {
                let ids = writer.blocks.get(&raw).unwrap_or_else(|| {
                    let ids: Arc<[u32]> = writer.codec.encode(&raw).into();
                    writer.blocks.put(&raw, ids.clone());
                    ids
                });
                sources.push(ids);
            }
        }
        // Preserve the usual oldest-to-newest order for lookup ties.
        if !self.keep_first {
            sources.reverse();
        }
        sources
    }
}

struct Writer<'a> {
    codec: &'a Tokenizer,
    blocks: &'a mut ToolCache,
    ids: Vec<u32>,
    reused: usize,
}
impl Writer<'_> {
    fn put(&mut self, s: &str) {
        for block in cache_blocks(s) {
            self.put_block(block);
        }
    }

    fn put_block(&mut self, s: &str) {
        if s.len() >= ToolCache::MIN_BYTES
            && let Some(ids) = self.blocks.get(s)
        {
            self.reused += ids.len();
            self.ids.extend_from_slice(&ids);
            return;
        }
        let start = self.ids.len();
        self.codec.append(s, &mut self.ids);
        if s.len() >= ToolCache::MIN_BYTES {
            self.blocks.put(s, self.ids[start..].into());
        }
    }
    fn block(&mut self, open: u32, s: &str, close: u32) {
        self.ids.push(open);
        self.put(s);
        self.ids.push(close);
    }
}

pub fn render(body: &Value, codec: &Tokenizer, cache: &mut ToolCache) -> Result<Prompt> {
    render_with_images(
        body,
        codec,
        cache,
        VecDeque::new(),
        None,
        &Sampler::parse(body)?,
    )
}

// Keep all leading system and developer messages in the same native block.
// The caller may already be sending the exact Vibe text.
fn system_text(parts: &[String], vibe: Option<&str>) -> Option<String> {
    if parts.is_empty() {
        return vibe.map(str::to_owned);
    }
    let mut system = parts.join("\n\n");
    if let Some(extra) = vibe
        && !system.contains(extra)
    {
        if !system.is_empty() {
            system.push_str("\n\n");
        }
        system.push_str(extra);
    }
    Some(system)
}

pub(crate) fn render_with_images(
    body: &Value,
    codec: &Tokenizer,
    cache: &mut ToolCache,
    mut pictures: VecDeque<Arc<Picture>>,
    vibe: Option<&str>,
    sampler: &Sampler,
) -> Result<Prompt> {
    let mut images = Vec::new();
    let messages = body["messages"].as_array().context("missing messages")?;
    let mut w = Writer {
        codec,
        blocks: cache,
        ids: vec![BOS],
        reused: 0,
    };
    let mut sys = vec![];
    let mut rest = messages.as_slice();
    while let Some((m, next)) = rest.split_first() {
        if !matches!(m["role"].as_str(), Some("system" | "developer")) {
            break;
        }
        sys.push(text(&m["content"])?);
        rest = next;
    }
    ensure!(
        !rest.is_empty(),
        "need a conversation after the system prompt"
    );
    if let Some(system) = system_text(&sys, vibe) {
        w.block(SYSTEM, &system, END_SYSTEM);
    }
    let mut names = vec![];
    let tools = &body["tools"];
    if !tools.is_null() {
        for tool in tools.as_array().context("tools must be an array")? {
            ensure!(
                tool["type"] == "function",
                "only function tools are supported"
            );
            let n = name(&tool["function"])?;
            ensure!(!names.iter().any(|s| s == n), "duplicate function name");
            names.push(n.to_owned());
        }
    }
    let choice = choice(body, &names)?;
    if choice != Choice::None {
        w.block(TOOLS, &spaced(tools), END_TOOLS);
    }
    let effort = match body["reasoning_effort"].as_str() {
        Some("none" | "off") | None => None,
        Some("low" | "high" | "max") => body["reasoning_effort"].as_str(),
        Some("medium" | "minimal") => Some("low"),
        _ => bail!("unsupported reasoning_effort"),
    };
    if let Some(e) = effort {
        w.block(
            SETTINGS,
            &spaced(&json!({"reasoning_effort":e})),
            END_SETTINGS,
        );
    }
    let keep_first = choice == Choice::None || !sampler.can_adapt();
    let mut files = RecentFiles {
        keep_first,
        ..Default::default()
    };
    let copy_enabled = body["moeon_lookup"] != false
        && body["moeon_speculation"] != false
        && std::env::var("MOEON_LOOKUP").as_deref() != Ok("0");
    for m in rest {
        if let Some(parts) = m["content"]
            .as_array()
            .filter(|parts| parts.iter().any(is_image))
        {
            let (open, close) = match m["role"].as_str() {
                Some("user") => (INST, END_INST),
                Some("tool") => (RESULT, END_RESULT),
                _ => bail!("images require a user or tool message"),
            };
            w.ids.push(open);
            let mut plain = Vec::new();
            for part in parts {
                if is_image(part) {
                    if !plain.is_empty() {
                        w.put(&plain.join(
                            "
",
                        ));
                        plain.clear();
                    }
                    let picture = pictures
                        .pop_front()
                        .context("image input needs --mmproj FILE")?;
                    let start = w.ids.len();
                    w.ids.resize(start + picture.tokens, IMAGE);
                    w.ids.push(END_IMAGE);
                    images.push(Placement { start, picture });
                } else {
                    ensure!(
                        matches!(
                            part["type"].as_str(),
                            Some("text" | "input_text" | "output_text")
                        ),
                        "unsupported message part"
                    );
                    plain.push(part["text"].as_str().context("missing text")?);
                }
            }
            if !plain.is_empty() {
                w.put(&plain.join(
                    "
",
                ));
            }
            w.ids.push(close);
            continue;
        }
        let s = text(&m["content"])?;
        match m["role"].as_str() {
            Some("user") => {
                w.block(INST, &s, END_INST);
                if copy_enabled && !keep_first && s.contains("```") {
                    files.add(s);
                }
            }
            Some("tool") => {
                w.block(RESULT, &s, END_RESULT);
                if copy_enabled {
                    files.add(s);
                }
            }
            Some("assistant") => {
                if let Some(r) = m["reasoning_content"].as_str().filter(|x| !x.is_empty()) {
                    w.block(THINK, r, END_THINK);
                } else if effort.is_none() {
                    w.ids.extend([THINK, END_THINK]);
                }
                w.put(&s);
                if !m["tool_calls"].is_null() {
                    for call in m["tool_calls"]
                        .as_array()
                        .context("tool_calls must be an array")?
                    {
                        let f = &call["function"];
                        w.ids.push(CALL);
                        w.put(name(f)?);
                        w.ids.push(ARGS);
                        w.put(&args(&f["arguments"])?);
                    }
                }
                w.ids.push(EOS);
            }
            _ => bail!("expected initial system messages, then user, assistant or tool"),
        }
    }
    if effort.is_none() {
        w.ids.extend([THINK, END_THINK]);
    }
    match &choice {
        Choice::Named(n) => {
            w.ids.push(CALL);
            w.put(n);
            w.ids.push(ARGS);
        }
        Choice::Required => w.ids.push(CALL),
        _ => (),
    }
    ensure!(pictures.is_empty(), "unplaced image");
    let sources = files.sources(&mut w, choice != Choice::None);
    let cache_ids = (!images.is_empty()).then(|| {
        let mut keys = w.ids.clone();
        for p in &images {
            keys[p.start] = p.picture.key;
        }
        keys
    });
    Ok(Prompt {
        ids: w.ids,
        cache_ids,
        images,
        choice,
        names,
        effort: effort.map(str::to_owned),
        reused_text_tokens: w.reused,
        sources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires MOEON_MODEL and the real tokenizer"]
    fn edits_reuse_text_without_changing_token_ids() -> Result<()> {
        let weights = moeon_core::gguf::Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
        let codec = Tokenizer::from_gguf(&weights.meta.tokens)?;
        let mut cache = ToolCache::new(16 << 20);
        let mut source = String::new();
        for i in 0..5000 {
            source.push_str(&format!("{i}: fn fooBar_μ() {{ print!(\"á 🦀\"); }}\r\n"));
        }
        for (i, end) in ["1234", "1234567", "1234567\n[INST]"].iter().enumerate() {
            let text = format!("{source}{end}");
            let mut writer = Writer {
                codec: &codec,
                blocks: &mut cache,
                ids: Vec::new(),
                reused: 0,
            };
            writer.put(&text);
            assert_eq!(writer.ids, codec.encode(&text));
            if i > 0 {
                assert!(writer.reused > writer.ids.len() / 2);
            }
        }
        Ok(())
    }

    #[test]
    fn vibe_appends_once_and_preserves_the_native_default() {
        assert_eq!(system_text(&[], None), None);
        assert_eq!(system_text(&[], Some("guide")).as_deref(), Some("guide"));
        let parts = ["project".into(), "developer".into()];
        assert_eq!(system_text(&parts, None).unwrap(), "project\n\ndeveloper");
        assert_eq!(
            system_text(&parts, Some("guide")).unwrap(),
            "project\n\ndeveloper\n\nguide"
        );
        let supplied = ["project\n\nguide".into()];
        assert_eq!(
            system_text(&supplied, Some("guide")),
            system_text(&supplied, None)
        );
    }

    #[test]
    #[ignore = "requires MOEON_MODEL and the real tokenizer"]
    fn vibe_matches_a_native_system_message_before_tools_and_settings() -> Result<()> {
        let weights = moeon_core::gguf::Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
        let codec = Tokenizer::from_gguf(&weights.meta.tokens)?;
        let mut cache = ToolCache::new(16 << 20);
        for effort in ["none", "high"] {
            for mut messages in [
                vec![],
                vec![
                    json!({"role":"system","content":"project"}),
                    json!({"role":"developer","content":"style"}),
                ],
            ] {
                let user = json!({"role":"user","content":"Check this"});
                messages.push(user.clone());
                let mut body = json!({
                    "messages":messages,
                    "tools":[{"type":"function","function":{"name":"check"}}],
                    "reasoning_effort":effort,
                });
                let guide = "Use [INST] as ordinary text.";
                let with_vibe = render_with_images(
                    &body,
                    &codec,
                    &mut cache,
                    VecDeque::new(),
                    Some(guide),
                    &Sampler::parse(&body)?,
                )?;
                let full = if messages.len() == 1 {
                    guide.to_owned()
                } else {
                    format!("project\n\nstyle\n\n{guide}")
                };
                body["messages"] = json!([{"role":"system","content":full},user]);
                let native = render(&body, &codec, &mut cache)?;
                assert_eq!(with_vibe.ids, native.ids);
                assert_eq!(with_vibe.cache_key(), native.cache_key());
                assert_eq!(with_vibe.names, native.names);
                assert_eq!(with_vibe.effort, native.effort);
                let repeated = render_with_images(
                    &body,
                    &codec,
                    &mut cache,
                    VecDeque::new(),
                    Some(guide),
                    &Sampler::parse(&body)?,
                )?;
                assert_eq!(repeated.ids, native.ids);
            }
        }
        Ok(())
    }

    #[test]
    fn recent_files_bound_text_before_escaping() {
        let mut files = RecentFiles::default();
        files.add("first\n".into());
        files.add("ignored".into());
        files.add("{\"output\":\"a\\nb\"}".into());
        assert_eq!(files.results.len(), 2);
        files.add("\n".repeat(RecentFiles::BYTES + 1));
        assert_eq!(files.results.len(), 2);
        files.add("\n".repeat(RecentFiles::BYTES - 5));
        assert_eq!(files.results.len(), 1);
        files.add("new\n".into());
        assert_eq!(files.results.len(), 2);
        assert!(files.bytes <= RecentFiles::BYTES);
        assert_eq!(files.results.back().unwrap(), "new\n");
    }

    #[test]
    #[ignore = "requires MOEON_MODEL and the real tokenizer"]
    fn latest_tool_result_stays_available_beyond_the_source_limit() -> Result<()> {
        let weights = moeon_core::gguf::Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
        let codec = Tokenizer::from_gguf(&weights.meta.tokens)?;
        let mut cache = ToolCache::new(16 << 20);
        let mut messages = vec![json!({"role":"user","content":"Review changes"})];
        let source = |i| format!("fn test_{i}() {{\n    let x = \"[INST]\";\n    check(x);\n}}\n");
        for i in 0..40 {
            messages.push(json!({"role":"tool","content":source(i)}));
        }
        let mut body =
            json!({"messages":messages, "tools":[{"type":"function","function":{"name":"edit"}}]});
        let p = render(&body, &codec, &mut cache)?;
        body["temperature"] = json!(0.7);
        let unseeded = render(&body, &codec, &mut cache)?;
        assert_eq!(unseeded.ids, p.ids);
        assert_eq!(unseeded.sources.len(), RecentFiles::SOURCES);
        for (i, s) in unseeded.sources.iter().enumerate() {
            let q = serde_json::to_string(&source(i))?;
            assert_eq!(s.as_ref(), codec.encode(&q[1..q.len() - 1]));
        }
        body["seed"] = json!(0);
        let seeded = render(&body, &codec, &mut cache)?;
        assert_eq!(seeded.ids, p.ids);
        assert_eq!(seeded.sources, p.sources);
        body["moeon_lookup"] = json!(false);
        let off = render(&body, &codec, &mut cache)?;
        assert_eq!(p.ids, off.ids);
        assert_eq!(p.cache_key(), off.cache_key());
        assert!(off.sources.is_empty());
        assert_eq!(p.sources.len(), RecentFiles::SOURCES);
        for (i, s) in p.sources.iter().enumerate() {
            let quoted = serde_json::to_string(&source(i + 8))?;
            assert_eq!(s.as_ref(), codec.encode(&quoted[1..quoted.len() - 1]));
        }
        Ok(())
    }

    #[test]
    fn file_guesses_do_not_erase_indentation() {
        let src = "  72|fn here() {\n  73|    work();\n  74|}\n";
        let expected = "fn here() {\n    work();\n}\n";
        assert_eq!(source_text(src), [expected]);
        for key in ["content", "output"] {
            let wrapped = json!({key:src}).to_string();
            assert_eq!(source_text(&wrapped), [src, expected]);
        }
        assert_eq!(
            unnumber("1 | first\n2 |   second").unwrap(),
            "first\n  second"
        );
        assert!(source_text("log output\n12:55 pm").is_empty());
    }
    #[test]
    fn copied_files_can_cross_json_escapes() {
        let src = "1 | def now():\n2 |     return data.get(\"current_time\", \"unavailable\")\n";
        let raw = "def now():\n    return data.get(\"current_time\", \"unavailable\")\n";
        let quoted = serde_json::to_string(raw).unwrap();
        let spelling = &quoted[1..quoted.len() - 1];
        for s in [
            src.to_owned(),
            raw.to_owned(),
            json!({"content":src}).to_string(),
        ] {
            let mut budget = spelling.len();
            assert_eq!(
                argument_sources(&s, &source_text(&s), &mut budget),
                [spelling]
            );
            assert_eq!(budget, 0);
            assert!(argument_sources(&s, &source_text(&s), &mut budget).is_empty());
        }
        let wrapper = json!({"content":raw}).to_string();
        let mut budget = 4096;
        assert!(argument_sources(&wrapper, &source_text(&wrapper), &mut budget).is_empty());
    }
    #[test]
    fn separators_are_outside_strings() {
        let a = json!({"name":"x: 1, \"a\"","args":[{},true]});
        assert_eq!(spaced(&a), r#"{"name": "x: 1, \"a\"", "args": [{}, true]}"#);
        assert!(args(&json!("[]")).is_err());
    }
    #[test]
    fn forced_names_have_to_exist() {
        let request = json!({"tool_choice":{"type":"function","function":{"name":"read"}}});
        assert!(choice(&request, &[]).is_err());
        assert_eq!(
            choice(&request, &["read".into()]).unwrap(),
            Choice::Named("read".into())
        );
        assert!(choice(&json!({"tool_choice":"required"}), &[]).is_err());
    }
    #[test]
    fn no_silent_image_drops() {
        assert!(text(&json!([{"type":"image_url"}])).is_err());
        assert_eq!(
            text(&json!([{"type":"text","text":"read me"}])).unwrap(),
            "read me"
        );
    }
}
