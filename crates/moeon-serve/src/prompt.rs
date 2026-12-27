//! Render model control tokens explicitly. Text from a user, file or
//! tool is always encoded as ordinary bytes, even if it looks like a tag.
use anyhow::{Context, Result, bail, ensure};
use moeon_cache::ToolCache;
use moeon_core::token::*;
use serde_json::{Value, json};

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
    pub choice: Choice,
    pub names: Vec<String>,
    pub effort: Option<String>,
    pub reused_text_tokens: usize,
}

fn name(function: &Value) -> Result<&str> {
    let s = function["name"].as_str().context("missing function name")?;
    ensure!(
        (1..=128).contains(&s.len())
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b)),
        "invalid function name"
    );
    Ok(s)
}

fn choice(body: &Value, names: &[String]) -> Result<Choice> {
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
fn spaced(v: &Value) -> String {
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
            "only text messages are supported"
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

struct Writer<'a> {
    codec: &'a Tokenizer,
    blocks: &'a mut ToolCache,
    ids: Vec<u32>,
    reused: usize,
}
impl Writer<'_> {
    fn put(&mut self, s: &str) {
        if s.len() >= 256
            && let Some(ids) = self.blocks.get(s)
        {
            self.reused += ids.len();
            self.ids.extend_from_slice(&ids);
            return;
        }
        let start = self.ids.len();
        self.codec.append(s, &mut self.ids);
        if s.len() >= 256 {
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
    if !sys.is_empty() {
        w.block(SYSTEM, &sys.join("\n\n"), END_SYSTEM);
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
    for m in rest {
        let s = text(&m["content"])?;
        match m["role"].as_str() {
            Some("user") => w.block(INST, &s, END_INST),
            Some("tool") => w.block(RESULT, &s, END_RESULT),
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
    Ok(Prompt {
        ids: w.ids,
        choice,
        names,
        effort: effort.map(str::to_owned),
        reused_text_tokens: w.reused,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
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
