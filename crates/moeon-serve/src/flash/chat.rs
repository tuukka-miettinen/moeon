//! Render the Qwen4 GGUF template as token IDs. Only this formatter can
//! insert controls. Text, tool results and file contents always use BPE.
use super::tools::{self, CALL, CLOSE, Tools};
use crate::image::{is_image, qwen_images};
use anyhow::{Context, Result, bail, ensure};
use moeon_core::flash::qwen4::{IMAGE_PAD, Image};
use moeon_core::flash::{END, END_THINK, START, THINK, Tokenizer};
use serde_json::Value;
use std::collections::VecDeque;

pub(super) struct Chat {
    pub ids: Vec<u32>,
    pub thinking: bool,
    pub tools: Tools,
    pub images: Vec<Image>,
}

fn effort(body: &Value) -> Result<&'static str> {
    let kw = &body["chat_template_kwargs"];
    let setting = [
        &body["reasoning_effort"],
        &body["reasoning"]["effort"],
        &kw["reasoning_effort"],
    ]
    .into_iter()
    .find(|x| !x.is_null());
    let enabled = [&kw["enable_thinking"], &body["enable_thinking"]]
        .into_iter()
        .find(|x| !x.is_null())
        .map(|x| x.as_bool().context("enable_thinking must be boolean"))
        .transpose()?;
    // Keep Moeon's existing default of starting directly in the answer.
    let effort = match setting
        .map(|x| x.as_str().context("reasoning_effort must be text"))
        .transpose()?
    {
        None if enabled == Some(true) => "high",
        None | Some("off" | "none") => "off",
        Some("minimal" | "low") => "low",
        Some("medium" | "high") => "high",
        Some("xhigh" | "max") => "xhigh",
        _ => bail!("expected off, low, high or xhigh for reasoning_effort"),
    };
    ensure!(
        enabled.is_none_or(|v| v == (effort != "off")),
        "conflicting Qwen4 thinking settings"
    );
    Ok(effort)
}

struct Writer<'a> {
    token: &'a Tokenizer,
    ids: Vec<u32>,
    buf: String,
    pending: VecDeque<Image>,
    images: Vec<Image>,
}
impl Writer<'_> {
    fn flush(&mut self) {
        self.token.append(&self.buf, &mut self.ids);
        self.buf.clear();
    }
    fn control(&mut self, id: u32) {
        self.flush();
        self.ids.push(id);
    }
    fn open(&mut self, role: &str) {
        self.control(START);
        self.buf.push_str(role);
        self.buf.push('\n');
    }
    fn close(&mut self) {
        self.control(END);
        self.buf.push('\n');
    }
    fn content(&mut self, v: &Value, trim: bool) -> Result<()> {
        let start = self.buf.len();
        match v {
            Value::Null => (),
            Value::String(s) => self.buf.push_str(s),
            Value::Array(parts) => {
                for part in parts {
                    if let Some(s) = part.as_str() {
                        self.buf.push_str(s);
                    } else if is_image(part) {
                        ensure!(!trim, "unexpected image in assistant history");
                        let mut image = self.pending.pop_front().context("missing Qwen4 image")?;
                        self.control(248053);
                        image.start = self.ids.len();
                        self.ids.resize(image.start + image.cells(), IMAGE_PAD);
                        self.images.push(image);
                        self.control(248054);
                    } else {
                        match part["type"].as_str() {
                            Some("text" | "input_text" | "output_text") | None => self
                                .buf
                                .push_str(part["text"].as_str().context("missing text")?),
                            Some("reasoning" | "thinking") => (),
                            _ => bail!("unsupported message content part"),
                        }
                    }
                }
            }
            _ => bail!("expected message text or a list of parts"),
        }
        if trim {
            let keep = self.buf[start..].trim();
            let leading = self.buf[start..].len() - self.buf[start..].trim_start().len();
            self.buf.truncate(start + leading + keep.len());
            self.buf.drain(start..start + leading);
        }
        Ok(())
    }
}

fn results(messages: &[Value]) -> Vec<&Value> {
    let mut batch: Vec<_> = messages.iter().collect();
    // Reorder only a fully identified text-only run. Otherwise keep the
    // original order, including all interleaved user and tool images.
    let mut i = 0;
    while i < batch.len() {
        if i == 0 || batch[i]["role"] != "tool" || batch[i - 1]["role"] != "assistant" {
            i += 1;
            continue;
        }
        let count = batch[i..]
            .iter()
            .take_while(|m| m["role"] == "tool")
            .count();
        let calls = batch[i - 1]["tool_calls"].as_array();
        let slice = &mut batch[i..i + count];
        let index = |m: &Value| {
            let id = m["tool_call_id"].as_str()?;
            calls?.iter().position(|c| c["id"] == id)
        };
        if slice
            .iter()
            .all(|m| index(m).is_some() && (m["content"].is_string() || m["content"].is_null()))
        {
            slice.sort_by_key(|m| index(m));
        }
        i += count;
    }
    batch
}

pub(super) fn render(body: &Value, token: &Tokenizer, vision: bool) -> Result<Chat> {
    let effort = effort(body)?;
    let preserve = match &body["chat_template_kwargs"]["preserve_thinking"] {
        Value::Null => true,
        other => other
            .as_bool()
            .context("preserve_thinking must be boolean")?,
    };
    let messages = body["messages"].as_array().context("missing messages")?;
    ensure!(!messages.is_empty(), "empty messages");
    let last_user = messages
        .iter()
        .rposition(|m| m["role"] == "user")
        .unwrap_or(0);
    let mut w = Writer {
        token,
        buf: String::new(),
        pending: qwen_images(body, vision)?,
        images: Vec::new(),
        ids: Vec::new(),
    };
    let tools = Tools::parse(body)?;
    w.open("system");
    w.buf
        .push_str(&format!("Reasoning effort is set to {effort}."));
    if tools.enabled() {
        tools.definitions(&mut w.buf);
        w.control(CALL);
        w.buf.push_str("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        w.control(CLOSE);
    }
    w.close();
    for (i, m) in results(messages).into_iter().enumerate() {
        let role = match m["role"].as_str() {
            Some("developer") => "system",
            Some(role @ ("user" | "system" | "assistant" | "tool")) => role,
            _ => bail!("invalid Qwen4 message role"),
        };
        w.open(role);
        if role == "assistant" {
            w.control(THINK);
            if preserve || i >= last_user {
                w.content(m.get("reasoning_content").unwrap_or(&m["reasoning"]), true)?;
            }
            w.control(END_THINK);
            w.content(&m["content"], true)?;
            if !m["tool_calls"].is_null() {
                for call in m["tool_calls"]
                    .as_array()
                    .context("invalid assistant tool calls")?
                {
                    w.control(CALL);
                    w.buf.push_str(&tools::history(call)?);
                    w.control(CLOSE);
                }
            }
        } else {
            w.content(&m["content"], false)?;
            if role == "tool" {
                w.buf.push('\n');
            }
        }
        w.close();
    }
    w.open("assistant");
    w.control(THINK);
    let forced = tools.initial();
    let thinking = effort != "off" && forced.is_none();
    if !thinking {
        w.control(END_THINK);
    }
    if let Some(begin) = forced {
        w.control(CALL);
        w.buf.push_str(&begin);
    }
    w.flush();
    ensure!(w.pending.is_empty(), "unused Qwen4 image");
    Ok(Chat {
        images: w.images,
        ids: w.ids,
        thinking,
        tools,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn compatible_effort() {
        assert_eq!(effort(&json!({})).unwrap(), "off");
        assert_eq!(
            effort(&json!({"reasoning_effort":"medium"})).unwrap(),
            "high"
        );
        assert_eq!(
            effort(&json!({"chat_template_kwargs":{"enable_thinking":true}})).unwrap(),
            "high"
        );
        assert!(effort(&json!({"enable_thinking":false,"reasoning_effort":"low"})).is_err());
    }
    #[test]
    fn sort_complete_results_only() {
        let mut data = [
            json!({"role":"assistant","tool_calls":[{"id":"x"},{"id":"y"}]}),
            json!({"role":"tool","tool_call_id":"y","content":"Y"}),
            json!({"role":"tool","tool_call_id":"x","content":"X"}),
        ];
        assert_eq!(results(&data)[1]["content"], "X");
        data[1]["tool_call_id"] = Value::Null;
        assert_eq!(results(&data)[1]["content"], "Y");
    }
}
