//! Streaming and non-streaming Qwen4 share the same token consumer. Only
//! verified target tokens reach it, including during sampled drafting.
use super::{
    Job,
    tools::{CALL, CLOSE, Tools},
};
use crate::{
    decode::split_output,
    sample::Sampler,
    worker::{Packet, send_delta},
};
use anyhow::Result;
use moeon_core::flash::{
    END, END_THINK, EOS, Tokenizer, chat_controls,
    qwen4::{self, Choice, Options, Selection},
};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicBool, Ordering};

struct Reply<'a> {
    tools: &'a Tools,
    thinking: bool,
    pending: Vec<u8>,
    reason: String,
    text: String,
    writing: Option<String>,
    calls: Vec<Value>,
    stopped: bool,
}

fn sample(sampler: &mut Sampler, choice: &Choice<'_>, allowed: &[u32]) -> Result<u32> {
    if sampler.greedy() {
        return Ok(choice.greedy(allowed));
    }
    if let Some(id) = sampler.pick_filtered_in(&choice.shortlist, EOS, allowed) {
        return Ok(id);
    }
    Ok(sampler.pick_in(&choice.dense()?, 0..EOS as usize, allowed))
}

impl<'a> Reply<'a> {
    fn new(tools: &'a Tools, thinking: bool) -> Self {
        Self {
            tools,
            thinking,
            pending: Vec::new(),
            reason: String::new(),
            text: String::new(),
            writing: tools.initial(),
            calls: Vec::new(),
            stopped: false,
        }
    }
    fn controls(&self) -> &'static [u32] {
        if self.writing.is_some() {
            &[EOS, END, CLOSE]
        } else if !self.thinking && self.tools.enabled() {
            &[EOS, END, CALL]
        } else {
            chat_controls(self.thinking)
        }
    }
    fn push(
        &mut self,
        id: u32,
        piece: &[u8],
        last: bool,
        stops: &[String],
        serial: u64,
        mut send: impl FnMut(Value) -> Result<()>,
    ) -> Result<bool> {
        if id < EOS {
            self.pending.extend_from_slice(piece);
        }
        let (piece, matched) = split_output(&mut self.pending, stops, last || id >= EOS);
        if !piece.is_empty() {
            if let Some(raw) = self.writing.as_mut() {
                raw.push_str(&piece);
            } else if self.thinking {
                self.reason.push_str(&piece);
                send(json!({"reasoning_content":piece}))?;
            } else {
                self.text.push_str(&piece);
                send(json!({"content":piece}))?;
            }
        }
        self.stopped = matched || matches!(id, END | EOS);
        if !self.stopped {
            match id {
                END_THINK => self.thinking = false,
                CALL => self.writing = Some(String::new()),
                CLOSE => {
                    if let Some(function) = self
                        .writing
                        .as_deref()
                        .and_then(|raw| self.tools.parse_call(raw))
                    {
                        let i = self.calls.len();
                        let call = json!({"id":format!("call_q{serial:x}_{i}"),"type":"function","function":function});
                        let mut delta = call.clone();
                        delta["index"] = json!(i);
                        send(json!({"tool_calls":[delta]}))?;
                        self.calls.push(call);
                        self.writing = None;
                    } else {
                        self.stopped = true;
                    }
                }
                _ => (),
            }
        }
        if (self.stopped || last)
            && let Some(partial) = self.writing.take()
        {
            // Preserve a malformed or incomplete call as ordinary text.
            let text = format!(
                "<tool_call>{partial}{}",
                if id == CLOSE { "</tool_call>" } else { "" }
            );
            self.text.push_str(&text);
            send(json!({"content":text}))?;
        }
        Ok(!self.stopped)
    }

    fn finish(self, reasoning: bool) -> (Value, &'static str) {
        let mut message = json!({"role":"assistant","content":self.text});
        if reasoning {
            message["reasoning_content"] = json!(self.reason);
        }
        let finish = if !self.calls.is_empty() {
            message["tool_calls"] = Value::Array(self.calls);
            "tool_calls"
        } else if self.stopped {
            "stop"
        } else {
            "length"
        };
        (message, finish)
    }
}

impl Job {
    pub(super) fn fast(
        &mut self,
        model: &mut qwen4::Session,
        tok: &Tokenizer,
        draft: usize,
        stopping: &AtomicBool,
    ) -> Result<()> {
        let cancel = || self.sink.is_closed() || stopping.load(Ordering::Acquire);
        if cancel() {
            return Ok(());
        }
        let mut reply = Reply::new(self.tools.as_ref().unwrap(), self.think);
        let selection = if self.sampler.greedy() {
            Selection::Greedy
        } else {
            Selection::Filtered(self.sampler.window())
        };
        let opts = Options {
            selection,
            draft,
            max_tokens: self.limit,
        };
        let mut count = 0;
        let mut interrupted = None;
        let t = model.generate_images(&self.ids, &self.images, opts, cancel, |row| {
            let id = sample(&mut self.sampler, row, reply.controls())?;
            count += 1;
            let more = reply.push(
                id,
                tok.bytes(id),
                count == self.limit,
                &self.stops,
                self.serial,
                |value| {
                    if self.stream {
                        send_delta(&self.sink, value)?;
                    }
                    Ok(())
                },
            );
            match more {
                Ok(again) => Ok((id, again)),
                Err(err) => {
                    interrupted = Some(err);
                    Ok((id, false))
                }
            }
        })?;
        if cancel() {
            return Ok(());
        }
        if let Some(err) = interrupted {
            let _ = self.sink.try_send(Packet::Error(err.to_string()));
            return Ok(());
        }
        let (message, finish) = reply.finish(self.think);
        let n = self.ids.len();
        let _=self.sink.try_send(Packet::Done{
            message,finish,
            usage:json!({"prompt_tokens":n,"completion_tokens":t.generated,"total_tokens":n+t.generated,
                "prompt_tokens_details":{"cached_tokens":t.cached,"image_tokens":self.images.iter().map(|pic|pic.cells()).sum::<usize>()}}),
            timings:json!({"prompt_n":n-t.cached,"cache_n":t.cached,"predicted_n":t.generated,
                "prompt_ms":t.prefill.as_secs_f64()*1000.,"predicted_ms":t.decode.as_secs_f64()*1000.,
                "prompt_pause_ms":t.prefill_pause.as_secs_f64()*1000.,"decode_pause_ms":t.decode_pause.as_secs_f64()*1000.,
                "decode_passes":t.passes,"lookup_n":t.lookup,"lookup_accepted":t.copied,"draft_n":t.proposed,"draft_n_accepted":t.accepted,"vram_experts":model.resident()})
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_complete_control_delimited_call_is_an_action() {
        let tools = Tools::parse(&json!({"tools":[{"name":"read"}]})).unwrap();
        let mut reply = Reply::new(&tools, true);
        let mut deltas = Vec::new();
        let mut send = |v| {
            deltas.push(v);
            Ok(())
        };
        let raw = b"\n<function=read>\n<parameter=path>\nfile\n</parameter>\n</function>\n";
        assert!(!reply.controls().contains(&CALL));
        for (id, s) in [
            (12, &b"why"[..]),
            (END_THINK, &[]),
            (CALL, &[]),
            (2, &raw[..]),
            (CLOSE, &[]),
            (END, &[]),
        ] {
            reply.push(id, s, false, &[], 42, &mut send).unwrap();
        }
        let (msg, finish) = reply.finish(true);
        assert_eq!(finish, "tool_calls");
        assert_eq!(msg["reasoning_content"], "why");
        assert_eq!(
            msg["tool_calls"][0]["function"]["arguments"],
            r#"{"path":"file"}"#
        );
        assert_eq!(deltas[1]["tool_calls"][0]["index"], 0);
        let mut reply = Reply::new(&tools, false);
        reply.push(CALL, &[], false, &[], 42, |_| Ok(())).unwrap();
        reply.push(2, raw, true, &[], 42, |_| Ok(())).unwrap();
        let (msg, finish) = reply.finish(false);
        assert_eq!(finish, "length");
        assert!(msg["tool_calls"].is_null());
        assert!(msg["content"].as_str().unwrap().starts_with("<tool_call>"));
    }
}
