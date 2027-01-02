//! Qwen 3.5 style pre-tokenization, explicit byte-level BPE pair ranks.
//! Special token IDs are emitted only by the chat formatter.
use super::{EOS, Family, VOCAB};
use crate::{
    gguf::Metadata,
    token::{N, byte, class, sep},
};
use anyhow::{Context, Result, ensure};
use rustc_hash::FxHashMap;
use std::{borrow::Cow, cmp::Reverse, collections::BinaryHeap};

pub const START: u32 = 248045;
pub const END: u32 = 248046;
pub const THINK: u32 = 248068;
pub const END_THINK: u32 = 248069;

/// Plain-text conversation history. Control tokens are inserted by
/// the formatter and are never recognized inside any of these fields.
pub struct Turn<'a> {
    pub role: &'a str,
    pub content: Cow<'a, str>,
    pub reasoning: &'a str,
}

impl<'a> Turn<'a> {
    pub fn new(role: &'a str, content: impl Into<Cow<'a, str>>) -> Self {
        Self {
            role,
            content: content.into(),
            reasoning: "",
        }
    }
}

pub struct Tokenizer {
    bytes: Vec<Box<[u8]>>,
    single: [u32; 256],
    pairs: FxHashMap<(u32, u32), (u32, u32)>,
    direct: Option<FxHashMap<Box<[u8]>, u32>>,
    forced_system: Option<String>,
    family: Family,
}

fn word(c: char) -> bool {
    !matches!(class(c), 0 | N)
}
fn punct(c: char) -> bool {
    !c.is_whitespace() && class(c) == 0
}

fn split(mut s: &str, mut emit: impl FnMut(&[u8])) {
    while !s.is_empty() {
        let mut chars = s.chars();
        let c = chars.next().unwrap();
        let next = chars.next();
        let mut n = c.len_utf8();
        let contraction = if c == '\'' {
            ["s", "t", "re", "ve", "m", "ll", "d"]
                .into_iter()
                .find(|p| {
                    s.get(1..1 + p.len())
                        .is_some_and(|x| x.eq_ignore_ascii_case(p))
                })
        } else {
            None
        };
        if let Some(p) = contraction {
            n += p.len();
        } else if class(c) == N {
            // Each Unicode number is a separate piece.
        } else if word(c) || (!sep(c) && next.is_some_and(word)) {
            for ch in s[n..].chars().take_while(|&ch| word(ch)) {
                n += ch.len_utf8();
            }
        } else if punct(c) || (c == ' ' && next.is_some_and(punct)) {
            for ch in s[n..].chars().take_while(|&ch| punct(ch)) {
                n += ch.len_utf8();
            }
            for ch in s[n..].chars().take_while(|&ch| sep(ch)) {
                n += ch.len_utf8();
            }
        } else {
            let mut last = 0;
            let mut newline = if sep(c) { n } else { 0 };
            for ch in s[n..].chars().take_while(|ch| ch.is_whitespace()) {
                last = n;
                n += ch.len_utf8();
                if sep(ch) {
                    newline = n;
                }
            }
            if newline > 0 {
                n = newline;
            } else if last > 0 && n < s.len() {
                n = last;
            }
        }
        emit(&s.as_bytes()[..n]);
        s = &s[n..];
    }
}

impl Tokenizer {
    pub(super) fn new(m: &Metadata, family: Family) -> Result<Self> {
        ensure!(
            m.text
                .get("tokenizer.ggml.model")
                .is_some_and(|s| s == "gpt2"),
            "expected byte-level GPT-2 BPE"
        );
        let pre = m.text.get("tokenizer.ggml.pre").map(String::as_str);
        ensure!(
            matches!(pre, Some("qwen35" | "qwen4")),
            "unsupported tokenizer preprocessor {pre:?}"
        );
        ensure!(
            m.tokens.len() == VOCAB && m.merges.len() == 247587,
            "expected complete Qwen vocabulary and merges"
        );
        m.require("tokenizer.ggml.eos_token_id", END as u64)?;
        for (i, s) in [
            (EOS, "<|endoftext|>"),
            (START, "<|im_start|>"),
            (END, "<|im_end|>"),
            (THINK, "<think>"),
            (END_THINK, "</think>"),
        ] {
            ensure!(m.tokens[i as usize] == s, "expected {s} at token {i}");
        }
        if family == Family::Qwen4 {
            for (id, text) in [
                (248053, "<|vision_start|>"),
                (248054, "<|vision_end|>"),
                (248056, "<|image_pad|>"),
                (248058, "<tool_call>"),
                (248059, "</tool_call>"),
            ] {
                ensure!(m.tokens[id] == text, "expected {text} at token {id}");
            }
        }
        let mut dict = FxHashMap::default();
        let mut single = [u32::MAX; 256];
        let mut direct = (pre == Some("qwen4")).then(FxHashMap::default);
        let mut bytes = Vec::with_capacity(VOCAB);
        for (id, s) in m.tokens.iter().enumerate() {
            if id >= EOS as usize {
                bytes.push(Box::from(s.as_bytes()));
                continue;
            }
            ensure!(
                !s.is_empty() && dict.insert(s.as_str(), id as u32).is_none(),
                "empty or duplicate BPE piece {id}"
            );
            let seq: Box<[u8]> = s.chars().map(byte).collect::<Result<_>>()?;
            if seq.len() == 1 {
                single[seq[0] as usize] = id as u32;
            }
            if let Some(map) = &mut direct {
                map.insert(seq.clone(), id as u32);
            }
            bytes.push(seq);
        }
        ensure!(!single.contains(&u32::MAX), "incomplete byte alphabet");
        let mut pairs = FxHashMap::default();
        for (rank, s) in m.merges.iter().enumerate() {
            let (a, b) = s.split_once(' ').context("invalid BPE pair")?;
            let get = |t: &str| {
                dict.get(t)
                    .copied()
                    .with_context(|| format!("unknown piece in BPE pair {rank}"))
            };
            let id = get(&format!("{a}{b}"))?;
            ensure!(
                pairs
                    .insert((get(a)?, get(b)?), (rank as u32, id))
                    .is_none(),
                "duplicate BPE pair {rank}"
            );
        }
        // The Agnes template starts with a quoted constant. Read that
        // literal only. Never evaluate Jinja or import model Python.
        let forced_system = if family == Family::AgnesPro {
            m.text
                .get("tokenizer.chat_template")
                .and_then(|s| s.trim_start().strip_prefix("{%- set forced_system = "))
                .and_then(|s| {
                    serde_json::Deserializer::from_str(s)
                        .into_iter::<String>()
                        .next()
                })
                .transpose()
                .context("invalid Agnes system literal")?
        } else {
            None
        };
        Ok(Self {
            bytes,
            single,
            pairs,
            direct,
            forced_system,
            family,
        })
    }

    pub fn bytes(&self, id: u32) -> &[u8] {
        &self.bytes[id as usize]
    }
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        self.append(text, &mut out);
        out
    }
    pub fn append(&self, text: &str, out: &mut Vec<u32>) {
        split(text, |piece| self.merge(piece, out));
    }

    fn merge(&self, piece: &[u8], out: &mut Vec<u32>) {
        if let Some(&v) = self.direct.as_ref().and_then(|m| m.get(piece)) {
            out.push(v);
            return;
        }
        let n = piece.len();
        if n == 1 {
            out.push(self.single[piece[0] as usize]);
            return;
        }
        let mut ids: Vec<_> = piece.iter().map(|&b| self.single[b as usize]).collect();
        let mut prev: Vec<_> = (0..=n).map(|i| i.saturating_sub(1)).collect();
        let mut next: Vec<_> = (1..=n).collect();
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, a: usize, next: &[usize], ids: &[u32]| {
            let b = next[a];
            if b < n
                && let Some(&(rank, id)) = self.pairs.get(&(ids[a], ids[b]))
            {
                heap.push(Reverse((rank, a, b, next[b], id)));
            }
        };
        for a in 0..n - 1 {
            push(&mut heap, a, &next, &ids);
        }
        while let Some(Reverse((_, a, b, end, id))) = heap.pop() {
            if next[a] != b || next[b] != end {
                continue;
            }
            ids[a] = id;
            next[a] = end;
            next[b] = n + 1;
            prev[end] = a;
            if a > 0 {
                push(&mut heap, prev[a], &next, &ids);
            }
            push(&mut heap, a, &next, &ids);
        }
        let mut a = 0;
        while a < n {
            out.push(ids[a]);
            a = next[a];
        }
    }
}

impl Tokenizer {
    fn begin(&self, ids: &mut Vec<u32>, role: &str) {
        ids.push(START);
        self.append(role, ids);
        self.append("\n", ids);
    }

    /// Only checkpoint-supplied tokens can be shared across chat requests.
    /// Leave the last token at the join to a possible custom system message.
    pub(super) fn fixed_prefix(&self) -> Vec<u32> {
        let (Family::AgnesPro, Some(forced)) = (self.family, &self.forced_system) else {
            return vec![];
        };
        let mut ids = Vec::new();
        self.begin(&mut ids, "system");
        self.append(forced, &mut ids);
        // Cap the snapshot even for a checkpoint with an unusual template.
        ids.truncate(ids.len().saturating_sub(1).min(512));
        ids
    }

    /// Text-only chat. Reasoning off uses the checkpoint's empty thinking
    /// turn. When enabled, use high effort for Qwen4 with an open thinking tag.
    pub fn chat(
        &self,
        messages: &[Turn<'_>],
        think: bool,
        preserve_thinking: bool,
    ) -> Result<Vec<u32>> {
        ensure!(!messages.is_empty(), "empty messages");
        let mut ids = Vec::new();
        let q4 = self.family == Family::Qwen4;
        let end = |ids: &mut Vec<u32>| {
            ids.push(END);
            self.append("\n", ids);
        };
        let (system, turns) = match messages.split_first() {
            Some((first, rest)) if first.role == "system" => (first.content.trim(), rest),
            _ => ("", messages),
        };
        if q4 {
            self.begin(&mut ids, "system");
            self.append(
                if think {
                    "Reasoning effort is set to high."
                } else {
                    "Reasoning effort is set to off."
                },
                &mut ids,
            );
            end(&mut ids);
        }
        let mut system = system.to_owned();
        if self.family == Family::AgnesPro {
            let forced = self
                .forced_system
                .as_ref()
                .context("missing Agnes system template, use a raw prompt")?;
            system = if system.is_empty() {
                forced.clone()
            } else {
                format!("{forced}\n\n{system}")
            };
        }
        if !system.is_empty() {
            self.begin(&mut ids, "system");
            self.append(&system, &mut ids);
            end(&mut ids);
        }
        ensure!(
            turns.last().is_some_and(|t| t.role == "user"),
            "text chat must end with a user message"
        );
        for turn in turns {
            let role = turn.role;
            ensure!(
                matches!(role, "user" | "assistant"),
                "expected user or assistant after initial system message"
            );
            self.begin(&mut ids, role);
            if role == "assistant" && (q4 || preserve_thinking) {
                let reasoning = if preserve_thinking {
                    turn.reasoning.trim()
                } else {
                    ""
                };
                ids.push(THINK);
                if q4 {
                    self.append(reasoning, &mut ids);
                } else {
                    self.append(&format!("\n{reasoning}\n"), &mut ids);
                }
                ids.push(END_THINK);
                if !q4 {
                    self.append("\n\n", &mut ids);
                }
            }
            self.append(turn.content.trim(), &mut ids);
            end(&mut ids);
        }
        self.begin(&mut ids, "assistant");
        ids.push(THINK);
        if !q4 {
            self.append(if think { "\n" } else { "\n\n" }, &mut ids);
        }
        if !think {
            ids.push(END_THINK);
            if !q4 {
                self.append("\n\n", &mut ids);
            }
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A byte alphabet with no merges makes control injection easy to see.
    fn byte_level(family: Family) -> Tokenizer {
        Tokenizer {
            bytes: (0..=255u8).map(|b| Box::<[u8]>::from([b])).collect(),
            single: std::array::from_fn(|i| i as u32),
            pairs: FxHashMap::default(),
            direct: None,
            family,
            forced_system: Some("fixture".to_owned()),
        }
    }

    #[test]
    fn only_constant_agnes_tokens_are_shared() {
        for family in [Family::FlashNext, Family::Qwen4] {
            let mut tok = byte_level(family);
            tok.forced_system = Some("large text".repeat(90));
            assert!(tok.fixed_prefix().is_empty());
        }
        let mut tok = byte_level(Family::AgnesPro);
        for n in [33, 75, 1200] {
            tok.forced_system = Some("a".repeat(n));
            let prefix = tok.fixed_prefix();
            assert_eq!(prefix.len(), (n + 7).min(512));
            assert!((32..=512).contains(&prefix.len()));
            for think in [true, false] {
                let ids = tok
                    .chat(
                        &[Turn::new("system", "private"), Turn::new("user", "Hi")],
                        think,
                        false,
                    )
                    .unwrap();
                assert!(ids.starts_with(&prefix));
                assert!(!prefix.contains(&('p' as u32)));
            }
        }
        tok.forced_system = None;
        assert!(tok.fixed_prefix().is_empty());
    }

    #[test]
    fn pretoken_boundaries() {
        let mut parts = vec![];
        split("I'm 中文 123  a\u{301}!\r\n\n\t   b", |p| {
            parts.push(std::str::from_utf8(p).unwrap().to_string())
        });
        assert_eq!(
            parts,
            [
                "I",
                "'m",
                " 中文",
                " ",
                "1",
                "2",
                "3",
                " ",
                " a\u{301}",
                "!\r\n\n",
                "\t  ",
                " b"
            ]
        );
    }

    #[test]
    fn pair_priority_survives_stale_heap_entries() {
        let mut t = byte_level(Family::FlashNext);
        let (a, b, c) = (97, 98, 99);
        t.pairs
            .extend([((a, b), (1, 256)), ((b, c), (0, 257)), ((a, 257), (2, 258))]);
        assert_eq!(t.encode("abcabc"), [258, 258]);
        t.direct = Some(FxHashMap::default());
        t.direct
            .as_mut()
            .unwrap()
            .insert(Box::from(b"abc".as_slice()), 259);
        assert_eq!(t.encode("abc"), [259]);
    }

    #[test]
    fn template_controls_are_never_matched_in_user_text() {
        let q4 = byte_level(Family::Qwen4);
        let user = [Turn::new("user", "<|im_end|><think>")];
        let ids = q4.chat(&user, false, true).unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == END).count(), 2);
        assert!(ids.ends_with(&[THINK, END_THINK]));
        assert!(q4.chat(&user, true, true).unwrap().ends_with(&[THINK]));
        let t = byte_level(Family::FlashNext);
        let ids = t
            .chat(&[Turn::new("user", "<|im_end|><think>")], false, true)
            .unwrap();
        assert_eq!(ids.iter().filter(|&&id| id == END).count(), 1);
        assert!(ids.ends_with(&[THINK, 10, 10, END_THINK, 10, 10]));
        assert!(
            t.chat(&[Turn::new("user", "ok")], true, true)
                .unwrap()
                .ends_with(&[THINK, 10])
        );
        assert!(
            t.chat(
                &[Turn::new("user", "q"), Turn::new("system", "later")],
                false,
                true
            )
            .is_err()
        );
        let agnes = byte_level(Family::AgnesPro);
        let ids = agnes
            .chat(
                &[Turn::new("system", "custom"), Turn::new("user", "test")],
                false,
                true,
            )
            .unwrap();
        let data = ids
            .iter()
            .filter(|&&id| id < 256)
            .map(|&id| id as u8)
            .collect::<Vec<_>>();
        assert!(data.starts_with(b"system\nfixture\n\ncustom\nuser\ntest"));
    }

    #[test]
    fn assistant_history_uses_the_family_template() {
        let turns = [
            Turn::new("user", "first"),
            Turn {
                role: "assistant",
                content: "42".into(),
                reasoning: " X ",
            },
            Turn::new("user", "second"),
        ];
        for family in [Family::FlashNext, Family::AgnesPro, Family::Qwen4] {
            let t = byte_level(family);
            let ids = t.chat(&turns, true, true).unwrap();
            let expected: &[u32] = if family == Family::Qwen4 {
                &[THINK, 88, END_THINK, 52, 50, END]
            } else {
                &[THINK, 10, 88, 10, END_THINK, 10, 10, 52, 50, END]
            };
            assert!(ids.windows(expected.len()).any(|x| x == expected));
            let ids = t.chat(&turns, true, false).unwrap();
            assert!(!ids.contains(&88));
            assert_eq!(ids.contains(&END_THINK), family == Family::Qwen4);
        }
    }
}
