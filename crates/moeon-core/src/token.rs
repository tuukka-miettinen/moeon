//! Tekken v15 for the GGUF's gpt2 byte alphabet. Split numeric runs from
//! the right in one pass. No regex backtracking on large code or logs.
use anyhow::{Result, bail, ensure};
use rustc_hash::FxHashMap;
use std::{cmp::Reverse, collections::BinaryHeap};
use unicode_general_category::{GeneralCategory::*, get_general_category};

pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const INST: u32 = 3;
pub const END_INST: u32 = 4;
pub const TOOLS: u32 = 5;
pub const END_TOOLS: u32 = 6;
pub const RESULT: u32 = 7;
pub const END_RESULT: u32 = 8;
pub const CALL: u32 = 9;
pub const IMAGE: u32 = 10;
pub const END_IMAGE: u32 = 13;
pub const SYSTEM: u32 = 17;
pub const END_SYSTEM: u32 = 18;
pub const ARGS: u32 = 32;
pub const THINK: u32 = 34;
pub const END_THINK: u32 = 35;
pub const SETTINGS: u32 = 36;
pub const END_SETTINGS: u32 = 37;
pub const TEXT: u32 = 1000;

pub struct Tokenizer {
    rank: FxHashMap<Box<[u8]>, u32>,
    bytes: Vec<Box<[u8]>>,
}

pub(crate) fn byte(c: char) -> Result<u8> {
    let value = c as u32;
    Ok(match value {
        33..=126 | 161..=172 | 174..=255 => value as u8,
        256..=288 => (value - 256) as u8,
        289..=322 => (value - 289 + 127) as u8,
        323 => 173,
        _ => bail!("unexpected symbol in GGUF byte alphabet U+{value:04x}"),
    })
}

const U: u8 = 1;
const L: u8 = 2;
pub(crate) const N: u8 = 4;
const MARK: u8 = 8;
pub(crate) fn class(c: char) -> u8 {
    if c.is_ascii() {
        return match c {
            'A'..='Z' => U,
            'a'..='z' => L,
            '0'..='9' => N,
            _ => 0,
        };
    }
    match get_general_category(c) {
        UppercaseLetter | TitlecaseLetter => U,
        LowercaseLetter => L,
        ModifierLetter | OtherLetter => U | L,
        NonspacingMark | SpacingMark | EnclosingMark => MARK | U | L,
        DecimalNumber | LetterNumber | OtherNumber => N,
        _ => 0,
    }
}
pub(crate) fn sep(c: char) -> bool {
    matches!(c, '\n' | '\r')
}
fn prefix(c: char) -> bool {
    let k = class(c);
    k == 0 || k & MARK != 0
}

/// Return pieces that can be tokenized independently. An edit near the
/// end of a large message can then reuse the earlier pieces verbatim.
/// A letter or digit followed by ASCII punctuation or whitespace must
/// end a piece of `split`. In particular, never split inside a number,
/// whose groups of three depend on the end of the run.
pub fn cache_blocks(mut text: &str) -> impl Iterator<Item = &str> {
    // Keep even a full-window message within half the 256-entry text
    // cache. Leave at least 256 bytes for the final cacheable chunk.
    let target = text.len().div_ceil(128).max(1).next_multiple_of(16 * 1024);
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        let cut = if text.len() >= target + 256 {
            cache_cut(text, target)
        } else {
            text.len()
        };
        let (block, tail) = text.split_at(cut);
        text = tail;
        Some(block)
    })
}

fn cache_cut(text: &str, target: usize) -> usize {
    let bytes = text.as_bytes();
    bytes[target - 1..bytes.len() - 255]
        .windows(2)
        .position(|p| {
            p[0].is_ascii_alphanumeric() && p[1].is_ascii() && !p[1].is_ascii_alphanumeric()
        })
        .map_or(bytes.len(), |i| target + i)
}

fn split(text: &str, mut emit: impl FnMut(&[u8])) {
    let mut s = text;
    while !s.is_empty() {
        let mut chars = s.chars();
        let c = chars.next().unwrap();
        let size = c.len_utf8();
        let k = class(c);
        if k == N {
            let count = 1 + chars.take_while(|&x| class(x) == N).count();
            let mut first = 0;
            for (j, (offset, _)) in s.char_indices().take(count).enumerate() {
                if j != 0 && (count - j).is_multiple_of(3) {
                    emit(&s.as_bytes()[first..offset]);
                    first = offset;
                }
            }
            let end = s.char_indices().nth(count).map_or(s.len(), |p| p.0);
            emit(&s.as_bytes()[first..end]);
            s = &s[end..];
            continue;
        }
        let mut n = 0;
        if !sep(c) && prefix(c) && chars.clone().next().is_some_and(|x| class(x) & 3 != 0) {
            n = size;
        }
        if n > 0 || k & 3 != 0 {
            let mut lower = false;
            for w in s[n..].chars() {
                let group = class(w);
                if group & 3 == 0 || lower && group & L == 0 {
                    break;
                }
                lower |= group & U == 0;
                n += w.len_utf8();
            }
        } else if !c.is_whitespace()
            || c == ' '
                && chars
                    .clone()
                    .next()
                    .is_some_and(|x| !x.is_whitespace() && prefix(x))
        {
            n = if c == ' ' { 1 } else { 0 };
            for w in s[n..].chars() {
                if w.is_whitespace() || !prefix(w) {
                    break;
                }
                n += w.len_utf8();
            }
            for w in s[n..].chars() {
                if w != '/' && !sep(w) {
                    break;
                }
                n += w.len_utf8();
            }
        } else {
            let (mut last, mut newline) = (0, 0);
            for w in s.chars() {
                if !w.is_whitespace() {
                    break;
                }
                last = n;
                n += w.len_utf8();
                if sep(w) {
                    newline = n;
                }
            }
            if newline > 0 {
                n = newline;
            } else if n < s.len() && last > 0 {
                n = last;
            }
        }
        debug_assert!(n > 0);
        emit(&s.as_bytes()[..n]);
        s = &s[n..];
    }
}

impl Tokenizer {
    pub fn from_gguf(tokens: &[String]) -> Result<Self> {
        ensure!(tokens.len() == 262144, "wrong vocabulary");
        for (i, s) in [
            (BOS, "<s>"),
            (EOS, "</s>"),
            (CALL, "[TOOL_CALLS]"),
            (ARGS, "[ARGS]"),
            (END_THINK, "[/THINK]"),
        ] {
            ensure!(tokens[i as usize] == s, "unexpected control token {i}");
        }
        let mut rank = FxHashMap::default();
        rank.reserve(tokens.len());
        let mut bytes = Vec::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            let decoded = if i < TEXT as usize {
                vec![]
            } else {
                t.chars().map(byte).collect::<Result<Vec<_>>>()?
            }
            .into_boxed_slice();
            if i >= TEXT as usize {
                ensure!(
                    !decoded.is_empty() && rank.insert(decoded.clone(), i as u32).is_none(),
                    "bad vocabulary entry {i}"
                );
            }
            bytes.push(decoded);
        }
        for v in 0..256 {
            ensure!(
                *bytes[v + TEXT as usize] == [v as u8],
                "missing byte token {v}"
            );
        }
        Ok(Self { rank, bytes })
    }
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b)
    }
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 8);
        self.append(text, &mut ids);
        ids
    }
    pub fn append(&self, text: &str, ids: &mut Vec<u32>) {
        split(text, |part| {
            if part.len() == 1 {
                ids.push(TEXT + part[0] as u32);
            } else if let Some(&v) = self.rank.get(part) {
                ids.push(v);
            } else {
                self.merge(part, ids);
            }
        });
    }
    fn merge(&self, bytes: &[u8], out: &mut Vec<u32>) {
        if bytes.len() <= 48 {
            let mut border = [0usize; 49];
            for (i, b) in border.iter_mut().enumerate() {
                *b = i;
            }
            let mut n = bytes.len();
            while n > 1 {
                let Some((_, cut)) = (0..n - 1)
                    .filter_map(|i| {
                        self.rank
                            .get(&bytes[border[i]..border[i + 2]])
                            .map(|&v| (v, i + 1))
                    })
                    .min()
                else {
                    break;
                };
                border.copy_within(cut + 1..=n, cut);
                n -= 1;
            }
            out.extend(
                border[..=n]
                    .windows(2)
                    .map(|w| self.rank[&bytes[w[0]..w[1]]]),
            );
            return;
        }
        // Long runs of punctuation and spaces can be tens of kilobytes.
        // Keep a linked list of live boundaries, plus stale-checked pairs.
        let n = bytes.len();
        let mut prev: Vec<usize> = (0..=n).map(|i| i.saturating_sub(1)).collect();
        let mut next: Vec<usize> = (1..=n + 1).collect();
        let mut todo = BinaryHeap::new();
        let push = |todo: &mut BinaryHeap<_>, next: &[usize], a: usize| {
            let b = next[a];
            if b >= n {
                return;
            }
            let end = next[b];
            if let Some(&v) = self.rank.get(&bytes[a..end]) {
                todo.push(Reverse((v, a, b, end)));
            }
        };
        for j in 0..n - 1 {
            push(&mut todo, &next, j);
        }
        while let Some(Reverse((_, a, b, end))) = todo.pop() {
            if next[a] != b || next[b] != end {
                continue;
            }
            next[a] = end;
            next[b] = n + 1;
            prev[end] = a;
            if a > 0 {
                push(&mut todo, &next, prev[a]);
            }
            push(&mut todo, &next, a);
        }
        let mut j = 0;
        while j < n {
            out.push(self.rank[&bytes[j..next[j]]]);
            j = next[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parts(s: &str) -> Vec<String> {
        let mut result = vec![];
        split(s, |b| {
            result.push(std::str::from_utf8(b).unwrap().to_string())
        });
        result
    }
    #[test]
    fn numbers() {
        assert_eq!(
            parts("a1234567 001234 12"),
            ["a", "1", "234", "567", " ", "001", "234", " ", "12"]
        );
        assert_eq!(parts("１２３４５６７"), ["１", "２３４", "５６７"]);
    }
    #[test]
    fn cached_blocks_preserve_every_pretoken() {
        let line = " [INST] f\u{301}oo(λ_μ, '🦀日本語', 123456789)\r\n\tval2=None; /\n";
        let text = line.repeat(1800);
        let chunks: Vec<_> = cache_blocks(&text).collect();
        assert!(chunks.len() > 2);
        assert!(chunks.iter().all(|block| block.len() >= 256));
        assert_eq!(
            chunks.into_iter().flat_map(parts).collect::<Vec<_>>(),
            parts(&text)
        );
        for raw in ["123".repeat(6500), "🦀".repeat(5600), "/ ".repeat(12000)] {
            assert_eq!(cache_blocks(&raw).collect::<Vec<_>>(), [raw.as_str()]);
        }
        assert_eq!(cache_blocks("").count(), 0);
    }

    #[test]
    fn block_cuts_leave_unicode_and_whitespace_lookahead_intact() {
        for pair in [
            "7A", "1\n", "a ", "B\t", "1\\", "z_", "3４", "a\u{301}", "8/", "4'",
        ] {
            let text = format!("\n   aB₁2{pair}4\r\n /x.{}", " ".repeat(256));
            for target in 1..=text.len() - 256 {
                let cut = cache_cut(&text, target);
                let (left, right) = text.split_at(cut);
                assert_eq!([parts(left), parts(right)].concat(), parts(&text));
            }
        }
    }
    #[test]
    fn code_and_unicode() {
        assert_eq!(
            parts("    fooBar_μ = 3\n\n"),
            ["   ", " foo", "Bar", "_μ", " =", " ", "3", "\n\n"]
        );
        for text in [
            "  a\n    b",
            "a:🦀日本語 á",
            "x\r\n\nλ_μ()",
            " f\u{301}oo",
            "a[INST]",
        ] {
            assert_eq!(parts(text).concat(), text);
        }
    }
    #[test]
    fn alphabet() {
        assert_eq!(byte('Ġ').unwrap(), 32);
        assert_eq!(byte('Ċ').unwrap(), 10);
        assert_eq!(byte('Ń').unwrap(), 173);
        assert_eq!(byte('Ā').unwrap(), 0);
    }
    #[test]
    fn long_runs() {
        let mut rank = FxHashMap::default();
        for n in [1, 2, 4, 8, 16, 32, 64, 128] {
            rank.insert(vec![b' '; n].into_boxed_slice(), n as u32);
        }
        let tk = Tokenizer {
            rank,
            bytes: vec![],
        };
        for n in [3, 20, 47, 83, 1000, 65535] {
            let v = tk.encode(&" ".repeat(n));
            assert_eq!(v.iter().sum::<u32>(), n as u32);
            assert!(v.windows(2).all(|p| p[0] >= p[1]));
        }
    }
}
