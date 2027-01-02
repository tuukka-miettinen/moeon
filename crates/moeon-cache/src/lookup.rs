//! Per-conversation continuation candidates. The model still scores every
//! token. Nothing stored here can cause a prefix-cache hit.
const GAP: u32 = u32::MAX;
const MIN: usize = 3;
const MAX: usize = 48;

#[derive(Debug)]
pub struct Lookup {
    tokens: Vec<u32>,
    // Each bucket heads a newest-first chain. Offsets point into this
    // request's tokens, and zero terminates a chain since matches need MIN.
    heads: Vec<u32>,
    previous: Vec<u32>,
    cursor: usize,
}
impl Lookup {
    pub fn new(expected: usize) -> Self {
        let n = expected.clamp(1024, 131072).next_power_of_two();
        Self {
            tokens: Vec::with_capacity(n),
            heads: vec![0; n],
            previous: Vec::with_capacity(n),
            cursor: 0,
        }
    }
    fn bucket(&self, end: usize) -> usize {
        let t = &self.tokens[end - MIN..end];
        let h =
            t[0].wrapping_mul(0x9e3779b9) ^ t[1].rotate_left(11) ^ t[2].wrapping_mul(0x85ebca6b);
        ((h ^ (h >> 16)) as usize) & (self.heads.len() - 1)
    }
    fn extend(&mut self, ids: &[u32]) {
        let before = self.tokens.len();
        self.tokens.extend_from_slice(ids);
        self.previous.resize(self.tokens.len(), 0);
        // Index only suffixes that already have a successor.
        for end in before.max(MIN)..self.tokens.len() {
            let key = self.bucket(end);
            self.previous[end] = std::mem::replace(&mut self.heads[key], end as u32);
        }
    }
    /// Include decoded file contents as a separate source of guesses.
    /// No match or suggestion may cross a source boundary.
    pub fn source(&mut self, ids: &[u32]) {
        self.extend(ids);
        self.extend(&[GAP]);
    }
    /// Supply the append-only, unmodified model input and emitted tokens.
    /// Grow the index by just the part emitted since the last call.
    pub fn suggest(&mut self, history: &[u32], limit: usize, minimum: usize) -> Vec<u32> {
        self.continuation(history, limit, minimum).1.to_vec()
    }

    /// Return the matched suffix length as well as a bounded continuation.
    /// The caller can shorten less certain proposals before allocating.
    pub fn continuation(
        &mut self,
        history: &[u32],
        limit: usize,
        minimum: usize,
    ) -> (usize, &[u32]) {
        self.search(history, limit, minimum, 4)
    }

    /// Look past repeated punctuation and boilerplate in file contents.
    /// The depth is bounded even when a long file repeats a single line.
    /// Other prompts keep the four most recent candidates per bucket.
    pub fn file_continuation(
        &mut self,
        history: &[u32],
        limit: usize,
        minimum: usize,
    ) -> (usize, &[u32]) {
        self.search(history, limit, minimum, 1024)
    }

    fn search(
        &mut self,
        history: &[u32],
        limit: usize,
        minimum: usize,
        depth: usize,
    ) -> (usize, &[u32]) {
        if limit == 0 || history.len() < self.cursor {
            return (0, &[]);
        }
        self.extend(&history[self.cursor..]);
        self.cursor = history.len();
        if history.len() < MIN {
            return (0, &[]);
        }
        let n = self.tokens.len();
        let mut best = minimum.max(MIN) - 1;
        let mut result = &[][..];
        let mut offset = self.heads[self.bucket(n)];
        for _ in 0..depth {
            if offset == 0 {
                break;
            }
            let end = offset as usize;
            offset = self.previous[end];
            if self.tokens[end] == GAP {
                continue;
            }
            let mut k = 0;
            while k < MAX.min(end).min(history.len())
                && self.tokens[end - 1 - k] == history[history.len() - 1 - k]
            {
                k += 1;
            }
            if k > best {
                best = k;
                let suffix = &self.tokens[end..n.min(end.saturating_add(limit))];
                result = &suffix[..suffix
                    .iter()
                    .position(|&x| x == GAP)
                    .unwrap_or(suffix.len())];
                if k == MAX {
                    break;
                }
            }
        }
        if result.is_empty() {
            (0, &[])
        } else {
            (best, result)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn longer_suffix_beats_more_recent_occurrence() {
        let mut cache = Lookup::new(0);
        let mut h = vec![5, 1, 2, 3, 7, 8, 6, 1, 2, 3, 9, 10, 5, 1, 2, 3];
        assert_eq!(cache.suggest(&h, 2, 3), [7, 8]);
        h.push(7);
        assert_eq!(cache.suggest(&h, 1, 4), [8]);
        h.push(137);
        assert!(cache.suggest(&h, 8, 3).is_empty());
    }
    #[test]
    fn source_boundaries_are_invisible() {
        let mut a = Lookup::new(128);
        a.source(&[1, 2, 3, 4, 5]);
        a.source(&[5, 4, 3, 2, 1]);
        assert_eq!(a.suggest(&[1, 2, 3], 8, 3), [4, 5]);
        assert!(a.suggest(&[1, 2, 3, 4, 5], 8, 3).is_empty());
        assert!(a.suggest(&[1, 2, 3, 4, 5, 5, 4], 8, 3).is_empty());
    }
    #[test]
    fn reports_match_length_even_when_the_continuation_is_shorter() {
        let mut lookup = Lookup::new(0);
        let source = (1..=16).collect::<Vec<_>>();
        lookup.source(&source);
        assert_eq!(lookup.continuation(&source[..7], 7, 8), (0, &[][..]));
        assert_eq!(lookup.continuation(&source[..8], 7, 8), (8, &source[8..15]));
        assert_eq!(
            lookup.continuation(&source[..14], 7, 8),
            (14, &source[14..])
        );
        assert_eq!(lookup.continuation(&source, 7, 8), (0, &[][..]));
    }
    #[test]
    fn file_matches_survive_repeated_delimiters() {
        let mut cache = Lookup::new(0);
        let file = [9, 20, 30, 40, 50, 60, 70, 80, 900, 901];
        cache.source(&file);
        for i in 0..64 {
            cache.source(&[3, 60, 70, 80, i]);
        }
        let history = &file[..8];
        // Four recent matches remain the limit for ordinary lookup.
        assert_eq!(cache.continuation(history, 7, 5), (0, &[][..]));
        assert_eq!(cache.suggest(history, 7, 3), [63]);
        assert_eq!(cache.file_continuation(history, 7, 5), (8, &file[8..]));
        assert_eq!(cache.file_continuation(&file[..9], 7, 5), (9, &file[9..]));
        // No proposal may cross into the next source.
        assert_eq!(cache.file_continuation(&file, 7, 5), (0, &[][..]));
    }

    #[test]
    fn deeper_search_keeps_the_newest_tie_and_checks_the_actual_tokens() {
        let mut cache = Lookup::new(0);
        cache.source(&[4, 5, 6, 7, 8, 1]);
        cache.source(&[4, 5, 6, 7, 8, 2]);
        // Four identical last tokens are not a five-token match.
        cache.source(&[0, 5, 6, 7, 8, 3]);
        let h = [4, 5, 6, 7, 8];
        assert_eq!(cache.search(&h, 1, 5, 1), (0, &[][..]));
        assert_eq!(cache.file_continuation(&h, 1, 5), (5, &[2][..]));
        assert_eq!(cache.file_continuation(&h[..4], 1, 3), (0, &[][..]));
        assert_eq!(cache.file_continuation(&h, 0, 3), (0, &[][..]));
    }

    #[test]
    fn no_cross_request_source() {
        let mut a = Lookup::new(20);
        a.source(&[1, 2, 3, 4, 5, 6]);
        let mut b = Lookup::new(20);
        assert!(b.suggest(&[1, 2, 3], 3, 3).is_empty());
        assert_eq!(a.suggest(&[1, 2, 3], 3, 3), [4, 5, 6]);
    }
}
