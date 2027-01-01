//! Only download full logits if the shortlist cannot prove which token the
//! original sampler would draw. Control tokens are always individually scored.
use super::{LOGITS, Session, VOCAB, graph::run};
use crate::engine::Shortlist;
use crate::flash::EOS;
use anyhow::{Result, ensure};
use moeon_hip::Buffer;

const HEADER: usize = 68;
const CAPACITY: usize = 8192;
pub(super) const BUFFER: usize = (HEADER + 2 * CAPACITY) * 4 * super::ROWS;

#[derive(Clone, Copy, Debug)]
pub enum Selection {
    /// Text argmax plus individual scores for known chat control tokens.
    Greedy,
    /// As above, plus every text score in this logit window below the best.
    Filtered(f32),
    /// Greedy over the full checkpoint vocabulary, including special tokens.
    Raw,
}

pub struct Choice<'a> {
    pub shortlist: Shortlist,
    id: u32,
    row: usize,
    logits: &'a Buffer,
}

impl Choice<'_> {
    pub fn greedy(&self, allowed: &[u32]) -> u32 {
        let mut pick = self.id;
        let mut peak = self.shortlist.best;
        for &id in allowed.iter().rev() {
            if let Some(&v) = self.shortlist.controls.get(id.wrapping_sub(EOS) as usize)
                && v >= peak
            {
                peak = v;
                pick = id;
            }
        }
        pick
    }
    pub fn dense(&self) -> Result<Vec<f32>> {
        let mut row = vec![0.; VOCAB];
        self.logits.read(self.row * LOGITS * 4, &mut row)?;
        ensure!(
            row.iter().all(|v: &f32| v.is_finite()),
            "nonfinite Qwen4 logits"
        );
        Ok(row)
    }
}

impl Session {
    pub(super) fn select_scores(&self, n: usize, mode: Selection) -> Result<()> {
        let f = &self.fixed;
        let words = if matches!(mode, Selection::Raw) {
            VOCAB
        } else {
            EOS as usize
        };
        let (cap, offset) = match mode {
            Selection::Filtered(value) => {
                ensure!(value.is_finite() && value <= 0., "invalid sampling window");
                (CAPACITY, value)
            }
            _ => (0, 0.),
        };
        let ptr = [
            f.scores.addr(),
            f.tmp,
            if cap > 0 {
                f.decode.inter
            } else {
                f.answer.addr()
            },
            f.answer.addr(),
        ];
        let k = [words as u32, cap as u32, offset.to_bits()];
        let grid = [words.div_ceil(1024), n];
        run(&self.device, "q_max", grid, 256, ptr, k)?;
        run(&self.device, "q_best", [n, 1], 256, ptr, k)?;
        if cap > 0 {
            run(&self.device, "q_collect", grid, 256, ptr, k)?;
            run(&self.device, "q_read", [16, n], 256, ptr, k)?;
        }
        self.device.stream.park()
    }
    pub(super) fn choice(&self, row: usize, mode: Selection) -> Result<Choice<'_>> {
        let cap = if matches!(mode, Selection::Filtered(_)) {
            CAPACITY
        } else {
            0
        };
        let p = self.fixed.answer.cpu().cast::<u32>();
        // SAFETY: select_scores synchronized all producers. Its header and
        // exactly count pairs (if in bounds) are initialized for this row.
        let p = unsafe { p.add(row * (HEADER + 2 * cap)) };
        let h = unsafe { std::slice::from_raw_parts(p, HEADER) };
        let controls = std::array::from_fn(|i| f32::from_bits(h[i]));
        let (best, floor, count, id) = (
            f32::from_bits(h[64]),
            f32::from_bits(h[65]),
            h[66] as usize,
            h[67],
        );
        ensure!(
            best.is_finite()
                && controls.iter().all(|v| v.is_finite())
                && (id as usize) < VOCAB
                && count <= VOCAB,
            "invalid Qwen4 output scores"
        );
        let text = if count <= cap && count > 0 {
            let v = unsafe { std::slice::from_raw_parts(p.add(HEADER).cast::<[u32; 2]>(), count) };
            v.iter().map(|&[i, s]| (i, f32::from_bits(s))).collect()
        } else {
            vec![]
        };
        Ok(Choice {
            shortlist: Shortlist {
                controls,
                best,
                floor,
                text,
            },
            id,
            row,
            logits: &self.fixed.scores,
        })
    }
}
