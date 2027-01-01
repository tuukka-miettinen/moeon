//! Bound the number of unmodified target logits copied over PCIe. The
//! untouched full rows stay valid until the caller commits its trial.
use super::*;

const CAPACITY: usize = 16384;
const HEADER: usize = 68;
const WORDS: usize = HEADER + CAPACITY * 2;
pub(super) const BYTES: usize = 4 * WORDS * (MAX_SEQUENCES + MAX_PROPOSALS);

/// Exact controls and every text score at or above `floor`. When the
/// list would overflow, `text` is empty and the caller must use dense
/// scores if it wants to sample text.
#[derive(Clone)]
pub struct Shortlist {
    pub controls: [f32; 64],
    pub best: f32,
    pub floor: f32,
    pub text: Vec<(u32, f32)>,
}

impl Pass<'_> {
    pub(super) fn shortlist(
        &self,
        n: usize,
        offset: f32,
        logits: &Buffer,
        output: &Host,
    ) -> Result<()> {
        // After the head projection, reuse the short-batch expert workspace.
        // Each row needs 256 partial (rank,id) pairs followed by its list.
        let scratch = &self.scratch.experts;
        // The short-batch planner reserves 10 expanded rows per input.
        ensure!(
            n <= MAX_SEQUENCES + MAX_PROPOSALS
                && (WORDS + 512) * n <= scratch.capacity * moeon_router::EXPANDED,
            "insufficient shortlist workspace"
        );
        let tmp = scratch.raw;
        let stage = tmp + (n * 256 * 8) as u64;
        let p = [logits.addr(), tmp, stage, output.addr()];
        let args = [
            crate::token::TEXT as usize,
            CAPACITY,
            offset.to_bits() as usize,
        ];
        self.run("text_max", 256, n, &p, &args)?;
        self.run("sample_bounds", n, 1, &p, &args)?;
        self.run("sample_gather", 256, n, &p, &args)?;
        self.run("sample_export", 32, n, &p, &args)
    }
}

/// # Safety
/// The device must have finished exporting this row, including the
/// reported number of pairs for a list that did not overflow.
pub(super) unsafe fn read(output: &Host, row: usize) -> Result<Scores> {
    ensure!(
        row < MAX_SEQUENCES + MAX_PROPOSALS && output.size() >= BYTES,
        "invalid shortlist row"
    );
    // SAFETY: sample_export writes all header words and only the active
    // pairs. Bound each slice to initialized data in this mapped row.
    let p = unsafe { output.cpu().cast::<f32>().add(row * WORDS) };
    let h = unsafe { std::slice::from_raw_parts(p, HEADER) };
    ensure!(
        h[..65].iter().all(|v| v.is_finite()) && !h[65].is_nan(),
        "non-finite output logits"
    );
    let count = h[66].to_bits() as usize;
    ensure!(
        count > 0 && count <= VOCAB - crate::token::TEXT as usize,
        "invalid shortlist size"
    );
    let mut text = Vec::new();
    if count <= CAPACITY {
        let pairs = unsafe { std::slice::from_raw_parts(p.add(HEADER).cast::<[f32; 2]>(), count) };
        text.extend(pairs.iter().map(|&[id, s]| (id as u32, s)));
    }
    Ok(Scores::Filtered(Box::new(Shortlist {
        controls: h[..64].try_into().unwrap(),
        best: h[64],
        floor: h[65],
        text,
    })))
}

pub(super) fn download(buf: &Buffer, row: usize) -> Result<Vec<f32>> {
    let mut logits = vec![0f32; VOCAB];
    buf.read(4 * VOCAB * row, &mut logits)?;
    ensure!(all_finite(&logits), "non-finite output logits");
    Ok(logits)
}
