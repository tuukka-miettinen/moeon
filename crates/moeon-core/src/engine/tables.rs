//! Transfer each batch's page addresses, sequences, rows and token IDs
//! together. The target and the draft both use this layout.
use super::{Config, MAX_PROPOSALS, MAX_SEQUENCES};
use crate::state::PAGE;

#[derive(Clone, Copy)]
pub(super) struct Tables<'a> {
    // The host and the kernels use the same packed sequence descriptors.
    descriptors: &'a [[u64; 4]],
    pub seq: u64,
    pub rows: u64,
    pub ids: u64,
    pub logit_rows: u64,
    /// Byte offset from each sequence's page list, or zero when absent.
    pub index_offset: u64,
}

impl<'a> Tables<'a> {
    /// Start within the packed input, number of new rows, and prior
    /// context length. The high word of field three holds rollback data.
    pub fn segment(&self, sequence: usize) -> (usize, usize, usize) {
        let [_, _, batch, state] = self.descriptors[sequence];
        (
            batch as u32 as usize,
            (batch >> 32) as usize,
            state as u32 as usize,
        )
    }

    /// Clip this sequence to a stripe of packed rows and return the
    /// number of keys visible to its last query. A fully dense segment
    /// has no index scores to produce.
    pub fn sparse_segment(
        &self,
        sequence: usize,
        stripe: &std::ops::Range<usize>,
    ) -> Option<(std::ops::Range<usize>, usize)> {
        let (begin, count, history) = self.segment(sequence);
        let start = begin.max(stripe.start);
        let end = (begin + count).min(stripe.end);
        if start >= end {
            return None;
        }
        let visible = history + (end - begin);
        (visible > 2048).then_some((start..end, visible))
    }

    pub fn capacity(c: &Config) -> usize {
        8 * (1 + usize::from(c.kv_spill > 0)) * MAX_SEQUENCES * c.context.div_ceil(PAGE)
            + 32 * MAX_SEQUENCES
            + 12 * c.batch
            + 4 * (MAX_SEQUENCES + MAX_PROPOSALS)
    }

    pub fn pack(
        base: u64,
        pages: &[u64],
        index: &[u64],
        seq: &'a [[u64; 4]],
        rows: &[[u32; 2]],
        ids: &[u32],
        last: &[u32],
    ) -> (Self, Vec<u8>) {
        debug_assert_eq!(ids.len(), rows.len());
        debug_assert!(index.is_empty() || index.len() == pages.len());
        let index = if index.iter().any(|&p| p != 0) {
            index
        } else {
            &[]
        };
        let mut bytes = Vec::with_capacity(
            8 * (pages.len() + index.len()) + 32 * seq.len() + 12 * ids.len() + 4 * last.len(),
        );
        let mut push = |data: &[u8]| {
            let addr = base + bytes.len() as u64;
            bytes.extend_from_slice(data);
            addr
        };
        // Sequence descriptors already refer to the page list relative
        // to base. Keep all u64 sections ahead of the u32 sections.
        push(bytemuck::cast_slice(pages));
        push(bytemuck::cast_slice(index));
        let tables = Self {
            descriptors: seq,
            index_offset: size_of_val(index) as u64,
            seq: push(bytemuck::cast_slice(seq)),
            rows: push(bytemuck::cast_slice(rows)),
            ids: push(bytemuck::cast_slice(ids)),
            logit_rows: push(bytemuck::cast_slice(last)),
        };
        (tables, bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_mask_undo_records_and_keep_the_global_row_start() {
        let seq = [
            [0, 0, (128 << 32), 245760 | (1 << 48)],
            [0, 0, (1 << 32) | 128, 2047 | (3 << 32)],
        ];
        let (t, _) = Tables::pack(0, &[], &[], &seq, &[], &[], &[]);
        assert_eq!(t.segment(0), (0, 128, 245760));
        assert_eq!(t.segment(1), (128, 1, 2047));
    }

    #[test]
    fn sparse_segments_respect_stripes_and_the_dense_boundary() {
        let seq = [[0, 0, 17 << 32, 2047], [0, 0, (25 << 32) | 17, 256000]];
        let (t, _) = Tables::pack(0, &[], &[], &seq, &[], &[], &[]);
        assert_eq!(t.sparse_segment(0, &(0..1)), None);
        assert_eq!(t.sparse_segment(0, &(1..2)), Some((1..2, 2049)));
        assert_eq!(t.sparse_segment(0, &(8..20)), Some((8..17, 2064)));
        assert_eq!(t.sparse_segment(1, &(8..20)), Some((17..20, 256003)));
        assert_eq!(t.sparse_segment(1, &(20..42)), Some((20..42, 256025)));
        assert_eq!(t.sparse_segment(0, &(17..42)), None);
        assert_eq!(t.sparse_segment(1, &(0..17)), None);
    }

    #[test]
    fn tables_keep_odd_page_counts_aligned_and_omit_unused_space() {
        let pages = [5u64, 6, 9];
        let seq = [[1u64, 4096, 2, 0], [2, 4112, 1, 0]];
        let rows = [[0u32, 0], [0, 1], [1, 0]];
        let ids = [4u32, 8, 12];
        for last in [&[][..], &[1u32, 2][..]] {
            let (t, data) = Tables::pack(4096, &pages, &[0; 3], &seq, &rows, &ids, last);
            assert_eq!(t.index_offset, 0);
            let section = |a: u64, b: u64| &data[(a - 4096) as usize..(b - 4096) as usize];
            assert_eq!(t.seq % 8, 0);
            assert_eq!(section(4096, t.seq), bytemuck::cast_slice::<_, u8>(&pages));
            assert_eq!(section(t.seq, t.rows), bytemuck::cast_slice::<_, u8>(&seq));
            assert_eq!(section(t.rows, t.ids), bytemuck::cast_slice::<_, u8>(&rows));
            assert_eq!(
                section(t.ids, t.logit_rows),
                bytemuck::cast_slice::<_, u8>(&ids)
            );
            assert_eq!(
                section(t.logit_rows, 4096 + data.len() as u64),
                bytemuck::cast_slice::<_, u8>(last)
            );
        }
    }

    #[test]
    fn sparse_index_pages_follow_the_same_offsets_across_lanes() {
        let base = 4096;
        let pages = [5u64, 6, 9];
        let index = [87u64, 0, 93];
        let seq = [[1u64, base, 2, 0], [2, base + 16, 1, 0]];
        let (t, data) = Tables::pack(base, &pages, &index, &seq, &[], &[], &[]);
        assert_eq!(t.seq, base + 48);
        for (i, start) in [0, 2].into_iter().enumerate() {
            let at = (seq[i][1] + t.index_offset - base) as usize;
            assert_eq!(
                &data[at..48],
                bytemuck::cast_slice::<_, u8>(&index[start..])
            );
        }
    }

    #[test]
    fn allocation_holds_all_verification_rows_and_partial_pages() {
        let c = Config {
            batch: 16,
            context: PAGE + 1,
            ..Config::default()
        };
        let (_, data) = Tables::pack(
            0,
            &[0; MAX_SEQUENCES * 2],
            &[],
            &[[0; 4]; MAX_SEQUENCES],
            &[[0; 2]; 16],
            &[0; 16],
            &[0; MAX_SEQUENCES + MAX_PROPOSALS],
        );
        assert_eq!(data.len(), Tables::capacity(&c));
    }
}
