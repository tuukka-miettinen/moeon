//! Transfer each batch's page addresses, sequences, rows and token IDs
//! together. The target and the draft both use this layout.
use super::{Config, MAX_PROPOSALS, MAX_SEQUENCES};
use crate::state::PAGE;

#[derive(Clone, Copy)]
pub(super) struct Tables {
    pub seq: u64,
    pub rows: u64,
    pub ids: u64,
    pub logit_rows: u64,
    /// Byte offset from each sequence's page list, or zero when absent.
    pub index_offset: u64,
}

impl Tables {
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
        seq: &[[u64; 4]],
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
