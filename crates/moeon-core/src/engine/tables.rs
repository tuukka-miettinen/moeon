//! Transfer each batch's page addresses, sequences, rows and token IDs
//! together. The target and the draft both use this layout.
use super::{Config, MAX_PROPOSALS, MAX_SEQUENCES, draft};
use crate::state::PAGE;

#[derive(Clone, Copy)]
pub(super) struct Tables {
    pub seq: u64,
    pub rows: u64,
    pub ids: u64,
    pub logit_rows: u64,
}

impl Tables {
    pub fn capacity(c: &Config) -> usize {
        let pages = 8 * c.context.div_ceil(PAGE);
        let target = MAX_SEQUENCES * pages
            + 32 * MAX_SEQUENCES
            + 12 * c.batch
            + 4 * (MAX_SEQUENCES + MAX_PROPOSALS);
        // A recent-token draft uses only one sequence and one pending ID.
        target.max(pages + 32 + 12 + 4 * draft::TAIL)
    }

    pub fn pack(
        base: u64,
        pages: &[u64],
        seq: &[[u64; 4]],
        rows: &[[u32; 2]],
        ids: &[u32],
        last: &[u32],
    ) -> (Self, Vec<u8>) {
        debug_assert_eq!(ids.len(), rows.len());
        let mut bytes =
            Vec::with_capacity(8 * pages.len() + 32 * seq.len() + 12 * ids.len() + 4 * last.len());
        let mut push = |data: &[u8]| {
            let addr = base + bytes.len() as u64;
            bytes.extend_from_slice(data);
            addr
        };
        // Sequence descriptors already refer to the page list relative
        // to base. Keep both u64 sections ahead of the u32 sections.
        push(bytemuck::cast_slice(pages));
        let tables = Self {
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
            let (t, data) = Tables::pack(4096, &pages, &seq, &rows, &ids, last);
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
    fn allocation_holds_all_verification_rows_and_partial_pages() {
        let c = Config {
            batch: 16,
            context: PAGE + 1,
            ..Config::default()
        };
        let (_, data) = Tables::pack(
            0,
            &[0; MAX_SEQUENCES * 2],
            &[[0; 4]; MAX_SEQUENCES],
            &[[0; 2]; 16],
            &[0; 16],
            &[0; MAX_SEQUENCES + MAX_PROPOSALS],
        );
        let (_, recent) = Tables::pack(0, &[0; 2], &[[0; 4]], &[[0; 2]], &[0], &[0; draft::TAIL]);
        assert_eq!(data.len().max(recent.len()), Tables::capacity(&c));
        let wide = Config { batch: 4096, ..c };
        assert_eq!(data.len() + 12 * (wide.batch - 16), Tables::capacity(&wide));
    }
}
