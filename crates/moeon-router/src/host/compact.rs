//! Compact the 24 MXFP4 exponent bytes in a routed up-projection row.
//! Codes stay in GGUF order. Each compact plane ends in one 64-bit
//! header per row. The next plane can follow immediately.
use super::{EXPANDED, LATENT, PLANE};
use anyhow::{Result, ensure};

const BLOCKS: usize = LATENT / 32;
const GGUF_ROW: usize = 17 * BLOCKS;
pub(super) const ROW_BYTES: usize = BLOCKS * 16;
pub(super) const CODES: usize = ROW_BYTES * EXPANDED;
/// Size of the packed codes and their exponent headers.
pub const COMPACT_UP: usize = CODES + EXPANDED * 8;
const _: () = assert!(BLOCKS * 2 + 8 <= 64 && COMPACT_UP < PLANE && COMPACT_UP.is_multiple_of(64));

/// Pack one complete up projection. Return false on a wider exponent
/// range so the caller can keep the entire layer in its original format.
/// In that case the destination is only partially written.
pub fn pack_up(raw: &[u8], plane: &mut [u8]) -> Result<bool> {
    ensure!(
        raw.len() == PLANE && plane.len() == COMPACT_UP,
        "invalid up projection size"
    );
    let (codes, headers) = plane.split_at_mut(CODES);
    for ((row, bytes), header) in raw
        .as_chunks::<GGUF_ROW>()
        .0
        .iter()
        .zip(codes.as_chunks_mut::<ROW_BYTES>().0)
        .zip(headers.as_chunks_mut::<8>().0)
    {
        let mut low = u8::MAX;
        let mut high = 0;
        for (src, dst) in row
            .as_chunks::<17>()
            .0
            .iter()
            .zip(bytes.as_chunks_mut::<16>().0)
        {
            dst.copy_from_slice(&src[1..]);
            low = low.min(src[0]);
            high = high.max(src[0]);
        }
        if high - low > 3 {
            return Ok(false);
        }
        // Low byte holds the minimum, followed by two bits per block.
        let mut word = u64::from(low);
        for b in 0..BLOCKS {
            word |= u64::from(row[b * 17] - low) << (8 + b * 2);
        }
        header.copy_from_slice(&word.to_le_bytes());
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_up_preserves_every_code_and_exponent() -> Result<()> {
        let mut raw = vec![0u8; PLANE];
        for (r, row) in raw.as_chunks_mut::<GGUF_ROW>().0.iter_mut().enumerate() {
            for (b, p) in row.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                p[0] = (r % 253 + (b + r) % 4) as u8;
                for (j, v) in p[1..].iter_mut().enumerate() {
                    *v = (41 * r + 17 * b + j) as u8;
                }
            }
        }
        let mut packed = vec![0xee; COMPACT_UP];
        assert!(pack_up(&raw, &mut packed)?);
        let (codes, headers) = packed.split_at(CODES);
        for (r, row) in raw.as_chunks::<GGUF_ROW>().0.iter().enumerate() {
            let word = u64::from_le_bytes(headers[8 * r..8 * r + 8].try_into()?);
            for (b, p) in row.as_chunks::<17>().0.iter().enumerate() {
                let pos = r * ROW_BYTES + b * 16;
                assert_eq!(&codes[pos..pos + 16], &p[1..]);
                assert_eq!((word as u8) + ((word >> (8 + 2 * b)) & 3) as u8, p[0]);
            }
        }
        Ok(())
    }

    #[test]
    fn wide_up_exponents_and_truncated_planes_are_never_silently_packed() -> Result<()> {
        let mut raw = vec![123u8; PLANE];
        let mut dst = vec![0u8; COMPACT_UP];
        raw[PLANE - 17] = 127;
        assert!(!pack_up(&raw, &mut dst)?);
        assert!(pack_up(&raw[1..], &mut dst).is_err());
        assert!(pack_up(&raw, &mut dst[1..]).is_err());
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sparse_workers_use_the_compact_stride_for_both_projections() -> Result<()> {
        use super::super::{Job, Workers, pack_columns};
        use crate::SELECT;

        if !crate::quant::fast_cpu() {
            return Ok(());
        }
        let mut raw = vec![0u8; 3 * 2 * PLANE];
        let mut packed = vec![0u8; 3 * (COMPACT_UP + PLANE)];
        let mut seed = 4679u32;
        let mut down = vec![0; PLANE];
        for (pair, dst) in raw
            .as_chunks_mut::<{ 2 * PLANE }>()
            .0
            .iter_mut()
            .zip(packed.as_chunks_mut::<{ COMPACT_UP + PLANE }>().0)
        {
            let (up, columns) = pair.split_at_mut(PLANE);
            for p in up
                .as_chunks_mut::<17>()
                .0
                .iter_mut()
                .chain(down.as_chunks_mut::<17>().0)
            {
                p[0] = 116 + (seed >> 30) as u8;
                for v in &mut p[1..] {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = (seed >> 24) as u8;
                }
            }
            pack_columns(&down, columns)?;
            assert!(pack_up(up, &mut dst[..COMPACT_UP])?);
            dst[COMPACT_UP..].copy_from_slice(columns);
        }
        let mut workers = Workers::with_bulk_threads(2, 3)?;
        let x: Vec<_> = (0..4 * LATENT)
            .map(|i| (i % 33) as f32 / 64. - 0.25)
            .collect();
        // Exercise one group, grouped stripes, and whole-expert work.
        // Compare both thread counts against the same CPU results.
        let mut small = Workers::new(2)?;
        for groups in [1, 2, 3, 12] {
            let jobs: Vec<_> = (0..groups)
                .flat_map(|i| {
                    (0..=i % 4).map(move |k| Job {
                        expert: i % 3,
                        output: k * SELECT + i % SELECT,
                    })
                })
                .collect();
            let mut reference = vec![0.; jobs.len() * LATENT];
            let mut actual = vec![f32::NAN; reference.len()];
            small.execute_with_columns(&raw, true, &x, &jobs, &mut reference)?;
            workers.execute_compact(&packed, &x, &jobs, &mut actual)?;
            assert!(reference.iter().all(|v| v.is_finite()) && reference.iter().any(|&v| v != 0.));
            assert!(
                reference
                    .iter()
                    .zip(&actual)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(
                workers
                    .execute_compact(&packed[1..], &x, &jobs, &mut actual)
                    .is_err()
            );
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn compact_rows_match_raw_avx2_for_chunks_and_whole_experts() -> Result<()> {
        if !crate::quant::fast_cpu() {
            return Ok(());
        }
        let mut raw = vec![0u8; PLANE];
        for (i, p) in raw.as_chunks_mut::<17>().0.iter_mut().enumerate() {
            p[0] = 116 + ((i / 24) % 5) as u8 + (i % 4) as u8;
            for (j, v) in p[1..].iter_mut().enumerate() {
                *v = (i * 37 + j * 71 + i / 5) as u8;
            }
        }
        let mut packed = vec![0; COMPACT_UP];
        assert!(pack_up(&raw, &mut packed)?);
        fn check<const N: usize>(raw: &[u8], packed: &[u8], first: usize, n: usize) {
            let input: Vec<f32> = (0..LATENT * N)
                .map(|i| ((i * 13) % 127) as f32 * 0.041 - 2.5)
                .collect();
            let x = std::array::from_fn(|r| &input[r * LATENT..(r + 1) * LATENT]);
            let mut reference = vec![0.0; N * n];
            let mut got = reference.clone();
            super::super::up_product::<false, N>(raw, first, x, &mut reference);
            super::super::up_product::<true, N>(packed, first, x, &mut got);
            assert!(reference.iter().any(|&v| v > 0.));
            assert!(
                reference
                    .iter()
                    .zip(got)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        check::<1>(&raw, &packed, 0, EXPANDED);
        check::<2>(&raw, &packed, EXPANDED - 64, 64);
        check::<3>(&raw, &packed, 64, 64);
        check::<4>(&raw, &packed, EXPANDED - 64, 64);
        Ok(())
    }
}
