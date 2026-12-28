//! Cross-check draft choices and confidence against a full CPU softmax.
//! No weights required.
use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};

fn main() -> Result<()> {
    let dev = Device::open()?;
    let mut m = Monitor::new(&dev.info.pci)?;
    let tail: Vec<u32> = (0..512).map(|i| 262144 - 1023 + i * 2).collect();
    let mapping = dev.upload(&tail)?;
    for (n, vocabulary, recent) in [
        (1usize, 1024usize, false),
        (6, 65536, false),
        (8, 262144, false),
        (1, 1024, true),
        (1, 65536, true),
    ] {
        let prefix = if recent {
            vocabulary - tail.len()
        } else {
            vocabulary
        };
        let mut logits = vec![0.0f32; n * vocabulary];
        for (t, row) in logits.chunks_mut(vocabulary).enumerate() {
            // Ties within one tile, ties across tiles, a late winner and
            // large offsets where an unstabilized exponential overflows.
            match t {
                0 if recent => {
                    row[vocabulary - 2] = 1000.;
                    row[vocabulary - 1] = 1000.;
                }
                0 => {}
                1 => {
                    row[1023] = 1000.;
                    row[1024] = 1000.;
                }
                2 => {
                    row.fill(-1280.);
                    row[vocabulary - 1] = -1271.;
                }
                3 => {
                    row[2] = 16.;
                    row[513] = 16.;
                }
                _ => {
                    for (i, z) in row.iter_mut().enumerate() {
                        let bits = (i as u32)
                            .wrapping_mul(2654435761)
                            .rotate_left(5 * t as u32);
                        *z = (bits as i32 as f32) * 5e-9;
                    }
                    row[t * 1024 - 1] = 6. * t as f32;
                }
            }
        }
        let x = dev.upload(&logits)?;
        let tiles = dev.allocate(3 * 4 * 256 * n)?;
        let seq = dev.upload(&vec![[0u64; 4]; n])?;
        let ids = dev.allocate(n * 4)?;
        let out = dev.upload(&vec![[u32::MAX; 2]; n * 2])?;
        let blocks = vocabulary / 1024;
        m.pace(&dev, true)?;
        // SAFETY: the inputs are complete vocabulary rows. Each first
        // dispatch writes one partial per tile. The second writes a single
        // ID and the score pair at step one for each mock sequence.
        unsafe {
            dev.run(
                "draft_max",
                [blocks as u32, n as u32, 1],
                256,
                Launch::args(&[x.addr(), tiles.addr()], &[vocabulary as u32]),
            )?;
            dev.run(
                "draft_next",
                [n as u32, 1, 1],
                256,
                Launch::args(
                    &[
                        tiles.addr(),
                        ids.addr(),
                        out.addr(),
                        seq.addr(),
                        mapping.addr(),
                    ],
                    &[n as u32, blocks as u32, prefix as u32],
                ),
            )?;
        }
        dev.sync()?;
        let mut observed = vec![[0u32; 2]; n * 2];
        let mut next = vec![0u32; n];
        out.read(0, &mut observed)?;
        ids.read(0, &mut next)?;
        ensure!(observed[..n].iter().all(|v| *v == [u32::MAX; 2]));
        for (t, row) in logits.chunks(vocabulary).enumerate() {
            let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let id = row.iter().position(|&x| x == maximum).unwrap();
            let probability = 1.0
                / row
                    .iter()
                    .map(|&x| (f64::from(x) - f64::from(maximum)).exp())
                    .sum::<f64>();
            let [got, bits] = observed[t + n];
            let expected = if id < prefix {
                id as u32
            } else {
                tail[id - prefix]
            };
            ensure!(next[t] == got && got == expected, "choice at row {t}");
            let measured = f64::from(f32::from_bits(bits));
            ensure!(
                (measured - probability).abs() <= probability * 1e-5,
                "row {t} got {measured} expected {probability}"
            );
        }
        println!("matched {n} × {vocabulary} logits, relative error ≤ 1e-5");
    }
    Ok(())
}
