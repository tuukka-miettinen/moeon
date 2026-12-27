//! Verify every lane of each RDNA 3 sum, max and paired ranking operation.
use anyhow::{Result, ensure};
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};

fn main() -> Result<()> {
    let d = Device::open()?;
    let mut mon = Monitor::new(&d.info.pci)?;
    let mut seed = 113u32;
    const N: usize = 1 << 19;
    let x = (0..N)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            match (i / 32) % 4 {
                0 => (seed % 5) as f32 - 2.,
                1 => (seed as i32 as f32) * 4.656613e-10,
                2 => {
                    if i % 2 == 0 {
                        1.
                    } else {
                        -1.
                    }
                }
                _ => f32::from_bits((seed & 0x807fffff) | ((90 + seed % 70) << 23)),
            }
        })
        .collect::<Vec<_>>();
    let src = d.upload(&x)?;
    let dest = d.allocate(N * 3 * 4)?;
    mon.poll(&d)?;
    // SAFETY: N is a multiple of 256. The kernel writes three N-float planes.
    unsafe {
        d.run(
            "wave_test",
            [(N / 256) as u32, 1, 1],
            256,
            Launch::args(&[src.addr(), dest.addr()], &[N as u32]),
        )?;
    }
    d.sync()?;
    let mut y = vec![0f32; N * 3];
    dest.read(0, &mut y)?;
    for (w, original) in x.as_chunks::<32>().0.iter().enumerate() {
        let mut sum: [f32; 32] = *original;
        for mask in [16usize, 8, 4, 2, 1] {
            sum = std::array::from_fn(|i| sum[i] + sum[i ^ mask]);
        }
        let best = (0..32)
            .reduce(|a, b| if original[a] >= original[b] { a } else { b })
            .unwrap();
        for (i, s) in sum.iter().enumerate() {
            let at = w * 32 + i;
            ensure!(
                y[at].to_bits() == s.to_bits()
                    && y[N + at] == original[best]
                    && y[2 * N + at] == best as f32,
                "wave mismatch at {at}"
            );
        }
    }
    println!("validated {N} lanes, including tied rankings and cancelling sums");
    Ok(())
}
