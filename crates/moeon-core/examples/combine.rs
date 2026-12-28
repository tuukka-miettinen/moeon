//! Compare direct GPU reads of mapped CPU results with a separate copy.
//! Run on a supported GPU without loading model weights.
use anyhow::{Result, ensure};
use moeon_core::{state::MAX_SEQUENCES, thermal::Monitor};
use moeon_hip::{Device, Launch};
use moeon_router::{EXPERTS, LATENT, SELECT};

fn main() -> Result<()> {
    let d = Device::open()?;
    let mut monitor = Monitor::new(&d.info.pci)?;
    let norm = d.upload(
        &(0..LATENT)
            .map(|i| 0.99 + i as f32 / 512.)
            .collect::<Vec<_>>(),
    )?;
    let mut cases = 0;
    let mut words = 0;
    for rows in 1..=MAX_SEQUENCES {
        let ranks = rows * SELECT;
        let mut values = vec![0f32; ranks * LATENT];
        let mut packed = vec![0u32; EXPERTS + values.len()];
        let mut addresses = vec![0u64; ranks];
        let weights = d.upload(
            &(0..ranks)
                .map(|i| (1 + i % SELECT) as f32 / 55.)
                .collect::<Vec<_>>(),
        )?;
        let gpu = d.allocate(values.len() * 4)?;
        let mut host = d.mapped(packed.len() * 4)?;
        let table = d.allocate(ranks * 8)?;
        let direct = d.allocate(rows * LATENT * 4)?;
        let copied = d.allocate(rows * LATENT * 4)?;
        let mut actual = vec![0f32; rows * LATENT];
        let mut expected = actual.clone();
        for jobs in 0..=ranks {
            monitor.pace(&d, false)?;
            // 17 is coprime to every rank count from 10 through 80 in
            // steps of ten. Vary the permutation with the CPU share.
            values.fill(f32::NAN);
            packed.fill(f32::NAN.to_bits());
            for j in 0..ranks {
                let rank = (j * 17 + 3 + 13 * jobs) % ranks;
                let start = EXPERTS + j * LATENT;
                addresses[rank] = if j < jobs {
                    packed[j] = rank as u32;
                    host.addr() + (4 * start) as u64
                } else {
                    gpu.addr() + (4 * rank * LATENT) as u64
                };
                for i in 0..LATENT {
                    let v = ((i * 837 + rank * 311 + jobs * 211) % 3111) as f32 / 1536. - 1.;
                    if j < jobs {
                        packed[start + i] = v.to_bits();
                    } else {
                        values[rank * LATENT + i] = v;
                    }
                }
            }
            gpu.write(0, &values)?;
            table.write(0, &addresses)?;
            let args = |src, dst| Launch::args(&[src, weights.addr(), norm.addr(), dst], &[]);
            let grid = [rows as u32, 1, 1];
            // SAFETY: sync below precedes reuse of the mapping. Each
            // address points to LATENT initialized floats. Run direct
            // first while the CPU ranks on the GPU are still NaNs.
            unsafe {
                host.as_bytes_mut()
                    .copy_from_slice(bytemuck::cast_slice(&packed));
                d.run(
                    "combine_mapped",
                    grid,
                    256,
                    args(table.addr(), direct.addr()),
                )?;
                if jobs > 0 {
                    d.run(
                        "merge_host",
                        [jobs as u32, 1, 1],
                        256,
                        Launch::args(&[host.addr(), gpu.addr()], &[EXPERTS as u32]),
                    )?;
                }
                d.run("combine", grid, 256, args(gpu.addr(), copied.addr()))?;
            }
            d.sync()?;
            direct.read(0, &mut actual)?;
            copied.read(0, &mut expected)?;
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                ensure!(
                    a.is_finite() && a.to_bits() == b.to_bits(),
                    "rows={rows}, jobs={jobs}, value {i} was {a}, expected {b}"
                );
            }
            words += actual.len();
            cases += 1;
        }
    }
    println!("{words} values matched exactly across {cases} cases");
    Ok(())
}
