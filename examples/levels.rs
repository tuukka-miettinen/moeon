//! Check scale-after-dot Q8 projections against independently decoded weights.
//! Exercise partial input tiles, padding, signed scales and output strides.
//! Compare all outputs with a direct WMMA implementation and sample
//! results against a double-precision dot. Positive one-hot inputs and
//! unsigned integer weights give an exact check independent of WMMA.
use anyhow::{Result, ensure};
use half::f16;
use moeon_core::thermal::Monitor;
use moeon_hip::{Device, Launch};

fn main() -> Result<()> {
    let d = Device::open()?;
    let mut mon = Monitor::new(&d.info.pci)?;
    let mut seed = 1234567u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let key = "levels_product";
    let (tx, ty) = (128usize, 32usize);
    for (width, height, rows) in [
        (3072usize, 768usize, 321usize),
        (768, 3072, 355),
        (1536, 3072, 593),
        (4096, 3072, 513),
    ] {
        for input in ["one-hot", "signed", "integer", "dense"] {
            mon.pace(&d, true)?;
            let mut raw = vec![0u8; width * height / 32 * 34];
            for g in raw.as_chunks_mut::<34>().0 {
                let scale = if input != "dense" {
                    1.
                } else {
                    (rand() as i32 as f32) / 68719476736.
                };
                g[0..2].copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
                for b in &mut g[2..] {
                    *b = (rand() >> 24) as u8;
                    if input == "one-hot" {
                        *b &= 127;
                    }
                }
            }
            let x = (0..width * rows)
                .map(|p| match input {
                    "one-hot" | "signed" => {
                        u8::from(p % width == (p / width * 73 + 31) % width) as f32
                    }
                    "integer" => ((rand() >> 28) as i32 - 8) as f32,
                    _ => (rand() as i32 as f32) / 2147483648.,
                })
                .collect::<Vec<_>>();
            let w = d.upload(&raw)?;
            let device_x = d.upload(&x)?;
            let levels = d.allocate(2 * width * height)?;
            let scales = d.allocate(width * height / 16)?;
            let fragments = d.allocate(4 * width * rows.next_multiple_of(ty))?;
            let stride = height + 4;
            let output = d.upload(&vec![f32::NAN; rows * stride + 32])?;
            let direct = d.allocate(rows * height * 4)?;
            // SAFETY: every tile reads a complete 32-element Q8 group.
            // Activations are padded to the last complete row tile. Scales
            // and output each have their own bounds including output guards.
            unsafe {
                d.run(
                    "levels_w",
                    [(width / 64) as u32, (height / 16) as u32, 1],
                    256,
                    Launch::args(
                        &[w.addr(), levels.addr(), scales.addr()],
                        &[width as u32, height as u32],
                    ),
                )?;
                d.run(
                    "levels_x",
                    [
                        (width / 64) as u32,
                        (rows.next_multiple_of(ty) / 16) as u32,
                        1,
                    ],
                    256,
                    Launch::args(
                        &[device_x.addr(), fragments.addr()],
                        &[width as u32, rows as u32],
                    ),
                )?;
                d.run(
                    key,
                    [height.div_ceil(tx) as u32, rows.div_ceil(128) as u32, 1],
                    256,
                    Launch::args(
                        &[
                            levels.addr(),
                            fragments.addr(),
                            output.addr(),
                            scales.addr(),
                        ],
                        &[width as u32, height as u32, stride as u32, 0, rows as u32],
                    ),
                )?;
                d.run(
                    "levels_direct",
                    [(height / 16) as u32, rows.div_ceil(16) as u32, 1],
                    32,
                    Launch::args(
                        &[w.addr(), device_x.addr(), direct.addr()],
                        &[width as u32, height as u32, rows as u32],
                    ),
                )?;
            }
            d.sync()?;
            let mut y = vec![0f32; rows * stride + 32];
            output.read(0, &mut y)?;
            ensure!(y[rows * stride..].iter().all(|v| v.is_nan()));
            let mut plain = vec![0f32; rows * height];
            direct.read(0, &mut plain)?;
            for (row, expected) in y[..rows * stride]
                .chunks_exact(stride)
                .zip(plain.chunks_exact(height))
            {
                for (got, want) in row.iter().zip(expected) {
                    ensure!(
                        got.to_bits() == want.to_bits(),
                        "direct WMMA mismatch {got} vs {want}"
                    );
                }
                ensure!(row[..height].iter().all(|v| v.is_finite()));
                ensure!(row[height..].iter().all(|v| v.is_nan()));
            }
            let mut ws = vec![0u16; width * height];
            let mut ds = vec![0u16; width / 32 * height];
            let mut xs = vec![0u16; width * rows.next_multiple_of(ty) * 2];
            levels.read(0, &mut ws)?;
            scales.read(0, &mut ds)?;
            fragments.read(0, &mut xs)?;
            for row in 0..height {
                for col in 0..width {
                    let i = 34 * ((row * width + col) / 32);
                    let b = raw[i + 2 + col % 32] as i8;
                    let g = (row / 16) * width + col / 32 * 32;
                    let addr = (g + col % 32 / 16 * 16 + row % 16) * 16 + col % 16;
                    ensure!(
                        f16::from_bits(ws[addr]).to_f32() == b as f32,
                        "wrong level {row} {col}"
                    );
                    ensure!(
                        u16::from_le_bytes([raw[i], raw[i + 1]]) == ds[g / 2 + row % 16],
                        "wrong scale {row} {col}"
                    );
                }
            }
            for row in 0..rows.next_multiple_of(ty) {
                for col in 0..width {
                    let xx = if row < rows { x[row * width + col] } else { 0. };
                    let g = (row / 16) * width + col / 32 * 32;
                    let addr = (2 * g + col % 32 / 16 * 16 + row % 16) * 16 + col % 16;
                    let hi = f16::from_f32(xx);
                    let lo = f16::from_f32(xx - hi.to_f32());
                    ensure!(
                        hi == f16::from_bits(xs[addr]),
                        "wrong high input {row} {col}"
                    );
                    ensure!(
                        lo == f16::from_bits(xs[addr + 512]),
                        "wrong low input {row} {col} {xx} -> {} {} expected {} {}",
                        f16::from_bits(xs[addr]),
                        f16::from_bits(xs[addr + 512]),
                        hi,
                        lo
                    );
                }
            }
            println!(
                "Checked {} Q8 values and {} activation fragments",
                ws.len(),
                xs.len()
            );
            let (mut sq, mut den) = (0., 0.);
            for t in [0, 1, 15, 16, ty - 1, ty, rows - 2, rows - 1] {
                for j in (0..height)
                    .step_by(23)
                    .chain([15, 16, tx - 1, tx, height - 1])
                {
                    let mut reference = 0.;
                    let row_bytes = width / 32 * 34;
                    let weights = &raw[j * row_bytes..(j + 1) * row_bytes];
                    let activations = &x[t * width..(t + 1) * width];
                    for (g, r) in weights
                        .as_chunks::<34>()
                        .0
                        .iter()
                        .zip(activations.as_chunks::<32>().0)
                    {
                        let d = f16::from_bits(u16::from_le_bytes([g[0], g[1]])).to_f64();
                        for (&b, &v) in g[2..].iter().zip(r) {
                            reference += d * (b as i8 as f64) * (v as f64);
                        }
                    }
                    let value = f64::from(y[t * stride + j]);
                    ensure!(
                        input != "one-hot" || reference == value,
                        "{key} {t} {j} got {value}, wanted {reference}"
                    );
                    if input == "signed" {
                        // A single signed product with zero neighbors can
                        // round to the adjacent float on this device.
                        ensure!((value - reference).abs() <= reference.abs() * f32::EPSILON as f64);
                    }
                    sq += (value - reference).powi(2);
                    den += reference.powi(2);
                }
            }
            let ratio = (sq / den).sqrt();
            let max_ratio = match input {
                "integer" => 5e-8,
                "signed" => 1.2e-7,
                _ => 3e-6,
            };
            ensure!(ratio < max_ratio, "{key} relative RMS error {ratio}");
            println!("{key} {rows}x{width}x{height} {input} relative RMS {ratio:.8}");
        }
    }
    Ok(())
}
