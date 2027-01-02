//! Exercise small images, partial stripes, downscaling and the largest
//! image grid. Compare interrupted projections with uninterrupted runs.
//! To check a kernel change, run the old build with --save DIRECTORY and
//! the new one with --check DIRECTORY. The 11 fixtures occupy 156 MiB.
use anyhow::{Result, ensure};
use clap::Parser;
use moeon_core::{
    engine::{BetweenLayers, Config, Engine, Input},
    state::State,
    token::BOS,
};
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Write little-endian FP32 vectors to a new directory.
    #[arg(long, conflicts_with = "check")]
    save: Option<PathBuf>,
    /// Compare all FP32 vectors with an earlier release.
    #[arg(long)]
    check: Option<PathBuf>,
}

// Force one independent decode step at every encoder boundary.
struct Yield {
    session: State,
    turns: usize,
}
impl BetweenLayers for Yield {
    fn ready(&mut self) -> bool {
        true
    }
    fn run(&mut self, e: &mut Engine) -> Result<()> {
        let token = if self.turns == 0 {
            BOS
        } else {
            (self.turns as u32 * 3181 + 17) % 60000
        };
        let out = e.forward(&mut [Input {
            state: &mut self.session,
            ids: &[token],
            predict: true,
        }])?;
        ensure!(out[0].len() == 262144 && out[0].iter().all(|v| v.is_finite()));
        self.turns += 1;
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mm = std::env::var("MOEON_MMPROJ")?.into();
    let mut e = Engine::open(
        std::env::var("MOEON_MODEL")?.as_ref(),
        Config {
            hot: 96,
            mmproj: Some(mm),
            ..Config::default()
        },
    )?;
    if let Some(dir) = &args.save {
        fs::create_dir(dir)?;
    }
    let mut total = 0;
    let mut group = vec![];
    for (w, h) in [
        (1usize, 1usize),
        (84, 56),
        (224, 224),
        (257, 157),
        (622, 625),
        (896, 896),
        (920, 899),
        (1260, 1260),
        (1325, 1330),
        (1568, 1680),
        (1540, 1540),
    ] {
        let rgb: Vec<_> = (0..w * h)
            .flat_map(|i| {
                [
                    ((i % w) * 3) as u8,
                    ((i / w) * 4) as u8,
                    ((i * 7) % 251) as u8,
                ]
            })
            .collect();
        let img = e.image_format().unwrap().patches(&rgb, w, h)?;
        let pause = e.monitor.paused;
        let start = Instant::now();
        let original = e.project_image(&img)?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let wait = (e.monitor.paused - pause).as_secs_f64() * 1000.;
        total += original.len();
        let name = format!("{w}x{h}.fp32");
        if let Some(dir) = &args.save {
            let raw: Vec<_> = original.iter().flat_map(|f| f.to_le_bytes()).collect();
            File::create_new(dir.join(&name))?.write_all(&raw)?;
        }
        if let Some(dir) = &args.check {
            let old = fs::read(dir.join(&name))?;
            ensure!(
                old.len() == 4 * original.len(),
                "wrong reference size for {name}"
            );
            for (index, (bytes, value)) in old.as_chunks::<4>().0.iter().zip(&original).enumerate()
            {
                ensure!(
                    *bytes == value.to_le_bytes(),
                    "{name} differs at element {index}"
                );
            }
        }
        let mut turns = 0;
        if matches!(w, 257 | 1540) {
            let mut hook = Yield {
                session: e.state()?,
                turns: 0,
            };
            let yielded = e.project_image_with(&img, Some(&mut hook))?;
            ensure!(
                hook.turns >= 31
                    && yielded.len() == original.len()
                    && yielded
                        .iter()
                        .zip(&original)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "interrupted projection changed {name} or missed a layer"
            );
            turns = hook.turns;
        }
        let values = original.len();
        if w <= 257 {
            group.push((img, original));
        }
        println!(
            "{w}x{h} · {} values · {:.1} ms including {:.1} ms cooling · {turns} interruptions",
            values, ms, wait
        );
    }
    let inputs = group.iter().map(|(img, _)| img).collect::<Vec<_>>();
    let mut hook = Yield {
        session: e.state()?,
        turns: 0,
    };
    let batch = e.project_images_with(&inputs, Some(&mut hook))?;
    ensure!(hook.turns >= 31 && batch.len() == group.len());
    for (out, (_, expected)) in batch.iter().zip(group) {
        ensure!(
            out.len() == expected.len()
                && out
                    .iter()
                    .zip(expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "interrupted image batch changed a projection"
        );
    }
    println!("Checked {total} FP32 values");
    Ok(())
}
