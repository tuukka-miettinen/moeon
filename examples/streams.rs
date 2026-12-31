//! Check fused decoding and prefill stream kernels against the separate FP32 passes.
use anyhow::{Result, ensure};
use moeon_core::{
    gguf::{Kind, Weights},
    thermal::Monitor,
};
use moeon_hip::{Buffer, Device, Launch};

const D: usize = 3072;

fn compare(name: &str, a: &Buffer, b: &Buffer) -> Result<()> {
    ensure!(a.size() == b.size() && a.size().is_multiple_of(4));
    let mut left = vec![0u32; 1 << 18];
    let mut right = vec![0u32; left.len()];
    for offset in (0..a.size()).step_by(4 * left.len()) {
        let n = left.len().min((a.size() - offset) / 4);
        a.read(offset, &mut left[..n])?;
        b.read(offset, &mut right[..n])?;
        if let Some(i) = left[..n].iter().zip(&right).position(|(x, y)| x != y) {
            anyhow::bail!("{name} differs at byte {}", offset + 4 * i);
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let w = Weights::open(std::env::var("MOEON_MODEL")?.as_ref())?;
    let d = Device::open()?;
    let mut monitor = Monitor::new(&d.info.pci)?;
    let tensor = |key: &str, kind, shape: &[usize]| {
        d.upload(w.checked(&format!("blk.3.{key}.weight"), kind, shape)?)
    };
    let read = |key: &str, norm: &str| -> Result<_> {
        Ok((
            tensor(&format!("hc_{key}_read"), Kind::F32, &[3])?,
            tensor(norm, Kind::F32, &[D])?,
        ))
    };
    let (rc, rn) = read("moe", "ffn_pre_exp_norm")?;
    let (ac, an) = read("attn", "attn_norm")?;
    let (fc, fnorm) = read("ffn", "ffn_norm")?;
    let mix = tensor("hc_attn_mix", Kind::F16, &[3, 3])?;
    let write = tensor("hc_attn_write", Kind::F32, &[3])?;
    let mut seed = 37u32;
    let mut value = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * 4.656613e-10
    };
    // The following read can overwrite the projection input only after
    // all output channels have been produced. The expansion case also
    // reuses the buffer containing the shared FFN addend.
    let flags = d.upload(&[0u32; 1])?;
    for (width, matrix) in [
        (768, "blk.3.ffn_latent_up.weight"),
        (1536, "blk.0.attn_output.weight"),
        (4096, "blk.3.ffn_down_shexp.weight"),
        (12288, "blk.0.ffn_down.weight"),
    ] {
        let w = d.upload(w.checked(matrix, Kind::Q8, &[width, D])?)?;
        for rows in 1..=8usize {
            let mut random = |n| (0..n).map(|_| value()).collect::<Vec<_>>();
            let data = random(3 * rows * D);
            let before = d.upload(&data)?;
            let streams = d.upload(&data)?;
            let x = d.upload(&random(rows * width.max(D)))?;
            let tmp = d.upload(&random(rows * D))?;
            let add = if width == 768 { tmp.addr() } else { 0 };
            let ref_out = d.allocate(rows * D * 4)?;
            let shape = [width as u32, D as u32, D as u32, 0, rows as u32];
            monitor.poll(&d)?;
            // SAFETY: all variants cover D output channels. The input
            // allocation holds both the original width and the result.
            unsafe {
                d.run(
                    [
                        "duo_write1",
                        "duo_write2",
                        "duo_write3",
                        "duo_write4",
                        "duo_write5",
                        "duo_write6",
                        "duo_write7",
                        "duo_write8",
                    ][rows - 1],
                    [(D / 16) as u32, 1, 1],
                    256,
                    Launch::args(
                        &[
                            w.addr(),
                            x.addr(),
                            before.addr(),
                            mix.addr(),
                            write.addr(),
                            add,
                        ],
                        &shape,
                    ),
                )?;
                d.run(
                    "read_streams",
                    [rows as u32, 1, 1],
                    256,
                    Launch::args(
                        &[before.addr(), fc.addr(), fnorm.addr(), ref_out.addr()],
                        &[],
                    ),
                )?;
                d.run(
                    [
                        "duo_wr1", "duo_wr2", "duo_wr3", "duo_wr4", "duo_wr5", "duo_wr6",
                        "duo_wr7", "duo_wr8",
                    ][rows - 1],
                    [(D / 16) as u32, 1, 1],
                    256,
                    Launch::args(
                        &[
                            w.addr(),
                            x.addr(),
                            streams.addr(),
                            mix.addr(),
                            write.addr(),
                            add,
                            fc.addr(),
                            fnorm.addr(),
                            x.addr(),
                            flags.addr(),
                            tmp.addr(),
                        ],
                        &shape,
                    ),
                )?;
            }
            d.sync()?;
            compare("decode write", &before, &streams)?;
            let mut expected = vec![0u32; rows * D];
            let mut observed = vec![0u32; rows * D];
            ref_out.read(0, &mut expected)?;
            x.read(0, &mut observed)?;
            ensure!(
                observed == expected,
                "decode read differs for {matrix}, {rows} rows"
            );
            let mut flag = [1u32];
            flags.read(0, &mut flag)?;
            ensure!(flag[0] == 0, "stale decode completion counter");
        }
    }
    // Dispatch cutoff, full 32-row tile and one live row in the last tile.
    for rows in [2048usize, 2064, 2065, 4095, 4096, 4097] {
        let padded = rows.next_multiple_of(32);
        let data: Vec<f32> = (0..3 * rows * D).map(|_| value()).collect();
        let x = d.upload(&data)?;
        let y = d.upload(&data)?;
        let update = d.upload(&(0..rows * D).map(|_| value()).collect::<Vec<_>>())?;
        let mut run = |key, gx: usize, gy: usize, p: &[u64], n: &[u32]| {
            monitor.poll(&d)?;
            // SAFETY: each tensor has the width and row capacity of its
            // kernel, including the final padding of both half panels.
            unsafe { d.run(key, [gx as u32, gy as u32, 1], 256, Launch::args(p, n)) }
        };
        let reference = d.allocate(rows * D * 4)?;
        let route = d.allocate(reference.size())?;
        let attention = d.allocate(reference.size())?;
        run(
            "read_pair",
            rows,
            1,
            &[
                y.addr(),
                rc.addr(),
                rn.addr(),
                route.addr(),
                ac.addr(),
                an.addr(),
                attention.addr(),
            ],
            &[],
        )?;
        for (c, norm, result, name) in [
            (&rc, &rn, &route, "shortcut"),
            (&ac, &an, &attention, "attention"),
        ] {
            run(
                "read_streams",
                rows,
                1,
                &[x.addr(), c.addr(), norm.addr(), reference.addr()],
                &[],
            )?;
            d.sync()?;
            compare(name, &reference, result)?;
        }
        let expected = d.allocate(padded * D * 2)?;
        // A missing padding store must fail even if the allocator returns zeros.
        let actual = d.upload(&vec![u16::MAX; padded * D])?;
        run(
            "write_streams",
            12,
            rows,
            &[x.addr(), mix.addr(), write.addr(), update.addr(), 0],
            &[],
        )?;
        run(
            "read_streams",
            rows,
            1,
            &[x.addr(), fc.addr(), fnorm.addr(), reference.addr()],
            &[],
        )?;
        run(
            "panel_x",
            D / 64,
            padded / 16,
            &[reference.addr(), expected.addr()],
            &[D as u32, rows as u32],
        )?;
        run(
            "write_ffn_panel",
            padded,
            1,
            &[
                y.addr(),
                mix.addr(),
                write.addr(),
                update.addr(),
                fc.addr(),
                fnorm.addr(),
                actual.addr(),
            ],
            &[rows as u32],
        )?;
        d.sync()?;
        compare("residuals", &x, &y)?;
        compare("FFN input", &expected, &actual)?;
        {
            let split = d.upload(&data)?;
            let expected = d.allocate(padded * D * 4)?;
            let actual = d.upload(&vec![u16::MAX; 2 * padded * D])?;
            run(
                "panel_split_x",
                D / 64,
                padded / 16,
                &[reference.addr(), expected.addr()],
                &[D as u32, rows as u32],
            )?;
            run(
                "write_ffn_split_panel",
                padded,
                1,
                &[
                    split.addr(),
                    mix.addr(),
                    write.addr(),
                    update.addr(),
                    fc.addr(),
                    fnorm.addr(),
                    actual.addr(),
                ],
                &[rows as u32],
            )?;
            d.sync()?;
            compare("split residuals", &x, &split)?;
            compare("split FFN input", &expected, &actual)?;
        }
        // Verify write_read and write_read_pair (including in-place aliasing of
        // update/extra with dst0/dst1) against separate write_streams + read_streams.
        let extra = d.upload(&(0..rows * D).map(|_| value()).collect::<Vec<_>>())?;
        let x2 = d.upload(&data)?;
        let y2 = d.upload(&data)?;
        let u_copy = d.upload(&(0..rows * D).map(|_| 0f32).collect::<Vec<_>>())?;
        let e_copy = d.upload(&(0..rows * D).map(|_| 0f32).collect::<Vec<_>>())?;
        unsafe {
            d.stream.copy(u_copy.addr(), update.addr(), update.size())?;
            d.stream.copy(e_copy.addr(), extra.addr(), extra.size())?;
        }
        run(
            "write_streams",
            12,
            rows,
            &[
                x2.addr(),
                mix.addr(),
                write.addr(),
                update.addr(),
                extra.addr(),
            ],
            &[],
        )?;
        run(
            "read_streams",
            rows,
            1,
            &[x2.addr(), rc.addr(), rn.addr(), route.addr()],
            &[],
        )?;
        run(
            "read_streams",
            rows,
            1,
            &[x2.addr(), ac.addr(), an.addr(), attention.addr()],
            &[],
        )?;
        run(
            "write_read_pair",
            rows,
            1,
            &[
                y2.addr(),
                mix.addr(),
                write.addr(),
                u_copy.addr(),
                e_copy.addr(),
                rc.addr(),
                rn.addr(),
                u_copy.addr(),
                ac.addr(),
                an.addr(),
                e_copy.addr(),
            ],
            &[],
        )?;
        d.sync()?;
        compare("write_read_pair residuals", &x2, &y2)?;
        compare("write_read_pair view0 (aliased)", &route, &u_copy)?;
        compare("write_read_pair view1 (aliased)", &attention, &e_copy)?;

        let y3 = d.upload(&data)?;
        run(
            "write_read",
            rows,
            1,
            &[
                y3.addr(),
                mix.addr(),
                write.addr(),
                update.addr(),
                extra.addr(),
                ac.addr(),
                an.addr(),
                reference.addr(),
            ],
            &[],
        )?;
        d.sync()?;
        compare("write_read residuals", &x2, &y3)?;
        compare("write_read view0", &attention, &reference)?;
        println!(
            "{rows} rows, all reads, fused write_read/pair, residuals and {padded} packed rows match bit for bit"
        );
    }
    Ok(())
}
