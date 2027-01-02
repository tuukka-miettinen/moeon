//! Optional Radeon offload for large, shared projections. Keep Q8_0 and
//! Q6_K packed and expand other formats exactly once in bounded tiles.
//! Routed experts can live in VRAM or in pinned host memory accessible
//! to the GPU. The CPU evaluates the rest directly from the GGUF.
mod routed;
use super::{
    layout::{Attention, Network},
    matrix::Matrix,
    quant,
};
use crate::{gguf::Kind, thermal::Monitor};
use anyhow::{Result, ensure};
use moeon_hip::{Buffer, Device, Host, Launch};
use rayon::prelude::*;
use rustc_hash::FxHashMap;

pub(super) struct Projections(Option<Box<Radeon>>);
struct Radeon {
    buffers: FxHashMap<usize, Buffer>,
    banks: Option<routed::Banks>,
    scratch: Scratch,
    guard: Monitor,
    device: Device,
}

impl<'a> Network<'a> {
    pub(super) fn device_bytes(&self) -> usize {
        self.projections().into_iter().map(bytes).sum()
    }

    fn projections(&self) -> Vec<Matrix<'a>> {
        let mut mats = vec![
            self.ple.key,
            self.ple.value,
            self.head.down,
            self.head.up,
            self.output,
        ];
        for l in &self.layers {
            mats.extend([
                l.attn_mix.down,
                l.attn_mix.up,
                l.ffn_mix.down,
                l.ffn_mix.up,
                l.router,
            ]);
            match &l.attention {
                Attention::Delta(a) => mats.extend([a.qkv, a.z, a.out]),
                Attention::Sparse(a) => mats.extend([a.q, a.k, a.v, a.index_k, a.index_q, a.out]),
            }
        }
        mats
    }
}

// Pinned memory cannot be paged out. Leave headroom for context,
// the OS and the CPU's working set when only part of the bank is pinned.
fn check_pin_budget(available: usize, bytes: usize) -> Result<()> {
    ensure!(
        available.saturating_sub(8 << 30) >= bytes,
        "--pin needs {} MiB of available host RAM plus 8 GiB headroom, {} MiB available. Reduce or omit --pin",
        bytes.div_ceil(1 << 20),
        available >> 20
    );
    Ok(())
}

fn bytes(m: Matrix<'_>) -> usize {
    if matches!(m.kind, Kind::Q8 | Kind::Q6K) {
        m.data.len()
    } else {
        m.cols * m.rows * 4
    }
}
impl Projections {
    pub fn new(
        net: &Network<'_>,
        #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
        weights: &crate::gguf::Weights,
        enabled: bool,
        hot: usize,
        pin: usize,
        active: usize,
    ) -> Result<Self> {
        if !enabled {
            ensure!(hot == 0, "--hot requires --gpu for this model");
            return Ok(Self(None));
        }
        let matrices = net.projections();
        let dense: usize = matrices.iter().copied().map(bytes).sum();
        let expert = net.expert_bytes(hot)?;
        // One temporary plane per distinct routed expert. All three
        // projections reuse this storage on the same stream.
        let max_plane = net
            .layers
            .iter()
            .flat_map(|l| [l.experts.gate, l.experts.up, l.experts.down])
            .map(|m| m.rows * m.stride)
            .max()
            .unwrap();
        let staging = max_plane * pin.min(active * super::BATCH);
        let need = dense + expert + staging;
        if pin > 0 {
            let bytes = net.expert_bytes(hot + pin)? - expert;
            if let Some(available) = crate::memory::available_ram() {
                check_pin_budget(available, bytes)?;
            }
            eprintln!(
                "{} MiB of pinned RAM for {pin} more experts per layer, {} MiB of VRAM for staging",
                bytes >> 20,
                staging >> 20
            );
        }
        let device = Device::open()?;
        let free = device.free()?;
        ensure!(
            free >= need + (256 << 20),
            "Radeon weights need {} MiB plus 256 MiB headroom, {} MiB free. Reduce --hot or omit --gpu and --hot to use the CPU",
            need >> 20,
            free >> 20
        );
        let mut guard = Monitor::new(&device.info.pci)?;
        let input = matrices
            .iter()
            .map(|m| m.cols * super::BATCH)
            .max()
            .unwrap();
        let single = matrices
            .iter()
            .map(|m| {
                m.rows
                    * if m.rows == super::VOCAB {
                        1
                    } else {
                        super::BATCH
                    }
            })
            .max()
            .unwrap();
        // Allocate space for the projections sharing a single input vector.
        let combined = net
            .layers
            .iter()
            .map(|l| match &l.attention {
                Attention::Delta(a) => a.qkv.rows + a.z.rows,
                Attention::Sparse(a) => a.index_k.rows + a.k.rows + a.v.rows + a.q.rows,
            })
            .max()
            .unwrap()
            * super::BATCH;
        let scratch = Scratch::new(&device, input, single.max(combined))?;
        let mut buffers = FxHashMap::default();
        for m in matrices {
            guard.poll(&device)?;
            let buf = upload(&device, m)?;
            buffers.insert(m.data.as_ptr() as usize, buf);
        }
        let banks = if hot == 0 {
            None
        } else {
            let first = &net.layers[0].experts;
            let mut banks = routed::Banks::new(
                &device,
                hot,
                pin,
                first.gate.cols,
                first.gate.rows,
                active,
                staging,
            )?;
            #[cfg(target_os = "linux")]
            let mut copies = std::collections::VecDeque::new();
            for l in &net.layers {
                for m in [l.experts.gate, l.experts.up, l.experts.down] {
                    let size = m.rows * m.stride * hot;
                    let buf = device.allocate(size)?;
                    const CHUNK: usize = 32 << 20;
                    if m.plane_stride == m.rows * m.stride {
                        for (i, tile) in m.data[..size].chunks(CHUNK).enumerate() {
                            guard.poll(&device)?;
                            buf.write(i * CHUNK, tile)?;
                        }
                    } else {
                        // Gate and up share each source plane. Copy only
                        // the requested half into this projection's bank.
                        for i in 0..hot {
                            guard.poll(&device)?;
                            buf.write(i * m.rows * m.stride, m.plane(i).data)?;
                        }
                    }
                    if pin > 0 {
                        guard.poll(&device)?;
                        banks.pin(&device, m)?;
                        // Only contiguous banks have a consumed byte prefix.
                        // A fused gate/up view can overlap the next projection.
                        #[cfg(target_os = "linux")]
                        if m.plane_stride == m.rows * m.stride {
                            let end = m.plane_stride * (hot + pin);
                            copies.push_back(&m.data[..end]);
                            weights.release_copies(&mut copies);
                        }
                    }
                    buffers.insert(m.data.as_ptr() as usize, buf);
                }
            }
            Some(banks)
        };
        eprintln!(
            "{} MiB dense and {} MiB routed weights ({hot} experts per layer) on {}",
            dense >> 20,
            expert >> 20,
            device.info.name
        );
        Ok(Self(Some(Box::new(Radeon {
            buffers,
            banks,
            scratch,
            guard,
            device,
        }))))
    }

    pub fn poll(&mut self) -> Result<()> {
        if let Some(g) = &mut self.0 {
            g.guard.poll(&g.device)?;
        }
        Ok(())
    }

    pub fn mul(&self, m: Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
        let [y] = self.together([m], x)?;
        Ok(y)
    }

    /// Upload inputs once and wait once for projections that share them.
    /// Each output still has its original shape and reduction order.
    pub(in crate::flash) fn together<const N: usize>(
        &self,
        matrices: [Matrix<'_>; N],
        x: &[f32],
    ) -> Result<[Vec<f32>; N]> {
        let Some(g) = &self.0 else {
            return Ok(matrices.map(|m| m.mul(x)));
        };
        let weights = matrices.map(|m| g.buffers.get(&(m.data.as_ptr() as usize)));
        if weights.iter().any(Option::is_none) {
            return Ok(matrices.map(|m| m.mul(x)));
        }
        let jobs = std::array::from_fn(|i| (matrices[i], weights[i].unwrap()));
        g.scratch.product(&g.device, jobs, x)
    }
}

fn upload(device: &Device, m: Matrix<'_>) -> Result<Buffer> {
    if matches!(m.kind, Kind::Q8 | Kind::Q6K | Kind::F32) {
        return device.upload(m.data);
    }
    let buf = device.allocate(bytes(m))?;
    let tile = (4 << 20) / m.cols;
    let mut scratch = vec![0f32; tile.min(m.rows) * m.cols];
    for (i, src) in m.data.chunks(tile * m.stride).enumerate() {
        let n = src.len() / m.stride * m.cols;
        let dst = &mut scratch[..n];
        dst.par_chunks_exact_mut(m.cols)
            .zip(src.par_chunks_exact(m.stride))
            .for_each(|(y, w)| quant::decode(m.kind, w, y));
        buf.write(i * tile * m.cols * 4, dst)?;
    }
    Ok(buf)
}

/// Page-locked staging lets the stream perform both transfers and all
/// projections as a single submission. Only use it on its owner's thread.
struct Scratch {
    x: Buffer,
    y: Buffer,
    input: Host,
    output: Host,
}

impl Scratch {
    fn new(device: &Device, inputs: usize, outputs: usize) -> Result<Self> {
        Ok(Self {
            x: device.allocate(inputs * 4)?,
            y: device.allocate(outputs * 4)?,
            input: device.mapped(inputs * 4)?,
            output: device.mapped(outputs * 4)?,
        })
    }

    fn product<const N: usize>(
        &self,
        device: &Device,
        jobs: [(Matrix<'_>, &Buffer); N],
        x: &[f32],
    ) -> Result<[Vec<f32>; N]> {
        let batch = x.len() / jobs[0].0.cols;
        let lengths = jobs.map(|(m, _)| m.rows * batch);
        let count = lengths.iter().sum::<usize>();
        ensure!(
            (1..=super::BATCH).contains(&batch)
                && std::mem::size_of_val(x) <= self.x.size()
                && count * 4 <= self.y.size()
                && jobs.iter().all(|(m, w)| m.cols * batch == x.len()
                    && m.cols.is_multiple_of(32)
                    && w.size() == bytes(*m)
                    && m.rows * m.cols <= u32::MAX as usize),
            "invalid Radeon projection dimensions"
        );
        // SAFETY: this scratch belongs to one non-Send, non-Sync session.
        // Host and device buffers have equal capacities, checked above.
        // No previous call returns with a pending read of the input.
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), self.input.cpu().cast(), x.len()) };
        let enqueue = || -> Result<()> {
            transfer(device, &self.input, &self.x, x.len(), true)?;
            let mut offset = 0;
            for (m, weights) in jobs {
                let args = Launch::args(
                    &[weights.addr(), self.x.addr(), self.y.addr() + offset],
                    &[m.cols as u32, m.rows as u32, batch as u32],
                );
                let kernel = match (m.kind, batch == 1) {
                    (Kind::Q8, true) => "flash_q8",
                    (Kind::Q6K, true) => "flash_q6k",
                    (_, true) => "flash_f32",
                    (Kind::Q8, false) => "flash_q8_8",
                    (Kind::Q6K, false) => "flash_q6k_8",
                    (_, false) => "flash_f32_8",
                };
                // SAFETY: widths are multiples of a wave, all buffers have checked
                // sizes and the stream finishes before the host reads or reuses them.
                unsafe {
                    device.run(
                        kernel,
                        [(m.rows as u32).div_ceil(4), (batch as u32).div_ceil(8), 1],
                        128,
                        args,
                    )?;
                }

                offset += (4 * m.rows * batch) as u64;
            }
            transfer(device, &self.output, &self.y, count, false)
        };
        let result = enqueue();
        // Drain even if an intermediate launch failed.
        let synced = device.sync();
        result?;
        synced?;
        // SAFETY: the kernels initialized exactly count aligned floats.
        // No host references escape into subsequent calls or uploads.
        let mut out = unsafe { std::slice::from_raw_parts(self.output.cpu().cast::<f32>(), count) };
        Ok(lengths.map(|n| out.split_off(..n).unwrap().to_vec()))
    }
}

fn transfer(device: &Device, host: &Host, vram: &Buffer, n: usize, to_device: bool) -> Result<()> {
    let mut pointers = [host.addr(), vram.addr()];
    if !to_device {
        pointers.reverse();
    }
    let args = Launch::args(&pointers, &[n as u32]);
    // SAFETY: the scratch sizes were checked in product. All transfers
    // are on the projection stream and the caller drains it before reuse.
    unsafe { device.run("flash_copy", [(n as u32).div_ceil(256), 1, 1], 256, args) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reserve_room_for_host_state() {
        check_pin_budget(50 << 30, 42 << 30).unwrap();
        assert!(check_pin_budget(50 << 30, (42 << 30) + 1).is_err());
        assert!(check_pin_budget(0, 1).is_err());
    }

    #[test]
    #[ignore = "requires a free supported Radeon"]
    fn radeon_projections_match_reference_and_serial_batch() -> Result<()> {
        let device = Device::open()?;
        let mut guard = Monitor::new(&device.info.pci)?;
        let rows = 13;
        let scratch = Scratch::new(
            &device,
            10240 * super::super::BATCH,
            rows * super::super::BATCH * 2,
        )?;
        for (kind, cols) in [
            (Kind::F32, 256),
            (Kind::Q8, 640),
            (Kind::Q3K, 2560),
            (Kind::Q6K, 6144),
            (Kind::Q8, 10240),
        ] {
            let stride = kind.bytes(cols)?;
            let mut data = vec![0u8; stride * rows];
            let sample = |i: usize| ((i * 19 + (i >> 7)) % 127) as f32 * 0.013 - 0.61;
            for (i, b) in data.chunks_exact_mut(kind.block().1).enumerate() {
                if kind == Kind::F32 {
                    b.copy_from_slice(&sample(i).to_le_bytes());
                } else {
                    for (j, a) in b.iter_mut().enumerate() {
                        *a = (j * 23 + 31 * i + (i >> 2)) as u8;
                    }
                    let offset = match kind {
                        Kind::Q8 => 0,
                        Kind::Q6K => 208,
                        _ => 108,
                    };
                    b[offset..offset + 2].copy_from_slice(
                        &half::f16::from_f32(0.001 + (i % 5) as f32 * 0.0002).to_le_bytes(),
                    );
                }
            }
            let m = Matrix {
                kind,
                rows,
                cols,
                stride,
                plane_stride: rows * stride,
                data: &data,
            };
            let weights = upload(&device, m)?;
            let evaluate = |x: &[f32]| scratch.product(&device, [(m, &weights)], x).map(|[v]| v);
            let x: Vec<_> = (0..cols * super::super::BATCH)
                .map(|i| sample(i + 3))
                .collect();
            let mut serial = Vec::new();
            for token in x.chunks_exact(cols) {
                guard.poll(&device)?;
                serial.extend(evaluate(token)?);
            }
            for n in [2, 7, 8, 9, 16] {
                assert_eq!(
                    evaluate(&x[..n * cols])?,
                    serial[..n * rows],
                    "{kind}, {n} tokens"
                );
            }
            // Odd lengths exercise the offset of a second output within a row.
            let (left, right) = m.split(5);
            let left_w = upload(&device, left)?;
            let right_w = upload(&device, right)?;
            for batch in [1, 3, 8, 15, 16] {
                let [a, b] = scratch.product(
                    &device,
                    [(left, &left_w), (right, &right_w)],
                    &x[..batch * cols],
                )?;
                for t in 0..batch {
                    assert_eq!(a[t * 5..t * 5 + 5], serial[t * rows..t * rows + 5]);
                    assert_eq!(b[t * 8..t * 8 + 8], serial[t * rows + 5..t * rows + 13]);
                }
            }
            assert!(scratch.product(&device, [(m, &weights); 3], &x).is_err());
            let mut raw = vec![0.; cols];
            for (i, &value) in serial.iter().enumerate() {
                m.row(i % rows, &mut raw);
                let terms = raw
                    .iter()
                    .zip(&x[i / rows * cols..])
                    .map(|(&w, &a)| w as f64 * a as f64);
                let expected = terms.clone().sum::<f64>();
                let error = (value as f64 - expected).abs();
                let bound = 2e-6 * terms.map(f64::abs).sum::<f64>();
                assert!(
                    error <= bound,
                    "{kind} output {i}: got {value}, expected {expected}"
                );
            }
        }
        Ok(())
    }
}
