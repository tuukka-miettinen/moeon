//! Keep GPU and CPU assignments fixed while caching the most recently
//! used GPU experts in VRAM. Launch before starting CPU experts.
mod cache;
use super::{FxHashMap, Matrix, Network, Projections, Radeon};
use crate::flash::{BATCH, grids, layout::Experts, quant};
use crate::gguf::Kind;
use anyhow::{Context, Result, ensure};
use cache::Placement;
use moeon_hip::{Buffer, Device, Host, Launch};
use rayon::prelude::*;
use std::cell::Cell;

pub(super) struct Banks {
    // The first count IDs per layer run on the GPU, the rest on CPU.
    // The first resident slots use VRAM, the rest use pinned RAM.
    placement: FxHashMap<usize, Placement>,
    ready: Cell<bool>,
    count: usize,
    resident: usize,
    pinned: FxHashMap<usize, Host>,
    ids: Buffer,
    staging: Option<Buffer>,
    gate: Buffer,
    hidden: Buffer,
    output: Buffer,
    iq3: Buffer,
    iq2: Buffer,
    iq4: Buffer,
}

fn supported(kind: Kind) -> bool {
    use Kind::*;
    matches!(
        kind,
        Q4_0 | Q4_1
            | Q5_0
            | Q5_1
            | Q8
            | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Iq3Xxs
            | Iq4Nl
            | Iq2S
            | Iq4Xs
            | Q2_0
    )
}

impl Network<'_> {
    pub(in crate::flash) fn expert_bytes(&self, count: usize) -> Result<usize> {
        if count == 0 {
            return Ok(0);
        }
        let mut size = 0;
        for l in &self.layers {
            ensure!(
                count <= l.router.rows,
                "--hot exceeds {} experts",
                l.router.rows
            );
            for m in [l.experts.gate, l.experts.up, l.experts.down] {
                ensure!(
                    supported(m.kind),
                    "--hot does not support {} experts, omit --hot",
                    m.kind
                );
                size += count * m.rows * m.stride;
            }
        }
        Ok(size)
    }
}

impl Banks {
    pub(super) fn new(
        device: &Device,
        resident: usize,
        pin: usize,
        width: usize,
        inner: usize,
        active: usize,
        staging: usize,
    ) -> Result<Self> {
        let routes = active * BATCH;
        Ok(Self {
            placement: FxHashMap::default(),
            ready: Cell::new(true),
            count: resident + pin,
            resident,
            pinned: FxHashMap::default(),
            ids: device.allocate((routes + routes.min(pin)) * 8)?,
            staging: if pin == 0 {
                None
            } else {
                Some(device.allocate(staging)?)
            },
            gate: device.allocate(routes * inner * 4)?,
            hidden: device.allocate(routes * inner * 4)?,
            output: device.allocate(routes * width * 4)?,
            iq3: device.upload(&grids::IQ3XXS)?,
            iq2: device.upload(&grids::IQ2S)?,
            iq4: device.upload(&quant::IQ4)?,
        })
    }

    pub(super) fn pin(&mut self, device: &Device, m: Matrix<'_>) -> Result<()> {
        let plane = m.rows * m.stride;
        let size = plane * (self.count - self.resident);
        let mut host = device.registered(size)?;
        // SAFETY: private allocation. Initialize every byte before
        // handing the bank exclusively to the device.
        let dst = unsafe { host.as_bytes_mut() };
        if plane == m.plane_stride {
            let src = &m.data[plane * self.resident..plane * self.count];
            const TILE: usize = 4 << 20;
            dst.par_chunks_mut(TILE)
                .zip(src.par_chunks(TILE))
                .for_each(|(a, b)| a.copy_from_slice(b));
        } else {
            // A fused gate/up view has the other projection between planes.
            dst.par_chunks_exact_mut(plane)
                .enumerate()
                .for_each(|(i, b)| b.copy_from_slice(m.plane(self.resident + i).data));
        }
        self.pinned.insert(m.data.as_ptr() as usize, host);
        Ok(())
    }

    /// Each selected host plane moves just once. The gathered weights
    /// are immediately available to all tokens routed to this expert.
    fn gather(
        &self,
        g: &Radeon,
        m: Matrix<'_>,
        bank: &Buffer,
        routes: usize,
        count: usize,
    ) -> Result<u64> {
        if count == 0 {
            return Ok(0);
        }
        let source = self
            .pinned
            .get(&(m.data.as_ptr() as usize))
            .context("missing pinned weights")?;
        let temp = self.staging.as_ref().context("missing expert workspace")?;
        let plane = m.rows * m.stride;
        ensure!(
            plane.is_multiple_of(16)
                && source.size() == (self.count - self.resident) * plane
                && source.size() / 16 <= u32::MAX as usize
                && count * plane <= temp.size()
                && count <= self.count - self.resident
                && bank.size() / 16 <= u32::MAX as usize
                && (routes + count) * 8 <= self.ids.size(),
            "invalid host expert dimensions"
        );
        let args = Launch::args(
            &[
                source.addr(),
                temp.addr(),
                self.ids.addr() + (routes * 8) as u64,
                bank.addr(),
            ],
            &[(plane / 16) as u32, self.resident as u32],
        );
        // SAFETY: Placement generates unique, in-range sources and
        // destinations for these disjoint writes. All banks are aligned,
        // mutable only by the GPU and alive until collect. The in-order
        // stream processes each gather before its corresponding product.
        unsafe {
            g.device.run(
                "flash_gather",
                [(plane / 16).div_ceil(256) as u32, count as u32, 1],
                256,
                args,
            )?;
        }
        Ok(temp.addr())
    }

    fn launch(
        &self,
        g: &Radeon,
        m: Matrix<'_>,
        stage: usize,
        n: usize,
        count: usize,
    ) -> Result<()> {
        let w = g
            .buffers
            .get(&(m.data.as_ptr() as usize))
            .context("missing expert weights")?;
        let (src, dst) = match stage {
            0 => (&g.scratch.x, &self.gate),
            1 => (&g.scratch.x, &self.hidden),
            2 => (&self.hidden, &self.output),
            _ => unreachable!(),
        };
        ensure!(
            supported(m.kind)
                && m.cols.is_multiple_of(32)
                && w.size() == self.resident * m.rows * m.stride
                && self.count * m.cols * m.rows <= u32::MAX as usize
                && n * m.rows * 4 <= dst.size()
                && (stage != 1 || n * m.rows * 4 <= self.gate.size())
                && (stage != 2 || n * m.cols * 4 <= src.size()),
            "invalid Radeon expert dimensions"
        );
        let args = Launch::args(
            &[
                w.addr(),
                src.addr(),
                dst.addr(),
                self.ids.addr(),
                self.iq3.addr(),
                self.iq2.addr(),
                self.iq4.addr(),
                self.gate.addr(),
                self.gather(g, m, w, n, count)?,
            ],
            &[
                m.cols as u32,
                m.rows as u32,
                stage as u32,
                m.kind as u32,
                self.resident as u32,
            ],
        );
        // SAFETY: enqueue validates both indices before copying the route
        // list. All remaining dimensions and the uploaded weight format are
        // checked here. The three kernels use the same in-order stream.
        unsafe {
            g.device.run(
                "flash_routed",
                [(m.rows as u32).div_ceil(4), n as u32, 1],
                128,
                args,
            )
        }
    }
}

pub(in crate::flash) struct Pending<'a> {
    gpu: &'a Radeon,
    banks: &'a Banks,
    routes: usize,
    width: usize,
}

impl Projections {
    pub(in crate::flash) fn enqueue(
        &mut self,
        e: &Experts<'_>,
        x: &[f32],
        groups: &[(usize, Vec<usize>)],
    ) -> Result<Option<Pending<'_>>> {
        let Some(g) = self.0.as_mut() else {
            return Ok(None);
        };
        let Some(b) = g.banks.as_mut() else {
            return Ok(None);
        };
        ensure!(
            b.ready.replace(false),
            "incomplete expert transfer, reload the model"
        );
        let width = e.gate.cols;
        let mut ids = Vec::new();
        let mut moves = Vec::new();
        let mut cache = if b.count > b.resident {
            let p = b
                .placement
                .entry(e.gate.data.as_ptr() as usize)
                .or_insert_with(|| Placement::new(b.resident, b.count));
            p.begin(groups);
            Some(p)
        } else {
            None
        };
        for (id, tokens) in groups {
            if *id >= b.count || tokens.is_empty() {
                continue;
            }
            let slot = if let Some(p) = cache.as_mut() {
                p.route(*id, &mut moves)
            } else {
                *id
            };
            for &t in tokens {
                ensure!(t < x.len() / width, "invalid route token");
                ids.extend([slot as u32, t as u32]);
            }
        }
        if ids.is_empty() {
            b.ready.set(true);
            return Ok(None);
        }
        ensure!(
            e.up.cols == width
                && e.down.rows == width
                && e.gate.rows == e.up.rows
                && e.down.cols == e.up.rows,
            "incompatible expert shapes"
        );
        let routes = ids.len() / 2;
        ensure!(
            moves.len() <= b.count - b.resident,
            "too many distinct host experts"
        );
        ids.extend_from_slice(moves.as_flattened());
        let b = g.banks.as_ref().unwrap();
        b.ids.write(0, &ids)?;
        g.scratch.x.write(0, x)?;
        for (i, m) in [e.gate, e.up, e.down].into_iter().enumerate() {
            if let Err(e) = b.launch(g, m, i, routes, moves.len()) {
                let _ = g.device.stream.sync();
                return Err(e);
            }
        }
        Ok(Some(Pending {
            gpu: g,
            banks: b,
            routes,
            width,
        }))
    }
}

impl Pending<'_> {
    pub(in crate::flash) fn count(&self) -> usize {
        self.banks.count
    }

    pub(in crate::flash) fn collect(
        self,
        groups: &[(usize, Vec<usize>)],
        values: &mut [Vec<f32>],
    ) -> Result<()> {
        self.gpu.device.stream.sync()?;
        // Never reuse a partially swapped bank after a failed launch.
        self.banks.ready.set(true);
        let mut y = vec![0.; self.routes * self.width];
        self.banks.output.read(0, &mut y)?;
        let mut at = 0;
        for ((id, tokens), dst) in groups.iter().zip(values) {
            if *id < self.banks.count {
                let end = at + tokens.len() * self.width;
                dst.extend_from_slice(&y[at..end]);
                at = end;
            }
        }
        debug_assert_eq!(at, y.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thermal::Monitor;

    fn compare(kind: Kind, label: &str, got: &[f32], reference: &[f32]) {
        assert_eq!(got.len(), reference.len());
        let delta: f64 = got
            .iter()
            .zip(reference)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum();
        let norm: f64 = reference.iter().map(|&x| f64::from(x).powi(2)).sum();
        let err = (delta / norm).sqrt();
        assert!(
            norm > 0. && err < 2e-6,
            "{kind} {label} relative RMS error {err:.8e}"
        );
    }

    #[test]
    #[ignore = "requires a free supported Radeon"]
    fn radeon_routed_experts_match_cpu() -> Result<()> {
        use Kind::*;
        let device = Device::open()?;
        let width = 512;
        let banks = Banks::new(&device, 3, 0, width, width, 2, 0)?;
        let mut ops = Projections(Some(Box::new(Radeon {
            buffers: Default::default(),
            scratch: super::super::Scratch::new(&device, 3 * width, 1)?,
            guard: Monitor::new(&device.info.pci)?,
            banks: Some(banks),
            device,
        })));
        let x: Vec<_> = (0..width * 3)
            .map(|i| ((i * 37 + i / 17) % 101) as f32 * 0.01 - 0.44)
            .collect();
        let groups = vec![(2, vec![2, 0]), (4, vec![1]), (0, vec![0, 1])];
        for kind in [
            Q4_0, Q4_1, Q5_0, Q5_1, Q8, Q3K, Q4K, Q5K, Q6K, Iq3Xxs, Iq4Nl, Iq2S, Iq4Xs, Q2_0,
        ] {
            ops.poll()?;
            let stride = kind.bytes(width)?;
            let mut data: Vec<_> = (0..stride * width * 3)
                .map(|i| ((i.wrapping_mul(2654435761) >> 15) & 255) as u8)
                .collect();
            for (i, b) in data.chunks_exact_mut(kind.block().1).enumerate() {
                let at = match kind {
                    Q6K => 208,
                    Q3K => 108,
                    _ => 0,
                };
                let d = half::f16::from_f32(0.00015 + 0.00002 * (i % 9) as f32).to_le_bytes();
                b[at..at + 2].copy_from_slice(&d);
                if matches!(kind, Q4_1 | Q5_1 | Q4K | Q5K) {
                    b[2..4].copy_from_slice(&d);
                }
            }
            let m = Matrix {
                cols: width,
                rows: width,
                stride,
                plane_stride: width * stride,
                kind,
                data: &data,
            };
            let g = ops.0.as_mut().unwrap();
            g.buffers.clear();
            g.buffers
                .insert(data.as_ptr() as usize, g.device.upload(&data)?);
            // All three banks must be distinct when moving an expert.
            let up = data.clone();
            let down = data.clone();
            let e = Experts {
                gate: m,
                up: Matrix { data: &up, ..m },
                down: Matrix { data: &down, ..m },
            };
            for w in [e.up, e.down] {
                g.buffers
                    .insert(w.data.as_ptr() as usize, g.device.upload(w.data)?);
            }
            let evaluate = |ops: &mut Projections| -> Result<_> {
                let pending = ops.enqueue(&e, &x, &groups)?.unwrap();
                let mut values = vec![Vec::new(); groups.len()];
                pending.collect(&groups, &mut values)?;
                Ok(values)
            };
            let values = evaluate(&mut ops)?;
            assert!(values[1].is_empty());
            for _ in 0..4 {
                let repeated = evaluate(&mut ops)?;
                assert!(
                    values
                        .iter()
                        .flatten()
                        .zip(repeated.iter().flatten())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "non-deterministic Radeon output for {kind}"
                );
            }
            let mut gate = vec![0.; width * 4];
            let bank = ops.0.as_ref().unwrap().banks.as_ref().unwrap();
            bank.gate.read(0, &mut gate)?;
            let mut hidden = vec![0.; width * 4];
            bank.hidden.read(0, &mut hidden)?;
            let mut at = 0;
            for (i, (plane, tokens)) in groups.iter().enumerate() {
                if *plane >= 3 {
                    continue;
                }
                let w = m.plane(*plane);
                let mut reference = Vec::new();
                for &t in tokens {
                    let mut y = w.mul(&x[t * width..(t + 1) * width]);
                    compare(kind, "gate", &gate[at..at + width], &y);
                    at += width;
                    for v in &mut y {
                        *v *= *v / (1. + (-*v).exp());
                    }
                    compare(kind, "hidden", &hidden[at - width..at], &y);
                    reference.extend(w.mul(&y));
                }
                compare(kind, "output", &values[i], &reference);
            }
            let g = ops.0.as_mut().unwrap();
            let mut split = Banks::new(&g.device, 1, 2, width, width, 2, width * stride * 2)?;
            split.pin(&g.device, m)?;
            for w in [e.up, e.down] {
                split.pin(&g.device, w)?;
                g.buffers
                    .insert(w.data.as_ptr() as usize, g.device.upload(w.plane(0).data)?);
            }
            // The same weights as the second projection in a fused bank.
            let plane = width * stride;
            let mut fused = vec![0u8; 2 * data.len()];
            for (p, src) in fused
                .chunks_exact_mut(2 * plane)
                .zip(data.chunks_exact(plane))
            {
                p[plane..].copy_from_slice(src);
            }
            let (_, second) = Matrix {
                data: &fused,
                rows: width * 2,
                plane_stride: 2 * plane,
                ..m
            }
            .split(width);
            split.pin(&g.device, second)?;
            let held = &split.pinned[&(second.data.as_ptr() as usize)];
            // SAFETY: pin initialized every byte. No launches have used the bank.
            let expected = unsafe { std::slice::from_raw_parts(held.cpu(), held.size()) };
            assert_eq!(expected, &data[plane..]);
            g.buffers.insert(
                data.as_ptr() as usize,
                g.device.upload(&data[..width * stride])?,
            );
            g.banks = Some(split);
            let mixed = evaluate(&mut ops)?;
            let bits = |rows: &[Vec<f32>]| {
                rows.iter()
                    .flatten()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&mixed), bits(&values), "staged placement for {kind}");
            // Force repeated replacement, a direct hit, a return from
            // pinned RAM and an oversubscribed batch after the swaps.
            for id in [2, 0, 2, 2, 0, 2] {
                let which = if id == 2 { 0 } else { 2 };
                let choice = [groups[which].clone()];
                let pending = ops.enqueue(&e, &x, &choice)?.unwrap();
                let mut out = [Vec::new()];
                pending.collect(&choice, &mut out)?;
                assert_eq!(
                    bits(&out),
                    bits(&values[which..which + 1]),
                    "{kind} swap {id}"
                );
            }
            assert_eq!(
                bits(&evaluate(&mut ops)?),
                bits(&values),
                "{kind} after swaps"
            );
            let g = ops.0.as_mut().unwrap();
            g.banks = Some(Banks::new(&g.device, 3, 0, width, width, 2, 0)?);
        }
        Ok(())
    }
}
