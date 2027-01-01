//! Pixtral preprocessing. OpenCV cubic interpolation uses a half-pixel
//! origin and a = -0.75. Preserve out-of-gamut samples until normalization.
//! Adapted from Pyroclast's NemoChonk image path, see third_party/Pyroclast-LICENSE.
use anyhow::{Result, ensure};

pub(super) const PATCH: usize = 14;
pub(super) const EDGE: usize = 1540;
const CELL: usize = PATCH * 2;
pub(super) const PIXELS: usize = 3 * PATCH * PATCH;

#[derive(Clone, Copy, Debug)]
pub struct ImageFormat {
    pub(super) mean: [f32; 3],
    pub(super) std: [f32; 3],
}

pub struct Patches {
    pub(super) cols: usize,
    pub(super) rows: usize,
    pub(super) pixels: Vec<f32>,
}

impl Patches {
    /// Includes learned row breaks. The end-of-image token is ordinary text.
    pub fn tokens(&self) -> usize {
        self.rows * (self.cols + 1) - 1
    }
}

/// Oriented source dimensions and the Pixtral grid to sample from them.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageGrid {
    width: usize,
    height: usize,
    cols: usize,
    rows: usize,
}

impl ImageGrid {
    pub fn new(width: usize, height: usize) -> Self {
        Self::at_edge(width, height, EDGE)
    }

    fn at_edge(width: usize, height: usize, edge: usize) -> Self {
        let factor = (width.max(height) as f64 / edge as f64).max(1.);
        let cells = |n| {
            ((n as f64 / factor).round_ties_even() as usize)
                .max(1)
                .div_ceil(CELL)
        };
        Self {
            width,
            height,
            cols: cells(width),
            rows: cells(height),
        }
    }

    /// Include row breaks and the final text token.
    pub fn positions(self) -> usize {
        self.rows * (self.cols + 1)
    }

    /// Find the largest scale that fits, before resampling the original pixels.
    pub fn fit(self, budget: usize) -> Result<Self> {
        ensure!(
            budget >= 2,
            "need two positions for an image and its end marker"
        );
        if self.positions() <= budget {
            return Ok(self);
        }
        let (mut lo, mut hi) = (1, EDGE);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if Self::at_edge(self.width, self.height, mid).positions() <= budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(Self::at_edge(self.width, self.height, lo))
    }
}

struct Filter {
    index: [usize; 4],
    weight: [f32; 4],
}

fn filters(from: usize, to: usize) -> Vec<Filter> {
    let scale = from as f64 / to as f64;
    (0..to)
        .map(|p| {
            let center = ((p as f64 + 0.5) * scale - 0.5) as f32;
            let left = center.floor();
            let index = std::array::from_fn(|i| {
                (left as isize + i as isize - 1).clamp(0, from as isize - 1) as usize
            });
            let x = center - left;
            let y = 1. - x;
            let cubic = |t: f32| (1.25 * t - 2.25) * t * t + 1.;
            let a = -0.75 * x * y * y;
            let b = cubic(x);
            let c = cubic(y);
            Filter {
                index,
                weight: [a, b, c, 1. - a - b - c],
            }
        })
        .collect()
}

impl ImageFormat {
    /// Packed, oriented RGB8, row major. Each output patch has three
    /// consecutive planes, each 14 by 14, matching v.patch_embd.weight.
    pub fn patches(&self, rgb: &[u8], width: usize, height: usize) -> Result<Patches> {
        self.patches_for(rgb, ImageGrid::new(width, height))
    }

    /// Sample directly from the oriented RGB8 source into a planned grid.
    pub fn patches_for(&self, rgb: &[u8], grid: ImageGrid) -> Result<Patches> {
        let ImageGrid {
            width,
            height,
            cols,
            rows,
        } = grid;
        ensure!(
            width > 0
                && height > 0
                && width.checked_mul(height).and_then(|n| n.checked_mul(3)) == Some(rgb.len()),
            "invalid RGB buffer"
        );
        let (w, h) = (cols * CELL, rows * CELL);
        let x_filter = filters(width, w);
        let y_filter = filters(height, h);
        let mut pixels = vec![0.; cols * rows * 4 * PIXELS];
        let direct = width == w && height == h;
        for (y, fy) in y_filter.iter().enumerate() {
            for (x, fx) in x_filter.iter().enumerate() {
                let mut sample = [0.; 3];
                if direct {
                    let i = (width * y + x) * 3;
                    for k in 0..3 {
                        sample[k] = rgb[i + k] as f32;
                    }
                } else {
                    for j in 0..4 {
                        for i in 0..4 {
                            let weight = fy.weight[j] * fx.weight[i];
                            let offset = (fy.index[j] * width + fx.index[i]) * 3;
                            for k in 0..3 {
                                sample[k] += weight * rgb[offset + k] as f32;
                            }
                        }
                    }
                }
                let patch = y / PATCH * cols * 2 + x / PATCH;
                let start = patch * PIXELS + (y % PATCH) * PATCH + x % PATCH;
                for (k, v) in sample.into_iter().enumerate() {
                    pixels[start + k * PATCH * PATCH] = (v / 255. - self.mean[k]) / self.std[k];
                }
            }
        }
        Ok(Patches { cols, rows, pixels })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const RGB: ImageFormat = ImageFormat {
        mean: [0.; 3],
        std: [1.; 3],
    };

    #[test]
    fn geometry_includes_row_breaks_and_caps_the_long_edge() {
        let grid = |w, h| {
            let g = ImageGrid::new(w, h);
            (g.cols, g.rows)
        };
        assert_eq!(grid(1, 1), (1, 1));
        assert_eq!(grid(28, 29), (1, 2));
        assert_eq!(grid(1920, 1080), (55, 31));
        assert_eq!(grid(1, 10000), (1, 55));
        assert_eq!(grid(3072, 3072), (55, 55));
        assert!(RGB.patches(&[], 0, 1).is_err());
        assert!(RGB.patches(&[], usize::MAX, 3).is_err());
        assert_eq!(RGB.patches(&[0; 28 * 29 * 3], 28, 29).unwrap().tokens(), 3);
    }

    #[test]
    fn fitted_grid_counts_breaks_and_end_before_sampling() -> Result<()> {
        let square = ImageGrid::new(1540, 1540);
        assert_eq!(square.positions(), 3080);
        assert_eq!(square.fit(3080)?, square);
        let four = square.fit(8192 / 4)?;
        assert_eq!((four.cols, four.rows, four.positions()), (44, 44, 1980));
        assert!(square.fit(1).is_err());
        let grid = ImageGrid::new(112, 56).fit(3)?;
        assert_eq!((grid.cols, grid.rows), (2, 1));
        let p = RGB.patches_for(&vec![128; 112 * 56 * 3], grid)?;
        assert_eq!(p.tokens() + 1, grid.positions());
        assert!(RGB.patches_for(&[128; 3], grid).is_err());
        Ok(())
    }

    #[test]
    fn fitting_preserves_the_largest_supported_scale() -> Result<()> {
        for (w, h) in [
            (1, 16384),
            (1540, 1),
            (28, 29),
            (1920, 1080),
            (641, 1397),
            (4096, 4096),
        ] {
            let full = ImageGrid::new(w, h);
            for budget in [2, 3, 10, 64, 512, 1000, 2048, 3080] {
                let fit = full.fit(budget)?;
                assert!(fit.positions() <= budget);
                let best = (1..=EDGE)
                    .rev()
                    .map(|edge| ImageGrid::at_edge(w, h, edge))
                    .find(|g| g.positions() <= budget)
                    .unwrap();
                assert_eq!(fit, best);
            }
        }
        Ok(())
    }

    #[test]
    fn direct_patch_order_and_cubic_edges() {
        let rgb: Vec<u8> = (0..28 * 28)
            .flat_map(|i| [(i % 28) as u8, (i / 28) as u8, 255])
            .collect();
        let p = RGB.patches(&rgb, 28, 28).unwrap();
        assert_eq!(p.pixels[PIXELS], 14. / 255.);
        assert_eq!(p.pixels[2 * PIXELS + PATCH * PATCH], 14. / 255.);
        assert_eq!(p.pixels[3 * PIXELS + 2 * PATCH * PATCH], 1.);
        let p = RGB.patches(&[255, 0, 85], 1, 1).unwrap();
        for patch in p.pixels.as_chunks::<PIXELS>().0 {
            for (k, &v) in patch.iter().enumerate() {
                assert!((v - [1., 0., 1. / 3.][k / (PATCH * PATCH)]).abs() < 2e-6);
            }
        }
    }
}
