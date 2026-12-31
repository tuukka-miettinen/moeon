//! Optional compact installation of AtomicChat's original MXFP4_MOE.
//! The installer verifies the complete SHA-256 of both logical shards.
//! Keep ordinary, independent GGUF pairs on the standard loader path.
use super::{Kind, Tensor, Weights};
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(super) const PROJECTIONS: &str = "original-projections.gguf";
const ORIGINAL: &str = "NemoChonk Nano 95B A7B Preview";
const BASE: &str = "NemoChonk Nano 95B A7B Preview Uncensored";

fn projection(name: &str) -> bool {
    let Some((block, suffix)) = name.strip_prefix("blk.").and_then(|s| s.split_once('.')) else {
        return false;
    };
    block.parse::<usize>().is_ok_and(|n| n < 40)
        && matches!(
            suffix,
            "attn_output.weight"
                | "ffn_down.weight"
                | "ffn_down_shexp.weight"
                | "ffn_latent_up.weight"
        )
}

fn compatible(name: &str, base: &Tensor, other: &Tensor) -> bool {
    projection(name)
        && base.kind == Kind::Q8
        && other.kind == base.kind
        && other.shape == base.shape
}

impl Weights {
    pub fn is_original(&self) -> bool {
        self.meta
            .text
            .get("general.name")
            .is_some_and(|s| s == ORIGINAL)
    }

    pub(super) fn open_original(dir: &Path) -> Result<Self> {
        for entry in dir.read_dir()? {
            let path = entry?.path();
            ensure!(
                path.extension().is_none_or(|e| e != "gguf") || path == dir.join(PROJECTIONS),
                "keep standalone GGUF shards outside the compact original directory"
            );
        }
        let mut base =
            Self::open_pair(&dir.join("shared")).context("opening shared NemoChonk weights")?;
        let delta = Self::single(&dir.join(PROJECTIONS))?;
        ensure!(
            base.meta
                .text
                .get("general.name")
                .is_some_and(|s| s == BASE)
                && base.tensors.len() == 1048
                && base.tensors.keys().filter(|n| projection(n)).count() == 100
                && delta.is_original()
                && delta.tensors.len() == 100,
            "expected the matching Uncensored MXFP4_MOE pair and 100 original projections"
        );
        delta.meta.require("moeon.original.version", 1)?;
        for (name, mut tensor) in delta.tensors {
            let slot = base
                .tensors
                .get_mut(&name)
                .with_context(|| format!("unknown projection {name}"))?;
            ensure!(
                compatible(&name, slot, &tensor),
                "incompatible projection {name}"
            );
            tensor.shard = base.files.len();
            *slot = tensor;
        }
        // Both views have identical numerical metadata and vocabulary.
        // Preserve the actual file indices for page eviction while loading.
        base.meta
            .text
            .insert("general.name".into(), ORIGINAL.into());
        base.files.extend(delta.files);
        base.shards.extend(delta.shards);
        Ok(base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_matching_output_projections_can_change() {
        let q = Tensor {
            shape: [768, 3072, 1, 1],
            kind: Kind::Q8,
            size: 2506752,
            shard: 0,
            offset: 0,
        };
        let name = "blk.3.ffn_latent_up.weight";
        assert!(compatible(name, &q, &q));
        for bad in [
            "output.weight",
            "blk.0.attn_q.weight",
            "blk.3.ffn_down_exps.weight",
            "blk.40.attn_output.weight",
            "blk.x.ffn_down.weight",
        ] {
            assert!(!compatible(bad, &q, &q));
        }
        assert!(!compatible(
            name,
            &q,
            &Tensor {
                kind: Kind::F16,
                ..q
            }
        ));
        assert!(!compatible(
            name,
            &q,
            &Tensor {
                shape: [3072, 768, 1, 1],
                ..q
            }
        ));
    }
}
