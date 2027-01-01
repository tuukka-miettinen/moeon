use super::*;
use crate::flash::{END, EOS, Turn};
use std::path::Path;

#[test]
fn prompt_overlap_excludes_live_expert_buffers() {
    use buffers::{CHUNK, Space, Work};
    for n in [1, 96, 512, 2048, 5551, CHUNK] {
        let w = Work::layout(&mut Space::new(0), n, n + 131072, true);
        let end = w.part + (n * 8 * H * 4) as u64;
        for addr in [
            w.st, w.ffn, w.inject, w.shared, w.tasks, w.weights, w.groups,
        ] {
            assert!(addr >= end);
        }
        assert!(w.inter < w.part && w.attn < w.part);
        assert!(w.norm >= w.part + (n.min(2048) * W * 4) as u64);
        assert!(w.norm >= w.part + (n.min(256) * W * 8) as u64);
        assert!(w.norm >= w.part + (n.min(128) * (n + 131072).div_ceil(4) * 4) as u64);
    }
}

fn greedy(model: &mut Session, ids: &[u32], draft: usize) -> Result<(Timings, Vec<u32>)> {
    let mut tokens = Vec::new();
    let opts = Options {
        max_tokens: 128,
        selection: Selection::Filtered(-4.),
        draft,
    };
    let t = model.generate(
        ids,
        opts,
        || false,
        |choice| {
            let id = choice.greedy(&[END, EOS]);
            if tokens.len() < 8 {
                let full = choice.dense()?;
                let scores = &full[..EOS as usize];
                let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(choice.shortlist.best, best);
                let mut list = choice.shortlist.text.clone();
                list.sort_unstable_by_key(|&(i, _)| i);
                let exact = scores
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, v)| v >= best - 4.)
                    .map(|(i, v)| (i as u32, v))
                    .collect::<Vec<_>>();
                assert_eq!(exact, list);
                assert_eq!(
                    &choice.shortlist.controls,
                    &full[EOS as usize..EOS as usize + 64]
                );
            }
            tokens.push(id);
            Ok((id, !matches!(id, END | EOS)))
        },
    )?;
    Ok((t, tokens))
}

#[test]
#[ignore = "requires MOEON_QWEN4_MODEL and an idle 7900 XTX"]
fn qwen4_target_scores_cache_and_drafting() -> Result<()> {
    let root = std::env::var("MOEON_QWEN4_MODEL")?;
    let cp = Checkpoint::open(Path::new(&root), Family::Qwen4)?;
    let tok = &cp.tokenizer;
    let mut model = Session::open(&cp, 32768, true)?;
    let ids = tok.encode("The capital of Finland is Helsinki. 来自芬兰的问候。");
    let mut serial = Vec::new();
    for &id in &ids {
        serial = model.forward(&[id])?;
    }
    model.reset()?;
    assert_eq!(serial, model.forward(&ids)?);
    model.enable_prefix_cache()?;
    let text = format!(
        "{}\nExplain how to implement a parser for this log in Python. Include tests.",
        "ok 34ms job=shell\nerror 141ms job=worker\n".repeat(321)
    );
    let prompt = tok.chat(&[Turn::new("user", &text)], false, true)?;
    assert!(prompt.len() > 4096);
    let (a, tokens) = greedy(&mut model, &prompt, ROWS - 1)?;
    assert!(a.accepted > 0 && a.cached == 0);
    let (b, retry) = greedy(&mut model, &prompt, ROWS - 1)?;
    assert_eq!(b.cached, prompt.len());
    assert_eq!(retry, tokens);
    model.reset()?;
    let (c, plain) = greedy(&mut model, &prompt, 0)?;
    assert_eq!(c.proposed, 0);
    assert_eq!(plain, tokens);
    Ok(())
}
