//! Model-level measurements. Replay a fixed continuation to keep expert
//! assignments and token counts comparable as the number of agents changes.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Config, Engine, Input},
    residency::Traffic,
    state::State,
    token::{BOS, END_INST, END_THINK, INST, THINK, Tokenizer},
};
use serde_json::{Value, json};
use std::path::Path;
use std::time::Instant;

fn prompt(codec: &Tokenizer, n: usize) -> Vec<u32> {
    let mut ids = vec![BOS, INST];
    let mut end = codec
        .encode("\nAdd a checked integer sum helper to this Rust file. Return code and tests.");
    end.extend([END_INST, THINK, END_THINK]);
    for i in 0..n {
        if ids.len() + end.len() >= n {
            break;
        }
        codec.append(
            &format!("fn sum_{i}(a: i32, b: i32) -> i32 {{ a + b }}\n"),
            &mut ids,
        );
    }
    ids.truncate(n - end.len());
    ids.extend_from_slice(&end);
    assert_eq!(ids.len(), n);
    ids
}
fn replay(codec: &Tokenizer, i: usize, n: usize) -> Vec<u32> {
    let mut tokens = vec![];
    let lang = ["rust", "python", "js", "go", "c", "cpp", "ts", "java"][i];
    for j in 0..n {
        if tokens.len() >= n {
            break;
        }
        let code = match i {
            0 => format!(
                "fn checked_sum_{j}(x: i32, y: i32) -> Option<i32> {{\n    x.checked_add(y)\n}}\n"
            ),
            1 => format!("def checked_sum_{j}(x, y):\n    return x + y\n"),
            2 => format!("export const add{j} = (a, b) => a + b;\n"),
            3 => format!("func Sum{j}(x, y int) int {{ return x + y }}\n"),
            4 => format!("int sum_{j}(int a, int b) {{ return a + b; }}\n"),
            5 => format!("constexpr auto sum{j}(auto a, auto b) {{ return a + b; }}\n"),
            6 => format!("function add{j}(x: number, y: number): number {{ return x + y; }}\n"),
            _ => format!(
                "public static int sum{j}(int a, int b) {{ return Math.addExact(a, b); }}\n"
            ),
        };
        codec.append(
            &format!("\x60\x60\x60{lang}\n{code}\x60\x60\x60\n"),
            &mut tokens,
        );
    }
    tokens.truncate(n);
    tokens
}
fn traffic(t: Traffic) -> Value {
    json!({"routes":t.routed,"resident_fraction":t.resident as f64/t.routed.max(1) as f64,
        "promotions":t.promotions,"expert_transfers":t.pairs_copied})
}
fn rates(e: &mut Engine, prefix: &State, count: usize, steps: usize) -> Result<Value> {
    let mut lanes = (0..count)
        .map(|i| Ok((e.snapshot(prefix)?, replay(&e.tokenizer, i, steps))))
        .collect::<Result<Vec<_>>>()?;
    let mut correct = 0;
    let mut previous = vec![0; count];
    e.traffic = Traffic::default();
    let mut ms = Vec::new();
    let start = Instant::now();
    for step in 0..steps {
        let now = Instant::now();
        let mut batch = vec![];
        for (i, (state, ids)) in lanes.iter_mut().enumerate() {
            if step > 0 && previous[i] == ids[step] {
                correct += 1;
            }
            batch.push(Input {
                state,
                ids: &ids[step..step + 1],
                predict: true,
            });
        }
        let outputs = e.forward(&mut batch)?;
        for (out, id) in outputs.iter().zip(&mut previous) {
            *id = out
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
        }
        ms.push(now.elapsed().as_secs_f64() * 1000.);
    }
    let wall = start.elapsed().as_secs_f64();
    ms.sort_by(f64::total_cmp);
    Ok(json!({"clients":count,"steps":steps,"seconds":wall,
        "aggregate_tps":count as f64*steps as f64/wall,"per_client_tps":steps as f64/wall,
        "median_step_ms":ms[steps/2],"p95_step_ms":ms[(steps-1)*95/100],
        "next_token_matches":correct,"traffic":traffic(e.traffic)}))
}

pub fn bench(dir: &Path, c: Config, prefill: usize, steps: usize, clients: &[usize]) -> Result<()> {
    ensure!(
        (32..=c.context).contains(&prefill)
            && (2..=16384).contains(&steps)
            && prefill + steps <= c.context,
        "prompt length or step count out of range"
    );
    ensure!(
        !clients.is_empty() && clients.iter().all(|n| (1..=8.min(c.batch)).contains(n)),
        "clients must be between 1 and 8"
    );
    let start = Instant::now();
    let mut e = Engine::open(dir, c.clone())?;
    let load = start.elapsed().as_secs_f64();
    let ids = prompt(&e.tokenizer, prefill);
    let mut state = e.state()?;
    let start = Instant::now();
    let mut first = 0;
    for chunk in ids.chunks(c.batch) {
        let predict = state.len() + chunk.len() == ids.len();
        let logits = e.forward(&mut [Input {
            state: &mut state,
            ids: chunk,
            predict,
        }])?;
        if predict {
            first = logits[0]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
        }
    }
    let cold = start.elapsed().as_secs_f64();
    let pp = traffic(e.traffic);
    eprintln!(
        "prefill {prefill} tokens in {cold:.3}s, {:.1} tok/s",
        prefill as f64 / cold
    );
    let mut rates_by_clients = vec![];
    for &n in clients {
        let report = rates(&mut e, &state, n, steps)?;
        eprintln!(
            "{n} clients: {:.2} tok/s combined",
            report["aggregate_tps"].as_f64().unwrap()
        );
        rates_by_clients.push(report);
    }
    let report = json!({"version":env!("CARGO_PKG_VERSION"),"model":"nemochonk","quant":"MXFP4_MOE",
        "scope":"model only, synchronized logits and CPU argmax, forced continuation, warm expert cache shared across client counts",
        "load_s":load,"batch":c.batch,"resident_experts_per_layer":c.hot,"context":c.context,
        "prefill":{"tokens":prefill,"seconds":cold,"tokens_per_second":prefill as f64/cold,
            "first_prediction":first,"traffic":pp},"decode":rates_by_clients,"peak_fan_rpm":e.monitor.peak_rpm,"sensors":e.monitor.sensors(),"thermal_pause_s":e.monitor.paused.as_secs_f64()});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
