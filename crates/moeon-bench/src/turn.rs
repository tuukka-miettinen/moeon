//! Model-level measurements. Replay a fixed continuation to keep expert
//! assignments and token counts comparable as the number of agents changes.
use anyhow::{Result, ensure};
use moeon_core::{
    engine::{Config, Engine, Input},
    residency::Traffic,
    state::{PAGE, STATE_BYTES, State},
    thermal::process_cpu_seconds,
    token::{BOS, END_INST, END_THINK, INST, THINK, Tokenizer},
};
use serde_json::{Value, json};
use std::path::Path;
use std::time::{Duration, Instant};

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
        "promotions":t.promotions,"expert_transfers":t.transfers(),
        "compact_copies":t.compact_copies,
        "up_only_copied":t.up_only_copied,"down_only_copied":t.down_only_copied,
        "expert_bytes":t.expert_bytes(),"cpu_jobs":t.cpu_jobs})
}

struct Phase {
    start: Instant,
    cpu: Option<f64>,
    paused: Duration,
}

impl Phase {
    fn start(e: &Engine) -> Self {
        Self {
            cpu: process_cpu_seconds(),
            paused: e.monitor.paused,
            start: Instant::now(),
        }
    }

    fn finish(self, e: &Engine) -> (f64, Value) {
        let wall = self.start.elapsed().as_secs_f64();
        let cpu = self.cpu.zip(process_cpu_seconds()).map(|(a, b)| b - a);
        let paused = (e.monitor.paused - self.paused).as_secs_f64();
        let (permanent, workspace) = e.expert_slots();
        let link = e
            .device_info()
            .pcie_link()
            .map(|(speed, width)| json!({"speed":speed, "width":width}));
        (
            wall,
            json!({
                "pcie":link, "process_cpu_s":cpu, "thermal_pause_s":paused,
                "vram_experts":permanent, "workspace_experts":workspace
            }),
        )
    }
}

// Each snapshot copies recurrent state. Only complete prefix pages stay
// shared during decode. A partial page becomes private on the first write.
const QUANTUM: usize = 2 << 20;
const STATE_ALLOCATION: usize = STATE_BYTES.next_multiple_of(QUANTUM);
// Like server admission, leave room for the driver. hipMemGetInfo can
// report enough free bytes even when another page allocation would fail.
const HEADROOM: usize = 160 << 20;

fn snapshot_budget(prefix: usize, steps: usize, lanes: usize, page_bytes: usize) -> usize {
    let private = (prefix % PAGE + steps).div_ceil(PAGE);
    lanes * (STATE_ALLOCATION + private * page_bytes.next_multiple_of(QUANTUM))
}

fn rates(e: &mut Engine, prefix: &State, count: usize, steps: usize) -> Result<Value> {
    let mut lanes = (0..count)
        .map(|i| Ok((e.snapshot(prefix)?, replay(&e.tokenizer, i, steps))))
        .collect::<Result<Vec<_>>>()?;
    let mut correct = 0;
    let mut previous = vec![0; count];
    e.traffic = Traffic::default();
    let mut ms = Vec::new();
    let phase = Phase::start(e);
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
    let (wall, usage) = phase.finish(e);
    ms.sort_by(f64::total_cmp);
    Ok(json!({"clients":count,"steps":steps,"seconds":wall,
        "aggregate_tps":count as f64*steps as f64/wall,"per_client_tps":steps as f64/wall,
        "median_step_ms":ms[steps/2],"p95_step_ms":ms[(steps-1)*95/100],
        "next_token_matches":correct,"traffic":traffic(e.traffic),"usage":usage}))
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
    ensure!(
        e.reserve(HEADROOM + STATE_ALLOCATION)?,
        "insufficient VRAM for prompt state"
    );
    let mut state = e.state()?;
    let phase = Phase::start(&e);
    let mut first = 0;
    for chunk in ids.chunks(c.batch) {
        let predict = state.len() + chunk.len() == ids.len();
        let pages = (state.len() + chunk.len()).div_ceil(PAGE) - state.len().div_ceil(PAGE);
        if pages > 0 {
            // A one-page allocation has the largest alignment overhead.
            ensure!(
                e.reserve(HEADROOM + pages * state.page_bytes().next_multiple_of(QUANTUM))?,
                "insufficient VRAM for prompt pages"
            );
        }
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
    let (cold, usage) = phase.finish(&e);
    let pp = traffic(e.traffic);
    eprintln!(
        "prefill {prefill} tokens in {cold:.3}s, {:.1} tok/s",
        prefill as f64 / cold
    );
    // Keep the permanent slot count the same across all client counts.
    let largest = *clients.iter().max().unwrap();
    let required = snapshot_budget(prefill, steps, largest, state.page_bytes());
    ensure!(
        e.reserve(HEADROOM + required)?,
        "insufficient VRAM for {largest} continuations"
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
    let (workers, bulk) = e.cpu_workers();
    let (rows, long_rows) = e.cpu_prefill_limits();
    let report = json!({"version":env!("CARGO_PKG_VERSION"),"model":"nemochonk","quant":"MXFP4_MOE",
        "precision_profile":e.precision_profile(),
        "kv_spill_gib":c.kv_spill,"kv_window":c.kv_window,"kv_spill_written_bytes":e.kv_spill_bytes().1,
        "scope":"model only, synchronized logits and CPU argmax, forced continuation, warm expert cache shared across client counts",
        "gpu":e.device_info().name,"load_s":load,"batch":c.batch,"resident_experts_per_layer":c.hot,"context":c.context,
        "cpu_workers": workers,"bulk_cpu_workers":bulk,"cpu_sensor":e.monitor.cpu,
        "thermal_monitoring":e.monitor.monitored(),
        "cpu_pacing":e.monitor.cpu_pacing(),"gpu_pacing":e.monitor.gpu_pacing(),
        "thermal_pause_by_trigger_s":e.monitor.pause_seconds,
        "prefill_cpu_rows":rows,"long_prefill_cpu_rows":long_rows,
        "busy_cache":e.busy_cache_enabled(),
        "prefill":{"tokens":prefill,"seconds":cold,"tokens_per_second":prefill as f64/cold,
            "first_prediction":first,"traffic":pp,"usage":usage},"decode":rates_by_clients,"peak_fan_rpm":e.monitor.monitored().then_some(e.monitor.peak_rpm),"sensors":e.monitor.sensors(),"thermal_pause_s":e.monitor.paused.as_secs_f64()});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_pages_include_the_first_partial_page() {
        for (prefix, steps, pages) in [
            (4096, 1, 1),
            (4096, PAGE, 1),
            (4096, PAGE + 1, 2),
            (4095, 1, 1),
            (4095, 2, 2),
            (16360, 64, 2),
        ] {
            for (bytes, page) in [(2, 4 << 20), (4, 6 << 20)] {
                let payload = PAGE * 640 * bytes * 9;
                assert_eq!(
                    snapshot_budget(prefix, steps, 8, payload),
                    8 * (STATE_ALLOCATION + pages * page)
                );
            }
        }
    }

    #[test]
    fn host_jobs_and_transfers_are_counted_separately() {
        let report = traffic(Traffic {
            routed: 12,
            resident: 7,
            cpu_jobs: 3,
            pairs_copied: 1,
            up_only_copied: 1,
            compact_copies: 2,
            down_only_copied: 0,
            promotions: 1,
        });
        assert_eq!(report["cpu_jobs"], 3);
        assert_eq!(report["expert_transfers"], 2);
        assert_eq!(report["up_only_copied"], 1);
        assert_eq!(report["compact_copies"], 2);
        assert_eq!(report["expert_bytes"], 3_342_336 + 1_671_168 - 2 * 65_536);
    }
}
