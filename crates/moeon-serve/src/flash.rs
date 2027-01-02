//! Single active inference session for qwen4exp. Share the HTTP framing, UTF-8
//! streaming and sampler with NemoChonk. Never share recurrent state between
//! unrelated conversations.
mod chat;
mod reply;
mod tools;

use crate::{
    Header, VERSION,
    decode::{split_output, stop_strings},
    error, respond,
    sample::Sampler,
    worker::{Packet, send_delta},
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::Response,
    routing::{get, post},
};
use moeon_core::flash::{
    Checkpoint, END, END_THINK, EOS, Family, Session, Tokenizer, Turn, chat_controls, qwen4,
};
use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone, Copy)]
pub enum Backend {
    Reference {
        gpu: bool,
        hot: usize,
        pin: usize,
        cache_mib: usize,
    },
    Qwen4 {
        mtp: bool,
        cache: bool,
    },
}

enum Runner<'a> {
    Reference(Box<Session<'a>>),
    Qwen4(Box<qwen4::Session>, usize),
}
impl<'a> Runner<'a> {
    fn new(
        cp: &'a Checkpoint,
        backend: Backend,
        context: usize,
        projector: Option<&std::path::Path>,
    ) -> Result<Self> {
        match backend {
            Backend::Reference {
                gpu,
                hot,
                pin,
                cache_mib,
            } => {
                let mut model = cp.session_with_pinned(gpu, hot, pin)?;
                if cache_mib > 0 && !model.enable_prompt_cache(cache_mib) {
                    eprintln!(
                        "Prompt cache unavailable within {cache_mib} MiB, evaluating each prompt in full"
                    );
                }
                Ok(Self::Reference(Box::new(model)))
            }
            Backend::Qwen4 { mtp, cache } => {
                let mut model = qwen4::Session::open(cp, context, mtp)?;
                if cache {
                    model.enable_prefix_cache()?;
                }
                if let Some(path) = projector {
                    model.attach_vision(path)?;
                    eprintln!("Qwen4 vision · {}", path.display());
                }
                eprintln!(
                    "Qwen4 · {} of 10240 experts resident · MTP {}",
                    model.resident(),
                    if mtp { "on" } else { "off" }
                );
                Ok(Self::Qwen4(Box::new(model), if mtp { 5 } else { 0 }))
            }
        }
    }
}

struct Shared {
    family: Family,
    context: usize,
    tokenizer: Arc<Tokenizer>,
    send: mpsc::Sender<Job>,
    serial: AtomicU64,
    busy: Arc<AtomicBool>,
    backend: Backend,
    vision: bool,
}

struct Job {
    tools: Option<tools::Tools>,
    images: Vec<qwen4::Image>,
    serial: u64,
    ids: Vec<u32>,
    limit: usize,
    think: bool,
    sampler: Sampler,
    stops: Vec<String>,
    stream: bool,
    sink: mpsc::Sender<Packet>,
}

fn messages(b: &Value) -> Result<Vec<Turn<'_>>> {
    let list = b["messages"].as_array().context("expected messages")?;
    ensure!(!list.is_empty(), "empty messages");
    list.iter()
        .map(|m| {
            ensure!(
                m["tool_calls"].is_null() || m["tool_calls"].as_array().is_some_and(Vec::is_empty),
                "tool calls are unsupported"
            );
            let role = m["role"].as_str().context("missing message role")?;
            let mut turn = match &m["content"] {
                Value::String(s) => Turn::new(role, s.as_str()),
                Value::Array(parts) => {
                    let mut out = String::new();
                    for part in parts {
                        ensure!(
                            part["type"] == "text",
                            "this model supports text input only"
                        );
                        out.push_str(part["text"].as_str().context("missing text")?);
                    }
                    Turn::new(role, out)
                }
                _ => anyhow::bail!("expected text content"),
            };
            if role == "assistant" && !m["reasoning_content"].is_null() {
                turn.reasoning = m["reasoning_content"]
                    .as_str()
                    .context("expected text reasoning_content")?;
            }
            Ok(turn)
        })
        .collect()
}

impl Job {
    fn parse(b: &Value, s: &Shared, serial: u64, sink: mpsc::Sender<Packet>) -> Result<Self> {
        ensure!(
            b["model"].is_null()
                || b["model"].as_str().and_then(Family::from_name) == Some(s.family),
            "unknown model"
        );
        ensure!(b["n"].is_null() || b["n"] == 1, "only n=1 is supported");
        ensure!(
            b["response_format"].is_null() || b["response_format"]["type"] == "text",
            "only text responses are supported"
        );
        let (ids, think, tools, images) = match s.backend {
            Backend::Qwen4 { .. } => {
                let rendered = chat::render(b, &s.tokenizer, s.vision)?;
                (
                    rendered.ids,
                    rendered.thinking,
                    Some(rendered.tools),
                    rendered.images,
                )
            }
            Backend::Reference { .. } => {
                ensure!(
                    b["tools"].is_null() || b["tools"].as_array().is_some_and(Vec::is_empty),
                    "this model supports text chat only, disable tools"
                );
                let turns = messages(b)?;
                let think = &b["chat_template_kwargs"]["enable_thinking"];
                let think = if think.is_null() {
                    &b["enable_thinking"]
                } else {
                    think
                };
                let think = if think.is_null() {
                    match b["reasoning_effort"].as_str() {
                        Some("medium") => true,
                        Some("none" | "off") | None => false,
                        _ => anyhow::bail!("expected medium or none for reasoning_effort"),
                    }
                } else {
                    think.as_bool().context("enable_thinking must be boolean")?
                };
                let preserve = &b["chat_template_kwargs"]["preserve_thinking"];
                let preserve = preserve.is_null()
                    || preserve
                        .as_bool()
                        .context("preserve_thinking must be boolean")?;
                let ids = s.tokenizer.chat(&turns, think, preserve)?;
                (ids, think, None, vec![])
            }
        };
        ensure!(
            ids.len() < s.context,
            "{} prompt tokens exceed the context window of {}",
            ids.len(),
            s.context
        );
        let limit = match b
            .get("max_completion_tokens")
            .filter(|v| !v.is_null())
            .or_else(|| b.get("max_tokens"))
        {
            Some(val) if !val.is_null() => {
                val.as_u64()
                    .context("max_tokens must be a positive integer")? as usize
            }
            _ => 8192,
        };
        ensure!(limit > 0, "max_tokens must be positive");
        Ok(Self {
            images,
            tools,
            serial,
            limit: limit.min(s.context - ids.len()),
            ids,
            think,
            sampler: Sampler::parse(b)?,
            stops: stop_strings(&b["stop"])?,
            stream: b["stream"] == true,
            sink,
        })
    }

    fn generate(
        &mut self,
        model: &mut Session<'_>,
        tok: &Tokenizer,
        stopping: &AtomicBool,
    ) -> Result<()> {
        let cancelled = || self.sink.is_closed() || stopping.load(Ordering::Acquire);
        if cancelled() {
            return Ok(());
        }
        let start = Instant::now();
        let Some((mut logits, cached)) = model.prefill_chat(&self.ids, cancelled)? else {
            return Ok(());
        };
        let prefill = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut why = String::new();
        let mut text = String::new();
        let mut pending = Vec::new();
        let mut thinking = self.think;
        let mut finish = "length";
        let mut generated = 0;
        for i in 0..self.limit {
            if cancelled() {
                return Ok(());
            }
            let controls = chat_controls(thinking);
            let id = self.sampler.pick_in(&logits, 0..EOS as usize, controls);
            generated += 1;
            let done = matches!(id, END | EOS);
            let boundary = id == END_THINK;
            if !done && !boundary {
                pending.extend_from_slice(tok.bytes(id));
            }
            let (piece, matched) = split_output(
                &mut pending,
                &self.stops,
                done || boundary || generated == self.limit,
            );
            if !piece.is_empty() {
                let (target, key) = if thinking {
                    (&mut why, "reasoning_content")
                } else {
                    (&mut text, "content")
                };
                target.push_str(&piece);
                if self.stream
                    && let Err(e) = send_delta(&self.sink, json!({(key):piece}))
                {
                    let _ = self.sink.try_send(Packet::Error(e.to_string()));
                    return Ok(());
                }
            }
            if done || matched {
                finish = "stop";
                break;
            }
            if boundary {
                thinking = false;
            }
            if i + 1 < self.limit {
                logits = model.step(id, true)?;
            }
        }
        let mut message = json!({"role":"assistant","content":text});
        if self.think {
            message["reasoning_content"] = json!(why);
        }
        let _ = self.sink.try_send(Packet::Done {
            message,
            finish,
            usage: json!({
                "prompt_tokens":self.ids.len(),
                "prompt_tokens_details":{"cached_tokens":cached},
                "completion_tokens":generated,
                "total_tokens":self.ids.len()+generated
            }),
            timings: json!({
                "prompt_n":self.ids.len()-cached,"cache_n":cached,"predicted_n":generated,
                "prompt_ms":prefill*1e3,
                "predicted_ms":start.elapsed().as_secs_f64()*1e3
            }),
        });
        Ok(())
    }
}

async fn chat(State(state): State<Arc<Shared>>, Json(body): Json<Value>) -> Response {
    let Ok(permit) = state.send.try_reserve() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "text queue is full");
    };
    let stream = body["stream"] == true;
    let include_usage = body["stream_options"]["include_usage"] == true;
    let serial = state.serial.fetch_add(1, Ordering::Relaxed);
    let header = Header::new(state.family.name(), serial);
    let (tx, rx) = mpsc::channel(256);
    let s = state.clone();
    match tokio::task::spawn_blocking(move || Job::parse(&body, &s, serial, tx)).await {
        Ok(Ok(job)) => permit.send(job),
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "tokenizer unavailable"),
    }
    respond(header, rx, stream, include_usage).await
}

async fn health(State(s): State<Arc<Shared>>) -> Json<Value> {
    let (backend, mtp) = match s.backend {
        Backend::Qwen4 { mtp, .. } => ("hip", mtp),
        Backend::Reference { gpu, .. } => (if gpu { "hip+cpu" } else { "cpu" }, false),
    };
    let mut status = json!({"status":"ok","engine":"moeon","version":VERSION,"model":s.family.name(),
        "backend":backend,"vision":s.vision,"mtp":mtp,"context":s.context,"slots":1,
        "busy":s.busy.load(Ordering::Acquire),"queued":s.send.max_capacity()-s.send.capacity()});
    if cfg!(windows) {
        status["thermal_monitoring"] = json!(false);
    }
    Json(status)
}
async fn models(State(s): State<Arc<Shared>>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":s.family.name(),"object":"model","created":0,"owned_by":"moeon"}]}),
    )
}

pub async fn serve(
    path: PathBuf,
    family: Family,
    addr: SocketAddr,
    context: usize,
    backend: Backend,
    projector: Option<PathBuf>,
) -> Result<()> {
    let vision = projector.is_some();
    let cp = Checkpoint::open(&path, family)?;
    ensure!(
        (1..=cp.max_context()).contains(&context),
        "invalid context for {}",
        family.name()
    );
    let tokenizer = cp.tokenizer.clone();
    let (send, mut rx) = mpsc::channel::<Job>(4);
    let (ready, loaded) = oneshot::channel();
    let (end, ended) = oneshot::channel();
    let busy = Arc::new(AtomicBool::new(false));
    let active = busy.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let stopping = stop.clone();
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let worker = std::thread::Builder::new()
        .name("moeon-text".into())
        .spawn(move || -> Result<()> {
            let mut model = match Runner::new(&cp, backend, context, projector.as_deref()) {
                Ok(m) => m,
                Err(e) => {
                    let _ = ready.send(Err(e));
                    return Ok(());
                }
            };
            let _ = ready.send(Ok(()));
            while let Some(mut job) = rx.blocking_recv() {
                if stopping.load(Ordering::Acquire) {
                    break;
                }
                active.store(true, Ordering::Release);
                let result = match &mut model {
                    Runner::Reference(m) => job.generate(m, &cp.tokenizer, &stopping),
                    Runner::Qwen4(m, draft) => job.fast(m, &cp.tokenizer, *draft, &stopping),
                };
                active.store(false, Ordering::Release);
                if let Err(e) = result {
                    let _ = job.sink.try_send(Packet::Error(e.to_string()));
                    return Err(e);
                }
            }
            let _ = end.send(());
            Ok(())
        })?;
    loaded
        .await
        .context("text worker stopped during startup")??;
    let state = Arc::new(Shared {
        family,
        context,
        tokenizer,
        send,
        serial: AtomicU64::new(1),
        busy,
        backend,
        vision,
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/stats", get(health))
        .route("/status", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(if vision {
            16 << 20
        } else {
            2 << 20
        }))
        .with_state(state);
    eprintln!(
        "moeon {VERSION} · {} · one session · http://{}/v1",
        family.name(),
        listener.local_addr()?
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! { _=tokio::signal::ctrl_c()=>(), _=ended=>() }
            stop.store(true, Ordering::Release);
        })
        .await?;
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("text worker panicked"))?
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn text_parts_and_assistant_history() {
        let b = json!({"messages":[
            {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
            {"role":"assistant","content":"42","reasoning_content":"xyz","tool_calls":[]},
            {"role":"user","content":"more"}
        ]});
        let turns = messages(&b).unwrap();
        assert_eq!(turns[0].content, "ab");
        assert_eq!(turns[1].reasoning, "xyz");
        assert_eq!(turns[2].content, "more");
        for bad in [
            json!({"role":"user","content":[{"type":"image_url"}]}),
            json!({"role":"assistant","content":"","tool_calls":[{}]}),
            json!({"role":"assistant","content":"","reasoning_content":3}),
            json!({"role":"user","content":null}),
            json!({"content":"no role"}),
        ] {
            assert!(messages(&json!({"messages":[bad]})).is_err());
        }
    }
}
