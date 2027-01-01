//! Single active inference session for qwen4exp. Share the HTTP framing, UTF-8
//! streaming and sampler with NemoChonk. Never share recurrent state between
//! unrelated conversations.
mod chat;
mod reply;
mod tools;

use crate::{
    Header, VERSION, decode::stop_strings, error, respond, sample::Sampler, worker::Packet,
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::Response,
    routing::{get, post},
};
use moeon_core::flash::{Checkpoint, Family, Tokenizer, qwen4};
use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone, Copy)]
pub struct Config {
    pub mtp: bool,
    pub cache: bool,
}
impl Config {
    fn open(
        self,
        cp: &Checkpoint,
        context: usize,
        projector: Option<&std::path::Path>,
    ) -> Result<qwen4::Session> {
        let Config { mtp, cache } = self;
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
        Ok(model)
    }
}

struct Shared {
    family: Family,
    context: usize,
    tokenizer: Arc<Tokenizer>,
    send: mpsc::Sender<Job>,
    serial: AtomicU64,
    busy: Arc<AtomicBool>,
    backend: Config,
    vision: bool,
}

struct Job {
    tools: tools::Tools,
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
        let chat::Chat {
            ids,
            thinking: think,
            tools,
            images,
        } = chat::render(b, &s.tokenizer, s.vision)?;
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
    let mtp = s.backend.mtp;
    let mut status = json!({"status":"ok","engine":"moeon","version":VERSION,"model":s.family.name(),
        "backend":"hip","vision":s.vision,"mtp":mtp,"context":s.context,"slots":1,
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
    backend: Config,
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
            let mut model = match backend.open(&cp, context, projector.as_deref()) {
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
                let result = job.fast(
                    &mut model,
                    &cp.tokenizer,
                    if backend.mtp { 5 } else { 0 },
                    &stopping,
                );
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
