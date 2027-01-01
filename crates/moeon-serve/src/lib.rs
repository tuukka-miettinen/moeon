//! OpenAI Chat Completions for local coding agents. The server never
//! executes a tool. It returns validated function call objects to the client.
mod decode;
pub mod flash;
mod image;
pub mod prompt;
mod sample;
mod worker;

use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use moeon_cache::ToolCache;
use moeon_core::{
    engine::{Config, Engine},
    state::{MAX_CONTEXT, PAGE, PAGE_BYTES_WITH_DRAFT, STATE_BYTES},
    thermal::{Monitor, process_cpu_seconds},
    token::Tokenizer,
};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{Semaphore, mpsc, oneshot};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use worker::{Job, Packet, Status, Worker};
const VERSION: &str = env!("CARGO_PKG_VERSION");
// Bound retention, not startup allocation. A full-window checkpoint can
// own live pages in both VRAM and spill RAM, plus compact device keys.
const WINDOW_BYTES: usize = MAX_CONTEXT / PAGE * PAGE_BYTES_WITH_DRAFT;
const MAX_CACHE_MIB: usize =
    (WINDOW_BYTES + WINDOW_BYTES / 5 + STATE_BYTES).next_power_of_two() >> 20;
#[derive(Clone)]
struct Shared {
    checkpoint: &'static str,
    vibe: Option<Arc<str>>,
    queue: mpsc::Sender<Job>,
    tok: Arc<Tokenizer>,
    text: Arc<Mutex<ToolCache>>,
    album: Option<Arc<Mutex<image::Album>>>,
    status: Status,
    probe: Arc<Monitor>,
    precision_profile: &'static str,
    context: usize,
    slots: usize,
    hot: usize,
    capacity: Arc<Semaphore>,
    serial: Arc<AtomicU64>,
}
fn error(code: StatusCode, msg: &str) -> Response<Body> {
    (code,Json(json!({"error":{"message":msg,"type":if code.is_client_error(){"invalid_request_error"}else{"server_error"},"code":code.as_u16()}}))).into_response()
}
async fn models() -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":"nemochonk","object":"model","created":0,"owned_by":"moeon"}]}),
    )
}
fn refresh(old: &mut Value, now: &Value) {
    let prev = old["peak_c"].as_f64().unwrap_or_default();
    *old = now.clone();
    if let Some(peak) = now["peak_c"].as_f64() {
        old["peak_c"] = json!(prev.max(peak));
    }
}

// Read the same sysfs files even when the inference worker is asleep.
// Keep the peaks observed by the worker during and between requests.
fn refresh_sensors(status: &mut Value, mut probe: Monitor) {
    status["thermal_monitoring"] = json!(probe.monitored());
    if !probe.monitored() {
        status["sensors"] = json!([]);
        for field in [
            "fan_rpm",
            "peak_fan_rpm",
            "gpu_pacing",
            "cpu_pacing",
            "cpu_sensor",
        ] {
            status[field] = Value::Null;
        }
        return;
    }
    if let Err(e) = probe.read() {
        status["sensor_error"] = json!(e.to_string());
        return;
    }
    let fresh = json!(probe.sensors());
    if let Some(sensors) = status["sensors"].as_array_mut() {
        for (old, new) in sensors.iter_mut().zip(fresh.as_array().unwrap()) {
            refresh(old, new);
        }
    } else {
        status["sensors"] = fresh;
    }
    refresh(&mut status["cpu_sensor"], &json!(probe.cpu));
    let rpm = status["peak_fan_rpm"].as_u64().unwrap_or(0);
    status["fan_rpm"] = json!(probe.rpm);
    status["peak_fan_rpm"] = json!(rpm.max(probe.peak_rpm as u64));
}

async fn stats(State(a): State<Shared>) -> Json<Value> {
    let mut status = a.status.lock().unwrap().clone();
    refresh_sensors(&mut status, (*a.probe).clone());
    if let Some(fields) = status.as_object_mut() {
        fields.insert("process_cpu_s".into(), json!(process_cpu_seconds()));
        let queued = fields
            .get("queued")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        fields.insert(
            "queued".into(),
            json!(queued + (a.queue.max_capacity() - a.queue.capacity()) as u64),
        );
        fields.insert(
            "busy".into(),
            json!(
                ["active", "queued"].iter().any(|key| fields
                    .get(*key)
                    .and_then(Value::as_u64)
                    .unwrap_or(0)
                    > 0)
            ),
        );
    }
    Json(status)
}
async fn health(State(a): State<Shared>) -> Response {
    if a.queue.is_closed() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model worker stopped");
    }
    let capacity = a.status.lock().unwrap()["vram_experts"]
        .as_u64()
        .unwrap_or((a.hot * 28) as u64);
    Json(json!({"status":"ok","engine":"moeon","version":VERSION,
        "precision_profile":a.precision_profile,"vision":a.album.is_some(),"thermal_monitoring":a.probe.monitored(),
        "model":"nemochonk","checkpoint":a.checkpoint,"vibe":a.vibe.is_some(),"max_ctx":a.context,"slots":a.slots,
        "vram_experts":capacity,"configured_experts":a.hot*28,"total_experts":512*28}))
    .into_response()
}
#[derive(Clone)]
struct Header {
    uid: String,
    created: u64,
    model: &'static str,
}
impl Header {
    fn new(model: &'static str, id: u64) -> Self {
        Self {
            uid: format!("chatcmpl-moeon-{id:x}"),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            model,
        }
    }
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id":self.uid,"object":"chat.completion.chunk","created":self.created,"model":self.model,
            "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
    }
    fn complete(&self, message: Value, finish: &str, usage: Value, timings: Value) -> Value {
        json!({"id":self.uid,"object":"chat.completion","created":self.created,"model":self.model,
           "choices":[{"index":0,"message":message,"finish_reason":finish}],"usage":usage,"timings":timings})
    }
}
async fn chat(State(a): State<Shared>, Json(body): Json<Value>) -> Response {
    let Ok(permit) = a.capacity.clone().try_acquire_owned() else {
        return error(StatusCode::TOO_MANY_REQUESTS, "request queue is full");
    };
    let (tx, rx) = mpsc::channel(256);
    let id = a.serial.fetch_add(1, Ordering::Relaxed);
    let stream = body["stream"] == true;
    let include_usage = body["stream_options"]["include_usage"] == true;
    let header = Header::new("nemochonk", id);
    let c = a.clone();
    let job = tokio::task::spawn_blocking(move || Job::parse(&body, id, &c, tx, permit)).await;
    let request = match job {
        Ok(Ok(request)) => request,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "tokenizer unavailable"),
    };
    if a.queue.try_send(request).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "model unavailable");
    }
    respond(header, rx, stream, include_usage).await
}

async fn respond(
    header: Header,
    mut rx: mpsc::Receiver<Packet>,
    stream: bool,
    include_usage: bool,
) -> Response {
    if stream {
        let first = tokio_stream::once(header.chunk(json!({"role":"assistant"}), None));
        let updates = ReceiverStream::new(rx).map(move |p| match p {
            Packet::Delta(v) => header.chunk(v, None),
            Packet::Done {
                finish,
                usage,
                timings,
                ..
            } => {
                let mut event = header.chunk(json!({}), Some(finish));
                if include_usage {
                    event["usage"] = usage;
                }
                event["timings"] = timings;
                event
            }
            Packet::Error(msg) => {
                json!({"error":{"message":msg,"type":"server_error"},"choices":[]})
            }
        });
        let events = first
            .chain(updates)
            .map(|v| Ok::<_, Infallible>(Event::default().data(v.to_string())))
            .chain(tokio_stream::once(Ok(Event::default().data("[DONE]"))));
        let mut response = Sse::new(events)
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .text("moeon"),
            )
            .into_response();
        response
            .headers_mut()
            .insert("x-accel-buffering", "no".parse().unwrap());
        response
    } else {
        while let Some(p) = rx.recv().await {
            match p {
                Packet::Delta(_) => (),
                Packet::Done {
                    message,
                    finish,
                    usage,
                    timings,
                } => return Json(header.complete(message, finish, usage, timings)).into_response(),
                Packet::Error(msg) => return error(StatusCode::INTERNAL_SERVER_ERROR, &msg),
            }
        }
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "request ended without a result",
        )
    }
}

/// Serve one checkpoint for the lifetime of this process. The HIP context,
/// loaded weights, cache and scheduler share one dedicated worker thread.
pub async fn serve(
    dir: PathBuf,
    config: Config,
    bind: SocketAddr,
    slots: usize,
    cache_mib: usize,
    profile_out: Option<PathBuf>,
    vibe: Option<String>,
) -> Result<()> {
    ensure!(
        (1..=8).contains(&slots) && slots <= config.batch,
        "use 1..8 slots and at least one row per slot"
    );
    ensure!(
        cache_mib <= MAX_CACHE_MIB,
        "cache budget cannot exceed {MAX_CACHE_MIB} MiB"
    );
    let host_mib = std::env::var("MOEON_HOST_CACHE_MIB").map_or(Ok(0usize), |s| {
        s.parse().context("invalid MOEON_HOST_CACHE_MIB")
    })?;
    ensure!(
        host_mib <= 8192,
        "host prefix cache budget cannot exceed 8192 MiB"
    );
    if let Some(path) = &profile_out {
        ensure!(!path.try_exists()?, "--profile-out needs a new filename");
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            ensure!(parent.is_dir(), "missing profile output directory");
        }
    }
    let listener = tokio::net::TcpListener::bind(bind).await?;
    let addr = listener.local_addr()?;
    if !addr.ip().is_loopback() {
        eprintln!("Warning: no authentication. Only expose this endpoint on a trusted network.");
    }
    const CAPACITY: usize = 64;
    let (queue, rx) = mpsc::channel(CAPACITY);
    let status = Arc::new(Mutex::new(json!({"active":0,"queued":0})));
    let shared = status.clone();
    let (ready, loaded) = oneshot::channel();
    let context = config.context;
    let hot = config.hot;
    let (end, ended) = oneshot::channel();
    let worker =
        std::thread::Builder::new()
            .name("moeon-hip".into())
            .spawn(move || -> Result<()> {
                let engine = match Engine::open(&dir, config) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = ready.send(Err(e));
                        return Ok(());
                    }
                };
                let _ = ready.send(Ok((
                    engine.tokenizer.clone(),
                    engine.monitor.clone(),
                    engine.precision_profile(),
                    engine.image_format(),
                    engine.checkpoint,
                )));
                let result = Worker::new(engine, slots, cache_mib << 20, host_mib << 20, shared)
                    .run(rx, profile_out.as_deref());
                let _ = end.send(());
                result
            })?;
    let (tok, probe, precision_profile, format, checkpoint) = loaded
        .await
        .context("GPU worker stopped during startup")??;
    let serial = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    let state = Shared {
        checkpoint,
        vibe: vibe.map(Arc::from),
        queue,
        status,
        probe: Arc::new(probe),
        precision_profile,
        tok,
        text: Arc::new(Mutex::new(ToolCache::new(16 << 20))),
        album: format.map(|f| Arc::new(Mutex::new(image::Album::new(f)))),
        context,
        hot,
        slots,
        capacity: Arc::new(Semaphore::new(CAPACITY)),
        serial: Arc::new(AtomicU64::new(serial)),
    };
    if state.vibe.is_some() {
        eprintln!("Vibe coding instructions enabled for every conversation");
    }
    let app = Router::new()
        .route("/health", get(health))
        .route("/stats", get(stats))
        .route("/status", get(stats))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(16 << 20))
        .with_state(state);
    eprintln!(
        "moeon {VERSION} · {checkpoint} · {precision_profile} · {slots} slots · http://{addr}/v1"
    );
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            tokio::select! { _=tokio::signal::ctrl_c()=>(), _=ended=>() }
        })
        .await?;
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("GPU worker panicked"))??;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    #[test]
    fn no_sensor_readings_are_invented_on_windows() {
        let mut status = json!({"active": 3, "fan_rpm": 0, "peak_fan_rpm": 0});
        refresh_sensors(&mut status, Monitor::new("").unwrap());
        assert_eq!(status["active"], 3);
        assert_eq!(status["thermal_monitoring"], false);
        assert_eq!(status["sensors"], json!([]));
        assert!(status["gpu_pacing"].is_null());
        assert!(status["fan_rpm"].is_null());
        assert!(status["peak_fan_rpm"].is_null());
        assert!(status.get("sensor_error").is_none());
    }

    #[test]
    fn idle_refresh_keeps_the_recorded_peak() {
        let mut v = json!({"name":"junction","current_c":66.0,"peak_c":70.0});
        refresh(
            &mut v,
            &json!({"name":"junction","current_c":45.0,"peak_c":49.0}),
        );
        assert_eq!(v["current_c"], 45.0);
        assert_eq!(v["peak_c"], 70.0);
        refresh(
            &mut v,
            &json!({"name":"junction","current_c":71.0,"peak_c":71.0}),
        );
        assert_eq!(v["peak_c"], 71.0);
        let mut empty = Value::Null;
        refresh(&mut empty, &Value::Null);
        assert_eq!(empty, Value::Null);
    }
}
