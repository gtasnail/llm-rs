//! OpenAI-compatible HTTP/1.1 + SSE inference server (`/v1/models`, `/v1/chat/completions`,
//! `/v1/completions`, `/health`) with a separate read-only status/metrics API port.
use crate::gpu::{telemetry, Gpu};
use crate::llm::grammar::JsonConstraint;
use crate::llm::{scan_models, GenStats, Llm, LoadOpts, SampleParams, StopReason};
use crate::template::Fmt;
use crate::ui;
use crate::err::Result;
use crate::json;
use crate::json::{Map, Value};
use crate::{anyhow, bail};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub struct ServeOpts {
    pub host: String,
    pub port: u16,
    pub status_host: String,
    /// Dedicated read-only status/metrics port (0 disables the status listener).
    pub status_port: u16,
    /// Optional bearer token required on the status port (`Authorization: Bearer <token>`).
    pub status_token: Option<String>,
    pub model_id: String,
    pub fmt: Fmt,
    /// Optional directory of `.llmrq`/`.gguf` models for on-demand hot-swap by `model` name.
    pub models_dir: Option<PathBuf>,
    pub load_opts: LoadOpts,
    pub default_system: String,
    pub base_params: SampleParams,
    pub load_secs: f32,
    pub gpu_name: String,
}

#[derive(Clone)]
struct ActiveReq {
    endpoint: String,
    phase: String,
    prompt_tokens: usize,
    tokens_out: usize,
    started: Instant,
    t_decode: Option<Instant>,
}

#[derive(Clone)]
struct RecentReq {
    ts: u64,
    endpoint: String,
    stream: bool,
    prompt: usize,
    cached: usize,
    out: usize,
    prefill_ms: f32,
    decode_ms: f32,
    pp_tps: f32,
    tg_tps: f32,
    finish: String,
}

struct LiveStats {
    started: Instant,
    started_at: u64,
    addr: String,
    status_addr: Option<String>,
    model_id: String,
    model_name: String,
    arch: String,
    quant: String,
    ctx: usize,
    ctx_train: usize,
    vocab: usize,
    kv_type: String,
    fmt_key: String,
    gpu_name: String,
    vram_bytes: usize,
    host_layers: usize,
    n_params: u64,
    load_secs: f32,
    queued: usize,
    active: Option<ActiveReq>,
    total_reqs: u64,
    total_errors: u64,
    total_prompt: u64,
    total_cached: u64,
    total_out: u64,
    total_prefill_ms: f64,
    total_decode_ms: f64,
    last_pp_tps: f32,
    last_tg_tps: f32,
    recent: VecDeque<RecentReq>,
}

impl LiveStats {
    fn status_str(&self) -> &'static str {
        if self.active.is_some() {
            "busy"
        } else {
            "ready"
        }
    }

    fn avg_pp_tps(&self) -> f64 {
        let eval_toks = self.total_prompt.saturating_sub(self.total_cached);
        if self.total_prefill_ms > 0.0 && eval_toks > 0 {
            eval_toks as f64 / (self.total_prefill_ms / 1000.0)
        } else {
            0.0
        }
    }

    fn avg_tg_tps(&self) -> f64 {
        if self.total_decode_ms > 0.0 && self.total_out > 0 {
            self.total_out as f64 / (self.total_decode_ms / 1000.0)
        } else {
            0.0
        }
    }

    fn cache_hit_pct(&self) -> f64 {
        if self.total_prompt > 0 {
            (self.total_cached as f64 / self.total_prompt as f64) * 100.0
        } else {
            0.0
        }
    }

    fn active_json(&self) -> Value {
        match &self.active {
            Some(a) => {
                let live_tps = a
                    .t_decode
                    .map(|td| a.tokens_out as f32 / td.elapsed().as_secs_f32().max(1e-3))
                    .unwrap_or(0.0);
                json!({
                    "endpoint": a.endpoint,
                    "phase": a.phase,
                    "prompt_tokens": a.prompt_tokens,
                    "tokens_out": a.tokens_out,
                    "elapsed_s": a.started.elapsed().as_secs_f32(),
                    "live_tps": live_tps,
                })
            }
            None => Value::Null,
        }
    }

    fn model_json(&self) -> Value {
        json!({
            "id": self.model_id,
            "name": self.model_name,
            "arch": self.arch,
            "quant": self.quant,
            "params": self.n_params,
            "vocab": self.vocab,
            "ctx": self.ctx,
            "ctx_train": self.ctx_train,
            "kv_type": self.kv_type,
            "format": self.fmt_key,
            "vram_bytes": self.vram_bytes,
            "host_layers": self.host_layers,
            "load_secs": self.load_secs,
        })
    }

    fn gpu_json(&self) -> Value {
        let nv = telemetry();
        json!({
            "name": self.gpu_name,
            "model_vram_bytes": self.vram_bytes,
            "host_layers": self.host_layers,
            "nvml": nv.map(|t| {
                let free = t.total.saturating_sub(t.used);
                let pct = if t.total > 0 { (t.used as f64 / t.total as f64) * 100.0 } else { 0.0 };
                json!({
                    "used_bytes": t.used,
                    "free_bytes": free,
                    "total_bytes": t.total,
                    "used_pct": (pct * 10.0).round() / 10.0,
                    "util_pct": t.util,
                    "temp_c": t.temp_c,
                })
            }),
        })
    }

    fn requests_json(&self) -> Value {
        let recent_val: Vec<Value> = self
            .recent
            .iter()
            .map(|r| {
                json!({
                    "ts": r.ts,
                    "endpoint": r.endpoint,
                    "stream": r.stream,
                    "prompt": r.prompt,
                    "cached": r.cached,
                    "out": r.out,
                    "prefill_ms": r.prefill_ms,
                    "decode_ms": r.decode_ms,
                    "pp_tps": r.pp_tps,
                    "tg_tps": r.tg_tps,
                    "finish": r.finish,
                })
            })
            .collect();
        json!({
            "active": self.active_json(),
            "queue": {
                "active": usize::from(self.active.is_some()),
                "queued": self.queued,
            },
            "totals": {
                "requests": self.total_reqs,
                "errors": self.total_errors,
                "prompt_tokens": self.total_prompt,
                "cached_tokens": self.total_cached,
                "completion_tokens": self.total_out,
                "cache_hit_pct": (self.cache_hit_pct() * 10.0).round() / 10.0,
                "last_pp_tps": self.last_pp_tps,
                "last_tg_tps": self.last_tg_tps,
                "avg_pp_tps": (self.avg_pp_tps() * 10.0).round() / 10.0,
                "avg_tg_tps": (self.avg_tg_tps() * 10.0).round() / 10.0,
                "total_prefill_ms": self.total_prefill_ms.round(),
                "total_decode_ms": self.total_decode_ms.round(),
            },
            "recent": recent_val,
        })
    }

    fn health_json(&self) -> Value {
        json!({
            "status": self.status_str(),
            "uptime_s": self.started.elapsed().as_secs(),
            "model": self.model_id,
        })
    }

    fn index_json(&self) -> Value {
        json!({
            "service": "llm-rs",
            "version": env!("CARGO_PKG_VERSION"),
            "status": self.status_str(),
            "uptime_s": self.started.elapsed().as_secs(),
            "model": self.model_id,
            "api_addr": self.addr,
            "endpoints": [
                "/status",
                "/status.txt",
                "/health",
                "/gpu",
                "/model",
                "/requests",
                "/metrics",
            ],
        })
    }

    fn status_json(&self) -> Value {
        let reqs = self.requests_json();
        json!({
            "service": "llm-rs",
            "version": env!("CARGO_PKG_VERSION"),
            "status": self.status_str(),
            "uptime_s": self.started.elapsed().as_secs(),
            "started_at": self.started_at,
            "api_addr": self.addr,
            "status_addr": self.status_addr,
            "model": self.model_json(),
            "gpu": self.gpu_json(),
            "active": reqs["active"],
            "queue": reqs["queue"],
            "totals": reqs["totals"],
            "recent": reqs["recent"],
        })
    }

    fn status_text(&self) -> String {
        let nv = telemetry();
        let mut s = String::with_capacity(512);
        s.push_str(&format!(
            "service: llm-rs v{}\nstatus:  {}\nuptime:  {}s\napi:     http://{}/v1\n",
            env!("CARGO_PKG_VERSION"),
            self.status_str(),
            self.started.elapsed().as_secs(),
            self.addr,
        ));
        s.push_str(&format!(
            "model:   {} ({}, {}, {:.1}B params)\nconfig:  ctx {} · kv {} · format {}\n",
            self.model_id,
            self.arch,
            self.quant,
            self.n_params as f64 / 1e9,
            self.ctx,
            self.kv_type,
            self.fmt_key,
        ));
        if let Some(t) = nv {
            s.push_str(&format!(
                "gpu:     {} · vram {:.2}/{:.2} GB · util {}% · temp {}C\n",
                self.gpu_name,
                t.used as f64 / 1e9,
                t.total as f64 / 1e9,
                t.util,
                t.temp_c,
            ));
        } else {
            s.push_str(&format!(
                "gpu:     {} · model vram {:.2} GB (host layers {})\n",
                self.gpu_name,
                self.vram_bytes as f64 / 1e9,
                self.host_layers,
            ));
        }
        if let Some(a) = &self.active {
            let live_tps = a
                .t_decode
                .map(|td| a.tokens_out as f32 / td.elapsed().as_secs_f32().max(1e-3))
                .unwrap_or(0.0);
            s.push_str(&format!(
                "active:  {} {} (prompt {} · out {} · {:.1} t/s · {:.1}s)\n",
                a.endpoint,
                a.phase,
                a.prompt_tokens,
                a.tokens_out,
                live_tps,
                a.started.elapsed().as_secs_f32(),
            ));
        } else {
            s.push_str("active:  none\n");
        }
        s.push_str(&format!(
            "queue:   active={} queued={}\n",
            usize::from(self.active.is_some()),
            self.queued,
        ));
        s.push_str(&format!(
            "totals:  reqs={} errors={} prompt={} cached={} ({:.1}%) out={}\n",
            self.total_reqs,
            self.total_errors,
            self.total_prompt,
            self.total_cached,
            self.cache_hit_pct(),
            self.total_out,
        ));
        s.push_str(&format!(
            "speed:   last {:.0} pp / {:.1} tg t/s · avg {:.0} pp / {:.1} tg t/s\n",
            self.last_pp_tps,
            self.last_tg_tps,
            self.avg_pp_tps(),
            self.avg_tg_tps(),
        ));
        s
    }

    fn metrics_prometheus(&self) -> String {
        let nv = telemetry();
        let mut s = String::with_capacity(1024);
        s.push_str("# HELP llm_rs_up Server liveness indicator.\n# TYPE llm_rs_up gauge\nllm_rs_up 1\n");
        s.push_str("# HELP llm_rs_uptime_seconds Server uptime in seconds.\n# TYPE llm_rs_uptime_seconds gauge\n");
        s.push_str(&format!("llm_rs_uptime_seconds {}\n", self.started.elapsed().as_secs()));
        s.push_str("# HELP llm_rs_active_requests Requests currently executing on GPU.\n# TYPE llm_rs_active_requests gauge\n");
        s.push_str(&format!("llm_rs_active_requests {}\n", usize::from(self.active.is_some())));
        s.push_str("# HELP llm_rs_queued_requests Requests waiting for GPU execution.\n# TYPE llm_rs_queued_requests gauge\n");
        s.push_str(&format!("llm_rs_queued_requests {}\n", self.queued));
        s.push_str("# HELP llm_rs_requests_total Completed inference requests.\n# TYPE llm_rs_requests_total counter\n");
        s.push_str(&format!("llm_rs_requests_total {}\n", self.total_reqs));
        s.push_str("# HELP llm_rs_request_errors_total Failed inference requests.\n# TYPE llm_rs_request_errors_total counter\n");
        s.push_str(&format!("llm_rs_request_errors_total {}\n", self.total_errors));
        s.push_str("# HELP llm_rs_tokens_prompt_total Total prompt tokens processed.\n# TYPE llm_rs_tokens_prompt_total counter\n");
        s.push_str(&format!("llm_rs_tokens_prompt_total {}\n", self.total_prompt));
        s.push_str("# HELP llm_rs_tokens_cached_total Prompt tokens served from KV prefix cache.\n# TYPE llm_rs_tokens_cached_total counter\n");
        s.push_str(&format!("llm_rs_tokens_cached_total {}\n", self.total_cached));
        s.push_str("# HELP llm_rs_tokens_generated_total Total generated tokens.\n# TYPE llm_rs_tokens_generated_total counter\n");
        s.push_str(&format!("llm_rs_tokens_generated_total {}\n", self.total_out));
        s.push_str("# HELP llm_rs_prefill_tokens_per_second Last request prefill throughput.\n# TYPE llm_rs_prefill_tokens_per_second gauge\n");
        s.push_str(&format!("llm_rs_prefill_tokens_per_second {:.3}\n", self.last_pp_tps));
        s.push_str("# HELP llm_rs_decode_tokens_per_second Last request decode throughput.\n# TYPE llm_rs_decode_tokens_per_second gauge\n");
        s.push_str(&format!("llm_rs_decode_tokens_per_second {:.3}\n", self.last_tg_tps));
        s.push_str("# HELP llm_rs_model_vram_bytes VRAM allocated by the loaded model.\n# TYPE llm_rs_model_vram_bytes gauge\n");
        s.push_str(&format!("llm_rs_model_vram_bytes {}\n", self.vram_bytes));
        s.push_str("# HELP llm_rs_model_host_layers Layers offloaded to host RAM.\n# TYPE llm_rs_model_host_layers gauge\n");
        s.push_str(&format!("llm_rs_model_host_layers {}\n", self.host_layers));
        s.push_str("# HELP llm_rs_model_context_tokens Allocated context window.\n# TYPE llm_rs_model_context_tokens gauge\n");
        s.push_str(&format!("llm_rs_model_context_tokens {}\n", self.ctx));
        if let Some(t) = nv {
            s.push_str("# HELP llm_rs_gpu_vram_used_bytes Total GPU VRAM currently used.\n# TYPE llm_rs_gpu_vram_used_bytes gauge\n");
            s.push_str(&format!("llm_rs_gpu_vram_used_bytes {}\n", t.used));
            s.push_str("# HELP llm_rs_gpu_vram_total_bytes Total GPU VRAM capacity.\n# TYPE llm_rs_gpu_vram_total_bytes gauge\n");
            s.push_str(&format!("llm_rs_gpu_vram_total_bytes {}\n", t.total));
            s.push_str("# HELP llm_rs_gpu_utilization_percent GPU SM utilization percent.\n# TYPE llm_rs_gpu_utilization_percent gauge\n");
            s.push_str(&format!("llm_rs_gpu_utilization_percent {}\n", t.util));
            s.push_str("# HELP llm_rs_gpu_temperature_celsius GPU temperature in Celsius.\n# TYPE llm_rs_gpu_temperature_celsius gauge\n");
            s.push_str(&format!("llm_rs_gpu_temperature_celsius {}\n", t.temp_c));
        }
        s
    }

    fn record_done(&mut self, endpoint: &str, stream: bool, st: &GenStats, finish: &str) {
        self.active = None;
        self.total_reqs += 1;
        self.total_prompt += st.prompt_tokens as u64;
        self.total_cached += st.reused_tokens as u64;
        self.total_out += st.new_tokens as u64;
        self.total_prefill_ms += st.prefill_ms as f64;
        self.total_decode_ms += st.decode_ms as f64;
        if st.prefill_tps > 0.0 {
            self.last_pp_tps = st.prefill_tps;
        }
        if st.decode_tps > 0.0 {
            self.last_tg_tps = st.decode_tps;
        }
        self.recent.push_front(RecentReq {
            ts: unix_now(),
            endpoint: endpoint.to_string(),
            stream,
            prompt: st.prompt_tokens,
            cached: st.reused_tokens,
            out: st.new_tokens,
            prefill_ms: st.prefill_ms,
            decode_ms: st.decode_ms,
            pp_tps: st.prefill_tps,
            tg_tps: st.decode_tps,
            finish: finish.to_string(),
        });
        while self.recent.len() > 32 {
            self.recent.pop_back();
        }
    }
}

struct GpuJob {
    req: HttpReq,
    stream: TcpStream,
    seq: u64,
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_bearer_auth(headers: &HashMap<String, String>, expected: Option<&str>) -> bool {
    let Some(token) = expected else {
        return true;
    };
    let Some(auth) = headers.get("authorization") else {
        return false;
    };
    let Some(got) = auth.strip_prefix("Bearer ").or_else(|| auth.strip_prefix("bearer ")) else {
        return false;
    };
    ct_eq(got.trim().as_bytes(), token.as_bytes())
}

fn spawn_status_server(listener: TcpListener, stats: Arc<Mutex<LiveStats>>, token: Option<String>) {
    std::thread::spawn(move || {
        for incoming in listener.incoming() {
            let mut stream = match incoming {
                Ok(s) => s,
                Err(_) => continue,
            };
            let stats = Arc::clone(&stats);
            let token = token.clone();
            std::thread::spawn(move || {
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let req = match read_request(&mut stream) {
                    Ok(Some(r)) => r,
                    _ => return,
                };
                let head_only = req.method == "HEAD";
                if req.method != "GET" && !head_only {
                    let _ = send_status_response(
                        &mut stream,
                        405,
                        "Method Not Allowed",
                        "application/json",
                        br#"{"error":"method not allowed"}"#,
                        false,
                        None,
                    );
                    return;
                }
                if !check_bearer_auth(&req.headers, token.as_deref()) {
                    let _ = send_status_response(
                        &mut stream,
                        401,
                        "Unauthorized",
                        "application/json",
                        br#"{"error":"unauthorized"}"#,
                        head_only,
                        Some("WWW-Authenticate: Bearer realm=\"llm-rs-status\"\r\n"),
                    );
                    return;
                }
                let (ct, body) = {
                    let st = stats.lock().unwrap();
                    match req.path.as_str() {
                        "/" => ("application/json", json::to_vec(&st.index_json()).unwrap_or_default()),
                        "/status" | "/stats" => {
                            ("application/json", json::to_vec(&st.status_json()).unwrap_or_default())
                        }
                        "/status.txt" => ("text/plain; charset=utf-8", st.status_text().into_bytes()),
                        "/health" => ("application/json", json::to_vec(&st.health_json()).unwrap_or_default()),
                        "/gpu" => ("application/json", json::to_vec(&st.gpu_json()).unwrap_or_default()),
                        "/model" => ("application/json", json::to_vec(&st.model_json()).unwrap_or_default()),
                        "/requests" => {
                            ("application/json", json::to_vec(&st.requests_json()).unwrap_or_default())
                        }
                        "/metrics" => (
                            "text/plain; version=0.0.4; charset=utf-8",
                            st.metrics_prometheus().into_bytes(),
                        ),
                        _ => {
                            let _ = send_status_response(
                                &mut stream,
                                404,
                                "Not Found",
                                "application/json",
                                br#"{"error":"unknown status endpoint"}"#,
                                head_only,
                                None,
                            );
                            return;
                        }
                    }
                };
                let _ = send_status_response(&mut stream, 200, "OK", ct, &body, head_only, None);
            });
        }
    });
}

fn build_model_catalog(initial_id: &str, initial_path: &std::path::Path, models_dir: Option<&PathBuf>) -> Vec<(String, PathBuf)> {
    let mut cat: Vec<(String, PathBuf)> = vec![(initial_id.to_string(), initial_path.to_path_buf())];
    if let Some(dir) = models_dir {
        for entry in scan_models(dir) {
            if entry.error.is_some() {
                continue;
            }
            let id = entry
                .path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&entry.name)
                .to_string();
            if !cat.iter().any(|(k, _)| k.eq_ignore_ascii_case(&id)) {
                cat.push((id, entry.path));
            }
        }
    }
    cat
}

pub fn serve(g: &Gpu, llm: Llm, opts: &ServeOpts) -> Result<()> {
    let addr = format!("{}:{}", opts.host, opts.port);
    let listener = TcpListener::bind(&addr).map_err(|e| anyhow!("bind {addr}: {e}"))?;

    let (status_listener, status_addr) = if opts.status_port > 0 {
        let sa = format!("{}:{}", opts.status_host, opts.status_port);
        let sl = TcpListener::bind(&sa).map_err(|e| anyhow!("bind status api {sa}: {e}"))?;
        (Some(sl), Some(sa))
    } else {
        (None, None)
    };

    let info = llm.info().clone();
    let catalog = build_model_catalog(&opts.model_id, &info.path, opts.models_dir.as_ref());
    let mut active_opts = ServeOpts {
        host: opts.host.clone(),
        port: opts.port,
        status_host: opts.status_host.clone(),
        status_port: opts.status_port,
        status_token: opts.status_token.clone(),
        model_id: opts.model_id.clone(),
        fmt: opts.fmt,
        models_dir: opts.models_dir.clone(),
        load_opts: opts.load_opts.clone(),
        default_system: opts.default_system.clone(),
        base_params: opts.base_params.clone(),
        load_secs: opts.load_secs,
        gpu_name: opts.gpu_name.clone(),
    };
    let mut active_llm: Option<Llm> = Some(llm);

    ui::serve_summary(
        &info,
        opts.load_secs,
        &addr,
        status_addr.as_deref(),
        &opts.model_id,
        opts.fmt.key(),
        &opts.gpu_name,
    );
    ui::serve_ready(&addr);

    let stats = Arc::new(Mutex::new(LiveStats {
        started: Instant::now(),
        started_at: unix_now(),
        addr: addr.clone(),
        status_addr: status_addr.clone(),
        model_id: opts.model_id.clone(),
        model_name: info.name.clone(),
        arch: info.arch.clone(),
        quant: info.quant.clone(),
        ctx: info.ctx,
        ctx_train: info.ctx_train,
        vocab: info.vocab,
        kv_type: info.kv_type.clone(),
        fmt_key: opts.fmt.key().to_string(),
        gpu_name: opts.gpu_name.clone(),
        vram_bytes: info.vram_bytes,
        host_layers: info.host_layers,
        n_params: info.n_params,
        load_secs: opts.load_secs,
        queued: 0,
        active: None,
        total_reqs: 0,
        total_errors: 0,
        total_prompt: 0,
        total_cached: 0,
        total_out: 0,
        total_prefill_ms: 0.0,
        total_decode_ms: 0.0,
        last_pp_tps: 0.0,
        last_tg_tps: 0.0,
        recent: VecDeque::new(),
    }));

    if let Some(sl) = status_listener {
        spawn_status_server(sl, Arc::clone(&stats), opts.status_token.clone());
    }

    let (tx, rx) = mpsc::channel::<GpuJob>();
    let stats_http = Arc::clone(&stats);
    let catalog_http: Vec<String> = catalog.iter().map(|(id, _)| id.clone()).collect();

    // Main OpenAI & Anthropic HTTP acceptor (isolated from status/telemetry routes).
    std::thread::spawn(move || {
        let req_seq = Arc::new(AtomicU64::new(0));
        for incoming in listener.incoming() {
            let mut stream = match incoming {
                Ok(s) => s,
                Err(_) => continue,
            };
            let stats_http = Arc::clone(&stats_http);
            let catalog_http = catalog_http.clone();
            let tx = tx.clone();
            let req_seq = Arc::clone(&req_seq);
            std::thread::spawn(move || {
                let _ = stream.set_nodelay(true);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
                let req = match read_request(&mut stream) {
                    Ok(Some(r)) => r,
                    _ => return,
                };
                if req.method == "OPTIONS" {
                    let mut hdr = b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n".to_vec();
                    write_cors_headers(&mut hdr);
                    hdr.extend_from_slice(b"\r\n");
                    let _ = stream.write_all(&hdr);
                    let _ = stream.flush();
                    return;
                }
                match (req.method.as_str(), req.path.as_str()) {
                    ("GET", "/health") | ("GET", "/v1/health") => {
                        let _ = send_json(&mut stream, 200, "OK", &json!({ "status": "ok" }));
                    }
                    ("GET", "/v1/models") | ("GET", "/models") => {
                        let ctx_now = stats_http.lock().unwrap().ctx;
                        let created = unix_now();
                        let data: Vec<Value> = catalog_http
                            .iter()
                            .map(|id| {
                                json!({
                                    "id": id,
                                    "object": "model",
                                    "created": created,
                                    "owned_by": "llm-rs",
                                    "context_length": ctx_now,
                                    "max_model_len": ctx_now,
                                })
                            })
                            .collect();
                        let _ = send_json(&mut stream, 200, "OK", &json!({ "object": "list", "data": data }));
                    }
                    ("POST", "/v1/chat/completions")
                    | ("POST", "/chat/completions")
                    | ("POST", "/v1/completions")
                    | ("POST", "/completions")
                    | ("POST", "/v1/messages")
                    | ("POST", "/messages")
                    | ("POST", "/v1/messages/count_tokens")
                    | ("POST", "/messages/count_tokens")
                    | ("POST", "/v1/embeddings")
                    | ("POST", "/embeddings") => {
                        let seq = req_seq.fetch_add(1, Ordering::Relaxed) + 1;
                        stats_http.lock().unwrap().queued += 1;
                        if tx.send(GpuJob { req, stream, seq }).is_err() {
                            let mut st = stats_http.lock().unwrap();
                            st.queued = st.queued.saturating_sub(1);
                        }
                    }
                    _ => {
                        let _ = send_error(
                            &mut stream,
                            404,
                            "Not Found",
                            &format!("unknown endpoint {} {}", req.method, req.path),
                        );
                    }
                }
            });
        }
    });

    // Main thread owns CUDA context and runs inference requests sequentially (with optional hot-swap).
    for mut job in rx {
        {
            let mut st = stats.lock().unwrap();
            st.queued = st.queued.saturating_sub(1);
        }
        ui::clear_line();

        // Hot-swap model if `--models-dir` is enabled and request asks for another model in catalog.
        if catalog.len() > 1 {
            if let Ok(v) = json::from_slice(&job.req.body) {
                if let Some(req_model) = v.get("model").and_then(|m| m.as_str()) {
                    if !req_model.eq_ignore_ascii_case(&active_opts.model_id) {
                        if let Some((new_id, new_path)) = catalog.iter().find(|(id, _)| id.eq_ignore_ascii_case(req_model)) {
                            let t_sw = Instant::now();
                            if let Some(old) = active_llm.take() {
                                old.free(g);
                            }
                            let mut last_pct = -1i32;
                            match Llm::load(g, new_path, &active_opts.load_opts, &mut |f| {
                                let p = (f * 100.0) as i32;
                                if p != last_pct {
                                    last_pct = p;
                                    ui::progress("swapping", f, new_id);
                                }
                            }) {
                                Ok(new_llm) => {
                                    ui::progress_done();
                                    let ninfo = new_llm.info().clone();
                                    let load_s = t_sw.elapsed().as_secs_f32();
                                    active_opts.model_id = new_id.clone();
                                    active_opts.fmt = opts.fmt.resolve(ninfo.chat_template.as_deref());
                                    active_opts.load_secs = load_s;
                                    {
                                        let mut st = stats.lock().unwrap();
                                        st.model_id = new_id.clone();
                                        st.model_name = ninfo.name.clone();
                                        st.arch = ninfo.arch.clone();
                                        st.quant = ninfo.quant.clone();
                                        st.ctx = ninfo.ctx;
                                        st.ctx_train = ninfo.ctx_train;
                                        st.vocab = ninfo.vocab;
                                        st.kv_type = ninfo.kv_type.clone();
                                        st.fmt_key = active_opts.fmt.key().to_string();
                                        st.vram_bytes = ninfo.vram_bytes;
                                        st.host_layers = ninfo.host_layers;
                                        st.n_params = ninfo.n_params;
                                        st.load_secs = load_s;
                                    }
                                    active_llm = Some(new_llm);
                                }
                                Err(e) => {
                                    ui::progress_done();
                                    let _ = send_error(&mut job.stream, 500, "Internal Server Error", &format!("swap {new_id}: {e}"));
                                    stats.lock().unwrap().total_errors += 1;
                                    ui::serve_ready(&addr);
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        let Some(llm) = active_llm.as_mut() else {
            let _ = send_error(&mut job.stream, 503, "Service Unavailable", "no model loaded");
            ui::serve_ready(&addr);
            continue;
        };

        let res = match job.req.path.as_str() {
            "/v1/chat/completions" | "/chat/completions" => {
                handle_chat_completions(g, llm, &active_opts, &stats, &mut job.stream, &job.req.body, job.seq)
            }
            "/v1/completions" | "/completions" => {
                handle_completions(g, llm, &active_opts, &stats, &mut job.stream, &job.req.body, job.seq)
            }
            "/v1/messages" | "/messages" => {
                handle_anthropic_messages(g, llm, &active_opts, &stats, &mut job.stream, &job.req.body, job.seq)
            }
            "/v1/messages/count_tokens" | "/messages/count_tokens" => {
                handle_anthropic_count_tokens(llm, &active_opts, &mut job.stream, &job.req.body)
            }
            "/v1/embeddings" | "/embeddings" => {
                handle_embeddings(g, llm, &active_opts, &stats, &mut job.stream, &job.req.body)
            }
            _ => Ok(()),
        };
        if let Err(e) = res {
            let mut st = stats.lock().unwrap();
            st.active = None;
            st.total_errors += 1;
            eprintln!("  error: {e}");
        }
        ui::serve_ready(&addr);
    }
    Ok(())
}

struct HttpReq {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> Result<Option<HttpReq>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line)?;
    if n == 0 {
        return Ok(None);
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        bail!("malformed http request line");
    }
    let method = parts[0].to_uppercase();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut headers: HashMap<String, String> = HashMap::new();
    let mut header_bytes = req_line.len();
    loop {
        let mut line = String::new();
        let m = reader.read_line(&mut line)?;
        if m == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        header_bytes += m;
        if header_bytes > 64 * 1024 {
            bail!("http headers too large");
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    const MAX_BODY: usize = 32 * 1024 * 1024;
    let body = if headers.get("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line)? == 0 {
                break;
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(hex, 16).unwrap_or(0);
            if sz == 0 {
                let mut trail = String::new();
                let _ = reader.read_line(&mut trail);
                break;
            }
            if out.len() + sz > MAX_BODY {
                bail!("request body exceeds limit");
            }
            let start = out.len();
            out.resize(start + sz, 0);
            reader.read_exact(&mut out[start..])?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
        out
    } else if let Some(cl) = headers.get("content-length").and_then(|v| v.parse::<usize>().ok()) {
        if cl > MAX_BODY {
            bail!("request body exceeds limit");
        }
        let mut out = vec![0u8; cl];
        reader.read_exact(&mut out)?;
        out
    } else {
        Vec::new()
    };

    Ok(Some(HttpReq { method, path, headers, body }))
}

fn write_cors_headers(out: &mut Vec<u8>) {
    out.extend_from_slice(
        b"Access-Control-Allow-Origin: *\r\n\
          Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
          Access-Control-Allow-Headers: *\r\n\
          Connection: close\r\n",
    );
}

fn send_status_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    head_only: bool,
    extra_hdr: Option<&str>,
) -> Result<()> {
    let mut hdr = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         X-Content-Type-Options: nosniff\r\n",
        body.len()
    );
    if let Some(ex) = extra_hdr {
        hdr.push_str(ex);
    }
    hdr.push_str("Connection: close\r\n\r\n");
    stream.write_all(hdr.as_bytes())?;
    if !head_only {
        stream.write_all(body)?;
    }
    stream.flush()?;
    Ok(())
}

fn send_json(stream: &mut TcpStream, status: u16, reason: &str, val: &Value) -> Result<()> {
    let body = json::to_vec(val)?;
    let mut hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    )
    .into_bytes();
    write_cors_headers(&mut hdr);
    hdr.extend_from_slice(b"\r\n");
    stream.write_all(&hdr)?;
    stream.write_all(&body)?;
    stream.flush()?;
    Ok(())
}

fn send_error(stream: &mut TcpStream, status: u16, reason: &str, msg: &str) -> Result<()> {
    send_json(
        stream,
        status,
        reason,
        &json!({ "error": { "message": msg, "type": "invalid_request_error", "code": status } }),
    )
}

fn send_sse_headers(stream: &mut TcpStream) -> Result<()> {
    let mut hdr = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n".to_vec();
    write_cors_headers(&mut hdr);
    hdr.extend_from_slice(b"\r\n");
    stream.write_all(&hdr)?;
    stream.flush()?;
    Ok(())
}

fn send_sse_data(stream: &mut TcpStream, val: &Value) -> std::io::Result<()> {
    let s = json::to_string(val).unwrap_or_default();
    stream.write_all(b"data: ")?;
    stream.write_all(s.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn parse_sample_params(body: &Value, base: &SampleParams, max_ctx: usize) -> SampleParams {
    let mut sp = base.clone();
    // Tool calls copy ids, ports, paths and code exactly, and the anti-repetition penalties make
    // the model skip repeated tokens (process id 54288 came out as 5428, 127.0.0.1:5000 as
    // 127.0:5). With tools in the request they start off; a repetition_penalty in the request
    // still applies, and LLMRS_TOOL_PENALTIES=1 keeps the server's defaults.
    if body.get("tools").and_then(|v| v.as_array()).is_some_and(|a| !a.is_empty()) && !std::env::var("LLMRS_TOOL_PENALTIES").is_ok_and(|v| v == "1") {
        sp.rep_penalty = 1.0;
        sp.dry_multiplier = 0.0;
        sp.stutter = 0.0;
    }
    if let Some(t) = body.get("temperature").and_then(|v| v.as_f64()) {
        sp.temperature = t as f32;
    }
    if let Some(p) = body.get("top_p").and_then(|v| v.as_f64()) {
        sp.top_p = p as f32;
    }
    if let Some(k) = body.get("top_k").and_then(|v| v.as_u64()) {
        sp.top_k = k as usize;
    }
    if let Some(m) = body.get("min_p").and_then(|v| v.as_f64()) {
        sp.min_p = m as f32;
    }
    if let Some(r) = body.get("repetition_penalty").and_then(|v| v.as_f64()) {
        sp.rep_penalty = r as f32;
    }
    if let Some(p) = body.get("presence_penalty").and_then(|v| v.as_f64()) {
        sp.presence = p as f32;
    }
    if let Some(f) = body.get("frequency_penalty").and_then(|v| v.as_f64()) {
        sp.frequency = f as f32;
    }
    if let Some(s) = body.get("seed").and_then(|v| v.as_u64()) {
        sp.seed = s;
    }
    let max_t = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    sp.max_tokens = match max_t {
        Some(n) if n > 0 => n.min(max_ctx),
        _ => max_ctx,
    };
    if sp.temperature <= 0.0 {
        sp.rep_penalty = 1.0;
        sp.dry_multiplier = 0.0;
        sp.stutter = 0.0;
    }
    if let Some(stop) = body.get("stop") {
        if let Some(s) = stop.as_str() {
            if !s.is_empty() {
                sp.stop.push(s.to_string());
            }
        } else if let Some(arr) = stop.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        sp.stop.push(s.to_string());
                    }
                }
            }
        }
    }
    sp
}

fn content_to_text(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                } else if let Some(s) = item.as_str() {
                    out.push_str(s);
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

fn effective_fmt(base: Fmt, body: &Value) -> Fmt {
    let think_opt = body
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .or_else(|| body.get("enable_thinking").and_then(|v| v.as_bool()))
        .or_else(|| {
            body.get("reasoning_effort")
                .and_then(|v| v.as_str())
                .map(|s| !matches!(s.to_ascii_lowercase().as_str(), "none" | "off" | "disabled"))
        });
    match (base, think_opt) {
        (Fmt::Qwen35 | Fmt::Qwen35NoThink, Some(true)) => Fmt::Qwen35,
        (Fmt::Qwen35 | Fmt::Qwen35NoThink, Some(false)) => Fmt::Qwen35NoThink,
        _ => base,
    }
}

fn format_qwen35_tools_block(tools: &[Value]) -> String {
    let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        s.push('\n');
        s.push_str(&json::to_string(t).unwrap_or_default());
    }
    s.push_str(
        "\n</tools>\n\n\
        If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
        <tool_call>\n\
        <function=example_function_name>\n\
        <parameter=example_parameter_1>\n\
        value_1\n\
        </parameter>\n\
        <parameter=example_parameter_2>\n\
        This is the value for the second parameter\n\
        that can span\n\
        multiple lines\n\
        </parameter>\n\
        </function>\n\
        </tool_call>\n\n\
        <IMPORTANT>\n\
        Reminder:\n\
        - Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
        - Required parameters MUST be specified\n\
        - You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
        - If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
        </IMPORTANT>",
    );
    s
}

fn format_generic_tools_block(tools: &[Value]) -> String {
    let mut s = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for t in tools {
        s.push('\n');
        s.push_str(&json::to_string(t).unwrap_or_default());
    }
    s.push_str(
        "\n</tools>\n\n\
        For each function call, return a JSON object with function name and arguments within <tool_call></tool_call> XML tags:\n\
        <tool_call>\n\
        {\"name\": \"function_name\", \"arguments\": {\"arg\": \"value\"}}\n\
        </tool_call>",
    );
    s
}

fn format_assistant_tool_calls(calls: &[Value], qwen35_xml: bool) -> String {
    let mut out = String::new();
    for (i, tc) in calls.iter().enumerate() {
        let f = tc.get("function").unwrap_or(tc);
        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let args_val = match f.get("arguments") {
            Some(Value::String(s)) => json::from_str(s).unwrap_or(Value::String(s.clone())),
            Some(v) => v.clone(),
            None => json!({}),
        };
        if i > 0 {
            out.push('\n');
        }
        if qwen35_xml {
            out.push_str("<tool_call>\n<function=");
            out.push_str(name);
            out.push_str(">\n");
            if let Some(obj) = args_val.as_object() {
                for (k, v) in obj {
                    out.push_str("<parameter=");
                    out.push_str(k);
                    out.push_str(">\n");
                    match v {
                        Value::String(sv) => out.push_str(sv),
                        other => out.push_str(&json::to_string(other).unwrap_or_default()),
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            out.push_str("</function>\n</tool_call>");
        } else {
            let obj = json!({ "name": name, "arguments": args_val });
            out.push_str("<tool_call>\n");
            out.push_str(&json::to_string(&obj).unwrap_or_default());
            out.push_str("\n</tool_call>");
        }
    }
    out
}

/// Render OpenAI `messages` + optional `tools` into the model's prompt format.
pub fn render_chat_prompt(fmt: Fmt, default_system: &str, messages: &[Value], tools: Option<&[Value]>) -> String {
    render_chat_prompt_with_splits(fmt, default_system, messages, tools).0
}

/// Render chat prompt plus clean byte offsets (end of system+tools block, start of final assistant header)
/// used as exact recurrent prefix-cache checkpoint boundaries.
fn render_chat_prompt_with_splits(
    fmt: Fmt,
    default_system: &str,
    messages: &[Value],
    tools: Option<&[Value]>,
) -> (String, Vec<usize>) {
    if fmt == Fmt::Qwen4 {
        return render_qwen4_prompt(default_system, messages, tools);
    }
    if matches!(fmt, Fmt::MuseGlimmer | Fmt::MuseGlimmerThink) {
        return render_muse_glimmer_prompt(fmt, default_system, messages, tools);
    }
    let qwen35 = matches!(fmt, Fmt::Qwen35 | Fmt::Qwen35NoThink);
    let tpl = fmt.tpl();
    let mut out = String::from(tpl.head);
    let mut splits: Vec<usize> = Vec::new();

    // Collect leading system/developer messages and optional tool definitions.
    let mut sys_parts: Vec<String> = Vec::new();
    if let Some(t) = tools.filter(|t| !t.is_empty()) {
        sys_parts.push(if qwen35 { format_qwen35_tools_block(t) } else { format_generic_tools_block(t) });
    }
    let mut start_idx = 0usize;
    while start_idx < messages.len() {
        let role = messages[start_idx].get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "system" || role == "developer" {
            let txt = content_to_text(messages[start_idx].get("content")).trim().to_string();
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
            start_idx += 1;
        } else {
            break;
        }
    }
    if sys_parts.is_empty() && !default_system.trim().is_empty() {
        sys_parts.push(default_system.trim().to_string());
    }
    if !sys_parts.is_empty() {
        out.push_str(tpl.sys_pre);
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str(tpl.sys_suf);
        splits.push(out.len());
    }

    let mut i = start_idx;
    while i < messages.len() {
        let m = &messages[i];
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        match role {
            "system" | "developer" => {
                let txt = content_to_text(m.get("content")).trim().to_string();
                if !txt.is_empty() {
                    out.push_str(tpl.sys_pre);
                    out.push_str(&txt);
                    out.push_str(tpl.sys_suf);
                }
                i += 1;
            }
            "user" => {
                let txt = content_to_text(m.get("content")).trim().to_string();
                out.push_str(tpl.user_pre);
                out.push_str(&txt);
                out.push_str(tpl.user_suf);
                i += 1;
            }
            "tool" => {
                // Group consecutive tool responses into one user turn matching Qwen3.5 / ChatML.
                out.push_str(tpl.user_pre);
                let mut first = true;
                while i < messages.len() && messages[i].get("role").and_then(|v| v.as_str()) == Some("tool") {
                    if !first {
                        out.push('\n');
                    }
                    first = false;
                    let txt = content_to_text(messages[i].get("content")).trim().to_string();
                    out.push_str("<tool_response>\n");
                    out.push_str(&txt);
                    out.push_str("\n</tool_response>");
                    i += 1;
                }
                out.push_str(tpl.user_suf);
            }
            "assistant" => {
                let content = content_to_text(m.get("content")).trim().to_string();
                let reasoning = m
                    .get("reasoning_content")
                    .and_then(|v| v.as_str())
                    .map(|s| s.trim())
                    .unwrap_or("");
                let tc_str = m
                    .get("tool_calls")
                    .and_then(|v| v.as_array())
                    .filter(|a| !a.is_empty())
                    .map(|a| format_assistant_tool_calls(a, qwen35))
                    .unwrap_or_default();

                if qwen35 {
                    out.push_str("<|im_start|>assistant\n");
                    if !reasoning.is_empty() {
                        out.push_str("<think>\n");
                        out.push_str(reasoning);
                        out.push_str("\n</think>\n\n");
                    }
                    out.push_str(&content);
                    if !tc_str.is_empty() {
                        if !content.is_empty() {
                            out.push_str("\n\n");
                        }
                        out.push_str(&tc_str);
                    }
                    out.push_str("<|im_end|>\n");
                } else {
                    out.push_str(tpl.bot_pre);
                    out.push_str(&content);
                    if !tc_str.is_empty() {
                        if !content.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(&tc_str);
                    }
                    out.push_str(tpl.bot_suf);
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if out.len() > tpl.head.len() {
        splits.push(out.len());
    }
    out.push_str(tpl.bot_pre);
    (out, splits)
}

/// Qwen4's chat template (tokenizer-compat/chat_template.jinja) with reasoning off: the tools go
/// into the "Reasoning effort" system turn, every system/developer message is its own system
/// turn, each tool result its own `tool` turn, and assistant turns open with `<think></think>`.
fn render_qwen4_prompt(default_system: &str, messages: &[Value], tools: Option<&[Value]>) -> (String, Vec<usize>) {
    let mut out = String::from("<|im_start|>system\nReasoning effort is set to off.");
    if let Some(t) = tools.filter(|t| !t.is_empty()) {
        out.push_str(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for tool in t {
            let spec = if tool.get("type").and_then(|v| v.as_str()) == Some("function") && tool.get("function").is_some() {
                tool.clone()
            } else if let Some(f) = tool.get("function") {
                json!({ "type": "function", "function": f.clone() })
            } else {
                json!({ "type": "function", "function": tool.clone() })
            };
            out.push_str(&json::to_string(&spec).unwrap_or_default());
            out.push('\n');
        }
        out.push_str(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
             <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>",
        );
    }
    out.push_str("<|im_end|>\n");
    let has_system = messages.iter().any(|m| matches!(m.get("role").and_then(|v| v.as_str()), Some("system" | "developer")));
    if !has_system && !default_system.trim().is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(default_system.trim());
        out.push_str("<|im_end|>\n");
    }
    let mut splits = vec![out.len()];
    for m in messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let text = content_to_text(m.get("content"));
        match role {
            "system" | "developer" | "user" => {
                out.push_str(if role == "user" { "<|im_start|>user\n" } else { "<|im_start|>system\n" });
                out.push_str(&text);
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>tool\n");
                out.push_str(&text);
                out.push_str("\n<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = m.get("reasoning_content").and_then(|v| v.as_str()).map(str::trim).unwrap_or("");
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(reasoning);
                out.push_str("</think>");
                out.push_str(text.trim());
                if let Some(a) = m.get("tool_calls").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
                    out.push_str(&format_assistant_tool_calls(a, true).replace("</tool_call>\n<tool_call>", "</tool_call><tool_call>"));
                }
                out.push_str("<|im_end|>\n");
            }
            _ => {}
        }
    }
    if out.len() > splits[0] {
        splits.push(out.len());
    }
    out.push_str("<|im_start|>assistant\n<think></think>");
    (out, splits)
}

fn format_atem_invoke(tc: &Value) -> Option<String> {
    let f = tc.get("function").unwrap_or(tc);
    let name = f.get("name").and_then(|v| v.as_str())?;
    let args_val = match f.get("arguments") {
        Some(Value::String(s)) => json::from_str(s).unwrap_or(Value::Object(Map::new())),
        Some(other) => other.clone(),
        None => Value::Object(Map::new()),
    };
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{name}\">\n");
    if let Some(obj) = args_val.as_object() {
        for (k, v) in obj {
            s.push_str(&format!("<atem:parameter name=\"{k}\">"));
            match v {
                Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
                Value::Null => s.push_str("null"),
                Value::String(st) => s.push_str(st),
                other => s.push_str(&json::to_string(other).unwrap_or_default()),
            }
            s.push_str("</atem:parameter>\n");
        }
    }
    s.push_str("</atem:invoke>\n</atem:function_calls>");
    Some(s)
}

/// Muse-Glimmer ATEM chat prompt renderer matching `chat_template.jinja` for OpenCode / OpenAI tools.
fn render_muse_glimmer_prompt(
    fmt: Fmt,
    default_system: &str,
    messages: &[Value],
    tools: Option<&[Value]>,
) -> (String, Vec<usize>) {
    let mut out = String::new();
    let mut splits: Vec<usize> = Vec::new();
    let mut sys_parts: Vec<String> = Vec::new();
    let mut start_idx = 0usize;
    while start_idx < messages.len() {
        let role = messages[start_idx].get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "system" || role == "developer" {
            let txt = content_to_text(messages[start_idx].get("content")).trim().to_string();
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
            start_idx += 1;
        } else {
            break;
        }
    }
    if sys_parts.is_empty() {
        let def = if !default_system.trim().is_empty() {
            default_system.trim()
        } else {
            "You are a helpful AI assistant."
        };
        sys_parts.push(def.to_string());
    }
    let sys_text = sys_parts.join("\n\n");
    out.push_str("<|start|>system<|message|>");
    out.push_str(&sys_text);
    if !sys_text.to_ascii_lowercase().contains("reasoning strength") {
        let level = if fmt == Fmt::MuseGlimmerThink { "256" } else { "8" };
        out.push_str(&format!("\n\nReasoning strength: {level}."));
    }
    let mut first_tool: Option<String> = None;
    if let Some(tlist) = tools.filter(|t| !t.is_empty()) {
        out.push_str(
            "\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n\
             You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
             <atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n\
             <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n\
             </atem:invoke>\n</atem:function_calls>\n\n\
             String and scalar parameters should be specified as is, while lists and objects should use JSON format. \
             Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
             Here are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas",
        );
        for t in tlist {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
            if first_tool.is_none() && !name.is_empty() {
                first_tool = Some(name.to_string());
            }
            let desc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let params = f.get("parameters").cloned().unwrap_or_else(|| json!({ "type": "object", "properties": {}, "additionalProperties": false }));
            let spec = json!({ "name": name, "description": desc, "parameters": params });
            out.push('\n');
            out.push_str(&json::to_string(&spec).unwrap_or_default());
        }
        out.push_str(
            "\n\nTool Use Constraints:\n\
             You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
        );
    }
    let mut recipients: Vec<String> = vec!["\"self\"".into(), "\"commentary\"".into()];
    out.push_str(
        "\n\nUse the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if let Some(ft) = &first_tool {
        recipients.push(format!("\"[func_name] (e.g., {ft})\""));
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".into());
    out.push_str(&format!(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: {}.<|eot|>",
        recipients.join(", ")
    ));
    splits.push(out.len());

    // Map tool_call_id -> function name for tool response messages that omit `name`.
    let mut call_names: HashMap<String, String> = HashMap::new();
    for m in messages {
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                if let (Some(id), Some(name)) = (
                    tc.get("id").and_then(|v| v.as_str()),
                    tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()),
                ) {
                    call_names.insert(id.to_string(), name.to_string());
                }
            }
        }
    }

    for m in &messages[start_idx..] {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let text = content_to_text(m.get("content"));
        match role {
            "system" | "developer" => {
                if !text.trim().is_empty() {
                    out.push_str("<|start|>system<|message|>");
                    out.push_str(text.trim());
                    out.push_str("<|eot|>");
                }
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&text);
                out.push_str("<|eot|>");
            }
            "tool" => {
                let tname = m
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| {
                        m.get("tool_call_id")
                            .and_then(|v| v.as_str())
                            .and_then(|id| call_names.get(id).cloned())
                    })
                    .unwrap_or_else(|| "tool".into());
                out.push_str(&format!(
                    "<|start|>tool {tname}<|message|><tool_output name=\"{tname}\">\n{text}\n</tool_output><|eot|>"
                ));
            }
            "assistant" => {
                if let Some(r) = m.get("reasoning_content").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(r.trim());
                    out.push_str("<|eom|>");
                }
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()).filter(|a| !a.is_empty()) {
                    if !text.trim().is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(text.trim());
                        out.push_str("<|eom|>");
                    }
                    for (idx, tc) in tcs.iter().enumerate() {
                        let name = tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("tool");
                        if let Some(body) = format_atem_invoke(tc) {
                            out.push_str(&format!("<|start|>assistant to={name}<|message|>{body}"));
                            out.push_str(if idx + 1 < tcs.len() { "<|eom|>" } else { "<|eot|>" });
                        }
                    }
                } else {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&text);
                    out.push_str("<|eot|>");
                }
            }
            _ => {}
        }
    }
    if out.len() > splits[0] {
        splits.push(out.len());
    }
    out.push_str("<|start|>assistant");
    (out, splits)
}

fn checkpoint_token_offsets(llm: &Llm, prompt_text: &str, prompt_toks: &[u32], byte_splits: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    for &b in byte_splits {
        if b > 0 && b < prompt_text.len() && prompt_text.is_char_boundary(b) {
            let sub = llm.tokenize(&prompt_text[..b], true);
            if !sub.is_empty() && sub.len() < prompt_toks.len() && prompt_toks.starts_with(&sub) {
                out.push(sub.len());
            }
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Parse one `<tool_call>...</tool_call>` inner body (either Qwen3.5 XML `<function=...>` or JSON).
pub fn parse_tool_call_body(body: &str, tool_schemas: &HashMap<String, Value>, id: String) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }
    // 1. Qwen3.5 XML format: <function=name><parameter=k>v</parameter>...</function>
    if let Some(f_start) = trimmed.find("<function=") {
        let rest = &trimmed[f_start + "<function=".len()..];
        let name_end = rest.find('>')?;
        let name = rest[..name_end].trim().to_string();
        let after_name = &rest[name_end + 1..];
        let body_end = after_name.find("</function>").unwrap_or(after_name.len());
        let params_src = &after_name[..body_end];
        let prop_types = tool_schemas
            .get(&name)
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.as_object());

        let mut args = Map::new();
        let mut cursor = params_src;
        while let Some(p_pos) = cursor.find("<parameter=") {
            let p_rest = &cursor[p_pos + "<parameter=".len()..];
            let Some(k_end) = p_rest.find('>') else { break };
            let key = p_rest[..k_end].trim().to_string();
            let v_rest = &p_rest[k_end + 1..];
            let Some(v_end) = v_rest.find("</parameter>") else { break };
            let mut raw = &v_rest[..v_end];
            if let Some(s) = raw.strip_prefix('\n') {
                raw = s;
            }
            if let Some(s) = raw.strip_suffix('\n') {
                raw = s;
            }
            let expected_type = prop_types
                .and_then(|m| m.get(&key))
                .and_then(|p| p.get("type"))
                .and_then(|t| t.as_str());
            let val = match expected_type {
                Some("string") => Value::String(raw.to_string()),
                Some("integer") | Some("number") | Some("boolean") | Some("array") | Some("object") => {
                    json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
                }
                _ => {
                    let t = raw.trim();
                    if (t.starts_with('{') && t.ends_with('}'))
                        || (t.starts_with('[') && t.ends_with(']'))
                        || t == "true"
                        || t == "false"
                        || t == "null"
                    {
                        json::from_str(t).unwrap_or_else(|_| Value::String(raw.to_string()))
                    } else {
                        Value::String(raw.to_string())
                    }
                }
            };
            args.insert(key, val);
            cursor = &v_rest[v_end + "</parameter>".len()..];
        }
        return Some(ParsedToolCall {
            id,
            name,
            arguments: json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into()),
        });
    }

    // 2. JSON format: {"name": "...", "arguments": {...}}
    if let Ok(v) = json::from_str(trimmed) {
        let name = v.get("name").and_then(|x| x.as_str())?.to_string();
        let arguments = match v.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => json::to_string(other).unwrap_or_else(|_| "{}".into()),
            None => "{}".into(),
        };
        return Some(ParsedToolCall { id, name, arguments });
    }
    None
}

fn collect_tool_schemas(tools: Option<&[Value]>) -> HashMap<String, Value> {
    let mut map = HashMap::new();
    if let Some(list) = tools {
        for t in list {
            let f = t.get("function").unwrap_or(t);
            if let Some(name) = f.get("name").and_then(|v| v.as_str()) {
                if let Some(params) = f.get("parameters") {
                    map.insert(name.to_string(), params.clone());
                }
            }
        }
    }
    map
}

fn find_open_think(s: &str) -> Option<(usize, usize, &'static str)> {
    let a = s.find("<think>").map(|p| (p, "<think>".len(), "</think>"));
    let b = s.find("<thinking>").map(|p| (p, "<thinking>".len(), "</thinking>"));
    match (a, b) {
        (Some(x), Some(y)) => Some(if x.0 <= y.0 { x } else { y }),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

fn coerce_param_value(raw: &str, expected_type: Option<&str>) -> Value {
    match expected_type {
        Some("string") => Value::String(raw.to_string()),
        Some("integer") | Some("number") | Some("boolean") | Some("array") | Some("object") => {
            json::from_str(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => {
            let t = raw.trim();
            if (t.starts_with('{') && t.ends_with('}'))
                || (t.starts_with('[') && t.ends_with(']'))
                || t == "true"
                || t == "false"
                || t == "null"
            {
                json::from_str(t).unwrap_or_else(|_| Value::String(raw.to_string()))
            } else {
                Value::String(raw.to_string())
            }
        }
    }
}

/// Parse one or more `<atem:invoke name="...">...</atem:invoke>` blocks inside `<atem:function_calls>`.
pub fn parse_atem_tool_calls(
    body: &str,
    tool_schemas: &HashMap<String, Value>,
    id_prefix: &str,
    start_idx: usize,
) -> Vec<ParsedToolCall> {
    let mut out = Vec::new();
    let mut cursor = body;
    while let Some(pos) = cursor.find("<atem:invoke") {
        let rest = &cursor[pos + "<atem:invoke".len()..];
        let Some(tag_end) = rest.find('>') else { break };
        let attrs = &rest[..tag_end];
        let name = attrs
            .find("name=\"")
            .and_then(|p| {
                let s = &attrs[p + 6..];
                s.find('"').map(|e| s[..e].trim().to_string())
            })
            .unwrap_or_default();
        let after_tag = &rest[tag_end + 1..];
        let body_end = after_tag.find("</atem:invoke>").unwrap_or(after_tag.len());
        let params_src = &after_tag[..body_end];
        let prop_types = tool_schemas
            .get(&name)
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.as_object());
        let mut args = Map::new();
        let mut pc = params_src;
        while let Some(p_pos) = pc.find("<atem:parameter") {
            let p_rest = &pc[p_pos + "<atem:parameter".len()..];
            let Some(k_tag_end) = p_rest.find('>') else { break };
            let pattrs = &p_rest[..k_tag_end];
            let key = pattrs
                .find("name=\"")
                .and_then(|p| {
                    let s = &pattrs[p + 6..];
                    s.find('"').map(|e| s[..e].trim().to_string())
                })
                .unwrap_or_default();
            let v_rest = &p_rest[k_tag_end + 1..];
            let Some(v_end) = v_rest.find("</atem:parameter>") else { break };
            let raw = &v_rest[..v_end];
            let expected_type = prop_types
                .and_then(|m| m.get(&key))
                .and_then(|p| p.get("type"))
                .and_then(|t| t.as_str());
            if !key.is_empty() {
                args.insert(key, coerce_param_value(raw, expected_type));
            }
            pc = &v_rest[v_end + "</atem:parameter>".len()..];
        }
        if !name.is_empty() {
            let id = format!("call_{}_{}", id_prefix, start_idx + out.len());
            out.push(ParsedToolCall {
                id,
                name,
                arguments: json::to_string(&Value::Object(args)).unwrap_or_else(|_| "{}".into()),
            });
        }
        cursor = if body_end < after_tag.len() {
            &after_tag[body_end + "</atem:invoke>".len()..]
        } else {
            ""
        };
    }
    out
}

/// Opening of a tool call written without the `<tool_call>` wrapper (Qwen XML format). Some models
/// (Cyber-Frost / Qwen4) emit `<function=name>…</function>` alone; read only when tools were given.
const BARE_FN_OPEN: &str = "<function=";
const ATEM_CALLS_OPEN: &str = "<atem:function_calls>";
const ATEM_CALLS_CLOSE: &str = "</atem:function_calls>";

/// The earliest tool-call opening in `s`: (position, opening tag, closing tag).
fn find_tool_open(s: &str, bare_fn: bool) -> Option<(usize, &'static str, &'static str)> {
    let mut best: Option<(usize, &'static str, &'static str)> = s
        .find("<tool_call>")
        .map(|p| (p, "<tool_call>", "</tool_call>"));
    if let Some(p) = s.find(ATEM_CALLS_OPEN) {
        if best.map_or(true, |b| p < b.0) {
            best = Some((p, ATEM_CALLS_OPEN, ATEM_CALLS_CLOSE));
        }
    }
    if bare_fn {
        if let Some(p) = s.find(BARE_FN_OPEN) {
            if best.map_or(true, |b| p < b.0) {
                best = Some((p, BARE_FN_OPEN, "</function>"));
            }
        }
    }
    best
}

/// Extract optional reasoning (`<think>...</think>` or `<thinking>...</thinking>`),
/// plain text content, and `<tool_call>` blocks (or bare `<function=…>` blocks when tools were given).
pub fn split_reply(
    raw: &str,
    started_in_think: bool,
    tool_schemas: &HashMap<String, Value>,
    id_prefix: &str,
) -> (Option<String>, String, Vec<ParsedToolCall>) {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut after_think = String::new();

    if raw.contains("<|message|>") || raw.contains("<|eom|>") {
        for seg in raw.split("<|eom|>") {
            let s = seg.trim_start();
            let s = s.strip_prefix("<|start|>").unwrap_or(s);
            let (is_self, body) = if let Some(mp) = s.find("<|message|>") {
                let hdr = &s[..mp];
                let body = &s[mp + "<|message|>".len()..];
                (hdr.contains("to=self"), body)
            } else {
                (false, s)
            };
            if is_self {
                let r = body.trim();
                if !r.is_empty() {
                    reasoning_parts.push(r.to_string());
                }
            } else if !body.is_empty() {
                if !after_think.is_empty() && !after_think.ends_with('\n') {
                    after_think.push('\n');
                }
                after_think.push_str(body);
            }
        }
    } else if started_in_think {
        let close = raw
            .find("</think>")
            .map(|p| (p, "</think>".len()))
            .or_else(|| raw.find("</thinking>").map(|p| (p, "</thinking>".len())));
        if let Some((end, clen)) = close {
            let r = raw[..end].trim();
            if !r.is_empty() {
                reasoning_parts.push(r.to_string());
            }
            after_think.push_str(raw[end + clen..].trim_start());
        } else {
            let r = raw.trim();
            if !r.is_empty() {
                reasoning_parts.push(r.to_string());
            }
        }
    } else {
        let mut cursor = raw;
        while let Some((pos, olen, close_tag)) = find_open_think(cursor) {
            after_think.push_str(&cursor[..pos]);
            let rest = &cursor[pos + olen..];
            if let Some(end) = rest.find(close_tag) {
                let r = rest[..end].trim();
                if !r.is_empty() {
                    reasoning_parts.push(r.to_string());
                }
                cursor = rest[end + close_tag.len()..].trim_start_matches(|c| c == '\n' || c == '\r');
            } else {
                let r = rest.trim();
                if !r.is_empty() {
                    reasoning_parts.push(r.to_string());
                }
                cursor = "";
                break;
            }
        }
        after_think.push_str(cursor);
    }

    let reasoning = if reasoning_parts.is_empty() {
        None
    } else {
        Some(reasoning_parts.join("\n"))
    };

    let mut content = String::new();
    let mut calls = Vec::new();
    let mut cursor = after_think.as_str();
    while let Some((pos, open, close)) = find_tool_open(cursor, !tool_schemas.is_empty()) {
        content.push_str(&cursor[..pos]);
        // a bare <function=…> block is its own body; <tool_call> wraps one
        let body_from = if open == BARE_FN_OPEN { pos } else { pos + open.len() };
        let after = &cursor[body_from..];
        let Some(end) = after.find(close) else {
            content.push_str(&cursor[pos..]);
            cursor = "";
            break;
        };
        if open == ATEM_CALLS_OPEN {
            calls.extend(parse_atem_tool_calls(&after[..end], tool_schemas, id_prefix, calls.len()));
        } else {
            let tc_id = format!("call_{}_{}", id_prefix, calls.len());
            let body_end = if open == BARE_FN_OPEN { end + close.len() } else { end };
            if let Some(tc) = parse_tool_call_body(&after[..body_end], tool_schemas, tc_id) {
                calls.push(tc);
            }
        }
        cursor = &after[end + close.len()..];
    }
    content.push_str(cursor);
    (reasoning, content.trim().to_string(), calls)
}

fn finish_reason_str(reason: &StopReason, has_tool_calls: bool) -> &'static str {
    if has_tool_calls {
        "tool_calls"
    } else {
        match reason {
            StopReason::MaxTokens | StopReason::ContextFull => "length",
            _ => "stop",
        }
    }
}

/// Incremental SSE parser for `<think>`, `<thinking>`, and `<tool_call>` blocks.
struct StreamState<'a> {
    stream: &'a mut TcpStream,
    cid: String,
    created: u64,
    model_id: String,
    think_close: Option<&'static str>,
    trim_after_think: bool,
    in_tool: bool,
    /// closing tag of the open tool call: `</tool_call>`, or `</function>` for a bare one
    tool_close: &'static str,
    buf: String,
    tool_buf: String,
    tool_schemas: HashMap<String, Value>,
    tool_count: usize,
    client_alive: bool,
    mg_channels: bool,
    mg_header: bool,
    mg_self: bool,
}

impl<'a> StreamState<'a> {
    fn emit_delta(&mut self, delta: Value) {
        if !self.client_alive {
            return;
        }
        let chunk = json!({
            "id": self.cid,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model_id,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": Value::Null }]
        });
        if send_sse_data(self.stream, &chunk).is_err() {
            self.client_alive = false;
        }
    }

    fn hold_prefix(s: &str, tags: &[&str]) -> usize {
        let mut hold = 0usize;
        for &tag in tags {
            let max_k = (tag.len() - 1).min(s.len());
            for k in (1..=max_k).rev() {
                if k > hold && s.is_char_boundary(s.len() - k) && tag.starts_with(&s[s.len() - k..]) {
                    hold = k;
                    break;
                }
            }
        }
        hold
    }

    fn push(&mut self, piece: &str) -> bool {
        if !self.client_alive {
            return false;
        }
        self.buf.push_str(piece);

        loop {
            if self.mg_channels {
                if self.mg_header {
                    if let Some(mp) = self.buf.find("<|message|>") {
                        let hdr = &self.buf[..mp];
                        self.mg_self = hdr.contains("to=self");
                        self.buf.drain(..mp + "<|message|>".len());
                        self.mg_header = false;
                        continue;
                    }
                    break;
                }
                if !self.in_tool {
                    let eom = self.buf.find("<|eom|>");
                    let st = self.buf.find("<|start|>");
                    let next_ctl = match (eom, st) {
                        (Some(a), Some(b)) => Some(if a <= b { (a, "<|eom|>", false) } else { (b, "<|start|>", true) }),
                        (Some(a), None) => Some((a, "<|eom|>", false)),
                        (None, Some(b)) => Some((b, "<|start|>", true)),
                        (None, None) => None,
                    };
                    if let Some((pos, tag, enter_hdr)) = next_ctl {
                        let open_tool = if !self.mg_self { find_tool_open(&self.buf[..pos], !self.tool_schemas.is_empty()) } else { None };
                        if open_tool.is_none() {
                            let pre = self.buf[..pos].to_string();
                            if !pre.is_empty() {
                                if self.mg_self {
                                    self.emit_delta(json!({ "reasoning_content": pre }));
                                } else {
                                    self.emit_delta(json!({ "content": pre }));
                                }
                            }
                            self.buf.drain(..pos + tag.len());
                            if enter_hdr {
                                self.mg_header = true;
                                self.mg_self = false;
                            }
                            continue;
                        }
                    }
                    if self.mg_self {
                        let hold = Self::hold_prefix(&self.buf, &["<|eom|>", "<|start|>"]);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            let pre = self.buf[..emit_len].to_string();
                            self.buf.drain(..emit_len);
                            self.emit_delta(json!({ "reasoning_content": pre }));
                        }
                        break;
                    }
                }
            }

            if let Some(close_tag) = self.think_close {
                if let Some(pos) = self.buf.find(close_tag) {
                    let pre = self.buf[..pos].to_string();
                    if !pre.is_empty() {
                        self.emit_delta(json!({ "reasoning_content": pre }));
                    }
                    self.buf.drain(..pos + close_tag.len());
                    self.think_close = None;
                    self.trim_after_think = true;
                    continue;
                }
                let hold = Self::hold_prefix(&self.buf, &[close_tag]);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    let pre = self.buf[..emit_len].to_string();
                    self.buf.drain(..emit_len);
                    self.emit_delta(json!({ "reasoning_content": pre }));
                }
                break;
            }

            if self.trim_after_think {
                let trimmed = self.buf.trim_start_matches(|c| c == '\n' || c == '\r');
                if trimmed.is_empty() {
                    self.buf.clear();
                    break;
                }
                let drop_n = self.buf.len() - trimmed.len();
                self.buf.drain(..drop_n);
                self.trim_after_think = false;
            }

            if self.in_tool {
                let close = self.tool_close;
                if let Some(pos) = self.buf.find(close) {
                    self.tool_buf.push_str(&self.buf[..pos]);
                    if close == "</function>" {
                        self.tool_buf.push_str(close);
                    }
                    self.buf.drain(..pos + close.len());
                    self.in_tool = false;
                    let raw_body = std::mem::take(&mut self.tool_buf);
                    if close == ATEM_CALLS_CLOSE {
                        let parsed = parse_atem_tool_calls(&raw_body, &self.tool_schemas, &self.cid, self.tool_count);
                        for tc in parsed {
                            let idx = self.tool_count;
                            self.tool_count += 1;
                            self.emit_delta(json!({
                                "tool_calls": [{
                                    "index": idx,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments }
                                }]
                            }));
                        }
                    } else {
                        let idx = self.tool_count;
                        let tc_id = format!("call_{}_{}", self.cid, idx);
                        if let Some(tc) = parse_tool_call_body(&raw_body, &self.tool_schemas, tc_id) {
                            self.tool_count += 1;
                            self.emit_delta(json!({
                                "tool_calls": [{
                                    "index": idx,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": { "name": tc.name, "arguments": tc.arguments }
                                }]
                            }));
                        }
                    }
                    continue;
                }
                let hold = Self::hold_prefix(&self.buf, &[close]);
                let take = self.buf.len() - hold;
                if take > 0 {
                    self.tool_buf.push_str(&self.buf[..take]);
                    self.buf.drain(..take);
                }
                break;
            }

            // Find earliest opening tag among <think>, <thinking>, <tool_call> (and bare <function=).
            let open_think = find_open_think(&self.buf);
            let open_tool = find_tool_open(&self.buf, !self.tool_schemas.is_empty());
            match (open_think, open_tool) {
                (Some((tp, tlen, close_tag)), Some((cp, _, _))) if tp < cp => {
                    let pre = self.buf[..tp].to_string();
                    if !pre.is_empty() {
                        self.emit_delta(json!({ "content": pre }));
                    }
                    self.buf.drain(..tp + tlen);
                    self.think_close = Some(close_tag);
                    continue;
                }
                (Some((tp, tlen, close_tag)), None) => {
                    let pre = self.buf[..tp].to_string();
                    if !pre.is_empty() {
                        self.emit_delta(json!({ "content": pre }));
                    }
                    self.buf.drain(..tp + tlen);
                    self.think_close = Some(close_tag);
                    continue;
                }
                (_, Some((cp, open, close))) => {
                    let pre = self.buf[..cp].to_string();
                    if !pre.is_empty() {
                        self.emit_delta(json!({ "content": pre }));
                    }
                    self.buf.drain(..cp + open.len());
                    self.in_tool = true;
                    self.tool_close = close;
                    self.tool_buf.clear();
                    if open == BARE_FN_OPEN {
                        self.tool_buf.push_str(open); // the opening holds the function name
                    }
                    continue;
                }
                (None, None) => {}
            }

            let hold = if self.mg_channels {
                Self::hold_prefix(&self.buf, &["<|eom|>", "<|start|>", "<think>", "<thinking>", "<tool_call>", ATEM_CALLS_OPEN, BARE_FN_OPEN])
            } else if self.tool_schemas.is_empty() {
                Self::hold_prefix(&self.buf, &["<think>", "<thinking>", "<tool_call>", ATEM_CALLS_OPEN])
            } else {
                Self::hold_prefix(&self.buf, &["<think>", "<thinking>", "<tool_call>", ATEM_CALLS_OPEN, BARE_FN_OPEN])
            };
            let emit_len = self.buf.len() - hold;
            if emit_len > 0 {
                let pre = self.buf[..emit_len].to_string();
                self.buf.drain(..emit_len);
                self.emit_delta(json!({ "content": pre }));
            }
            break;
        }
        self.client_alive
    }

    fn flush_remaining(&mut self) {
        if !self.client_alive {
            return;
        }
        if self.mg_header {
            self.buf.clear();
            return;
        }
        if self.think_close.is_some() || self.mg_self {
            let rem = std::mem::take(&mut self.buf);
            if !rem.is_empty() {
                self.emit_delta(json!({ "reasoning_content": rem }));
            }
        } else if self.in_tool {
            let mut rem = String::from(match self.tool_close {
                "</function>" => "",
                ATEM_CALLS_CLOSE => ATEM_CALLS_OPEN,
                _ => "<tool_call>",
            });
            rem.push_str(&self.tool_buf);
            rem.push_str(&self.buf);
            self.buf.clear();
            self.tool_buf.clear();
            self.emit_delta(json!({ "content": rem }));
        } else if !self.buf.is_empty() {
            let rem = std::mem::take(&mut self.buf);
            self.emit_delta(json!({ "content": rem }));
        }
    }
}

fn handle_chat_completions(
    g: &Gpu,
    llm: &mut Llm,
    opts: &ServeOpts,
    stats: &Arc<Mutex<LiveStats>>,
    stream: &mut TcpStream,
    raw_body: &[u8],
    req_seq: u64,
) -> Result<()> {
    let body: Value = match json::from_slice(raw_body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, "Bad Request", &format!("invalid json: {e}")),
    };
    let Some(messages) = body.get("messages").and_then(|v| v.as_array()) else {
        return send_error(stream, 400, "Bad Request", "missing 'messages' array");
    };
    let tools = body.get("tools").and_then(|v| v.as_array()).map(|a| a.as_slice());
    let tool_schemas = collect_tool_schemas(tools);
    let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|s| s.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let fmt = effective_fmt(opts.fmt, &body);
    let tpl = fmt.tpl();
    let (prompt_text, byte_splits) = render_chat_prompt_with_splits(fmt, &opts.default_system, messages, tools);
    let prompt_toks = llm.tokenize(&prompt_text, true);
    let ckpt_hints = checkpoint_token_offsets(llm, &prompt_text, &prompt_toks, &byte_splits);
    llm.set_next_checkpoints(&ckpt_hints);

    let mut sp = parse_sample_params(&body, &opts.base_params, llm.info().ctx);
    if let Some(rf) = body.get("response_format") {
        match rf.get("type").and_then(|v| v.as_str()) {
            Some("json_object") => {
                sp.json_constraint = Some(JsonConstraint::json_object());
            }
            Some("json_schema") => {
                if let Some(sch) = rf.get("json_schema").and_then(|j| j.get("schema")) {
                    sp.json_constraint = Some(JsonConstraint::from_schema(sch.clone()));
                } else {
                    sp.json_constraint = Some(JsonConstraint::json_object());
                }
            }
            _ => {}
        }
    }
    for s in &tpl.stops {
        if !sp.stop.contains(s) {
            sp.stop.push(s.clone());
        }
    }

    let cid = format!("chatcmpl-{req_seq:08x}");
    let created = unix_now();
    let started_in_think = fmt == Fmt::Qwen35;
    {
        let mut st = stats.lock().unwrap();
        st.active = Some(ActiveReq {
            endpoint: "/v1/chat/completions".into(),
            phase: "prefill".into(),
            prompt_tokens: prompt_toks.len(),
            tokens_out: 0,
            started: Instant::now(),
            t_decode: None,
        });
    }

    if stream_mode {
        send_sse_headers(stream)?;
        let mut anim = ui::WaveAnim::start(prompt_toks.len());
        let mg_ch = matches!(opts.fmt, Fmt::MuseGlimmer | Fmt::MuseGlimmerThink);
        let mut ss = StreamState {
            stream,
            cid: cid.clone(),
            created,
            model_id: opts.model_id.clone(),
            think_close: if started_in_think { Some("</think>") } else { None },
            trim_after_think: false,
            in_tool: false,
            tool_close: "</tool_call>",
            buf: String::new(),
            tool_buf: String::new(),
            tool_schemas,
            tool_count: 0,
            client_alive: true,
            mg_channels: mg_ch,
            mg_header: mg_ch,
            mg_self: false,
        };
        ss.emit_delta(json!({ "role": "assistant" }));

        let (_, st) = llm.generate(g, &prompt_toks, &sp, &mut |piece| {
            let phase = if ss.think_close.is_some() {
                "thinking"
            } else if ss.in_tool {
                "tool"
            } else {
                "streaming"
            };
            anim.tick(phase);
            if let Ok(mut s) = stats.try_lock() {
                if let Some(a) = s.active.as_mut() {
                    if a.t_decode.is_none() {
                        a.t_decode = Some(Instant::now());
                    }
                    a.tokens_out += 1;
                    a.phase = phase.to_string();
                }
            }
            ss.push(piece)
        })?;
        anim.finish();
        ss.flush_remaining();
        let finish = finish_reason_str(&st.stop_reason, ss.tool_count > 0);
        if ss.client_alive {
            let end_chunk = json!({
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": opts.model_id,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": finish }]
            });
            let _ = send_sse_data(ss.stream, &end_chunk);
            if include_usage {
                let usage_chunk = json!({
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": opts.model_id,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": st.prompt_tokens,
                        "completion_tokens": st.new_tokens,
                        "total_tokens": st.prompt_tokens + st.new_tokens,
                    }
                });
                let _ = send_sse_data(ss.stream, &usage_chunk);
            }
            let _ = ss.stream.write_all(b"data: [DONE]\n\n");
            let _ = ss.stream.flush();
        }
        stats.lock().unwrap().record_done("/v1/chat/completions", true, &st, finish);
        ui::serve_log("/v1/chat/completions", true, &st, finish);
        Ok(())
    } else {
        let mut anim = ui::WaveAnim::start(prompt_toks.len());
        let (reply, st) = llm.generate(g, &prompt_toks, &sp, &mut |_| {
            anim.tick("generating");
            if let Ok(mut s) = stats.try_lock() {
                if let Some(a) = s.active.as_mut() {
                    if a.t_decode.is_none() {
                        a.t_decode = Some(Instant::now());
                    }
                    a.tokens_out += 1;
                    a.phase = "generating".into();
                }
            }
            true
        })?;
        anim.finish();
        let (reasoning, content, calls) = split_reply(&reply, started_in_think, &tool_schemas, &cid);
        let finish = finish_reason_str(&st.stop_reason, !calls.is_empty());

        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        if calls.is_empty() || !content.is_empty() {
            msg.insert("content".into(), json!(content));
        } else {
            msg.insert("content".into(), Value::Null);
        }
        if let Some(r) = reasoning {
            msg.insert("reasoning_content".into(), json!(r));
        }
        if !calls.is_empty() {
            let arr: Vec<Value> = calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": { "name": tc.name, "arguments": tc.arguments }
                    })
                })
                .collect();
            msg.insert("tool_calls".into(), Value::Array(arr));
        }

        let resp = json!({
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": opts.model_id,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": finish,
            }],
            "usage": {
                "prompt_tokens": st.prompt_tokens,
                "completion_tokens": st.new_tokens,
                "total_tokens": st.prompt_tokens + st.new_tokens,
            }
        });
        stats.lock().unwrap().record_done("/v1/chat/completions", false, &st, finish);
        ui::serve_log("/v1/chat/completions", false, &st, finish);
        send_json(stream, 200, "OK", &resp)
    }
}

fn handle_completions(
    g: &Gpu,
    llm: &mut Llm,
    opts: &ServeOpts,
    stats: &Arc<Mutex<LiveStats>>,
    stream: &mut TcpStream,
    raw_body: &[u8],
    req_seq: u64,
) -> Result<()> {
    let body: Value = match json::from_slice(raw_body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, "Bad Request", &format!("invalid json: {e}")),
    };
    let prompt_text = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str()).collect::<Vec<_>>().join(""),
        _ => return send_error(stream, 400, "Bad Request", "missing 'prompt'"),
    };
    let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let sp = parse_sample_params(&body, &opts.base_params, llm.info().ctx);
    let prompt_toks = llm.tokenize(&prompt_text, true);
    let cid = format!("cmpl-{req_seq:08x}");
    let created = unix_now();
    {
        let mut st = stats.lock().unwrap();
        st.active = Some(ActiveReq {
            endpoint: "/v1/completions".into(),
            phase: "prefill".into(),
            prompt_tokens: prompt_toks.len(),
            tokens_out: 0,
            started: Instant::now(),
            t_decode: None,
        });
    }

    if stream_mode {
        send_sse_headers(stream)?;
        let mut anim = ui::WaveAnim::start(prompt_toks.len());
        let mut alive = true;
        let (_, st) = llm.generate(g, &prompt_toks, &sp, &mut |piece| {
            anim.tick("streaming");
            if let Ok(mut s) = stats.try_lock() {
                if let Some(a) = s.active.as_mut() {
                    if a.t_decode.is_none() {
                        a.t_decode = Some(Instant::now());
                    }
                    a.tokens_out += 1;
                    a.phase = "streaming".into();
                }
            }
            let chunk = json!({
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": opts.model_id,
                "choices": [{ "index": 0, "text": piece, "finish_reason": Value::Null }]
            });
            if send_sse_data(stream, &chunk).is_err() {
                alive = false;
            }
            alive
        })?;
        anim.finish();
        let finish = finish_reason_str(&st.stop_reason, false);
        if alive {
            let end_chunk = json!({
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": opts.model_id,
                "choices": [{ "index": 0, "text": "", "finish_reason": finish }]
            });
            let _ = send_sse_data(stream, &end_chunk);
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
        }
        stats.lock().unwrap().record_done("/v1/completions", true, &st, finish);
        ui::serve_log("/v1/completions", true, &st, finish);
        Ok(())
    } else {
        let mut anim = ui::WaveAnim::start(prompt_toks.len());
        let (reply, st) = llm.generate(g, &prompt_toks, &sp, &mut |_| {
            anim.tick("generating");
            if let Ok(mut s) = stats.try_lock() {
                if let Some(a) = s.active.as_mut() {
                    if a.t_decode.is_none() {
                        a.t_decode = Some(Instant::now());
                    }
                    a.tokens_out += 1;
                    a.phase = "generating".into();
                }
            }
            true
        })?;
        anim.finish();
        let finish = finish_reason_str(&st.stop_reason, false);
        let resp = json!({
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": opts.model_id,
            "choices": [{ "index": 0, "text": reply, "finish_reason": finish }],
            "usage": {
                "prompt_tokens": st.prompt_tokens,
                "completion_tokens": st.new_tokens,
                "total_tokens": st.prompt_tokens + st.new_tokens,
            }
        });
        stats.lock().unwrap().record_done("/v1/completions", false, &st, finish);
        ui::serve_log("/v1/completions", false, &st, finish);
        send_json(stream, 200, "OK", &resp)
    }
}

fn send_anthropic_sse(stream: &mut TcpStream, event: &str, payload: &Value) -> Result<()> {
    let line = format!("event: {event}\ndata: {}\n\n", json::to_string(payload)?);
    stream.write_all(line.as_bytes())?;
    stream.flush()?;
    Ok(())
}

fn anthropic_effective_fmt(base: Fmt, body: &Value) -> Fmt {
    let think_opt = body
        .get("thinking")
        .and_then(|t| t.get("type"))
        .and_then(|v| v.as_str())
        .map(|s| matches!(s, "enabled" | "adaptive"));
    match (base, think_opt) {
        (Fmt::Qwen35 | Fmt::Qwen35NoThink, Some(true)) => Fmt::Qwen35,
        (Fmt::Qwen35 | Fmt::Qwen35NoThink, Some(false)) => Fmt::Qwen35NoThink,
        _ => base,
    }
}

/// Convert Anthropic `system` + `messages` + `tools` into our OpenAI-style internal representation.
pub fn anthropic_to_openai(body: &Value) -> (Vec<Value>, Vec<Value>) {
    let mut out_msgs: Vec<Value> = Vec::new();
    if let Some(sys) = body.get("system") {
        let s = content_to_text(Some(sys)).trim().to_string();
        if !s.is_empty() {
            out_msgs.push(json!({ "role": "system", "content": s }));
        }
    }
    if let Some(msgs) = body.get("messages").and_then(|v| v.as_array()) {
        for m in msgs {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
            match m.get("content") {
                Some(Value::String(s)) => {
                    out_msgs.push(json!({ "role": role, "content": s }));
                }
                Some(Value::Array(blocks)) => {
                    if role == "assistant" {
                        let mut text_parts = Vec::new();
                        let mut think_parts = Vec::new();
                        let mut calls = Vec::new();
                        for b in blocks {
                            match b.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                                "text" => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        text_parts.push(t);
                                    }
                                }
                                "thinking" => {
                                    if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                        think_parts.push(t);
                                    }
                                }
                                "tool_use" => {
                                    let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("toolu_0");
                                    let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                    let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                                    calls.push(json!({
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": json::to_string(&input).unwrap_or_else(|_| "{}".into()),
                                        }
                                    }));
                                }
                                _ => {}
                            }
                        }
                        let mut obj = Map::new();
                        obj.insert("role".into(), json!("assistant"));
                        obj.insert("content".into(), json!(text_parts.join("")));
                        if !think_parts.is_empty() {
                            obj.insert("reasoning_content".into(), json!(think_parts.join("\n")));
                        }
                        if !calls.is_empty() {
                            obj.insert("tool_calls".into(), Value::Array(calls));
                        }
                        out_msgs.push(Value::Object(obj));
                    } else {
                        let mut user_buf = String::new();
                        for b in blocks {
                            match b.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                                "tool_result" => {
                                    if !user_buf.trim().is_empty() {
                                        out_msgs.push(json!({ "role": "user", "content": user_buf.trim() }));
                                        user_buf.clear();
                                    }
                                    let tid = b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                                    let txt = content_to_text(b.get("content"));
                                    out_msgs.push(json!({
                                        "role": "tool",
                                        "tool_call_id": tid,
                                        "content": txt,
                                    }));
                                }
                                "text" => {
                                    if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                        if !user_buf.is_empty() {
                                            user_buf.push('\n');
                                        }
                                        user_buf.push_str(t);
                                    }
                                }
                                _ => {}
                            }
                        }
                        if !user_buf.trim().is_empty() {
                            out_msgs.push(json!({ "role": "user", "content": user_buf.trim() }));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut out_tools: Vec<Value> = Vec::new();
    if let Some(tools) = body.get("tools").and_then(|v| v.as_array()) {
        for t in tools {
            if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                let desc = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
                let schema = t
                    .get("input_schema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                out_tools.push(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": schema,
                    }
                }));
            }
        }
    }
    (out_msgs, out_tools)
}

fn anthropic_stop_reason(reason: &StopReason, has_tools: bool) -> &'static str {
    if has_tools {
        "tool_use"
    } else {
        match reason {
            StopReason::MaxTokens | StopReason::ContextFull => "max_tokens",
            StopReason::Stop(_) => "stop_sequence",
            _ => "end_turn",
        }
    }
}

struct AnthropicStream<'a> {
    stream: &'a mut TcpStream,
    msg_id: String,
    think_close: Option<&'static str>,
    trim_after_think: bool,
    in_tool: bool,
    buf: String,
    tool_buf: String,
    tool_schemas: HashMap<String, Value>,
    tool_count: usize,
    block_idx: usize,
    open_block: Option<&'static str>,
    client_alive: bool,
}

impl<'a> AnthropicStream<'a> {
    fn ensure_block(&mut self, kind: &'static str) {
        if self.open_block == Some(kind) || !self.client_alive {
            return;
        }
        self.close_block();
        let block = match kind {
            "thinking" => json!({ "type": "thinking", "thinking": "" }),
            _ => json!({ "type": "text", "text": "" }),
        };
        if send_anthropic_sse(
            self.stream,
            "content_block_start",
            &json!({ "type": "content_block_start", "index": self.block_idx, "content_block": block }),
        )
        .is_err()
        {
            self.client_alive = false;
            return;
        }
        self.open_block = Some(kind);
    }

    fn close_block(&mut self) {
        if self.open_block.take().is_some() && self.client_alive {
            if send_anthropic_sse(
                self.stream,
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": self.block_idx }),
            )
            .is_err()
            {
                self.client_alive = false;
            }
            self.block_idx += 1;
        }
    }

    fn emit_thinking(&mut self, s: &str) {
        if s.is_empty() || !self.client_alive {
            return;
        }
        self.ensure_block("thinking");
        if self.client_alive
            && send_anthropic_sse(
                self.stream,
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": self.block_idx,
                    "delta": { "type": "thinking_delta", "thinking": s }
                }),
            )
            .is_err()
        {
            self.client_alive = false;
        }
    }

    fn emit_text(&mut self, s: &str) {
        if s.is_empty() || !self.client_alive {
            return;
        }
        self.ensure_block("text");
        if self.client_alive
            && send_anthropic_sse(
                self.stream,
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": self.block_idx,
                    "delta": { "type": "text_delta", "text": s }
                }),
            )
            .is_err()
        {
            self.client_alive = false;
        }
    }

    fn emit_tool(&mut self, tc: &ParsedToolCall) {
        if !self.client_alive {
            return;
        }
        self.close_block();
        let idx = self.block_idx;
        let ok = send_anthropic_sse(
            self.stream,
            "content_block_start",
            &json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": { "type": "tool_use", "id": tc.id, "name": tc.name, "input": {} }
            }),
        )
        .and_then(|_| {
            send_anthropic_sse(
                self.stream,
                "content_block_delta",
                &json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "input_json_delta", "partial_json": tc.arguments }
                }),
            )
        })
        .and_then(|_| {
            send_anthropic_sse(
                self.stream,
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": idx }),
            )
        });
        if ok.is_err() {
            self.client_alive = false;
        }
        self.block_idx += 1;
    }

    fn push(&mut self, piece: &str) -> bool {
        self.buf.push_str(piece);
        loop {
            if !self.client_alive {
                return false;
            }
            if let Some(close_tag) = self.think_close {
                if let Some(pos) = self.buf.find(close_tag) {
                    let pre = self.buf[..pos].to_string();
                    self.buf.drain(..pos + close_tag.len());
                    self.think_close = None;
                    self.trim_after_think = true;
                    self.emit_thinking(&pre);
                    self.close_block();
                    continue;
                }
                let hold = StreamState::hold_prefix(&self.buf, &[close_tag]);
                let emit_len = self.buf.len() - hold;
                if emit_len > 0 {
                    let pre = self.buf[..emit_len].to_string();
                    self.buf.drain(..emit_len);
                    self.emit_thinking(&pre);
                }
                break;
            }

            if self.trim_after_think {
                let trim_n = self.buf.len() - self.buf.trim_start_matches(|c| c == '\n' || c == '\r').len();
                if trim_n > 0 {
                    self.buf.drain(..trim_n);
                }
                if !self.buf.is_empty() {
                    self.trim_after_think = false;
                } else {
                    break;
                }
            }

            if self.in_tool {
                if let Some(end) = self.buf.find("</tool_call>") {
                    self.tool_buf.push_str(&self.buf[..end]);
                    self.buf.drain(..end + "</tool_call>".len());
                    let body = std::mem::take(&mut self.tool_buf);
                    self.in_tool = false;
                    let tc_id = format!("toolu_{}_{}", self.msg_id, self.tool_count);
                    if let Some(tc) = parse_tool_call_body(&body, &self.tool_schemas, tc_id) {
                        self.tool_count += 1;
                        self.emit_tool(&tc);
                    }
                    continue;
                }
                let hold = StreamState::hold_prefix(&self.buf, &["</tool_call>"]);
                let take_len = self.buf.len() - hold;
                if take_len > 0 {
                    self.tool_buf.push_str(&self.buf[..take_len]);
                    self.buf.drain(..take_len);
                }
                break;
            }

            let open_t = find_open_think(&self.buf);
            let open_c = self.buf.find("<tool_call>");
            match (open_t, open_c) {
                (Some((tp, olen, ctag)), copt) if copt.map_or(true, |cp| tp < cp) => {
                    let pre = self.buf[..tp].to_string();
                    self.emit_text(&pre);
                    self.close_block();
                    self.buf.drain(..tp + olen);
                    self.think_close = Some(ctag);
                    continue;
                }
                (_, Some(cp)) => {
                    let pre = self.buf[..cp].to_string();
                    self.emit_text(&pre);
                    self.close_block();
                    self.buf.drain(..cp + "<tool_call>".len());
                    self.in_tool = true;
                    self.tool_buf.clear();
                    continue;
                }
                _ => {}
            }

            let hold = StreamState::hold_prefix(&self.buf, &["<think>", "<thinking>", "<tool_call>"]);
            let emit_len = self.buf.len() - hold;
            if emit_len > 0 {
                let pre = self.buf[..emit_len].to_string();
                self.buf.drain(..emit_len);
                self.emit_text(&pre);
            }
            break;
        }
        self.client_alive
    }

    fn flush_remaining(&mut self) {
        if !self.client_alive {
            return;
        }
        if self.think_close.is_some() {
            let rem = std::mem::take(&mut self.buf);
            self.emit_thinking(&rem);
        } else if self.in_tool {
            let mut rem = String::from("<tool_call>");
            rem.push_str(&self.tool_buf);
            rem.push_str(&self.buf);
            self.buf.clear();
            self.tool_buf.clear();
            self.emit_text(&rem);
        } else if !self.buf.is_empty() {
            let rem = std::mem::take(&mut self.buf);
            self.emit_text(&rem);
        }
        self.close_block();
    }
}

fn handle_anthropic_count_tokens(
    llm: &Llm,
    opts: &ServeOpts,
    stream: &mut TcpStream,
    raw_body: &[u8],
) -> Result<()> {
    let body: Value = match json::from_slice(raw_body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, "Bad Request", &format!("invalid json: {e}")),
    };
    let (messages, tools) = anthropic_to_openai(&body);
    let tools_opt = if tools.is_empty() { None } else { Some(tools.as_slice()) };
    let fmt = anthropic_effective_fmt(opts.fmt, &body);
    let prompt_text = render_chat_prompt(fmt, &opts.default_system, &messages, tools_opt);
    let n = llm.tokenize(&prompt_text, true).len();
    send_json(stream, 200, "OK", &json!({ "input_tokens": n }))
}

fn handle_anthropic_messages(
    g: &Gpu,
    llm: &mut Llm,
    opts: &ServeOpts,
    stats: &Arc<Mutex<LiveStats>>,
    stream: &mut TcpStream,
    raw_body: &[u8],
    req_seq: u64,
) -> Result<()> {
    let body: Value = match json::from_slice(raw_body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, "Bad Request", &format!("invalid json: {e}")),
    };
    if body.get("messages").and_then(|v| v.as_array()).is_none() {
        return send_error(stream, 400, "Bad Request", "missing 'messages' array");
    }
    let (messages, tools) = anthropic_to_openai(&body);
    let tools_opt = if tools.is_empty() { None } else { Some(tools.as_slice()) };
    let tool_schemas = collect_tool_schemas(tools_opt);
    let stream_mode = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);

    let fmt = anthropic_effective_fmt(opts.fmt, &body);
    let tpl = fmt.tpl();
    let (prompt_text, byte_splits) = render_chat_prompt_with_splits(fmt, &opts.default_system, &messages, tools_opt);
    let prompt_toks = llm.tokenize(&prompt_text, true);
    let ckpt_hints = checkpoint_token_offsets(llm, &prompt_text, &prompt_toks, &byte_splits);
    llm.set_next_checkpoints(&ckpt_hints);

    let mut sp = parse_sample_params(&body, &opts.base_params, llm.info().ctx);
    if let Some(arr) = body.get("stop_sequences").and_then(|v| v.as_array()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.is_empty() && !sp.stop.contains(&s.to_string()) {
                    sp.stop.push(s.to_string());
                }
            }
        }
    }
    for s in &tpl.stops {
        if !sp.stop.contains(s) {
            sp.stop.push(s.clone());
        }
    }

    let msg_id = format!("msg_{req_seq:08x}");
    let started_in_think = fmt == Fmt::Qwen35;
    {
        let mut st = stats.lock().unwrap();
        st.active = Some(ActiveReq {
            endpoint: "/v1/messages".into(),
            phase: "prefill".into(),
            prompt_tokens: prompt_toks.len(),
            tokens_out: 0,
            started: Instant::now(),
            t_decode: None,
        });
    }

    if stream_mode {
        send_sse_headers(stream)?;
        let mut anim = ui::WaveAnim::start(prompt_toks.len());
        let _ = send_anthropic_sse(
            stream,
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": opts.model_id,
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": { "input_tokens": prompt_toks.len(), "output_tokens": 0 }
                }
            }),
        );
        let mut astream = AnthropicStream {
            stream,
            msg_id: msg_id.clone(),
            think_close: if started_in_think { Some("</think>") } else { None },
            trim_after_think: false,
            in_tool: false,
            buf: String::new(),
            tool_buf: String::new(),
            tool_schemas,
            tool_count: 0,
            block_idx: 0,
            open_block: None,
            client_alive: true,
        };
        let (_, st) = llm.generate(g, &prompt_toks, &sp, &mut |piece| {
            let phase = if astream.think_close.is_some() {
                "thinking"
            } else if astream.in_tool {
                "tool"
            } else {
                "streaming"
            };
            anim.tick(phase);
            if let Ok(mut s) = stats.try_lock() {
                if let Some(a) = s.active.as_mut() {
                    if a.t_decode.is_none() {
                        a.t_decode = Some(Instant::now());
                    }
                    a.tokens_out += 1;
                    a.phase = phase.to_string();
                }
            }
            astream.push(piece)
        })?;
        anim.finish();
        astream.flush_remaining();
        let stop_reason = anthropic_stop_reason(&st.stop_reason, astream.tool_count > 0);
        if astream.client_alive {
            let _ = send_anthropic_sse(
                astream.stream,
                "message_delta",
                &json!({
                    "type": "message_delta",
                    "delta": { "stop_reason": stop_reason, "stop_sequence": Value::Null },
                    "usage": {
                        "input_tokens": st.prompt_tokens,
                        "output_tokens": st.new_tokens,
                        "cache_read_input_tokens": st.reused_tokens,
                    }
                }),
            );
            let _ = send_anthropic_sse(astream.stream, "message_stop", &json!({ "type": "message_stop" }));
        }
        stats.lock().unwrap().record_done("/v1/messages", true, &st, stop_reason);
        ui::serve_log("/v1/messages", true, &st, stop_reason);
        Ok(())
    } else {
        let mut anim = ui::WaveAnim::start(prompt_toks.len());
        let (reply, st) = llm.generate(g, &prompt_toks, &sp, &mut |_| {
            anim.tick("generating");
            if let Ok(mut s) = stats.try_lock() {
                if let Some(a) = s.active.as_mut() {
                    if a.t_decode.is_none() {
                        a.t_decode = Some(Instant::now());
                    }
                    a.tokens_out += 1;
                    a.phase = "generating".into();
                }
            }
            true
        })?;
        anim.finish();
        let (reasoning, content, calls) = split_reply(&reply, started_in_think, &tool_schemas, &msg_id);
        let stop_reason = anthropic_stop_reason(&st.stop_reason, !calls.is_empty());

        let mut blocks: Vec<Value> = Vec::new();
        if let Some(r) = reasoning {
            blocks.push(json!({ "type": "thinking", "thinking": r }));
        }
        if !content.is_empty() || calls.is_empty() {
            blocks.push(json!({ "type": "text", "text": content }));
        }
        for tc in &calls {
            let input: Value = json::from_str(&tc.arguments).unwrap_or_else(|_| json!({}));
            blocks.push(json!({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.name,
                "input": input,
            }));
        }
        let resp = json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": opts.model_id,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": st.prompt_tokens,
                "output_tokens": st.new_tokens,
                "cache_read_input_tokens": st.reused_tokens,
            }
        });
        stats.lock().unwrap().record_done("/v1/messages", false, &st, stop_reason);
        ui::serve_log("/v1/messages", false, &st, stop_reason);
        send_json(stream, 200, "OK", &resp)
    }
}

fn handle_embeddings(
    g: &Gpu,
    llm: &mut Llm,
    opts: &ServeOpts,
    stats: &Arc<Mutex<LiveStats>>,
    stream: &mut TcpStream,
    raw_body: &[u8],
) -> Result<()> {
    let body: Value = match json::from_slice(raw_body) {
        Ok(v) => v,
        Err(e) => return send_error(stream, 400, "Bad Request", &format!("invalid json: {e}")),
    };
    let inputs: Vec<String> = match body.get("input") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr.iter().filter_map(|v| v.as_str().map(String::from)).collect(),
        _ => return send_error(stream, 400, "Bad Request", "missing 'input' string or array"),
    };
    if inputs.is_empty() {
        return send_error(stream, 400, "Bad Request", "'input' must not be empty");
    }
    let mut data: Vec<Value> = Vec::with_capacity(inputs.len());
    let mut total_toks = 0usize;
    let t0 = Instant::now();
    for (idx, text) in inputs.iter().enumerate() {
        let (vec, n_tok) = llm.embed(g, text)?;
        total_toks += n_tok;
        data.push(json!({
            "object": "embedding",
            "index": idx,
            "embedding": vec,
        }));
    }
    let dt = t0.elapsed().as_secs_f32().max(1e-6);
    let st = GenStats {
        prompt_tokens: total_toks,
        reused_tokens: 0,
        new_tokens: 0,
        prefill_tps: total_toks as f32 / dt,
        decode_tps: 0.0,
        stop_reason: StopReason::Eos,
        prefill_ms: dt * 1e3,
        decode_ms: 0.0,
        passes: inputs.len(),
        drafted: 0,
        accepted: 0,
    };
    stats.lock().unwrap().record_done("/v1/embeddings", false, &st, "stop");
    ui::serve_log("/v1/embeddings", false, &st, "embed");
    send_json(
        stream,
        200,
        "OK",
        &json!({
            "object": "list",
            "data": data,
            "model": opts.model_id,
            "usage": {
                "prompt_tokens": total_toks,
                "total_tokens": total_toks,
            }
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_qwen35_xml_and_json_tool_calls() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "line": { "type": "integer" }
                    }
                }
            }
        })];
        let schemas = collect_tool_schemas(Some(&tools));

        let raw = "checking file\n</think>\n\nI will read it.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>";
        let (reasoning, content, calls) = split_reply(raw, true, &schemas, "t1");
        assert_eq!(reasoning.as_deref(), Some("checking file"));
        assert_eq!(content, "I will read it.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        let parsed: Value = json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(parsed["path"], "src/main.rs");
        assert_eq!(parsed["line"], 42);

        let raw_json = "<thinking>\nplan step\n</thinking>\n\n<tool_call>\n{\"name\":\"bash\",\"arguments\":{\"cmd\":\"ls\"}}\n</tool_call>";
        let (r2, content2, calls2) = split_reply(raw_json, false, &schemas, "t2");
        assert_eq!(r2.as_deref(), Some("plan step"));
        assert!(content2.is_empty());
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "bash");
        assert_eq!(json::from_str(&calls2[0].arguments).unwrap()["cmd"], "ls");
    }

    fn exec_tools() -> HashMap<String, Value> {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "exec_command",
                "parameters": { "type": "object", "properties": { "cmd": { "type": "string" }, "timeout": { "type": "integer" } } }
            }
        })];
        collect_tool_schemas(Some(&tools))
    }

    #[test]
    fn parse_bare_function_tool_calls() {
        // Cyber-Frost (Qwen4) leaves out the <tool_call> wrapper
        let schemas = exec_tools();
        let raw = "Starting.\n<function=exec_command>\n<parameter=cmd>\nls -la /workspace\n</parameter>\n<parameter=timeout>\n60\n</parameter>\n</function>\n<function=exec_command>\n<parameter=cmd>\nid\n</parameter>\n</function>";
        let (_, content, calls) = split_reply(raw, false, &schemas, "b1");
        assert_eq!(content, "Starting.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "exec_command");
        let a: Value = json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(a["cmd"], "ls -la /workspace");
        assert_eq!(a["timeout"], 60);
        assert_eq!(json::from_str(&calls[1].arguments).unwrap()["cmd"], "id");
        // without tools in the request the text stays text
        let (_, content, calls) = split_reply(raw, false, &HashMap::new(), "b2");
        assert!(calls.is_empty());
        assert!(content.contains("<function=exec_command>"));
        // a wrapped call is still read once, not twice
        let wrapped = "<tool_call>\n<function=exec_command>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>";
        let (_, content, calls) = split_reply(wrapped, false, &schemas, "b3");
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn stream_bare_function_tool_calls() {
        use std::io::Read;
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (mut server, _) = l.accept().unwrap();
        let raw = "Starting.\n<function=exec_command>\n<parameter=cmd>\nls -la /workspace\n</parameter>\n</function>\n<tool_call>\n<function=exec_command>\n<parameter=cmd>\nid\n</parameter>\n</function>\n</tool_call>";
        {
            let mut ss = StreamState {
                stream: &mut server,
                cid: "c".into(),
                created: 0,
                model_id: "m".into(),
                think_close: None,
                trim_after_think: false,
                in_tool: false,
                tool_close: "</tool_call>",
                buf: String::new(),
                tool_buf: String::new(),
                tool_schemas: exec_tools(),
                tool_count: 0,
                client_alive: true,
                mg_channels: false,
                mg_header: false,
                mg_self: false,
            };
            // feed it in small pieces, as tokens arrive
            let b = raw.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let mut j = (i + 3).min(b.len());
                while !raw.is_char_boundary(j) {
                    j += 1;
                }
                ss.push(&raw[i..j]);
                i = j;
            }
            ss.flush_remaining();
        }
        drop(server);
        let mut out = String::new();
        client.read_to_string(&mut out).unwrap();
        let (mut content, mut calls) = (String::new(), Vec::new());
        for line in out.lines().filter_map(|l| l.strip_prefix("data: ")) {
            let v: Value = json::from_str(line).unwrap();
            let d = &v["choices"][0]["delta"];
            if let Some(c) = d["content"].as_str() {
                content.push_str(c);
            }
            if let Some(a) = d["tool_calls"].as_array() {
                calls.extend(a.iter().cloned());
            }
        }
        assert_eq!(content.trim(), "Starting.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "exec_command");
        let a: Value = json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a["cmd"], "ls -la /workspace");
        let a: Value = json::from_str(calls[1]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a["cmd"], "id");
    }

    #[test]
    fn render_qwen35_tool_conversation() {
        let tools = vec![json!({ "type": "function", "function": { "name": "ls" } })];
        let msgs = vec![
            json!({ "role": "system", "content": "You are a coding assistant." }),
            json!({ "role": "user", "content": [{ "type": "text", "text": "List files" }] }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "ls", "arguments": "{\"dir\":\".\"}" } }]
            }),
            json!({ "role": "tool", "tool_call_id": "call_1", "content": "Cargo.toml\nsrc/" }),
        ];
        let p = render_chat_prompt(Fmt::Qwen35NoThink, "", &msgs, Some(&tools));
        assert!(p.contains("# Tools"));
        assert!(p.contains("<function=ls>\n<parameter=dir>\n.\n</parameter>\n</function>"));
        assert!(p.contains("<|im_start|>user\n<tool_response>\nCargo.toml\nsrc/\n</tool_response><|im_end|>\n"));
        assert!(p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn status_api_payloads_and_auth() {
        let mut st = LiveStats {
            started: Instant::now(),
            started_at: 1_700_000_000,
            addr: "127.0.0.1:8080".into(),
            status_addr: Some("127.0.0.1:8081".into()),
            model_id: "muse-glimmer-30b".into(),
            model_name: "Muse-Glimmer-1.5-30B-LLMRQ3".into(),
            arch: "muse-glimmer".into(),
            quant: "LQ3_64".into(),
            ctx: 262_144,
            ctx_train: 262_144,
            vocab: 201_088,
            kv_type: "q4".into(),
            fmt_key: "muse-glimmer".into(),
            gpu_name: "NVIDIA GeForce RTX 5080".into(),
            vram_bytes: 12_400_000_000,
            host_layers: 0,
            n_params: 27_900_000_000,
            load_secs: 5.5,
            queued: 0,
            active: None,
            total_reqs: 0,
            total_errors: 0,
            total_prompt: 0,
            total_cached: 0,
            total_out: 0,
            total_prefill_ms: 0.0,
            total_decode_ms: 0.0,
            last_pp_tps: 0.0,
            last_tg_tps: 0.0,
            recent: VecDeque::new(),
        };
        let idx = st.index_json();
        assert_eq!(idx["status"], "ready");
        assert_eq!(idx["model"], "muse-glimmer-30b");
        assert!(idx["endpoints"].as_array().unwrap().iter().any(|v| v == "/metrics"));

        st.record_done(
            "/v1/chat/completions",
            true,
            &GenStats {
                prompt_tokens: 120,
                reused_tokens: 40,
                new_tokens: 32,
                prefill_tps: 840.0,
                decode_tps: 49.5,
                stop_reason: StopReason::Eos,
                prefill_ms: 95.0,
                decode_ms: 646.0,
                passes: 32,
                drafted: 0,
                accepted: 0,
            },
            "stop",
        );
        let full = st.status_json();
        assert_eq!(full["totals"]["requests"], 1);
        assert_eq!(full["totals"]["cached_tokens"], 40);
        assert_eq!(full["recent"].as_array().unwrap().len(), 1);
        assert!(st.status_text().contains("model:   muse-glimmer-30b"));
        let prom = st.metrics_prometheus();
        assert!(prom.contains("llm_rs_requests_total 1\n"));
        assert!(prom.contains("llm_rs_tokens_generated_total 32\n"));

        let mut hdrs = HashMap::new();
        assert!(check_bearer_auth(&hdrs, None));
        assert!(!check_bearer_auth(&hdrs, Some("secret123")));
        hdrs.insert("authorization".into(), "Bearer wrong".into());
        assert!(!check_bearer_auth(&hdrs, Some("secret123")));
        hdrs.insert("authorization".into(), "Bearer secret123".into());
        assert!(check_bearer_auth(&hdrs, Some("secret123")));
    }

    #[test]
    fn anthropic_messages_and_tools_translation() {
        let req = json!({
            "system": [{ "type": "text", "text": "Be concise." }],
            "tools": [{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": { "type": "object", "properties": { "path": { "type": "string" } } }
            }],
            "messages": [
                { "role": "user", "content": "Check main.rs" },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "thinking", "thinking": "need main.rs" },
                        { "type": "tool_use", "id": "toolu_1", "name": "read_file", "input": { "path": "src/main.rs" } }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        { "type": "tool_result", "tool_use_id": "toolu_1", "content": "fn main() {}" },
                        { "type": "text", "text": "Summarize it." }
                    ]
                }
            ]
        });
        let (msgs, tools) = anthropic_to_openai(&req);
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "read_file");
        let p = render_chat_prompt(Fmt::Qwen35NoThink, "", &msgs, Some(&tools));
        assert!(p.contains("Be concise."));
        assert!(p.contains("<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>"));
        assert!(p.contains("<tool_response>\nfn main() {}\n</tool_response>"));
        assert!(p.contains("Summarize it."));
        assert_eq!(anthropic_stop_reason(&StopReason::Eos, true), "tool_use");
        assert_eq!(anthropic_stop_reason(&StopReason::MaxTokens, false), "max_tokens");
        assert_eq!(anthropic_stop_reason(&StopReason::Eos, false), "end_turn");
    }

    #[test]
    fn muse_glimmer_atem_prompt_and_tool_parse() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string" },
                        "timeout": { "type": "integer" }
                    }
                }
            }
        })];
        let msgs = vec![
            json!({ "role": "user", "content": "list files" }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "bash", "arguments": "{\"command\":\"ls\",\"timeout\":10}" }
                }]
            }),
            json!({ "role": "tool", "tool_call_id": "call_1", "content": "Cargo.toml\nsrc" }),
        ];
        let p = render_chat_prompt(Fmt::MuseGlimmer, "", &msgs, Some(&tools));
        assert!(p.contains("<|start|>system<|message|>"));
        assert!(p.contains("<atem:function_calls>"));
        assert!(p.contains("<|start|>tool bash<|message|><tool_output name=\"bash\">\nCargo.toml\nsrc\n</tool_output><|eot|>"));
        assert!(p.ends_with("<|start|>assistant"));

        let schemas = collect_tool_schemas(Some(&tools));
        let raw = " to=self<|message|>Need git status.<|eom|><|start|>assistant to=commentary<|message|>Checking now.<|eom|><|start|>assistant to=bash<|message|><atem:function_calls>\n<atem:invoke name=\"bash\">\n<atem:parameter name=\"command\">git status</atem:parameter>\n<atem:parameter name=\"timeout\">30</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let (r, c, calls) = split_reply(raw, false, &schemas, "mg");
        assert_eq!(r.as_deref(), Some("Need git status."));
        assert_eq!(c, "Checking now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        let args: Value = json::from_str(&calls[0].arguments).unwrap();
        assert_eq!(args["command"], "git status");
        assert_eq!(args["timeout"], 30);
    }
}
