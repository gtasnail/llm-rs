//! Minimal truecolor terminal UI with an orange/gray palette, shaded ASCII Ferris banner
//! for `serve`, and clean progress bars. Enables Windows Virtual Terminal processing
//! automatically and degrades cleanly when `NO_COLOR` is set or output is redirected.
use crate::llm::{GenStats, ModelEntry, ModelInfo};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

static COLOR_ERR: AtomicBool = AtomicBool::new(false);
static COLOR_OUT: AtomicBool = AtomicBool::new(false);
static INIT_DONE: AtomicBool = AtomicBool::new(false);

const ORANGE: (u8, u8, u8) = (247, 102, 28);     // #F7661C
const ORANGE_HI: (u8, u8, u8) = (255, 138, 66);  // #FF8A42
const ORANGE_LO: (u8, u8, u8) = (96, 48, 26);    // #60301A
const WHITE: (u8, u8, u8) = (238, 240, 244);     // #EEF0F4
const MUTED: (u8, u8, u8) = (138, 144, 154);     // #8A909A
const DIM: (u8, u8, u8) = (74, 79, 90);          // #4A4F5A

// Sampled directly from the Ferris silhouette (40x12).
const FERRIS_ART: [&str; 12] = [
    "                 * +% ==                ",
    "            : %%%#######*#= +           ",
    "   :     ::=################# :    :=   ",
    ":* %%:   =#####################   =## =%",
    "*#==#% :%%#####################%* %#%%#+",
    " =###+:=########################%=:##%: ",
    "   =%+=##########@==##=@ =#######%**:   ",
    "     %##########== =##== =#########+    ",
    "    :##=#%%##########=########%==*##:   ",
    "     :%*.-  .==**%%%==%%**==.  ..+%:    ",
    "       =*:.                    .:*      ",
    "         +                      +       ",
];

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    pub const STD_OUTPUT_HANDLE: i32 = -11;
    pub const STD_ERROR_HANDLE: i32 = -12;
    pub const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    unsafe extern "system" {
        pub fn GetStdHandle(n: i32) -> *mut c_void;
        pub fn GetConsoleMode(h: *mut c_void, mode: *mut u32) -> i32;
        pub fn SetConsoleMode(h: *mut c_void, mode: u32) -> i32;
        pub fn SetConsoleOutputCP(cp: u32) -> i32;
    }

    pub fn enable_vt(handle_id: i32) -> bool {
        unsafe {
            let h = GetStdHandle(handle_id);
            if h.is_null() || h as isize == -1 {
                return false;
            }
            let mut mode = 0u32;
            if GetConsoleMode(h, &mut mode) == 0 {
                return false;
            }
            let _ = SetConsoleOutputCP(65001);
            SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
        }
    }
}

pub fn init() {
    if INIT_DONE.swap(true, Ordering::SeqCst) {
        return;
    }
    if std::env::var_os("NO_COLOR").is_some() {
        return;
    }
    #[cfg(windows)]
    {
        COLOR_OUT.store(win::enable_vt(win::STD_OUTPUT_HANDLE), Ordering::Relaxed);
        COLOR_ERR.store(win::enable_vt(win::STD_ERROR_HANDLE), Ordering::Relaxed);
    }
    #[cfg(not(windows))]
    {
        let ok = std::env::var("TERM").map_or(true, |t| t != "dumb");
        COLOR_OUT.store(ok, Ordering::Relaxed);
        COLOR_ERR.store(ok, Ordering::Relaxed);
    }
}

pub fn use_color_err() -> bool {
    init();
    COLOR_ERR.load(Ordering::Relaxed)
}

pub fn use_color_out() -> bool {
    init();
    COLOR_OUT.load(Ordering::Relaxed)
}

fn fg(c: (u8, u8, u8), enabled: bool) -> String {
    if enabled {
        format!("\x1b[38;2;{};{};{}m", c.0, c.1, c.2)
    } else {
        String::new()
    }
}

fn rst(enabled: bool) -> &'static str {
    if enabled { "\x1b[0m" } else { "" }
}

fn lerp_rgb(a: (u8, u8, u8), b: (u8, u8, u8), t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    (
        (a.0 as f32 + (b.0 as f32 - a.0 as f32) * t).round() as u8,
        (a.1 as f32 + (b.1 as f32 - a.1 as f32) * t).round() as u8,
        (a.2 as f32 + (b.2 as f32 - a.2 as f32) * t).round() as u8,
    )
}

fn short_gpu_name(name: &str) -> &str {
    name.strip_prefix("NVIDIA GeForce ")
        .or_else(|| name.strip_prefix("NVIDIA "))
        .unwrap_or(name)
}

fn render_ferris_row(row: usize, col: bool) -> String {
    let t = row as f32 / (FERRIS_ART.len() - 1) as f32;
    let base = lerp_rgb(ORANGE_HI, ORANGE_LO, t * t * 0.8 + t * 0.2);
    let line = FERRIS_ART[row];
    if !col {
        return line.to_string();
    }
    let mut out = String::with_capacity(line.len() + 32);
    out.push_str(&fg(base, true));
    for ch in line.chars() {
        if ch == '@' {
            out.push_str(&fg(WHITE, true));
            out.push('@');
            out.push_str(&fg(base, true));
        } else {
            out.push(ch);
        }
    }
    out.push_str(rst(true));
    out
}

/// Clean orange/gray progress bar for loading and conversion.
pub fn progress(label: &str, frac: f32, detail: &str) {
    let col = use_color_err();
    let f = frac.clamp(0.0, 1.0);
    const W: usize = 26;
    let filled = (f * W as f32).round() as usize;
    let mut bar = String::with_capacity(W * 18);
    for i in 0..W {
        if i < filled {
            let t = i as f32 / (W - 1) as f32;
            bar.push_str(&fg(lerp_rgb(ORANGE, ORANGE_HI, t), col));
            bar.push('━');
        } else {
            bar.push_str(&fg(DIM, col));
            bar.push('─');
        }
    }
    bar.push_str(rst(col));
    let pct = (f * 100.0).round() as u32;
    if col {
        eprint!(
            "\r  {}{label}{}  {bar}  {}{pct:3}%{}  {}{detail}{}\x1b[K",
            fg(MUTED, col),
            rst(col),
            fg(WHITE, col),
            rst(col),
            fg(DIM, col),
            rst(col),
        );
    } else {
        eprint!("\r  {label}  {pct:3}%  {detail}");
    }
    let _ = std::io::stderr().flush();
}

pub fn progress_done() {
    let col = use_color_err();
    if col {
        eprint!("\r\x1b[K");
    } else {
        eprintln!();
    }
    let _ = std::io::stderr().flush();
}

pub fn clear_line() {
    if use_color_err() {
        eprint!("\r\x1b[K");
        let _ = std::io::stderr().flush();
    }
}

/// Quiet settled status line when the server is waiting for requests.
pub fn serve_ready(addr: &str) {
    let col = use_color_err();
    if col {
        eprint!(
            "\r  {}›{} {}listening on http://{addr}/v1{}\x1b[K",
            fg(ORANGE, true),
            rst(true),
            fg(MUTED, true),
            rst(true),
        );
        let _ = std::io::stderr().flush();
    } else {
        eprintln!("  › listening on http://{addr}/v1");
    }
}

fn sliding_bar(step: usize, col: bool) -> String {
    const W: usize = 16;
    const SEG: usize = 5;
    let travel = W - SEG;
    let period = travel * 2;
    let m = step % period;
    let start = if m <= travel { m } else { period - m };

    let mut bar = String::with_capacity(W * 18);
    for i in 0..W {
        if i >= start && i < start + SEG {
            let local = (i - start) as f32 / (SEG - 1) as f32;
            let glow = 1.0 - (local * 2.0 - 1.0).abs();
            bar.push_str(&fg(lerp_rgb(ORANGE, ORANGE_HI, glow), col));
            bar.push('━');
        } else {
            bar.push_str(&fg(DIM, col));
            bar.push('─');
        }
    }
    bar.push_str(rst(col));
    bar
}

/// Smooth sliding orange/gray progress bar for active prefill and token generation.
pub struct WaveAnim {
    enabled: bool,
    stop_prefill: Arc<AtomicBool>,
    prefill_thread: Option<JoinHandle<()>>,
    t_decode: Option<Instant>,
    last_draw: Instant,
    frame: usize,
    tokens: usize,
}

impl WaveAnim {
    pub fn start(prompt_tokens: usize) -> Self {
        let enabled = use_color_err();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = if enabled {
            let stop_c = Arc::clone(&stop);
            Some(std::thread::spawn(move || {
                let t0 = Instant::now();
                let mut step = 0usize;
                while !stop_c.load(Ordering::Relaxed) {
                    let bar = sliding_bar(step, true);
                    let secs = t0.elapsed().as_secs_f32();
                    eprint!(
                        "\r  {bar}  {}prefill{} {}{prompt_tokens} tok{}  {}{secs:.1}s{}\x1b[K",
                        fg(ORANGE, true),
                        rst(true),
                        fg(WHITE, true),
                        rst(true),
                        fg(DIM, true),
                        rst(true),
                    );
                    let _ = std::io::stderr().flush();
                    step = step.wrapping_add(1);
                    std::thread::sleep(Duration::from_millis(65));
                }
            }))
        } else {
            None
        };
        Self {
            enabled,
            stop_prefill: stop,
            prefill_thread: handle,
            t_decode: None,
            last_draw: Instant::now() - Duration::from_secs(1),
            frame: 0,
            tokens: 0,
        }
    }

    fn stop_prefill_thread(&mut self) {
        if !self.stop_prefill.swap(true, Ordering::SeqCst) {
            if let Some(h) = self.prefill_thread.take() {
                let _ = h.join();
            }
        }
    }

    pub fn tick(&mut self, phase: &str) {
        self.tokens += 1;
        if !self.enabled {
            return;
        }
        if self.t_decode.is_none() {
            self.stop_prefill_thread();
            self.t_decode = Some(Instant::now());
        }
        if self.last_draw.elapsed() < Duration::from_millis(55) {
            return;
        }
        self.last_draw = Instant::now();
        self.frame = self.frame.wrapping_add(1);
        let dt = self.t_decode.unwrap().elapsed().as_secs_f32().max(1e-3);
        let tps = self.tokens as f32 / dt;
        let pcol = if phase == "thinking" { MUTED } else { ORANGE };
        let bar = sliding_bar(self.frame, true);
        eprint!(
            "\r  {bar}  {}{phase}{}  {}{} tok{}  {}{tps:.1} t/s{}\x1b[K",
            fg(pcol, true),
            rst(true),
            fg(WHITE, true),
            self.tokens,
            rst(true),
            fg(MUTED, true),
            rst(true),
        );
        let _ = std::io::stderr().flush();
    }

    pub fn finish(mut self) {
        self.stop_prefill_thread();
        clear_line();
    }
}

impl Drop for WaveAnim {
    fn drop(&mut self) {
        self.stop_prefill_thread();
    }
}

/// Compact text summary for CLI chat / bench / ppl (no ASCII art).
pub fn model_card(info: &ModelInfo, load_secs: f32, fmt_key: &str, gpu_name: &str) {
    let col = use_color_err();
    let vram_note = if info.host_layers == 0 {
        format!("{}all on gpu{}", fg(MUTED, col), rst(col))
    } else {
        format!("{}{} in ram{}", fg(ORANGE_HI, col), info.host_layers, rst(col))
    };
    eprintln!(
        "\n  {}llm-rs{}  {}{}{} {}({} · {:.1}B · {load_secs:.1}s){}",
        fg(ORANGE, col),
        rst(col),
        fg(WHITE, col),
        info.name,
        rst(col),
        fg(MUTED, col),
        info.quant,
        info.n_params as f64 / 1e9,
        rst(col),
    );
    eprintln!(
        "  {}{}{} {}· {:.1} GB{} ({vram_note})  {}· ctx {} · {} · {}{}\n",
        fg(MUTED, col),
        short_gpu_name(gpu_name),
        rst(col),
        fg(DIM, col),
        info.vram_bytes as f64 / 1e9,
        rst(col),
        fg(DIM, col),
        info.ctx,
        info.kv_type,
        fmt_key,
        rst(col),
    );
}

/// Top banner for `llm-rs serve`: shaded orange Ferris side-by-side with server status.
pub fn serve_summary(
    info: &ModelInfo,
    load_secs: f32,
    addr: &str,
    status_addr: Option<&str>,
    model_id: &str,
    fmt_key: &str,
    gpu_name: &str,
) {
    let col = use_color_err();
    let ver = env!("CARGO_PKG_VERSION");
    let vram_note = if info.host_layers == 0 {
        format!("{}all on gpu{}", fg(MUTED, col), rst(col))
    } else {
        format!("{}{} in ram{}", fg(ORANGE_HI, col), info.host_layers, rst(col))
    };
    let status_line = match status_addr {
        Some(sa) => format!("{}status  http://{sa}{}", fg(DIM, col), rst(col)),
        None => String::new(),
    };
    let right = vec![
        String::new(),
        format!("{}llm-rs{}", fg(ORANGE, col), rst(col)),
        format!("{}http://{addr}/v1{}", fg(WHITE, col), rst(col)),
        status_line,
        format!("{}v{ver}  ·  {}{}", fg(DIM, col), short_gpu_name(gpu_name), rst(col)),
        format!("{}-----------------------------{}", fg(DIM, col), rst(col)),
        String::new(),
        format!("{}model{}   {}{}{} {}({}){}", fg(MUTED, col), rst(col), fg(WHITE, col), model_id, rst(col), fg(MUTED, col), info.quant, rst(col)),
        format!("{}vram{}    {}{:.1} GB{} ({vram_note})", fg(MUTED, col), rst(col), fg(WHITE, col), info.vram_bytes as f64 / 1e9, rst(col)),
        format!("{}ctx{}     {}{} · {} · {}{}", fg(MUTED, col), rst(col), fg(WHITE, col), info.ctx, info.kv_type, fmt_key, rst(col)),
        format!("{}loaded{}  {}{:.1}s · {:.1}B params{}", fg(MUTED, col), rst(col), fg(MUTED, col), load_secs, info.n_params as f64 / 1e9, rst(col)),
    ];

    eprintln!();
    for i in 0..FERRIS_ART.len() {
        let left = render_ferris_row(i, col);
        let r = right.get(i).map(|s| s.as_str()).unwrap_or("");
        if r.is_empty() {
            eprintln!("  {left}");
        } else {
            eprintln!("  {left}    {r}");
        }
    }
    eprintln!();
}

/// Compact one-line request log printed after each completed API call.
pub fn serve_log(endpoint: &str, stream: bool, st: &GenStats, finish: &str) {
    let col = use_color_err();
    let fin_col = match finish {
        "tool_calls" => ORANGE_HI,
        "length" => ORANGE,
        _ => MUTED,
    };
    let cached = if st.reused_tokens > 0 {
        format!(" {}({} cached){}", fg(DIM, col), st.reused_tokens, rst(col))
    } else {
        String::new()
    };
    let mode = if stream { "sse" } else { "json" };
    eprintln!(
        "  {}200{}  {}{endpoint}{}  {}{:>5}{} {}->{} {}{:<4}{} tok{cached}  {}{:.0} pp / {:.1} tg{}  {}{mode}  {}{finish}{}",
        fg(ORANGE, col),
        rst(col),
        fg(MUTED, col),
        rst(col),
        fg(WHITE, col),
        st.prompt_tokens,
        rst(col),
        fg(DIM, col),
        rst(col),
        fg(WHITE, col),
        st.new_tokens,
        rst(col),
        fg(MUTED, col),
        st.prefill_tps,
        st.decode_tps,
        rst(col),
        fg(DIM, col),
        fg(fin_col, col),
        rst(col),
    );
}

pub fn gen_stats(st: &GenStats, host_layers: usize) {
    let col = use_color_err();
    let ram = if host_layers > 0 {
        format!("  {}({host_layers} in ram){}", fg(ORANGE_HI, col), rst(col))
    } else {
        String::new()
    };
    eprintln!(
        "\n  {}{}{} {}->{} {}{} tok  {:.0} pp / {:.1} tg{}{ram}",
        fg(MUTED, col),
        st.prompt_tokens,
        rst(col),
        fg(DIM, col),
        rst(col),
        fg(MUTED, col),
        st.new_tokens,
        st.prefill_tps,
        st.decode_tps,
        rst(col),
    );
    if st.drafted > 0 {
        eprintln!(
            "  {}{} passes, {:.2} tok/pass, {} guesses checked, {} accepted{}",
            fg(DIM, col),
            st.passes,
            st.new_tokens as f32 / st.passes.max(1) as f32,
            st.drafted,
            st.accepted,
            rst(col),
        );
    }
}

pub fn chat_prompt() {
    let col = use_color_out();
    print!("\n  {}>{} ", fg(ORANGE, col), rst(col));
    let _ = std::io::stdout().flush();
}

pub fn chat_bot_prefix() {
    print!("  ");
    let _ = std::io::stdout().flush();
}

pub fn chat_hint() {
    let col = use_color_err();
    eprintln!("  {}/reset  /system <text>  /exit{}", fg(DIM, col), rst(col));
}

pub fn scan_table(dir_label: &str, entries: &[ModelEntry]) {
    let col = use_color_out();
    println!("\n  {}llm-rs{}  {}scan {dir_label}{}\n", fg(ORANGE, col), rst(col), fg(MUTED, col), rst(col));
    if entries.is_empty() {
        println!("  {}no .gguf, .llmrq, or .basalt models found{}\n", fg(MUTED, col), rst(col));
        return;
    }
    println!(
        "  {}{:<34} {:<8} {:<8} {:>8} {:>9} {:>8}{}",
        fg(DIM, col),
        "model",
        "arch",
        "quant",
        "ctx",
        "size",
        "params",
        rst(col),
    );
    println!("  {}{}{}", fg(DIM, col), "-".repeat(81), rst(col));
    for m in entries {
        let qcol = if m.quant == "LLMRQ" { ORANGE } else { MUTED };
        let err = match &m.error {
            Some(e) => format!("  {}{e}{}", fg(ORANGE_HI, col), rst(col)),
            None => String::new(),
        };
        println!(
            "  {}{:<34}{} {:<8} {}{:<8}{} {:>8} {:>6.2} GB {:>6.1}B{err}",
            fg(WHITE, col),
            truncate(&m.name, 34),
            rst(col),
            m.arch,
            fg(qcol, col),
            m.quant,
            rst(col),
            m.ctx_train,
            m.file_bytes as f64 / 1e9,
            m.n_params as f64 / 1e9,
        );
    }
    println!();
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut t: String = s.chars().take(max.saturating_sub(1)).collect();
        t.push('…');
        t
    }
}

pub fn print_help() {
    let col = use_color_out();
    let ver = env!("CARGO_PKG_VERSION");
    println!(
        "\n  {}llm-rs{}  {}v{ver}  local cuda llm engine{}\n",
        fg(ORANGE, col),
        rst(col),
        fg(MUTED, col),
        rst(col),
    );

    let opt = |flag: &str, desc: &str| {
        println!("    {}{:<30}{} {}{desc}{}", fg(WHITE, col), flag, rst(col), fg(MUTED, col), rst(col));
    };

    println!("  {}commands{}", fg(ORANGE, col), rst(col));
    opt("serve PATH", "openai-compatible server (--host, --port, --alias, --status-port)");
    opt("-m, --model PATH [prompt]", "interactive chat or single reply (--bench, --ppl)");
    opt("--convert HF_DIR", "quantize safetensors on gpu (--llmrq, --quant, --basalt)");
    opt("--scan DIR", "list .gguf, .llmrq, and .basalt models in a folder");
    println!();

    println!("  {}options{}", fg(ORANGE, col), rst(col));
    opt("-c, --ctx N", "context length in tokens (default 8192)");
    opt("--kv auto|f16|q8|q4", "kv cache precision (default auto)");
    opt("--sparse F", "llmrquant swiglu skip 0.0..0.8 (default 0.45)");
    opt("--format FMT", "auto, chatml, llama3, mistral, gemma, qwen35, qwen35-nothink");
    opt("--temp / --topp / --topk", "sampling (--greedy for deterministic, --max N)");
    opt("--draft N / -d PATH", "speculative decoding length and optional draft model");
    println!();
}
