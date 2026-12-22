//! llm-rs: run, serve, and convert GGUF / llmrquant models on CUDA.
//!
//!   llm-rs serve PATH [options]                      OpenAI-compatible API server (--host 127.0.0.1 --port 8080 --alias ID)
//!   llm-rs --model PATH [options]                    interactive chat (the default)
//!   llm-rs --model PATH [options] "prompt"           one reply to a prompt, in the model's chat format
//!   llm-rs --model PATH --prompt-file FILE           the file's text sent as is (no chat format)
//!   llm-rs --model PATH --bench                      prefill / decode speed at 512 / 2K / 4K context
//!   llm-rs --model PATH --ppl FILE.txt               perplexity of a text file
//!   llm-rs --model PATH --tokens "text"              token ids and pieces
//!   llm-rs --scan DIR                                list the GGUF models in a folder
//!   llm-rs --convert HF_DIR -o OUT [--quant Q]       convert HF safetensors to GGUF on GPU (Q: q4_k_m, q4_k_s, q5_k_m, q6_k, q8_0, bf16, f16, f32, llmrq, comma-list, or `all`; --cpu for CPU)
//!   llm-rs --convert HF_DIR --llmrq OUT.llmrq        export HF safetensors to llmrquant v1 (.llmrq) on GPU (4.25 bpw LQ4_64 + transposed sparse SwiGLU)
//!   llm-rs --convert HF_DIR --basalt OUT.basalt      export HF safetensors to Basalt v2 NVFP4 pack on GPU (--head nvfp4|fp8, default nvfp4; --no-vision)
//!
//! Options: --ctx N (context tokens, default 8192) · --kv auto|f16|q8|q4 · --sparse F (llmrquant SwiGLU skip 0.0..0.8, default 0.45 for .llmrq) · --format auto|chatml|
//! mistral|mistral-v7|llama3|llama2|alpaca|vicuna|gemma|qwen35|qwen35-nothink|qwen4 · --system TEXT · --temp T · --max N ·
//! --seed S (--max N: reply length limit, default 0 = none) · --greedy · --stop TEXT · --draft N (tokens guessed ahead, 0 = off, default 7) · --draft-model PATH (a small model with the
//! same vocabulary that makes the guesses) · --draft-p P (it stops guessing below this top
//! probability, default 0.3) · --rep / --rep-window / --dry / --topk / --topp / --minp /
//! --smooth / --smooth-curve (sampler) · --raw (prompt sent without a chat format).
//!
//! In chat: /reset clears the conversation, /system TEXT sets the system prompt, /exit quits.
use llm_rs::err::Result;
use llm_rs::{anyhow, bail};
use llm_rs::gpu::Gpu;
use llm_rs::llm::*;
use llm_rs::template::{Fmt, Turn};
use llm_rs::ui;
use std::io::{BufRead, Write};
use std::path::PathBuf;

fn main() -> Result<()> {
    ui::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        ui::print_help();
        return Ok(());
    }
    let mut model = None;
    let mut draft_model: Option<PathBuf> = None;
    let mut dflash_model: Option<PathBuf> = None;
    let mut opts = LoadOpts { ctx: 8192, ..LoadOpts::default() };
    // no reply limit by default (0): it runs until the model ends it or the context is full
    let mut sp = SampleParams { max_tokens: 0, ..SampleParams::default() };
    let mut prompt = None;
    let (mut bench, mut ppl, mut tokens, mut scan, mut raw) = (false, None, false, None, false);
    let mut bench_spec = false;
    let mut check_mega = false;
    let mut check_fuse = false;
    let mut serve_mode = false;
    let mut serve_host = String::from("127.0.0.1");
    let mut serve_port: u16 = 8080;
    let mut status_host = String::from("127.0.0.1");
    let mut status_port: Option<u16> = None;
    let mut status_token: Option<String> = std::env::var("LLMRS_STATUS_TOKEN").ok().filter(|s| !s.is_empty());
    let mut models_dir: Option<PathBuf> = None;
    let mut serve_alias: Option<String> = None;
    let mut convert_dir: Option<PathBuf> = None;
    let mut convert_out: Option<PathBuf> = None;
    let mut convert_llmrq: Option<PathBuf> = None;
    let mut convert_llmrq3: Option<PathBuf> = None;
    let mut convert_basalt: Option<PathBuf> = None;
    let mut convert_head = String::from("nvfp4");
    let mut convert_no_vision = false;
    let mut convert_quant = String::from("q4_k_m");
    let mut convert_name: Option<String> = None;
    let mut convert_cpu = false;
    let mut fmt = Fmt::Auto;
    let mut system = String::new();
    let mut i = 0;
    let val = |i: &mut usize| -> Result<String> {
        *i += 1;
        args.get(*i).cloned().ok_or_else(|| anyhow!("missing value for {}", args[*i - 1]))
    };
    while i < args.len() {
        match args[i].as_str() {
            "serve" if i == 0 => serve_mode = true,
            "--serve" => serve_mode = true,
            "--host" => serve_host = val(&mut i)?,
            "--port" | "-p" => serve_port = val(&mut i)?.parse()?,
            "--status-host" => status_host = val(&mut i)?,
            "--status-port" => status_port = Some(val(&mut i)?.parse()?),
            "--status-token" => {
                let t = val(&mut i)?;
                status_token = if t.is_empty() { None } else { Some(t) };
            }
            "--models-dir" => models_dir = Some(PathBuf::from(val(&mut i)?)),
            "--alias" => serve_alias = Some(val(&mut i)?),
            "--model" | "-m" => model = Some(PathBuf::from(val(&mut i)?)),
            "--ctx" | "-c" => opts.ctx = val(&mut i)?.parse()?,
            "--kv" => {
                opts.kv = match val(&mut i)?.as_str() {
                    "f16" => KvType::F16,
                    "q8" => KvType::Q8,
                    "q4" => KvType::Q4,
                    _ => KvType::Auto,
                }
            }
            "--rope-scale" => opts.rope_scale = Some(val(&mut i)?.parse()?),
            "--sparse" => opts.sparse = Some(val(&mut i)?.parse()?),
            "--format" => {
                let f = val(&mut i)?;
                fmt = Fmt::parse(&f).ok_or_else(|| anyhow!("unknown --format {f}"))?;
            }
            "--system" => system = val(&mut i)?.replace("\\n", "\n"),
            "--temp" => sp.temperature = val(&mut i)?.parse()?,
            "--max" => sp.max_tokens = val(&mut i)?.parse()?,
            "--seed" => sp.seed = val(&mut i)?.parse()?,
            "--greedy" => {
                sp.temperature = 0.0;
                sp.rep_penalty = 1.0;
                sp.dry_multiplier = 0.0;
                sp.stutter = 0.0;
            }
            "--stop" => sp.stop.push(val(&mut i)?.replace("\\n", "\n")),
            "--draft" => sp.draft = val(&mut i)?.parse()?,
            "--draft-model" | "-d" => draft_model = Some(PathBuf::from(val(&mut i)?)),
            "--dflash" => dflash_model = Some(PathBuf::from(val(&mut i)?)),
            "--draft-p" => sp.draft_min_p = val(&mut i)?.parse()?,
            "--prompt-file" => {
                prompt = Some(std::fs::read_to_string(val(&mut i)?)?);
                raw = true;
            }
            "--rep" => sp.rep_penalty = val(&mut i)?.parse()?,
            "--rep-window" => sp.rep_window = val(&mut i)?.parse()?,
            "--dry" => sp.dry_multiplier = val(&mut i)?.parse()?,
            "--topk" => sp.top_k = val(&mut i)?.parse()?,
            "--topp" => sp.top_p = val(&mut i)?.parse()?,
            "--minp" => sp.min_p = val(&mut i)?.parse()?,
            "--smooth" => sp.smoothing = val(&mut i)?.parse()?,
            "--smooth-curve" => sp.smoothing_curve = val(&mut i)?.parse()?,
            "--exp" => llm_rs::llm::exp::enable(&val(&mut i)?),
            "--bench" => bench = true,
            "--bench-spec" => bench_spec = true,
            "--check-mega" => check_mega = true,
            "--check-fuse" => check_fuse = true,
            "--ppl" => ppl = Some(PathBuf::from(val(&mut i)?)),
            "--tokens" => tokens = true,
            "--raw" => raw = true,
            "--scan" => scan = Some(PathBuf::from(val(&mut i)?)),
            "--convert" => convert_dir = Some(PathBuf::from(val(&mut i)?)),
            "--out" | "-o" => convert_out = Some(PathBuf::from(val(&mut i)?)),
            "--llmrq" => convert_llmrq = Some(PathBuf::from(val(&mut i)?)),
            "--llmrq3" => convert_llmrq3 = Some(PathBuf::from(val(&mut i)?)),
            "--basalt" => convert_basalt = Some(PathBuf::from(val(&mut i)?)),
            "--head" => convert_head = val(&mut i)?,
            "--no-vision" => convert_no_vision = true,
            "--quant" | "-q" => convert_quant = val(&mut i)?,
            "--name" => convert_name = Some(val(&mut i)?),
            "--cpu" => convert_cpu = true,
            s if s.starts_with("--") => bail!("unknown option {s} (see --help)"),
            s if serve_mode && model.is_none() => model = Some(PathBuf::from(s)),
            s => prompt = Some(s.replace("\\n", "\n")),
        }
        i += 1;
    }
    if let Some(in_dir) = convert_dir {
        if let Some(llmrq_out) = convert_llmrq {
            return llm_rs::convert::convert_hf_to_ggufs(&llm_rs::convert::ConvertMultiOpts {
                input_dir: in_dir,
                targets: vec![(llm_rs::convert::QuantRecipe::LLMRQ, llmrq_out)],
                model_name: convert_name,
                use_gpu: !convert_cpu,
            });
        }
        if let Some(llmrq3_out) = convert_llmrq3 {
            return llm_rs::convert::convert_hf_to_ggufs(&llm_rs::convert::ConvertMultiOpts {
                input_dir: in_dir,
                targets: vec![(llm_rs::convert::QuantRecipe::LLMRQ3, llmrq3_out)],
                model_name: convert_name,
                use_gpu: !convert_cpu,
            });
        }
        if let Some(basalt_out) = convert_basalt {
            let head = llm_rs::basalt_export::HeadQuant::parse(&convert_head)?;
            return llm_rs::basalt_export::export_hf_to_basalt(&llm_rs::basalt_export::BasaltExportOpts {
                input_dir: in_dir,
                output_path: basalt_out,
                head,
                model_name: convert_name,
                include_vision: !convert_no_vision,
            });
        }
        let recipes = llm_rs::convert::QuantRecipe::parse_list(&convert_quant)?;
        let base_stem = in_dir
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .trim_end_matches("-hf")
            .to_string();
        let targets: Vec<(llm_rs::convert::QuantRecipe, PathBuf)> = if recipes.len() == 1 {
            let r = recipes[0];
            let ext = if r.is_llmrq() { "llmrq" } else { "gguf" };
            let p = match convert_out {
                Some(ref o) if o.is_dir() => o.join(format!("{base_stem}-{}.{ext}", r.name())),
                Some(o) => o,
                None => in_dir.with_file_name(format!("{base_stem}-{}.{ext}", r.name())),
            };
            vec![(r, p)]
        } else {
            let out_dir = convert_out.unwrap_or_else(|| in_dir.parent().unwrap_or(in_dir.as_path()).to_path_buf());
            recipes
                .into_iter()
                .map(|r| {
                    let ext = if r.is_llmrq() { "llmrq" } else { "gguf" };
                    (r, out_dir.join(format!("{base_stem}-{}.{ext}", r.name())))
                })
                .collect()
        };
        return llm_rs::convert::convert_hf_to_ggufs(&llm_rs::convert::ConvertMultiOpts {
            input_dir: in_dir,
            targets,
            model_name: convert_name,
            use_gpu: !convert_cpu,
        });
    }
    if let Some(d) = scan {
        ui::scan_table(&d.display().to_string(), &scan_models(&d));
        return Ok(());
    }
    let model = match model {
        Some(p) => p,
        None if serve_mode && models_dir.is_some() => {
            let dir = models_dir.as_ref().unwrap();
            scan_models(dir)
                .into_iter()
                .find(|e| e.error.is_none())
                .map(|e| e.path)
                .ok_or_else(|| anyhow!("no valid .llmrq or .gguf models in {}", dir.display()))?
        }
        None => bail!("--model PATH required (see --help)"),
    };
    if sp.max_tokens == 0 {
        sp.max_tokens = if opts.ctx == 0 { 1 << 20 } else { opts.ctx };
    }

    let g = Gpu::new()?;
    let exps = if std::env::var_os("LLMRS_VERBOSE").is_some() {
        llm_rs::llm::exp::active()
    } else {
        llm_rs::llm::exp::active_extra()
    };
    if !exps.is_empty() {
        eprintln!("  experiments on: {}", exps.join(", "));
    }
    let mut dflash: Option<llm_rs::llm::dflash2::DFlash2> = match &dflash_model {
        Some(p) => Some(llm_rs::llm::dflash2::DFlash2::load(&g, p)?),
        None => None,
    };
    let draft = match &draft_model {
        Some(p) if dflash.is_none() && llm_rs::llm::dflash2::DFlash2::is_dflash2_file(p) => {
            dflash = Some(llm_rs::llm::dflash2::DFlash2::load(&g, p)?);
            None
        }
        Some(p) => {
            let d = Llm::load(&g, p, &LoadOpts { ctx: opts.ctx, lean: true, ..LoadOpts::default() }, &mut |_| {})?;
            eprintln!("  draft {} ({:.2} GB vram)", d.info().name, d.info().vram_bytes as f64 / 1e9);
            Some(d)
        }
        None => None,
    };
    let t0 = std::time::Instant::now();
    let mut last_pct = -1i32;
    let mut llm = Llm::load(&g, &model, &opts, &mut |f| {
        let p = (f * 100.0) as i32;
        if p != last_pct {
            last_pct = p;
            ui::progress("loading", f, model.file_name().and_then(|s| s.to_str()).unwrap_or(""));
        }
    })?;
    ui::progress_done();
    if let Some(d) = draft {
        llm.set_draft(d)?;
    }
    if let Some(df) = dflash {
        llm.set_dflash(df)?;
    }
    let info = llm.info().clone();
    let fmt = fmt.resolve(info.chat_template.as_deref());
    let load_secs = t0.elapsed().as_secs_f32();

    if serve_mode {
        let model_id = serve_alias.unwrap_or_else(|| {
            model
                .file_stem()
                .and_then(|s| s.to_str())
                .map(String::from)
                .unwrap_or_else(|| info.name.clone())
        });
        let resolved_status_port = status_port.unwrap_or_else(|| serve_port.saturating_add(1));
        return llm_rs::server::serve(
            &g,
            llm,
            &llm_rs::server::ServeOpts {
                host: serve_host,
                port: serve_port,
                status_host,
                status_port: resolved_status_port,
                status_token,
                model_id,
                fmt,
                models_dir,
                load_opts: opts,
                default_system: system,
                base_params: sp,
                load_secs,
                gpu_name: g.name.clone(),
            },
        );
    }

    ui::model_card(&info, load_secs, fmt.key(), &g.name);

    if tokens {
        let t = llm.tokenize(prompt.as_deref().unwrap_or(""), true);
        println!("{t:?}");
        for &id in &t {
            print!("[{}]", String::from_utf8_lossy(llm.tok.piece(id)));
        }
        println!();
        return Ok(());
    }
    if let Some(f) = ppl {
        let text = std::fs::read_to_string(f)?;
        let t = llm.tokenize(&text, true);
        let t0 = std::time::Instant::now();
        let p = llm.perplexity(&g, &t)?;
        println!("perplexity {p:.4} over {} tokens ({:.1}s)", t.len().min(info.ctx), t0.elapsed().as_secs_f32());
        return Ok(());
    }
    if check_fuse {
        let t = llm.tokenize(&"The history of the city is long and full of surprising turns. ".repeat(60), true);
        return llm.check_exp(&g, &t[..400], "fuse");
    }
    if check_mega {
        let t = llm.tokenize(&"The history of the city is long and full of surprising turns. ".repeat(60), true);
        return llm.check_mega(&g, &t[..400]);
    }
    if bench_spec {
        let t = llm.tokenize(&"The history of the city is long and full of surprising turns. ".repeat(60), true);
        llm.check_spec(&g, &t[..300])?;
        return llm.bench_spec(&g, &t[..512]);
    }
    if bench {
        let base = "The history of the city is long and full of surprising turns. ";
        let need = info.ctx.min(4096);
        let mut text = String::new();
        while llm.count_tokens(&text) < need {
            text.push_str(base);
        }
        let all = llm.tokenize(&text, true);
        let (free, _) = g.mem_info();
        println!("VRAM: model {:.2} GB, device free now {:.2} GB", info.vram_bytes as f64 / 1e9, free as f64 / 1e9);
        for &n in &[512usize, 2048, 4096, 512] {
            let n = n.min(info.ctx - 130);
            let (pp, tg) = llm.bench(&g, &all[..n], 128)?;
            let i = llm.info();
            println!("ctx {n:5}: prefill {pp:8.1} tok/s ({:.2} s)   decode {tg:6.2} tok/s   (VRAM {:.2} GB, {} layers in RAM)", n as f32 / pp, i.vram_bytes as f64 / 1e9, i.host_layers);
        }
        return Ok(());
    }

    let tpl = fmt.tpl();
    sp.stop.extend(tpl.stops.iter().cloned());
    match prompt {
        // one reply
        Some(p) => {
            let text = if raw { p } else { tpl.build(&system, &[Turn { user: true, text: p }]) };
            reply(&g, &mut llm, &text, &sp)?;
            Ok(())
        }
        None => chat(&g, &mut llm, &tpl, system, &sp),
    }
}

/// Generates and streams one reply to `text` (the whole prompt); returns it.
fn reply(g: &Gpu, llm: &mut Llm, text: &str, sp: &SampleParams) -> Result<String> {
    let ids = llm.tokenize(text, true);
    let mut out = std::io::stdout();
    // watchdog: if decoding crawls (< 3 tok/s after 8 pieces) VRAM is almost certainly being
    // paged by Windows; stop instead of hanging the machine
    let (mut n_cb, mut t_first, mut crawled) = (0usize, None, false);
    let (r, st) = llm.generate(g, &ids, sp, &mut |t| {
        print!("{t}");
        let _ = out.flush();
        n_cb += 1;
        let t0 = *t_first.get_or_insert_with(std::time::Instant::now);
        if n_cb >= 9 && (n_cb - 1) as f32 / t0.elapsed().as_secs_f32() < 3.0 {
            crawled = true;
            return false;
        }
        true
    })?;
    println!();
    if crawled {
        bail!("decode is crawling (< 3 tok/s): VRAM is probably being paged to system RAM; free VRAM or use a smaller --ctx");
    }
    ui::gen_stats(&st, llm.info().host_layers);
    Ok(r)
}

/// Interactive chat loop; drops oldest turns when needed to stay within context.
fn chat(g: &Gpu, llm: &mut Llm, tpl: &llm_rs::template::Tpl, mut system: String, sp: &SampleParams) -> Result<()> {
    let ctx = llm.info().ctx;
    let mut turns: Vec<Turn> = Vec::new();
    ui::chat_hint();
    let stdin = std::io::stdin();
    loop {
        ui::chat_prompt();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => return Ok(()),
            "/reset" => {
                turns.clear();
                llm.reset_cache();
                eprintln!("  conversation cleared");
                continue;
            }
            _ if line.starts_with("/system") => {
                system = line["/system".len()..].trim().to_string();
                eprintln!("  system prompt updated");
                continue;
            }
            _ => {}
        }
        turns.push(Turn { user: true, text: line.to_string() });
        let mut text = tpl.build(&system, &turns);
        while turns.len() > 1 && llm.count_tokens(&text) + sp.max_tokens.min(2048) + 16 > ctx {
            turns.drain(..2.min(turns.len() - 1));
            text = tpl.build(&system, &turns);
        }
        println!();
        ui::chat_bot_prefix();
        let r = reply(g, llm, &text, sp)?;
        turns.push(Turn { user: false, text: r.trim().to_string() });
    }
}
