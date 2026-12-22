//! HuggingFace Qwen4 MoE (`Qwen4MoeForConditionalGeneration`, e.g. Qwen4-35B-A3B and finetunes)
//! -> `qwen4exp` GGUF / llmrquant, with the tensor names and layouts of llama.cpp's
//! conversion/qwen4exp.py, which is what the engine in src/llm/qwen4.rs reads:
//!
//! * hyper-connection mixers: `hc_{attn,ffn}_norm` (+1), `hc_*_down_inject` = [down ; inject]
//!   rows, `hc_*_up`; the head mixer `output_hc_*` (no inject)
//! * Gated DeltaNet / gated attention exactly as Qwen3.5 (V heads reordered to tiled order)
//! * MoE: `gate_up_proj` [E, 2F, D] split into `ffn_gate_exps` / `ffn_up_exps`, `ffn_down_exps`,
//!   router and shared-expert gate in F32
//! * PLE: the 128 n-gram table shards concatenated into `per_layer_token_embd` (Q8_0), the
//!   45-bit hash constants as u64 arrays (exact)
//!
//! Not written: the MTP head, the QSA indexer (the engine attends densely) and the vision tower.
use super::*;

pub(super) fn is_qwen4(archs: &[&str]) -> bool {
    archs.iter().any(|a| {
        matches!(
            *a,
            "Qwen4MoeForConditionalGeneration" | "Qwen4MoeForCausalLM" | "Qwen4ExpForConditionalGeneration" | "Qwen4ExpForCausalLM"
                | "Qwen4ForConditionalGeneration" | "Qwen4ForCausalLM"
        )
    })
}

pub(super) fn plan(
    dir: &Path,
    st: &Safetensors,
    cfg_root: &Value,
    prefix: &str,
    model_name: String,
    tok: Tok,
) -> Result<(Vec<(String, KvVal)>, Vec<PlannedSource>)> {
    let tcfg = cfg_root.get("text_config").unwrap_or(cfg_root);
    let u = |k: &str| -> Result<usize> {
        tcfg.get(k).and_then(|v| v.as_u64()).map(|v| v as usize).ok_or_else(|| anyhow!("config.json text_config missing '{k}'"))
    };
    let d = u("hidden_size")?;
    let n_layer = u("num_hidden_layers")?;
    let nh = u("num_attention_heads")?;
    let nkv = u("num_key_value_heads")?;
    let hd = u("head_dim")?;
    let vocab = u("vocab_size")?;
    let eps = tcfg.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
    let (hk, hv, nk, nv) = (u("linear_key_head_dim")?, u("linear_value_head_dim")?, u("linear_num_key_heads")?, u("linear_num_value_heads")?);
    let conv_kernel = u("linear_conv_kernel_dim")?;
    let (hc, hc_lr) = (u("hc_count")?, u("hc_lowrank")?);
    let (n_exp, n_used, ff_exp, ff_sh) = (u("num_experts")?, u("num_experts_per_tok")?, u("moe_intermediate_size")?, u("shared_expert_intermediate_size")?);
    let rp = tcfg.get("rope_parameters");
    let rope_theta = rp.and_then(|r| r.get("rope_theta")).and_then(|v| v.as_f64()).unwrap_or(1e7) as f32;
    let partial = rp.and_then(|r| r.get("partial_rotary_factor")).and_then(|v| v.as_f64()).unwrap_or(0.25);
    let n_rot = (hd as f64 * partial).round() as usize;
    let mut mrope: Vec<i32> = rp
        .and_then(|r| r.get("mrope_section"))
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect())
        .unwrap_or_else(|| vec![11, 11, 10]);
    mrope.resize(4, 0);
    let recurrent: Vec<bool> = match tcfg.get("layer_types").and_then(|v| v.as_array()) {
        Some(a) if a.len() == n_layer => a.iter().map(|v| v.as_str() == Some("linear_attention")).collect(),
        Some(a) => bail!("layer_types len {} != num_hidden_layers {n_layer}", a.len()),
        None => (0..n_layer).map(|i| (i + 1) % 4 != 0).collect(),
    };
    // ple_layer_ids is 1-based in the HF config
    let ple_layers: Vec<usize> = tcfg
        .get("ple_layer_ids")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize - 1).collect())
        .unwrap_or_default();
    if ple_layers.len() > 1 {
        bail!("the qwen4 engine takes one PLE layer, config has {ple_layers:?}");
    }
    let eos_ple = match tcfg.get("eos_token_id") {
        Some(Value::Array(a)) => a.last().and_then(|v| v.as_u64()),
        Some(v) => v.as_u64(),
        None => None,
    }
    .ok_or_else(|| anyhow!("text_config.eos_token_id missing (the PLE hash resets on it)"))? as u32;
    eprintln!(
        "[convert] Qwen4 MoE: {n_layer} layers (recr {}), D={d}, hc={hc}x{hc_lr}, heads={nh}/{nkv}x{hd} rot={n_rot}, ssm={nk}/{nv}x{hk}, experts {n_used}/{n_exp}x{ff_exp} + shared {ff_sh}, PLE layers {ple_layers:?}, vocab={vocab}",
        recurrent.iter().filter(|&&r| r).count()
    );

    let a = "qwen4exp";
    let mut kv: Vec<(String, KvVal)> = vec![
        ("general.architecture".into(), KvVal::Str(a.into())),
        ("general.type".into(), KvVal::Str("model".into())),
        ("general.name".into(), KvVal::Str(model_name)),
        ("general.alignment".into(), KvVal::U32(GGUF_ALIGN as u32)),
    ];
    if let Some(bm) = parse_base_model(dir) {
        kv.push(("general.base_model.count".into(), KvVal::U32(1)));
        kv.push(("general.base_model.0.name".into(), KvVal::Str(bm)));
    }
    let k = |s: &str| format!("{a}.{s}");
    kv.extend([
        (k("block_count"), KvVal::U32(n_layer as u32)),
        (k("context_length"), KvVal::U32(tcfg.get("max_position_embeddings").and_then(|v| v.as_u64()).unwrap_or(262144) as u32)),
        (k("embedding_length"), KvVal::U32(d as u32)),
        (k("attention.head_count"), KvVal::U32(nh as u32)),
        (k("attention.head_count_kv"), KvVal::U32(nkv as u32)),
        (k("attention.key_length"), KvVal::U32(hd as u32)),
        (k("attention.value_length"), KvVal::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), KvVal::F32(eps)),
        (k("attention.recurrent_layers"), KvVal::ArrBool(recurrent.clone())),
        (k("full_attention_interval"), KvVal::U32(tcfg.get("full_attention_interval").and_then(|v| v.as_u64()).unwrap_or(4) as u32)),
        (k("rope.dimension_count"), KvVal::U32(n_rot as u32)),
        (k("rope.freq_base"), KvVal::F32(rope_theta)),
        (k("rope.dimension_sections"), KvVal::ArrI32(mrope)),
        (k("ssm.conv_kernel"), KvVal::U32(conv_kernel as u32)),
        (k("ssm.inner_size"), KvVal::U32((nv * hv) as u32)),
        (k("ssm.state_size"), KvVal::U32(hk as u32)),
        (k("ssm.time_step_rank"), KvVal::U32(nv as u32)),
        (k("ssm.group_count"), KvVal::U32(nk as u32)),
        (k("hyper_connection.count"), KvVal::U32(hc as u32)),
        (k("hyper_connection.low_rank"), KvVal::U32(hc_lr as u32)),
        (k("expert_count"), KvVal::U32(n_exp as u32)),
        (k("expert_used_count"), KvVal::U32(n_used as u32)),
        (k("expert_feed_forward_length"), KvVal::U32(ff_exp as u32)),
        (k("expert_shared_feed_forward_length"), KvVal::U32(ff_sh as u32)),
        (k("vocab_size"), KvVal::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), KvVal::Str("qwen4".into())),
        ("tokenizer.ggml.tokens".into(), KvVal::ArrStr(tok.tokens)),
        ("tokenizer.ggml.token_type".into(), KvVal::ArrI32(tok.token_types)),
        ("tokenizer.ggml.merges".into(), KvVal::ArrStr(tok.merges)),
        ("tokenizer.ggml.eos_token_id".into(), KvVal::U32(tok.eos)),
        ("tokenizer.ggml.padding_token_id".into(), KvVal::U32(tok.pad)),
        ("tokenizer.ggml.add_bos_token".into(), KvVal::Bool(false)),
    ]);
    if let Some(b) = tok.bos {
        kv.push(("tokenizer.ggml.bos_token_id".into(), KvVal::U32(b)));
    }
    if let Some(t) = tok.template {
        kv.push(("tokenizer.chat_template".into(), KvVal::Str(t)));
    }

    let mut plan: Vec<PlannedSource> = Vec::new();
    let mut add = |gguf_name: String, dims: Vec<u64>, role: TensorRole, src: TensorSource| {
        plan.push(PlannedSource { gguf_name, dims, role, src });
    };
    let shape = |name: &str| -> Result<Vec<usize>> { Ok(st.info(name)?.shape.clone()) };
    // a whole tensor as rows of its last dimension
    let whole = |name: String| -> Result<(String, usize, usize)> {
        let s = shape(&name)?;
        let rows = s[..s.len() - 1].iter().product();
        Ok((name, 0, rows))
    };
    let rows_of = |parts: Vec<(String, usize, usize)>, cols: usize| TensorSource::Rows { parts, cols };

    add(
        "token_embd.weight".into(),
        vec![d as u64, vocab as u64],
        TensorRole::Q8,
        rows_of(vec![whole(format!("{prefix}embed_tokens.weight"))?], d),
    );

    let hd_mix = hc * d;
    let mixer = |add: &mut dyn FnMut(String, Vec<u64>, TensorRole, TensorSource), gp: &str, hp: &str, inject: bool| -> Result<()> {
        add(format!("{gp}_norm.weight"), vec![hd_mix as u64], TensorRole::NormOrSsm1D, TensorSource::Norm1D { hf_name: format!("{hp}.hc_norm.weight"), add_one: true });
        let mut parts = vec![whole(format!("{hp}.input_mix_weight_down.weight"))?];
        if inject {
            parts.push(whole(format!("{hp}.block_inject_weight.weight"))?);
        }
        let rows: usize = parts.iter().map(|p| p.2).sum();
        let dn = if inject { "down_inject" } else { "down" };
        add(format!("{gp}_{dn}.weight"), vec![hd_mix as u64, rows as u64], TensorRole::Q8, TensorSource::Rows { parts, cols: hd_mix });
        add(format!("{gp}_up.weight"), vec![hc_lr as u64, hd_mix as u64], TensorRole::Q8, TensorSource::Rows { parts: vec![whole(format!("{hp}.input_mix_weight_up.weight"))?], cols: hc_lr });
        Ok(())
    };

    let conv_dim = 2 * nk * hk + nv * hv;
    for il in 0..n_layer {
        let lp = format!("{prefix}layers.{il}.");
        let bp = format!("blk.{il}.");
        mixer(&mut add, &format!("{bp}hc_attn"), &format!("{lp}attn_hyper_connection"), true)?;
        mixer(&mut add, &format!("{bp}hc_ffn"), &format!("{lp}mlp_hyper_connection"), true)?;
        if recurrent[il] {
            add(
                format!("{bp}attn_qkv_gate.weight"),
                vec![d as u64, (conv_dim + nv * hv) as u64],
                TensorRole::Mat6,
                TensorSource::MergeQkvZ { qkv_name: format!("{lp}linear_attn.in_proj_qkv.weight"), z_name: format!("{lp}linear_attn.in_proj_z.weight"), nk, nv, hk, hv, d },
            );
            add(
                format!("{bp}ssm_beta_alpha.weight"),
                vec![d as u64, (2 * nv) as u64],
                TensorRole::SsmBetaAlpha,
                TensorSource::MergeBetaAlpha { b_name: format!("{lp}linear_attn.in_proj_b.weight"), a_name: format!("{lp}linear_attn.in_proj_a.weight"), nk, nv, d },
            );
            add(
                format!("{bp}ssm_conv1d.weight"),
                vec![conv_kernel as u64, conv_dim as u64],
                TensorRole::SsmConv1d,
                TensorSource::SsmConv { hf_name: format!("{lp}linear_attn.conv1d.weight"), nk, nv, hk, hv, kernel: conv_kernel },
            );
            add(format!("{bp}ssm_dt.bias"), vec![nv as u64], TensorRole::NormOrSsm1D, TensorSource::SsmDt { hf_name: format!("{lp}linear_attn.dt_bias"), nk, nv });
            add(format!("{bp}ssm_a"), vec![nv as u64], TensorRole::NormOrSsm1D, TensorSource::SsmA { hf_name: format!("{lp}linear_attn.A_log"), nk, nv });
            add(format!("{bp}ssm_norm.weight"), vec![hv as u64], TensorRole::NormOrSsm1D, TensorSource::Norm1D { hf_name: format!("{lp}linear_attn.norm.weight"), add_one: false });
            add(
                format!("{bp}ssm_out.weight"),
                vec![(nv * hv) as u64, d as u64],
                TensorRole::Mat6,
                TensorSource::SsmOut { hf_name: format!("{lp}linear_attn.out_proj.weight"), nrows: d, nk, nv, hv },
            );
        } else {
            let st2 = |n: &str, rows: usize, cols: usize| TensorSource::Stream2D { hf_name: format!("{lp}self_attn.{n}.weight"), nrows: rows, cols };
            add(format!("{bp}attn_q.weight"), vec![d as u64, (2 * nh * hd) as u64], TensorRole::Mat6, st2("q_proj", 2 * nh * hd, d));
            add(format!("{bp}attn_k.weight"), vec![d as u64, (nkv * hd) as u64], TensorRole::Mat6, st2("k_proj", nkv * hd, d));
            add(format!("{bp}attn_v.weight"), vec![d as u64, (nkv * hd) as u64], TensorRole::Mat6, st2("v_proj", nkv * hd, d));
            add(format!("{bp}attn_output.weight"), vec![(nh * hd) as u64, d as u64], TensorRole::Mat6, st2("o_proj", d, nh * hd));
            add(format!("{bp}attn_q_norm.weight"), vec![hd as u64], TensorRole::NormOrSsm1D, TensorSource::Norm1D { hf_name: format!("{lp}self_attn.q_norm.weight"), add_one: true });
            add(format!("{bp}attn_k_norm.weight"), vec![hd as u64], TensorRole::NormOrSsm1D, TensorSource::Norm1D { hf_name: format!("{lp}self_attn.k_norm.weight"), add_one: true });
        }
        if ple_layers.contains(&il) {
            let pp = format!("{lp}ple.");
            let pk = shape(&format!("{pp}key_proj.weight"))?;
            let pv = shape(&format!("{pp}value_proj.weight"))?;
            add(format!("{bp}ple_key.weight"), vec![pk[1] as u64, pk[0] as u64], TensorRole::Mat6, rows_of(vec![whole(format!("{pp}key_proj.weight"))?], pk[1]));
            add(format!("{bp}ple_value.weight"), vec![pv[1] as u64, pv[0] as u64], TensorRole::Mat6, rows_of(vec![whole(format!("{pp}value_proj.weight"))?], pv[1]));
            for n in ["key", "query", "conv"] {
                let hf = format!("{pp}norm_{n}.weight");
                let len = shape(&hf)?[0];
                add(format!("{bp}ple_norm_{n}.weight"), vec![len as u64], TensorRole::NormOrSsm1D, TensorSource::Norm1D { hf_name: hf, add_one: true });
            }
            let cw = shape(&format!("{pp}conv1d.weight"))?;
            let kk = *cw.last().unwrap();
            add(format!("{bp}ple_conv1d.weight"), vec![kk as u64, cw[0] as u64], TensorRole::SsmConv1d, rows_of(vec![whole(format!("{pp}conv1d.weight"))?], kk));
        }
        // MoE
        add(
            format!("{bp}ffn_gate_inp.weight"),
            vec![d as u64, n_exp as u64],
            TensorRole::NormOrSsm1D,
            rows_of(vec![whole(format!("{lp}mlp.gate.weight"))?], d),
        );
        add(
            format!("{bp}ffn_gate_inp_shexp.weight"),
            vec![d as u64, 1],
            TensorRole::NormOrSsm1D,
            rows_of(vec![whole(format!("{lp}mlp.shared_expert_gate.weight"))?], d),
        );
        let sx = |n: &str| format!("{lp}mlp.shared_expert.{n}.weight");
        add(format!("{bp}ffn_gate_shexp.weight"), vec![d as u64, ff_sh as u64], TensorRole::Mat6, rows_of(vec![whole(sx("gate_proj"))?], d));
        add(format!("{bp}ffn_up_shexp.weight"), vec![d as u64, ff_sh as u64], TensorRole::Mat6, rows_of(vec![whole(sx("up_proj"))?], d));
        add(format!("{bp}ffn_down_shexp.weight"), vec![ff_sh as u64, d as u64], TensorRole::Mat6, rows_of(vec![whole(sx("down_proj"))?], ff_sh));
        let gu = format!("{lp}mlp.experts.gate_up_proj");
        let gs = shape(&gu)?;
        if gs != [n_exp, 2 * ff_exp, d] {
            bail!("{gu}: shape {gs:?}, expected [{n_exp}, {}, {d}]", 2 * ff_exp);
        }
        for (j, nm) in ["ffn_gate_exps", "ffn_up_exps"].iter().enumerate() {
            let parts = (0..n_exp).map(|e| (gu.clone(), e * 2 * ff_exp + j * ff_exp, ff_exp)).collect();
            add(format!("{bp}{nm}.weight"), vec![d as u64, ff_exp as u64, n_exp as u64], TensorRole::Mat4, TensorSource::Rows { parts, cols: d });
        }
        let dn = format!("{lp}mlp.experts.down_proj");
        if shape(&dn)? != [n_exp, d, ff_exp] {
            bail!("{dn}: shape {:?}, expected [{n_exp}, {d}, {ff_exp}]", shape(&dn)?);
        }
        add(format!("{bp}ffn_down_exps.weight"), vec![ff_exp as u64, d as u64, n_exp as u64], TensorRole::Mat4, rows_of(vec![(dn, 0, n_exp * d)], ff_exp));
    }

    // the head: mixer (no inject) + lm_head
    mixer(&mut add, "output_hc", &format!("{prefix}hyper_connection_mixer"), false)?;
    let lm = if st.has("lm_head.weight") { "lm_head.weight".to_string() } else { format!("{prefix}embed_tokens.weight") };
    add("output.weight".into(), vec![d as u64, vocab as u64], TensorRole::Mat6, rows_of(vec![whole(lm)?], d));

    // PLE n-gram table and hash constants
    if let Some(&pl) = ple_layers.first() {
        let pp = format!("{prefix}layers.{pl}.ple.ple_embedding.");
        let n_parts = u("split_ngram_parts")?;
        let mut parts = vec![];
        let mut dim = 0;
        for i in 0..n_parts {
            let name = format!("{pp}ngram_embedding.shard_{i}.weight");
            let s = shape(&name)?;
            dim = s[1];
            parts.push((name, 0, s[0]));
        }
        let rows: usize = parts.iter().map(|p| p.2).sum();
        eprintln!("[convert] PLE table: {n_parts} shards, {rows} x {dim}");
        drop(add);
        plan.push(PlannedSource {
            gguf_name: "per_layer_token_embd.weight".into(),
            dims: vec![dim as u64, rows as u64],
            role: TensorRole::Q8,
            src: TensorSource::Rows { parts, cols: dim },
        });
        kv.extend([
            (k("ple.layers"), KvVal::ArrI32(vec![pl as i32])),
            (k("ple.ngram_size"), KvVal::U32(u("ngram_size")? as u32)),
            (k("ple.heads_per_ngram"), KvVal::U32(u("heads_per_ngram")? as u32)),
            (k("ple.conv_kernel"), KvVal::U32(u("ple_conv_kernel_size")? as u32)),
            (k("ple.eos_token_id"), KvVal::U32(eos_ple)),
            (k("embedding_length_per_layer_input"), KvVal::U32(dim as u32)),
            (k("ple.layer_multipliers"), KvVal::ArrU64(st.read_u64s(&format!("{pp}layer_multipliers"))?)),
            (k("ple.head_offsets"), KvVal::ArrU64(st.read_u64s(&format!("{pp}ngram_heads_offsets"))?)),
            (k("ple.head_vocab_sizes"), KvVal::ArrU64(st.read_u64s(&format!("{pp}ngram_heads_vocab_sizes"))?)),
        ]);
        if let Some(img) = cfg_root.get("image_token_id").and_then(|v| v.as_u64()) {
            kv.push((k("ple.image_token_id"), KvVal::U32(img as u32)));
        }
    }
    Ok((kv, plan))
}
