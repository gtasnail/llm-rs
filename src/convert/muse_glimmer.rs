//! HuggingFace Muse-Glimmer (`MuseGlimmerForConditionalGeneration`, `MuseGlimmerForCausalLM`)
//! -> `muse-glimmer` GGUF / llmrquant.
//!
//! Per-layer sandwich norms fold `+1.0` (GemmaRMSNorm), while the final `norm.weight` has no
//! offset. Q/K RMSNorms are weightless in HF with query pre-scale `qk_scale_factor` folded into
//! synthesized `attn_q_norm.weight` / `attn_k_norm.weight`. Vision weights are skipped.
use super::*;

pub(super) fn is_muse_glimmer(archs: &[&str]) -> bool {
    archs.iter().any(|a| {
        matches!(
            *a,
            "MuseGlimmerForConditionalGeneration"
                | "MuseGlimmerForCausalLM"
                | "MuseGlimmerTextModel"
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
        tcfg.get(k)
            .or_else(|| cfg_root.get(k))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| anyhow!("config.json missing '{k}'"))
    };
    let f = |k: &str, def: f64| -> f64 {
        tcfg.get(k)
            .or_else(|| cfg_root.get(k))
            .and_then(|v| v.as_f64())
            .unwrap_or(def)
    };

    let d = u("hidden_size")?;
    let n_layer = u("num_hidden_layers")?;
    let ff = u("intermediate_size")?;
    let nh = u("num_attention_heads")?;
    let nkv = u("num_key_value_heads")?;
    let hd = u("head_dim").unwrap_or(d / nh);
    let vocab = u("vocab_size")?;
    let ctx_len = u("max_position_embeddings").unwrap_or(131072);
    let eps = f("rms_norm_eps", 1e-5) as f32;
    let post_norm_eps = f("post_norm_eps", 1e-8) as f32;
    let qk_scale = f("qk_scale_factor", 1.0) as f32;
    let logit_scale = f("output_multiplier", 1.0) as f32;
    let softcap = f("final_logit_softcapping", 0.0) as f32;
    let sliding_window = u("sliding_window").unwrap_or(2048);
    let rope_theta = tcfg
        .get("rope_parameters")
        .or_else(|| tcfg.get("rope_scaling"))
        .and_then(|r| r.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| f("rope_theta", 500_000.0)) as f32;
    let tie_emb = tcfg
        .get("tie_word_embeddings")
        .or_else(|| cfg_root.get("tie_word_embeddings"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let swa_layers: Vec<bool> = match tcfg.get("layer_types").and_then(|v| v.as_array()) {
        Some(a) if a.len() == n_layer => a.iter().map(|v| v.as_str() == Some("sliding_attention")).collect(),
        Some(a) => bail!("layer_types len {} != num_hidden_layers {n_layer}", a.len()),
        None => (0..n_layer).map(|i| i % 4 != 3).collect(),
    };
    let rope_layers: Vec<bool> = match tcfg.get("layer_rope_theta").and_then(|v| v.as_array()) {
        Some(a) if a.len() == n_layer => a.iter().map(|v| v.as_f64().unwrap_or(0.0) > 0.0).collect(),
        _ => swa_layers.clone(),
    };

    let n_swa = swa_layers.iter().filter(|&&b| b).count();
    let n_rope = rope_layers.iter().filter(|&&b| b).count();
    eprintln!(
        "[convert] Muse-Glimmer text: {n_layer} layers (swa {n_swa}, full {}, rope {n_rope}, nope {}), D={d}, FF={ff}, heads={nh}/{nkv}x{hd}, vocab={vocab}",
        n_layer - n_swa,
        n_layer - n_rope,
    );

    let eot_id = tok.tokens.iter().position(|t| t == "<|eot|>").map(|i| i as u32);
    let bos_id = tok
        .bos
        .or_else(|| tcfg.get("bos_token_id").or_else(|| cfg_root.get("bos_token_id")).and_then(|v| v.as_u64()).map(|v| v as u32));

    let a = "muse-glimmer";
    let k = |s: &str| format!("{a}.{s}");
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
    kv.extend([
        (k("block_count"), KvVal::U32(n_layer as u32)),
        (k("context_length"), KvVal::U32(ctx_len as u32)),
        (k("embedding_length"), KvVal::U32(d as u32)),
        (k("feed_forward_length"), KvVal::U32(ff as u32)),
        (k("attention.head_count"), KvVal::U32(nh as u32)),
        (k("attention.head_count_kv"), KvVal::U32(nkv as u32)),
        (k("attention.key_length"), KvVal::U32(hd as u32)),
        (k("attention.value_length"), KvVal::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), KvVal::F32(eps)),
        (k("attention.post_norm_rms_epsilon"), KvVal::F32(post_norm_eps)),
        (k("attention.sliding_window"), KvVal::U32(sliding_window as u32)),
        (k("attention.sliding_window_layers"), KvVal::ArrBool(swa_layers)),
        (k("rope.dimension_count"), KvVal::U32(hd as u32)),
        (k("rope.freq_base"), KvVal::F32(rope_theta)),
        (k("rope.layers"), KvVal::ArrBool(rope_layers)),
        (k("logit_scale"), KvVal::F32(logit_scale)),
        (k("final_logit_softcapping"), KvVal::F32(softcap)),
        (k("vocab_size"), KvVal::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), KvVal::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), KvVal::Str("gpt-4o".into())),
        ("tokenizer.ggml.tokens".into(), KvVal::ArrStr(tok.tokens)),
        ("tokenizer.ggml.token_type".into(), KvVal::ArrI32(tok.token_types)),
        ("tokenizer.ggml.merges".into(), KvVal::ArrStr(tok.merges)),
        ("tokenizer.ggml.eos_token_id".into(), KvVal::U32(tok.eos)),
        ("tokenizer.ggml.padding_token_id".into(), KvVal::U32(tok.pad)),
        ("tokenizer.ggml.add_bos_token".into(), KvVal::Bool(true)),
    ]);
    if let Some(b) = bos_id {
        kv.push(("tokenizer.ggml.bos_token_id".into(), KvVal::U32(b)));
    }
    if let Some(eot) = eot_id {
        kv.push(("tokenizer.ggml.eot_token_id".into(), KvVal::U32(eot)));
    }
    if let Some(t) = tok.template {
        kv.push(("tokenizer.chat_template".into(), KvVal::Str(t)));
    }

    let mut plan: Vec<PlannedSource> = Vec::new();
    let mut add = |gguf_name: String, dims: Vec<u64>, role: TensorRole, src: TensorSource| {
        plan.push(PlannedSource { gguf_name, dims, role, src });
    };

    add(
        "token_embd.weight".into(),
        vec![d as u64, vocab as u64],
        TensorRole::TokenEmbd,
        TensorSource::Stream2D {
            hf_name: format!("{prefix}embed_tokens.weight"),
            nrows: vocab,
            cols: d,
        },
    );

    let qd = nh * hd;
    let kvd = nkv * hd;
    for il in 0..n_layer {
        let lp = format!("{prefix}layers.{il}.");
        let bp = format!("blk.{il}.");

        add(
            format!("{bp}attn_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}input_layernorm.weight"), add_one: true },
        );
        add(
            format!("{bp}attn_post_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}post_attention_layernorm.weight"), add_one: true },
        );
        add(
            format!("{bp}ffn_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}pre_feedforward_layernorm.weight"), add_one: true },
        );
        add(
            format!("{bp}ffn_post_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}post_feedforward_layernorm.weight"), add_one: true },
        );
        add(
            format!("{bp}attn_q_norm.weight"),
            vec![hd as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::ConstF32(vec![qk_scale; hd]),
        );
        add(
            format!("{bp}attn_k_norm.weight"),
            vec![hd as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::ConstF32(vec![1.0; hd]),
        );

        add(
            format!("{bp}attn_q.weight"),
            vec![d as u64, qd as u64],
            TensorRole::AttnQ,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.q_proj.weight"), nrows: qd, cols: d },
        );
        add(
            format!("{bp}attn_k.weight"),
            vec![d as u64, kvd as u64],
            TensorRole::AttnK,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.k_proj.weight"), nrows: kvd, cols: d },
        );
        add(
            format!("{bp}attn_v.weight"),
            vec![d as u64, kvd as u64],
            TensorRole::AttnV { i_wv: il, n_wv: n_layer },
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.v_proj.weight"), nrows: kvd, cols: d },
        );
        add(
            format!("{bp}attn_gate.weight"),
            vec![d as u64, qd as u64],
            TensorRole::AttnQ,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.gate_proj.weight"), nrows: qd, cols: d },
        );
        add(
            format!("{bp}attn_output.weight"),
            vec![qd as u64, d as u64],
            TensorRole::AttnOut,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.o_proj.weight"), nrows: d, cols: qd },
        );

        add(
            format!("{bp}ffn_gate.weight"),
            vec![d as u64, ff as u64],
            TensorRole::FfnGate,
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.gate_proj.weight"), nrows: ff, cols: d },
        );
        add(
            format!("{bp}ffn_up.weight"),
            vec![d as u64, ff as u64],
            TensorRole::FfnUp,
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.up_proj.weight"), nrows: ff, cols: d },
        );
        add(
            format!("{bp}ffn_down.weight"),
            vec![ff as u64, d as u64],
            TensorRole::FfnDown { i_layer: il, n_layer },
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.down_proj.weight"), nrows: d, cols: ff },
        );
    }

    // Final norm has no +1 offset in Muse-Glimmer
    add(
        "output_norm.weight".into(),
        vec![d as u64],
        TensorRole::NormOrSsm1D,
        TensorSource::Norm1D { hf_name: format!("{prefix}norm.weight"), add_one: false },
    );
    if !tie_emb || st.has("lm_head.weight") {
        let lm_name = if st.has("lm_head.weight") { "lm_head.weight" } else { "model.lm_head.weight" };
        add(
            "output.weight".into(),
            vec![d as u64, vocab as u64],
            TensorRole::Output,
            TensorSource::Stream2D { hf_name: lm_name.into(), nrows: vocab, cols: d },
        );
    }

    Ok((kv, plan))
}
