//! HuggingFace DFlash-2 draft model (`DFlash2DraftModel`) -> `dflash2` GGUF / llmrquant.
//!
//! Shares token embeddings and `lm_head` with the target model. All RMSNorms follow standard
//! Qwen3 convention (no `+1` offset). Dynamic causal conv base kernels stay `F32`, conv
//! projections and candidate-selector codebooks stay `Q8_0`, and main layer weights use the
//! recipe's non-transposed matrix quant (`LQ4_64` for `--llmrq`).
use super::*;

pub(super) fn is_dflash2(archs: &[&str]) -> bool {
    archs.iter().any(|a| matches!(*a, "DFlash2DraftModel" | "DFlashDraftModel"))
}

pub(super) fn plan(
    dir: &Path,
    st: &Safetensors,
    cfg_root: &Value,
    model_name: String,
) -> Result<(Vec<(String, KvVal)>, Vec<PlannedSource>)> {
    let dcfg = cfg_root.get("dflash_config").unwrap_or(cfg_root);
    let u = |k: &str| -> Result<usize> {
        cfg_root
            .get(k)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .ok_or_else(|| anyhow!("config.json missing '{k}'"))
    };
    let du = |k: &str, def: usize| -> usize {
        dcfg.get(k)
            .or_else(|| cfg_root.get(k))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(def)
    };
    let f = |k: &str, def: f64| -> f64 {
        cfg_root.get(k).and_then(|v| v.as_f64()).unwrap_or(def)
    };

    let d = u("hidden_size")?;
    let n_layer = u("num_hidden_layers")?;
    let ff = u("intermediate_size")?;
    let nh = u("num_attention_heads")?;
    let nkv = u("num_key_value_heads")?;
    let hd = u("head_dim").unwrap_or(d / nh);
    let vocab = u("vocab_size")?;
    let eps = f("rms_norm_eps", 1e-5) as f32;
    let sliding_window = du("sliding_window", 2048);
    let rope_theta = cfg_root
        .get("rope_parameters")
        .or_else(|| cfg_root.get("rope_scaling"))
        .and_then(|r| r.get("rope_theta"))
        .and_then(|v| v.as_f64())
        .unwrap_or_else(|| f("rope_theta", 500_000.0)) as f32;

    let block_size = du("block_size", 16);
    let mask_token_id = du("mask_token_id", 0);
    let conv_kernel_size = du("conv_kernel_size", 2);
    let conv_group_size = du("conv_group_size", 16);
    let selector_rank = du("selector_rank", 256);
    let selector_top_k = du("selector_top_k", 16);

    let target_layer_ids: Vec<i32> = dcfg
        .get("target_layer_ids")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect())
        .unwrap_or_default();
    if target_layer_ids.is_empty() {
        bail!("dflash_config.target_layer_ids missing or empty");
    }
    let n_target_cap = target_layer_ids.len();

    let pfx = if st.has("model.fc.weight") { "model." } else { "" };
    if !st.has(&format!("{pfx}fc.weight")) {
        bail!("dflash2 safetensors missing {pfx}fc.weight");
    }

    eprintln!(
        "[convert] DFlash-2 drafter: {n_layer} layers, D={d}, FF={ff}, heads={nh}/{nkv}x{hd}, block={block_size}, target_layers={target_layer_ids:?}, sw={sliding_window}"
    );

    let a = "dflash2";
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
        (k("embedding_length"), KvVal::U32(d as u32)),
        (k("feed_forward_length"), KvVal::U32(ff as u32)),
        (k("attention.head_count"), KvVal::U32(nh as u32)),
        (k("attention.head_count_kv"), KvVal::U32(nkv as u32)),
        (k("attention.key_length"), KvVal::U32(hd as u32)),
        (k("attention.value_length"), KvVal::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), KvVal::F32(eps)),
        (k("attention.sliding_window"), KvVal::U32(sliding_window as u32)),
        (k("rope.dimension_count"), KvVal::U32(hd as u32)),
        (k("rope.freq_base"), KvVal::F32(rope_theta)),
        (k("vocab_size"), KvVal::U32(vocab as u32)),
        (k("block_size"), KvVal::U32(block_size as u32)),
        (k("mask_token_id"), KvVal::U32(mask_token_id as u32)),
        (k("target_layer_ids"), KvVal::ArrI32(target_layer_ids)),
        (k("conv_kernel_size"), KvVal::U32(conv_kernel_size as u32)),
        (k("conv_group_size"), KvVal::U32(conv_group_size as u32)),
        (k("selector_rank"), KvVal::U32(selector_rank as u32)),
        (k("selector_top_k"), KvVal::U32(selector_top_k as u32)),
    ]);

    let mut plan: Vec<PlannedSource> = Vec::new();
    let mut add = |gguf_name: String, dims: Vec<u64>, role: TensorRole, src: TensorSource| {
        plan.push(PlannedSource { gguf_name, dims, role, src });
    };

    let fc_in = n_target_cap * d;
    add(
        "fc.weight".into(),
        vec![fc_in as u64, d as u64],
        TensorRole::Mat4,
        TensorSource::Stream2D { hf_name: format!("{pfx}fc.weight"), nrows: d, cols: fc_in },
    );
    add(
        "hidden_norm.weight".into(),
        vec![d as u64],
        TensorRole::NormOrSsm1D,
        TensorSource::Norm1D { hf_name: format!("{pfx}hidden_norm.weight"), add_one: false },
    );
    add(
        "norm.weight".into(),
        vec![d as u64],
        TensorRole::NormOrSsm1D,
        TensorSource::Norm1D { hf_name: format!("{pfx}norm.weight"), add_one: false },
    );

    let qd = nh * hd;
    let kvd = nkv * hd;
    let n_groups = d / conv_group_size;
    let conv_proj_rows = 2 * conv_kernel_size * n_groups;
    let conv_base_elems = 2 * conv_kernel_size * d;

    for il in 0..n_layer {
        let lp = format!("{pfx}layers.{il}.");
        let bp = format!("blk.{il}.");

        add(
            format!("{bp}attn_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}input_layernorm.weight"), add_one: false },
        );
        add(
            format!("{bp}ffn_norm.weight"),
            vec![d as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}post_attention_layernorm.weight"), add_one: false },
        );
        add(
            format!("{bp}attn_q_norm.weight"),
            vec![hd as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}self_attn.q_norm.weight"), add_one: false },
        );
        add(
            format!("{bp}attn_k_norm.weight"),
            vec![hd as u64],
            TensorRole::NormOrSsm1D,
            TensorSource::Norm1D { hf_name: format!("{lp}self_attn.k_norm.weight"), add_one: false },
        );

        add(
            format!("{bp}attn_q.weight"),
            vec![d as u64, qd as u64],
            TensorRole::Mat4,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.q_proj.weight"), nrows: qd, cols: d },
        );
        add(
            format!("{bp}attn_k.weight"),
            vec![d as u64, kvd as u64],
            TensorRole::Mat4,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.k_proj.weight"), nrows: kvd, cols: d },
        );
        add(
            format!("{bp}attn_v.weight"),
            vec![d as u64, kvd as u64],
            TensorRole::Mat4,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.v_proj.weight"), nrows: kvd, cols: d },
        );
        add(
            format!("{bp}attn_output.weight"),
            vec![qd as u64, d as u64],
            TensorRole::Mat4,
            TensorSource::Stream2D { hf_name: format!("{lp}self_attn.o_proj.weight"), nrows: d, cols: qd },
        );

        let ac_base = format!("{lp}attention_conv.base_kernel");
        if st.has(&ac_base) {
            add(
                format!("{bp}attn_conv_base"),
                vec![conv_base_elems as u64],
                TensorRole::NormOrSsm1D,
                TensorSource::Norm1D { hf_name: ac_base, add_one: false },
            );
            add(
                format!("{bp}attn_conv_proj.weight"),
                vec![d as u64, conv_proj_rows as u64],
                TensorRole::Q8,
                TensorSource::Stream2D {
                    hf_name: format!("{lp}attention_conv.kernel_projection.weight"),
                    nrows: conv_proj_rows,
                    cols: d,
                },
            );
        }

        add(
            format!("{bp}ffn_gate.weight"),
            vec![d as u64, ff as u64],
            TensorRole::Mat4,
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.gate_proj.weight"), nrows: ff, cols: d },
        );
        add(
            format!("{bp}ffn_up.weight"),
            vec![d as u64, ff as u64],
            TensorRole::Mat4,
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.up_proj.weight"), nrows: ff, cols: d },
        );
        add(
            format!("{bp}ffn_down.weight"),
            vec![ff as u64, d as u64],
            TensorRole::Mat4,
            TensorSource::Stream2D { hf_name: format!("{lp}mlp.down_proj.weight"), nrows: d, cols: ff },
        );

        let mc_base = format!("{lp}mlp_conv.base_kernel");
        if st.has(&mc_base) {
            add(
                format!("{bp}mlp_conv_base"),
                vec![conv_base_elems as u64],
                TensorRole::NormOrSsm1D,
                TensorSource::Norm1D { hf_name: mc_base, add_one: false },
            );
            add(
                format!("{bp}mlp_conv_proj.weight"),
                vec![d as u64, conv_proj_rows as u64],
                TensorRole::Q8,
                TensorSource::Stream2D {
                    hf_name: format!("{lp}mlp_conv.kernel_projection.weight"),
                    nrows: conv_proj_rows,
                    cols: d,
                },
            );
        }
    }

    let sel_hp = format!("{pfx}candidate_selector.hidden_projection.weight");
    if st.has(&sel_hp) {
        add(
            "selector.hidden_proj.weight".into(),
            vec![d as u64, selector_rank as u64],
            TensorRole::Q8,
            TensorSource::Stream2D { hf_name: sel_hp, nrows: selector_rank, cols: d },
        );
        add(
            "selector.pred_codebook".into(),
            vec![selector_rank as u64, vocab as u64],
            TensorRole::Q8,
            TensorSource::Stream2D {
                hf_name: format!("{pfx}candidate_selector.predecessor_codebook"),
                nrows: vocab,
                cols: selector_rank,
            },
        );
        add(
            "selector.succ_codebook".into(),
            vec![selector_rank as u64, vocab as u64],
            TensorRole::Q8,
            TensorSource::Stream2D {
                hf_name: format!("{pfx}candidate_selector.successor_codebook"),
                nrows: vocab,
                cols: selector_rank,
            },
        );
    }

    Ok((kv, plan))
}
