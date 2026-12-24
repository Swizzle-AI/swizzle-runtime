//! Deterministic RL / GRPO rollout worker endpoint (`/v1/rl/rollout`) and
//! cryptographic receipt verification endpoint (`/v1/receipts/verify`).
//!
//! Designed for zero train-inference numerical drift with `verl`, Hugging Face
//! `TRL` (`GRPOTrainer`), and `OpenRLHF`: every trajectory in a GRPO group gets
//! a deterministic BLAKE3-derived seed, exact token IDs, exact token logprobs,
//! a canonical trajectory hash, and optional `BLAKE3` + `Ed25519` receipts.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use serde::Deserialize;
use serde_json::{json, Value};

use crate::api::ApiError;
use crate::engine::{Engine, Prompt, Request};
use crate::receipt::Receipt;
use crate::server::{send_json, send_json_with_headers, TraceContext};
use crate::Logprobs;

/// Maximum trajectories allowed in a single GRPO group to bound memory.
const MAX_GROUP_SIZE: usize = 64;
/// Maximum top alternative logprobs returned per token.
const MAX_TOP_LOGPROBS: usize = 20;

fn default_group_size() -> usize {
    1
}

fn default_return_logprobs() -> bool {
    true
}

/// Request payload for `POST /v1/rl/rollout`.
#[derive(Clone, Debug, Deserialize)]
pub struct RolloutRequest {
    /// Raw text prompts. Mutually exclusive with `prompt_ids`.
    #[serde(default)]
    pub prompts: Vec<String>,
    /// Pre-tokenized prompt token IDs (preferred by `verl` / `OpenRLHF`).
    #[serde(default)]
    pub prompt_ids: Vec<Vec<u32>>,
    /// Number of trajectories per prompt (GRPO group size `G`, `1..=64`).
    #[serde(default = "default_group_size")]
    pub group_size: usize,
    /// Maximum tokens to generate per trajectory.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Sampling temperature (`0.0` = greedy bit-exact).
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: Option<f32>,
    /// Base seed for deterministic per-(prompt, group) seed derivation.
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Vec<String>,
    /// Return per-token log-probabilities for KL / PPO / GRPO ratio math.
    #[serde(default = "default_return_logprobs")]
    pub return_logprobs: bool,
    /// Optional number of top alternative logprobs per step (`0..=20`).
    #[serde(default)]
    pub top_logprobs: usize,
    /// Attach a cryptographic receipt + `BLAKE3` receipt hash to each trajectory.
    #[serde(default)]
    pub receipt: bool,
}

/// Request payload for `POST /v1/receipts/verify`.
#[derive(Clone, Debug, Deserialize)]
struct VerifyReceiptRequest {
    receipt: Value,
    #[serde(default)]
    rerun: bool,
}

/// Derives a collision-free deterministic `u64` seed for `(base_seed, prompt_idx, group_idx)`.
pub fn derive_trajectory_seed(base_seed: u64, prompt_idx: usize, group_idx: usize) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(b"swizzle-rl-v1:");
    h.update(&base_seed.to_le_bytes());
    h.update(&(prompt_idx as u64).to_le_bytes());
    h.update(&(group_idx as u64).to_le_bytes());
    let out = h.finalize();
    let bytes = out.as_bytes();
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Canonical `BLAKE3` hex digest covering `(seed, prompt_ids, output_ids)`.
pub fn trajectory_blake3(prompt_ids: &[u32], output_ids: &[u32], seed: u64) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"swizzle-traj-v1:");
    h.update(&seed.to_le_bytes());
    h.update(&(prompt_ids.len() as u64).to_le_bytes());
    for &id in prompt_ids {
        h.update(&id.to_le_bytes());
    }
    h.update(&(output_ids.len() as u64).to_le_bytes());
    for &id in output_ids {
        h.update(&id.to_le_bytes());
    }
    h.finalize().to_hex().to_string()
}

fn validate_rollout_request(req: &RolloutRequest) -> Result<(), ApiError> {
    if req.prompts.is_empty() && req.prompt_ids.is_empty() {
        return Err(ApiError::invalid(
            "provide either `prompts` or `prompt_ids` with at least one prompt",
        ));
    }
    if !req.prompts.is_empty() && !req.prompt_ids.is_empty() {
        return Err(ApiError::invalid(
            "provide either `prompts` or `prompt_ids`, not both",
        ));
    }
    if req.group_size == 0 || req.group_size > MAX_GROUP_SIZE {
        return Err(ApiError::invalid(format!(
            "`group_size` must be between 1 and {MAX_GROUP_SIZE}"
        )));
    }
    if req.top_logprobs > MAX_TOP_LOGPROBS {
        return Err(ApiError::invalid(format!(
            "`top_logprobs` must be at most {MAX_TOP_LOGPROBS}"
        )));
    }
    Ok(())
}

struct PreparedPrompt {
    ids: Vec<u32>,
    prompt: Prompt,
    input_val: Value,
}

struct TrajectoryResult {
    json: Value,
    prompt_tokens: usize,
    cached_tokens: usize,
    generated_tokens: usize,
}

fn run_one_trajectory(
    engine: &Engine,
    req: &RolloutRequest,
    prepared: &PreparedPrompt,
    base_seed: u64,
    prompt_idx: usize,
    group_idx: usize,
) -> Result<TrajectoryResult, ApiError> {
    let encoded_ids = &prepared.ids;
    let prompt_obj = &prepared.prompt;
    let input_val = &prepared.input_val;
    let traj_seed = derive_trajectory_seed(base_seed, prompt_idx, group_idx);
    let mut sampling = engine.default_sampling().clone();
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }
    if let Some(m) = req.min_p {
        sampling.min_p = m;
    }
    sampling.seed = Some(traj_seed);

    let request = Request {
        sampling,
        max_tokens: req.max_tokens,
        stop: req.stop.clone(),
        grammar: None,
        ignore_eos: false,
    };

    let log = req.return_logprobs.then(|| Logprobs::new(req.top_logprobs));
    let c = engine
        .complete_tokens(
            encoded_ids.to_vec(),
            prompt_obj,
            &request,
            log.as_ref(),
            &mut |_, _| true,
        )
        .map_err(|e| ApiError::invalid(e.0))?;

    let token_logprobs: Value = match &log {
        Some(lp) => {
            let entries = lp.range(0, usize::MAX);
            let vals: Vec<f32> = entries.iter().map(|t| t.logprob.max(-9999.0)).collect();
            json!(vals)
        }
        None => Value::Null,
    };

    let traj_hash = trajectory_blake3(&c.prompt_ids, &c.output_ids, traj_seed);
    let ttft_ms = c.timings.prefill.as_secs_f64() * 1000.0;
    let decode_ms = c.timings.decode.as_secs_f64() * 1000.0;
    let tok_s = if c.timings.decode.as_secs_f64() > 0.0 {
        c.completion_tokens as f64 / c.timings.decode.as_secs_f64()
    } else {
        0.0
    };

    let mut traj = json!({
        "group_index": group_idx,
        "seed": traj_seed,
        "text": c.content,
        "finish_reason": c.finish.as_str(),
        "prompt_ids": c.prompt_ids,
        "output_ids": c.output_ids,
        "logprobs": token_logprobs,
        "trajectory_blake3": traj_hash,
        "timings": {
            "ttft_ms": ttft_ms,
            "decode_ms": decode_ms,
            "tokens_per_sec": tok_s,
            "prompt_tokens": c.timings.prompt_tokens,
            "cached_tokens": c.timings.cached_tokens,
            "generated_tokens": c.timings.generated,
        }
    });

    if req.receipt {
        if let Some(receipts) = engine.receipts() {
            let r = receipts
                .make(input_val.clone(), None, &request, &c)
                .map_err(|message| ApiError {
                    status: 500,
                    message,
                })?;
            let text = serde_json::to_string(&r).expect("a receipt serializes");
            let r_hash = blake3::hash(text.as_bytes()).to_hex().to_string();
            engine.record_receipt_issued();
            traj["receipt_hash"] = Value::String(r_hash);
            traj["receipt"] = serde_json::from_str(&text).expect("a receipt parses");
        }
    }

    Ok(TrajectoryResult {
        json: traj,
        prompt_tokens: c.timings.prompt_tokens,
        cached_tokens: c.timings.cached_tokens,
        generated_tokens: c.timings.generated,
    })
}

/// Minimum prompt token length before priming `group_idx = 0` ahead of siblings
/// so Warm Start caches the shared prefix without stalling short prompts.
const PREFIX_PRIME_MIN_TOKENS: usize = 128;

/// Handles `POST /v1/rl/rollout` (and `/rl/rollout`).
///
/// Flattens `(prompt_idx, group_idx)` trajectories across all `Engine` slots
/// (`--parallel N`) so `Convoy` gathers active trajectories into shared GPU
/// weight passes while preserving bit-for-bit identical output (`Invariant 1`).
/// For long prompts (`>= 128` tokens) with `group_size > 1`, `group_idx = 0`
/// primes Warm Start first (in parallel across prompts) so sibling trajectories
/// reuse the cached KV/recurrent prefix.
pub(crate) fn handle_rollout(
    engine: &Engine,
    req: RolloutRequest,
    trace: &TraceContext,
    out: &mut impl Write,
) -> Result<(), ApiError> {
    validate_rollout_request(&req)?;
    if req.receipt && engine.receipts().is_none() {
        return Err(ApiError::invalid("this server does not make receipts"));
    }

    let base_seed = req.seed.unwrap_or(0);
    let wall_start = Instant::now();
    let total_slots = engine.slots().0.max(1);
    let num_prompts = if !req.prompts.is_empty() {
        req.prompts.len()
    } else {
        req.prompt_ids.len()
    };

    let prepared: Vec<PreparedPrompt> = (0..num_prompts)
        .map(|prompt_idx| {
            if !req.prompts.is_empty() {
                let text = req.prompts[prompt_idx].clone();
                let ids = engine.encode(&text);
                let input_val = Value::String(text.clone());
                PreparedPrompt {
                    ids,
                    prompt: Prompt::raw(text),
                    input_val,
                }
            } else {
                let ids = req.prompt_ids[prompt_idx].clone();
                let input_val = json!(ids);
                PreparedPrompt {
                    ids,
                    prompt: Prompt::raw(String::new()),
                    input_val,
                }
            }
        })
        .collect();

    let total_jobs = num_prompts * req.group_size;
    let mut flat_results: Vec<Option<TrajectoryResult>> = (0..total_jobs).map(|_| None).collect();

    let mut phase1_tasks: Vec<(usize, usize)> = Vec::new();
    let mut phase2_tasks: Vec<(usize, usize)> = Vec::new();
    for (p_idx, item) in prepared.iter().enumerate() {
        if req.group_size > 1 && item.ids.len() >= PREFIX_PRIME_MIN_TOKENS {
            phase1_tasks.push((p_idx, 0));
            for g_idx in 1..req.group_size {
                phase2_tasks.push((p_idx, g_idx));
            }
        } else {
            for g_idx in 0..req.group_size {
                phase2_tasks.push((p_idx, g_idx));
            }
        }
    }

    let run_phase = |tasks: &[(usize, usize)],
                     flat_results: &mut [Option<TrajectoryResult>]|
     -> Result<(), ApiError> {
        if tasks.is_empty() {
            return Ok(());
        }
        if total_slots <= 1 || tasks.len() == 1 {
            for &(p_idx, g_idx) in tasks {
                let res = run_one_trajectory(
                    engine,
                    req_ref(&req),
                    &prepared[p_idx],
                    base_seed,
                    p_idx,
                    g_idx,
                )?;
                flat_results[p_idx * req.group_size + g_idx] = Some(res);
            }
            return Ok(());
        }

        let workers = tasks.len().min(total_slots);
        let next_task = AtomicUsize::new(0);
        let out_slots: Mutex<&mut [Option<TrajectoryResult>]> = Mutex::new(flat_results);
        let first_err: Mutex<Option<ApiError>> = Mutex::new(None);

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = next_task.fetch_add(1, Ordering::Relaxed);
                    if idx >= tasks.len() {
                        break;
                    }
                    let (p_idx, g_idx) = tasks[idx];
                    match run_one_trajectory(
                        engine,
                        &req,
                        &prepared[p_idx],
                        base_seed,
                        p_idx,
                        g_idx,
                    ) {
                        Ok(res) => {
                            out_slots.lock().unwrap()[p_idx * req.group_size + g_idx] = Some(res);
                        }
                        Err(e) => {
                            let mut err = first_err.lock().unwrap();
                            if err.is_none() {
                                *err = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
        Ok(())
    };

    run_phase(&phase1_tasks, &mut flat_results)?;
    run_phase(&phase2_tasks, &mut flat_results)?;

    let mut groups = Vec::with_capacity(num_prompts);
    let mut total_trajectories = 0usize;
    let mut total_prompt_tokens = 0usize;
    let mut total_cached_tokens = 0usize;
    let mut total_output_tokens = 0usize;

    let mut flat_iter = flat_results.into_iter();
    for (prompt_idx, item) in prepared.iter().enumerate() {
        let mut trajectories = Vec::with_capacity(req.group_size);
        for _ in 0..req.group_size {
            if let Some(res) = flat_iter.next().flatten() {
                total_trajectories += 1;
                total_prompt_tokens += res.prompt_tokens;
                total_cached_tokens += res.cached_tokens;
                total_output_tokens += res.generated_tokens;
                trajectories.push(res.json);
            }
        }
        groups.push(json!({
            "prompt_index": prompt_idx,
            "prompt_tokens": item.ids.len(),
            "trajectories": trajectories,
        }));
    }

    let elapsed = wall_start.elapsed();
    engine.record_rl_rollout(
        total_trajectories,
        total_prompt_tokens,
        total_cached_tokens,
        total_output_tokens,
        elapsed,
    );

    let wall_secs = elapsed.as_secs_f64();
    let rollout_tok_s = if wall_secs > 0.0 {
        total_output_tokens as f64 / wall_secs
    } else {
        0.0
    };
    let prefix_cache_hit_ratio = if total_prompt_tokens > 0 {
        total_cached_tokens as f64 / total_prompt_tokens as f64
    } else {
        0.0
    };
    let parallel_slots_used = total_slots.min(total_jobs);

    let body = json!({
        "object": "swizzle.rl.rollout_batch",
        "model": engine.name(),
        "backend": engine.backend_name(),
        "base_seed": base_seed,
        "group_size": req.group_size,
        "groups": groups,
        "summary": {
            "total_prompts": num_prompts,
            "total_trajectories": total_trajectories,
            "total_prompt_tokens": total_prompt_tokens,
            "total_cached_tokens": total_cached_tokens,
            "prefix_cache_hit_ratio": prefix_cache_hit_ratio,
            "parallel_slots_used": parallel_slots_used,
            "total_output_tokens": total_output_tokens,
            "wall_ms": wall_secs * 1000.0,
            "rollout_tokens_per_sec": rollout_tok_s,
        }
    });

    let mut headers = vec![
        ("X-Swizzle-Backend", engine.backend_name().to_owned()),
        ("X-Swizzle-RL-Trajectories", total_trajectories.to_string()),
        (
            "X-Swizzle-RL-Parallel-Slots",
            parallel_slots_used.to_string(),
        ),
        (
            "X-Swizzle-RL-Prefix-Cache-Hit-Ratio",
            format!("{prefix_cache_hit_ratio:.4}"),
        ),
        ("X-Swizzle-RL-Tokens-Per-Sec", format!("{rollout_tok_s:.2}")),
    ];
    trace.append_headers(&mut headers);
    send_json_with_headers(out, &body, &headers)
}

#[inline]
fn req_ref(req: &RolloutRequest) -> &RolloutRequest {
    req
}

/// Handles `POST /v1/receipts/verify` (and `/receipts/verify`).
///
/// Accepts either `{"receipt": {...}, "rerun": false}` or a bare receipt JSON
/// object directly. Verifies token `BLAKE3` hashes, optional `Ed25519`
/// signature, and (when `rerun: true`) replays the prompt on the loaded engine
/// to verify bit-for-bit reproducibility.
pub(crate) fn handle_verify_receipt(
    engine: &Engine,
    body: &[u8],
    out: &mut impl Write,
) -> Result<(), ApiError> {
    let raw: Value = serde_json::from_slice(body)
        .map_err(|e| ApiError::invalid(format!("invalid JSON: {e}")))?;

    let (receipt_val, rerun) = if raw.get("receipt").is_some_and(Value::is_object) {
        let req: VerifyReceiptRequest = serde_json::from_value(raw)
            .map_err(|e| ApiError::invalid(format!("invalid verify request: {e}")))?;
        (req.receipt, req.rerun)
    } else {
        (raw, false)
    };

    let receipt_text = serde_json::to_string(&receipt_val).expect("receipt value serializes");
    let receipt_hash = blake3::hash(receipt_text.as_bytes()).to_hex().to_string();
    let parsed = match Receipt::parse(&receipt_text) {
        Ok(r) => r,
        Err(e) => {
            engine.record_receipt_verification(false);
            return Err(ApiError::invalid(e));
        }
    };

    let signer = match parsed.check() {
        Ok(signer) => signer.map(str::to_owned),
        Err(reason) => {
            engine.record_receipt_verification(false);
            return send_json(
                out,
                &json!({
                    "valid": false,
                    "receipt_hash": receipt_hash,
                    "error": reason,
                }),
            );
        }
    };

    if !rerun {
        engine.record_receipt_verification(true);
        return send_json(
            out,
            &json!({
                "valid": true,
                "receipt_hash": receipt_hash,
                "model_blake3": parsed.model.blake3,
                "prompt_blake3": parsed.prompt.blake3,
                "output_blake3": parsed.output.tokens.blake3,
                "signed": signer.is_some(),
                "public_key": signer,
                "rerun": false,
            }),
        );
    }

    let Some(receipts) = engine.receipts() else {
        engine.record_receipt_verification(false);
        return Err(ApiError::invalid(
            "this server does not have receipts enabled for rerun verification",
        ));
    };

    let replay_req = parsed.request().map_err(ApiError::invalid)?;
    let prompt_obj = Prompt::raw(String::new());
    let c = engine
        .complete_tokens(
            parsed.prompt.ids.clone(),
            &prompt_obj,
            &replay_req,
            None,
            &mut |_, _| true,
        )
        .map_err(|e| ApiError::invalid(e.0))?;

    let rerun_receipt = receipts
        .make(
            parsed.input.clone(),
            parsed.sampling.constraint.clone(),
            &replay_req,
            &c,
        )
        .map_err(|message| ApiError {
            status: 500,
            message,
        })?;

    let cmp = parsed.compare(&rerun_receipt);
    let bit_exact = cmp.first_difference.is_none();
    engine.record_receipt_verification(bit_exact);

    send_json(
        out,
        &json!({
            "valid": bit_exact,
            "bit_exact": bit_exact,
            "receipt_hash": receipt_hash,
            "model_blake3": parsed.model.blake3,
            "signed": signer.is_some(),
            "public_key": signer,
            "rerun": true,
            "first_difference": cmp.first_difference.map(|(pos, want, got)| json!({
                "position": pos,
                "expected": want,
                "actual": got,
            })),
            "reasons": cmp.reasons,
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derive_seed_is_deterministic_and_unique() {
        let s00 = derive_trajectory_seed(42, 0, 0);
        let s01 = derive_trajectory_seed(42, 0, 1);
        let s10 = derive_trajectory_seed(42, 1, 0);
        let s00_again = derive_trajectory_seed(42, 0, 0);
        let s_other_base = derive_trajectory_seed(43, 0, 0);

        assert_eq!(s00, s00_again);
        assert_ne!(s00, s01);
        assert_ne!(s00, s10);
        assert_ne!(s01, s10);
        assert_ne!(s00, s_other_base);
    }

    #[test]
    fn trajectory_hash_detects_any_mutation() {
        let h1 = trajectory_blake3(&[1, 2, 3], &[4, 5], 99);
        let h2 = trajectory_blake3(&[1, 2, 3], &[4, 5], 99);
        let h_diff_out = trajectory_blake3(&[1, 2, 3], &[4, 6], 99);
        let h_diff_seed = trajectory_blake3(&[1, 2, 3], &[4, 5], 100);
        let h_diff_split = trajectory_blake3(&[1, 2], &[3, 4, 5], 99);

        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);
        assert_ne!(h1, h_diff_out);
        assert_ne!(h1, h_diff_seed);
        assert_ne!(h1, h_diff_split);
    }

    #[test]
    fn rollout_request_validation_enforces_bounds() {
        let empty: RolloutRequest = serde_json::from_str("{}").unwrap();
        assert!(validate_rollout_request(&empty).is_err());

        let both: RolloutRequest =
            serde_json::from_str(r#"{"prompts":["hi"],"prompt_ids":[[1,2]]}"#).unwrap();
        assert!(validate_rollout_request(&both).is_err());

        let bad_group: RolloutRequest =
            serde_json::from_str(r#"{"prompts":["hi"],"group_size":0}"#).unwrap();
        assert!(validate_rollout_request(&bad_group).is_err());

        let ok: RolloutRequest =
            serde_json::from_str(r#"{"prompts":["solve 2+2"],"group_size":4}"#).unwrap();
        assert!(validate_rollout_request(&ok).is_ok());
        assert!(ok.return_logprobs);
        assert_eq!(ok.group_size, 4);
    }
}
