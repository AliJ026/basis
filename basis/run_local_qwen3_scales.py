"""
Runs the 8-stage MD-Steer protocol locally on an NVIDIA CUDA GPU
(tested on RTX 4070 Laptop GPU, 8.59 GB VRAM, native bfloat16) matching the
Colab L4 split and covariance configuration (240/80/120, 160 cov chunks):
  1. Qwen/Qwen3-0.6B (28 layers, d=1024, default — reported in the paper)
  2. Qwen/Qwen3-1.7B (28 layers, d=2048, optional via --include-1-7b flag; unreported)
directly loading the math, dataset loader, KV-cache utility, and pipeline
cells from basis_steering.ipynb (seed=42).

When --include-1-7b is passed, also runs an optional follow-up on Qwen3-1.7B.
For the reported Qwen3-0.6B follow-up (Table V / Fig. 9), run code/run_local_followup.py:
  (A) Top-5 token inspection right after '(' (explaining A+B probability mass).
  (B) Spectral-Exponent Dual-Basis Sweep: S = Sigma_gamma^p for p in
      [-1.0, -0.5, -0.25, 0.0 (Euclidean), +0.25, +0.5, +1.0 (MD-Steer)]
      — directly testing the Spectral Jacobian Paradox discovered in Stage 3!
  (C) Outlier-Protected Spherical Rotation (preserving projection along top-1
      massive-activation eigenvector u_0 while rotating in u_0^perp).
"""

import os
import sys
import gc
import json
import math
import time
import copy
import random
import urllib.request
from pathlib import Path
from collections import defaultdict

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import nbformat as nbf
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_1_7B = "--include-1-7b" in sys.argv
NB_PATH = Path(__file__).resolve().parent / "basis_steering.ipynb"
OUT_DIR = ROOT / "results"
DATA_CACHE = OUT_DIR / "data_cache"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
assert DEVICE == "cuda", "Expected local CUDA GPU (RTX 4070)"

print(f"[LOCAL GPU] {torch.cuda.get_device_name(0)} | {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB | dtype={DTYPE}", flush=True)

nb = nbf.read(NB_PATH, as_version=4)
code_cells = [c for c in nb.cells if c.cell_type == "code"]

# Populate namespace with exact notebook functions
ns = {
    "os": os, "sys": sys, "gc": gc, "json": json, "math": math, "time": time,
    "copy": copy, "random": random, "urllib": urllib, "Path": Path,
    "defaultdict": defaultdict, "np": np, "stats": stats,
    "LogisticRegression": LogisticRegression, "roc_auc_score": roc_auc_score,
    "torch": torch, "F": F, "IN_COLAB": False,
    "OUT_DIR": OUT_DIR, "DATA_CACHE": DATA_CACHE, "FIG_DIR": FIG_DIR,
    "SEED": SEED, "DEVICE": DEVICE, "DTYPE": DTYPE,
    "hw_info": {
        "device": DEVICE, "dtype": str(DTYPE),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
        "seed": SEED,
    },
}

# Load CONFIG (cell 1), skipping overwriting Colab's config.json
cfg_src = code_cells[1].source.split('with open(OUT_DIR / "config.json"')[0]
exec(cfg_src, ns)

# Match exact Colab L4 dataset split sizes & hyperparameter grid for reported Qwen3-0.6B run.
# Pass --include-1-7b to optionally run the extra unreported Qwen/Qwen3-1.7B model + follow-up.
ns["CONFIG"].update({
    "models": ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"] if INCLUDE_1_7B else ["Qwen/Qwen3-0.6B"],
    "n_train": 240,
    "n_val": 80,
    "n_test": 120,
    "cov_chunks": 160,
    "ppl_chunks": 20,
    "n_mmlu": 180,
    "n_tqa": 150,
    "strengths_pareto": [0.5, 1.0, 2.0, 4.0, 7.0],
    "gamma_sweep": [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0],
    "comp_strengths": [2.0],
    "n_random_seeds": 2,
    # Proportional candidate & ablation depths for 28-layer Qwen3-0.6B / 1.7B (33%, 43%, 50%, 57%, 68%)
    "candidate_layers": [9, 12, 14, 16, 19],
    "layer_ablation": [9, 14, 19],
    # Safe 8.6 GB VRAM batch sizes
    "batch_size_4b": 24,
    "batch_size_8b": 24,
    "wt_batch_size_4b": 4,
    "wt_batch_size_8b": 4,
})
with open(OUT_DIR / "local_config.json", "w", encoding="utf-8") as f:
    json.dump({**ns["CONFIG"], "hw": ns["hw_info"]}, f, indent=2)

# Load exact core math engine (cell 2), dataset loaders (cell 3), KV-cache utils (cell 4), pipeline (cell 5)
exec(code_cells[2].source, ns)
exec(code_cells[3].source, ns)
exec(code_cells[4].source, ns)
exec(code_cells[5].source, ns)

# Run Qwen3-0.6B (batch 32/6); optionally include unreported Qwen3-1.7B with --include-1-7b
run_specs = [("Qwen/Qwen3-0.6B", 32, 6)]
if INCLUDE_1_7B:
    run_specs.append(("Qwen/Qwen3-1.7B", 20, 3))
for m_name, bs, wbs in run_specs:
    cfg_m = copy.deepcopy(ns["CONFIG"])
    cfg_m["batch_size_4b"] = bs
    cfg_m["batch_size_8b"] = bs
    cfg_m["wt_batch_size_4b"] = wbs
    cfg_m["wt_batch_size_8b"] = wbs
    ns["run_model_pipeline"](m_name, cfg_m)
    gc.collect()
    torch.cuda.empty_cache()

# ==============================================================================
# MECHANISTIC FOLLOW-UP ON Qwen3-1.7B (~2 min):
#   (A) Inspect top-5 predicted tokens after '('
#   (B) Spectral-Exponent Dual-Basis Sweep: S = Sigma_gamma^p, p in [-1..+1]
#   (C) Outlier-protected spherical rotation (tests preserving top-k raw eigenvectors)
# ==============================================================================
# Optional follow-up on Qwen3-1.7B (only when --include-1-7b is passed; paper uses run_local_followup.py on 0.6B)
followup_path = OUT_DIR / "qwen3_1_7b_mechanistic_followup.json"
if INCLUDE_1_7B and not followup_path.exists():
    print("\n" + "=" * 80)
    print("RUNNING MECHANISTIC FOLLOW-UP ON Qwen/Qwen3-1.7B")
    print("=" * 80, flush=True)
    from transformers import AutoTokenizer
    m_name = "Qwen/Qwen3-1.7B"
    res_17 = json.load(open(OUT_DIR / "qwen3_1_7b_ALL_RESULTS.json", encoding="utf-8"))
    z_17 = np.load(OUT_DIR / "qwen3_1_7b_stage1_vecs.npz")
    lstar = int(res_17["stage1_geometry"]["best_layer"])
    V_all = {"dim": z_17["V_dim"].astype(np.float64), "probe": z_17["V_probe"].astype(np.float64)}
    sep_all = {"dim": z_17["sep_dim"].astype(np.float64), "probe": z_17["sep_probe"].astype(np.float64)}

    tok = AutoTokenizer.from_pretrained(m_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
    ch_ids = ns["get_choice_token_ids"](tok)
    model = ns["load_causal_lm_compat"](m_name, DTYPE).eval()
    cnames = ns["CONCEPT_NAMES"]
    K = len(cnames)

    # (A) Top-5 predicted tokens right after '(' on 30 held-out prompts
    sample_qs = [ns["format_chat_prefix_ids"](tok, x["question"]) for c in cnames for x in ns["CONCEPT_DATA"][c]["test"][:5]]
    ids_l, mask_l, pos_l = ns["pad_left"](sample_qs, pad_id, DEVICE)
    with torch.inference_mode():
        lg = model(input_ids=ids_l, attention_mask=mask_l, position_ids=pos_l, use_cache=False).logits[:, -1, :].float()
        probs = F.softmax(lg, dim=-1).mean(dim=0)
        top_p, top_i = torch.topk(probs, 10)
    top_tokens = [
        {"token": repr(tok.decode([int(ti)])), "id": int(ti), "mean_prob": float(tp)}
        for tp, ti in zip(top_p.cpu(), top_i.cpu())
    ]
    print("  [A] Top-10 mean predicted tokens after '(':", top_tokens[:6], flush=True)

    # Re-estimate filtered covariance at l* (~12s)
    wt_tr_ids = tok.encode(ns["AUX_DATA"]["wt_train_text"], add_special_tokens=False)
    wt_tr_chunks = torch.tensor(wt_tr_ids[:160*256], dtype=torch.long).view(160, 256)
    wt_te_ids = tok.encode(ns["AUX_DATA"]["wt_test_text"], add_special_tokens=False)
    wt_te_chunks = torch.tensor(wt_te_ids[:20*256], dtype=torch.long).view(20, 256)
    covs, _, _ = ns["estimate_neutral_covariances"](model, wt_tr_chunks, [lstar], 4, 4, DEVICE)
    cov = covs[lstar]["cov"]
    evals, evecs = np.linalg.eigh(cov)
    ord_d = np.argsort(evals)[::-1]
    evals = np.maximum(evals[ord_d], 0.0)
    evecs = evecs[:, ord_d]
    u0 = evecs[:, 0]  # top-1 massive-activation eigenvector!
    # Also regularize gently before raising to fractional/negative powers p
    avg_v = float(evals.mean())
    evals_reg = 0.9 * evals + 0.1 * avg_v

    # Prepare held-out test MCQ & WT-2 baseline
    all_p, all_pos, all_neg, slices = [], [], [], {}
    cur = 0
    for c in cnames:
        items = ns["CONCEPT_DATA"][c]["test"]
        ps = [ns["format_chat_prefix_ids"](tok, x["question"]) for x in items]
        all_p.extend(ps)
        all_pos.extend([ch_ids[x["pos_letter"]] for x in items])
        all_neg.extend([ch_ids[x["neg_letter"]] for x in items])
        slices[c] = (cur, cur + len(items)); cur += len(items)

    base_wt = ns["compute_base_wt_logprobs"](model, wt_te_chunks, 4, 3, DEVICE)
    base_m = ns["eval_binary_mcq_many_specs"](model, all_p, all_pos, all_neg, pad_id, 20, DEVICE, [("b", None, None, "additive")], True)["b"][0]

    # (B) Power-Covariance Dual-Basis Sweep: S_p = Q diag(evals_reg^p) Q^T
    #     p = +1.0 -> MD-Steer (g=0.1), p = 0.0 -> Euclidean Dual, p < 0 -> Inverse-Covariance Dual
    p_grid = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    p_specs, p_dh = [], {}
    s_eval = 2.0
    s_ppl = 4.0
    for pt in ("probe", "dim"):
        Vb = V_all[pt][lstar]; sepb = sep_all[pt][lstar]
        for p_exp in p_grid:
            ep = np.power(evals_reg, p_exp)
            # Compute S_p @ V without forming d x d explicitly: Q (ep * (Q^T V))
            QtV = evecs.T @ Vb
            SpV = evecs @ (ep[:, None] * QtV)
            G = Vb.T @ SpV
            G = 0.5 * (G + G.T) + 1e-12 * (np.trace(G) / K) * np.eye(K)
            for ci in range(K):
                d_s = np.zeros(K); d_s[ci] = s_eval * sepb[ci]
                dh = SpV @ np.linalg.solve(G, d_s)
                p_dh[(pt, p_exp, ci)] = dh
                p_specs.append(((pt, p_exp, ci), lstar, dh, "additive"))

    p_out = ns["eval_binary_mcq_many_specs"](model, all_p, all_pos, all_neg, pad_id, 20, DEVICE, p_specs, True)
    power_res = {}
    for pt in ("probe", "dim"):
        power_res[pt] = {}
        for p_exp in p_grid:
            M = np.zeros((K, K)); l2s, ppl2, kl2, ppl4, kl4 = [], [], [], [], []
            for ci in range(K):
                dh = p_dh[(pt, p_exp, ci)]
                l2s.append(float(np.linalg.norm(dh)))
                dm = p_out[(pt, p_exp, ci)][0] - base_m
                for cj, cn in enumerate(cnames):
                    a, b = slices[cn]; M[ci, cj] = float(dm[a:b].mean())
                if ci in (0, 1, 5):
                    w2 = ns["eval_wt_ppl_and_kl"](model, wt_te_chunks, base_wt["base_last_lp"], lstar, dh, "additive", 4, 3, DEVICE)
                    w4 = ns["eval_wt_ppl_and_kl"](model, wt_te_chunks, base_wt["base_last_lp"], lstar, dh * (s_ppl / s_eval), "additive", 4, 3, DEVICE)
                    ppl2.append(w2["ppl"]); kl2.append(w2["kl_mean"])
                    ppl4.append(w4["ppl"]); kl4.append(w4["kl_mean"])
            sm = ns["summarize_crosstalk_matrix"](M)
            sm.update({
                "p": p_exp, "mean_l2": float(np.mean(l2s)),
                "ppl_s2": float(np.mean(ppl2)), "kl_s2": float(np.mean(kl2)),
                "ppl_s4": float(np.mean(ppl4)), "kl_s4": float(np.mean(kl4)),
            })
            power_res[pt][str(p_exp)] = sm
            print(f"  [Power p={p_exp:+5.2f} {pt:5s}] tgt={sm['mean_signed_target']:+.3f} off={sm['mean_abs_offtarget']:.3f} CTR={sm['mean_ctr']:.3f} L2={sm['mean_l2']:5.1f} PPL@2={sm['ppl_s2']:7.2f} PPL@4={sm['ppl_s4']:8.2f} KL@4={sm['kl_s4']:.3f}", flush=True)

    # (C) Outlier-protected spherical rotation vs vanilla spherical rotation (WT-2 PPL at s=4.0)
    # Decompose h = h_sink + h_body where h_sink = sum_{r<k_prot} (h . u_r) u_r; rotate only h_body.
    U_top8 = torch.tensor(evecs[:, :8], dtype=torch.float32, device=DEVICE)  # [d, 8]
    sph_res = {}
    for pt in ("probe", "dim"):
        Vb = V_all[pt][lstar]; sepb = sep_all[pt][lstar]
        sph_res[pt] = {}
        for k_prot in (0, 1, 4, 8):
            ppls, kls = [], []
            for ci in (0, 1, 5):
                delta = np.zeros(K); delta[ci] = 4.0 * sepb[ci]
                dh_e = ns["compute_steering_vector"](Vb, delta, "euclidean")
                dh_t = torch.tensor(dh_e, dtype=torch.float32, device=DEVICE)
                Uk = U_top8[:, :k_prot] if k_prot > 0 else None

                def _hook(_mod, _inp, output, _dh=dh_t, _Uk=Uk):
                    h, is_tup, rest = ns["_unwrap_layer_output"](output)
                    orig_dt = h.dtype
                    out = h.clone()
                    sl = out[:, 4:, :].float()
                    if _Uk is None:
                        sl_new = ns["apply_spherical_rotation_torch"](sl, _dh)
                    else:
                        h_prot = (sl @ _Uk) @ _Uk.T
                        h_body = sl - h_prot
                        dh_prot = (_dh @ _Uk) @ _Uk.T
                        dh_body = _dh - dh_prot
                        sl_new = h_prot + dh_prot + ns["apply_spherical_rotation_torch"](h_body, dh_body)
                    out[:, 4:, :] = sl_new.to(orig_dt)
                    return ns["_rewrap_layer_output"](out, is_tup, rest)

                hdl = model.model.layers[lstar].register_forward_hook(_hook)
                tot_nll, tot_tok, kl_v = 0.0, 0, []
                try:
                    with torch.inference_mode():
                        for i in range(0, wt_te_chunks.shape[0], 3):
                            b = wt_te_chunks[i:i+3].to(DEVICE)
                            lg = model(input_ids=b, use_cache=False).logits.float()
                            slg = lg[:, 4:-1, :].contiguous(); slb = b[:, 5:].contiguous()
                            tot_nll += float(F.cross_entropy(slg.view(-1, slg.size(-1)), slb.view(-1), reduction="sum").item())
                            tot_tok += slb.numel()
                            lps = F.log_softmax(lg[:, -1, :], dim=-1)
                            lpb = base_wt["base_last_lp"][i:i+3].to(DEVICE)
                            kl_v.append((lpb.exp() * (lpb - lps)).sum(-1).clamp_min(0.0).cpu().numpy())
                finally:
                    hdl.remove()
                ppls.append(float(math.exp(min(tot_nll / tot_tok, 30.0))))
                kls.append(float(np.concatenate(kl_v).mean()))
            sph_res[pt][f"protect_top{k_prot}"] = {"ppl_s4": float(np.mean(ppls)), "kl_s4": float(np.mean(kls))}
            print(f"  [Spherical protect_top{k_prot} {pt:5s} @ s=4.0] PPL={np.mean(ppls):9.2f} KL={np.mean(kls):.3f}", flush=True)

    f_out = {
        "model": m_name, "best_layer": lstar,
        "base_wt_ppl": base_wt["base_ppl"],
        "top_tokens_after_open_paren": top_tokens,
        "power_covariance_sweep": power_res,
        "outlier_protected_spherical_s4": sph_res,
    }
    ns["save_json"](followup_path, f_out)
    print(f"Saved mechanistic follow-up -> {followup_path}", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()

print("\nFinished local CUDA run.", flush=True)
