"""
90-second mechanistic follow-up on already-cached Qwen/Qwen3-0.6B (local RTX 4070, native bf16):
  (A) Top-10 predicted tokens after '(' (explaining A+B mass precisely).
  (B) Spectral-Exponent Dual-Basis Sweep: S_p = Sigma_gamma^p for p in
      [-1.0, -0.5, -0.25, 0.0 (Euclidean), +0.25, +0.5, +1.0 (MD-Steer)],
      directly testing the Spectral Jacobian Paradox discovered in Stage 3!
  (C) Outlier-Protected Spherical Rotation (protect_top{0, 1, 4, 8}) at s=4.0.
"""

import os, gc, json, math, time, copy, random, urllib.request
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
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results"
DATA_CACHE = OUT_DIR / "data_cache"
FIG_DIR = OUT_DIR / "figures"

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
DEVICE = "cuda"
DTYPE = torch.bfloat16

nb = nbf.read(Path(__file__).resolve().parent / "basis_steering.ipynb", as_version=4)
code_cells = [c for c in nb.cells if c.cell_type == "code"]
ns = {
    "os": os, "gc": gc, "json": json, "math": math, "time": time, "copy": copy,
    "random": random, "urllib": urllib, "Path": Path, "defaultdict": defaultdict,
    "np": np, "stats": stats, "LogisticRegression": LogisticRegression,
    "roc_auc_score": roc_auc_score, "torch": torch, "F": F, "IN_COLAB": False,
    "OUT_DIR": OUT_DIR, "DATA_CACHE": DATA_CACHE, "FIG_DIR": FIG_DIR,
    "SEED": SEED, "DEVICE": DEVICE, "DTYPE": DTYPE, "hw_info": {},
}
exec(code_cells[1].source.split('with open(OUT_DIR / "config.json"')[0], ns)
ns["CONFIG"].update({"n_train": 240, "n_val": 80, "n_test": 120, "cov_chunks": 160, "ppl_chunks": 20, "n_mmlu": 180, "n_tqa": 150})
exec(code_cells[2].source, ns)
exec(code_cells[3].source, ns)
exec(code_cells[4].source, ns)
exec(code_cells[5].source, ns)

t0 = time.time()
m_name = "Qwen/Qwen3-0.6B"
res_06 = json.load(open(OUT_DIR / "qwen3_0_6b_ALL_RESULTS.json", encoding="utf-8"))
z_06 = np.load(OUT_DIR / "qwen3_0_6b_stage1_vecs.npz")
lstar = int(res_06["stage1_geometry"]["best_layer"])
V_all = {"dim": z_06["V_dim"].astype(np.float64), "probe": z_06["V_probe"].astype(np.float64)}
sep_all = {"dim": z_06["sep_dim"].astype(np.float64), "probe": z_06["sep_probe"].astype(np.float64)}

tok = AutoTokenizer.from_pretrained(m_name)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
pad_id = tok.pad_token_id
ch_ids = ns["get_choice_token_ids"](tok)
model = ns["load_causal_lm_compat"](m_name, DTYPE).eval()
cnames = ns["CONCEPT_NAMES"]
K = len(cnames)

# (A) Top-10 predicted tokens right after '('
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
print("[A] Top-10 tokens after '(':", top_tokens[:6], flush=True)

# Also inspect exact token IDs for 'A)', 'B)', 'A', 'B'
tok_debug = {s: tok.encode(s, add_special_tokens=False) for s in ["A", "B", "A)", "B)", "(A)", "(B)", " A", " B"]}
print("[A] Tokenizer encoding check:", tok_debug, flush=True)

# Re-estimate filtered covariance at l* (~6s)
wt_tr_ids = tok.encode(ns["AUX_DATA"]["wt_train_text"], add_special_tokens=False)
wt_tr_chunks = torch.tensor(wt_tr_ids[:160*256], dtype=torch.long).view(160, 256)
wt_te_ids = tok.encode(ns["AUX_DATA"]["wt_test_text"], add_special_tokens=False)
wt_te_chunks = torch.tensor(wt_te_ids[:20*256], dtype=torch.long).view(20, 256)
covs, _, _ = ns["estimate_neutral_covariances"](model, wt_tr_chunks, [lstar], 4, 8, DEVICE)
cov = covs[lstar]["cov"]
evals, evecs = np.linalg.eigh(cov)
ord_d = np.argsort(evals)[::-1]
evals = np.maximum(evals[ord_d], 0.0)
evecs = evecs[:, ord_d]
avg_v = float(evals.mean())
evals_reg = 0.9 * evals + 0.1 * avg_v

all_p, all_pos, all_neg, slices = [], [], [], {}
cur = 0
for c in cnames:
    items = ns["CONCEPT_DATA"][c]["test"]
    ps = [ns["format_chat_prefix_ids"](tok, x["question"]) for x in items]
    all_p.extend(ps)
    all_pos.extend([ch_ids[x["pos_letter"]] for x in items])
    all_neg.extend([ch_ids[x["neg_letter"]] for x in items])
    slices[c] = (cur, cur + len(items)); cur += len(items)

base_wt = ns["compute_base_wt_logprobs"](model, wt_te_chunks, 4, 6, DEVICE)
base_m = ns["eval_binary_mcq_many_specs"](model, all_p, all_pos, all_neg, pad_id, 32, DEVICE, [("b", None, None, "additive")], True)["b"][0]

# (B) Power-Covariance Dual-Basis Sweep: S_p = Q diag(evals_reg^p) Q^T
p_grid = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
p_specs, p_dh = [], {}
s_eval, s_ppl = 2.0, 4.0
for pt in ("probe", "dim"):
    Vb = V_all[pt][lstar]; sepb = sep_all[pt][lstar]
    for p_exp in p_grid:
        ep = np.power(evals_reg, p_exp)
        SpV = evecs @ (ep[:, None] * (evecs.T @ Vb))
        G = Vb.T @ SpV
        G = 0.5 * (G + G.T) + 1e-12 * (np.trace(G) / K) * np.eye(K)
        for ci in range(K):
            d_s = np.zeros(K); d_s[ci] = s_eval * sepb[ci]
            dh = SpV @ np.linalg.solve(G, d_s)
            p_dh[(pt, p_exp, ci)] = dh
            p_specs.append(((pt, p_exp, ci), lstar, dh, "additive"))

p_out = ns["eval_binary_mcq_many_specs"](model, all_p, all_pos, all_neg, pad_id, 32, DEVICE, p_specs, True)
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
                w2 = ns["eval_wt_ppl_and_kl"](model, wt_te_chunks, base_wt["base_last_lp"], lstar, dh, "additive", 4, 6, DEVICE)
                w4 = ns["eval_wt_ppl_and_kl"](model, wt_te_chunks, base_wt["base_last_lp"], lstar, dh * (s_ppl / s_eval), "additive", 4, 6, DEVICE)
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

# (C) Outlier-protected spherical rotation (preserve top-k raw-with-sinks eigenvectors)
_, raw_cov_info, _ = ns["estimate_neutral_covariances"](model, wt_tr_chunks[:40], [lstar], 4, 8, DEVICE, track_raw_layer=lstar)
ev_r, Q_r = np.linalg.eigh(raw_cov_info["cov"])
Q_r = Q_r[:, np.argsort(ev_r)[::-1]]
U_top8 = torch.tensor(Q_r[:, :8].copy(), dtype=torch.float32, device=DEVICE)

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
                    for i in range(0, wt_te_chunks.shape[0], 6):
                        b = wt_te_chunks[i:i+6].to(DEVICE)
                        lg = model(input_ids=b, use_cache=False).logits.float()
                        slg = lg[:, 4:-1, :].contiguous(); slb = b[:, 5:].contiguous()
                        tot_nll += float(F.cross_entropy(slg.view(-1, slg.size(-1)), slb.view(-1), reduction="sum").item())
                        tot_tok += slb.numel()
                        lps = F.log_softmax(lg[:, -1, :], dim=-1)
                        lpb = base_wt["base_last_lp"][i:i+6].to(DEVICE)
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
    "tokenizer_encoding_check": tok_debug,
    "power_covariance_sweep": power_res,
    "outlier_protected_spherical_s4": sph_res,
    "elapsed_sec": round(time.time() - t0, 1),
}
ns["save_json"](OUT_DIR / "qwen3_0_6b_mechanistic_followup.json", f_out)
print(f"\nFinished follow-up in {f_out['elapsed_sec']}s.", flush=True)
