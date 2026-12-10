"""
Offline unit test & verification suite for basis_steering.ipynb.
Extracts and executes the EXACT code cells from the generated .ipynb so zero
bugs reach Colab H100 compute!
"""

import ast
import math
import types
from pathlib import Path
import nbformat as nbf
import numpy as np
from scipy.optimize import minimize
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
NB_PATH = Path(__file__).resolve().parent / "basis_steering.ipynb"
nb = nbf.read(NB_PATH, as_version=4)

code_cells = [c for c in nb.cells if c.cell_type == "code"]
print(f"Found {len(code_cells)} code cells in {NB_PATH.name}")

# 1. AST syntax check on EVERY code cell
for idx, c in enumerate(code_cells):
    try:
        ast.parse(c.source)
    except SyntaxError as e:
        raise AssertionError(f"SyntaxError in code cell {idx}: {e}")
print("[PASS] 1. All code cells parse with ast.parse().")

# 2. Load exact math engine (code cell 2) + inference utils (code cell 4)
ns = {
    "np": np, "math": math, "time": __import__("time"), "torch": torch, "F": torch.nn.functional,
    "stats": __import__("scipy.stats", fromlist=["stats"]),
    "LogisticRegression": __import__("sklearn.linear_model", fromlist=["LogisticRegression"]).LogisticRegression,
    "roc_auc_score": __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score,
}
exec(code_cells[2].source, ns)
exec(code_cells[4].source, ns)

# 3. OnlineCovariance vs np.cov
rng = np.random.default_rng(123)
d, N, K = 32, 1500, 6
eig_true = np.geomspace(50.0, 0.05, d)
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
Sigma_true = (Q * eig_true[None, :]) @ Q.T
X = rng.multivariate_normal(rng.standard_normal(d), Sigma_true, size=N)

oc = ns["OnlineCovariance"](d)
for i in range(0, N, 137):
    oc.update(X[i:i+137])
mu, cov, n_out = oc.finalize()
assert n_out == N
assert np.max(np.abs(mu - X.mean(axis=0))) < 1e-12
assert np.max(np.abs(cov - np.cov(X, rowvar=False))) < 1e-11
print("[PASS] 2. OnlineCovariance matches np.cov to <1e-11.")

# 4. OAS shrinkage bounds & monotonicity
g_small = ns["oas_shrinkage_gamma"](np.cov(X[:40], rowvar=False), 40)
g_large = ns["oas_shrinkage_gamma"](cov, N)
assert 0.0 < g_large < g_small <= 1.0, (g_small, g_large)
print(f"[PASS] 3. OAS shrinkage monotonic: g(N=40)={g_small:.4f} > g(N=1500)={g_large:.4f}.")

# 5. Spectral clipping + diagnostics
cov_clip, cap, ev = ns["spectral_clip_covariance"](cov, quantile=0.90)
assert np.allclose(cov_clip, cov_clip.T, atol=1e-12)
ev_c = np.linalg.eigvalsh(cov_clip)
assert ev_c.min() >= -1e-10 and ev_c.max() <= cap + 1e-10
diag = ns["spectrum_diagnostics"](cov)
assert 1.0 < diag["stable_rank"] < diag["effective_rank"] < d
print(f"[PASS] 4. Spectral clipping & diagnostics valid (eff_rank={diag['effective_rank']:.2f}/{d}).")

# 6. Proposition 1 (exact zero cross-talk), Unification (gamma=1 == Euclidean), Proposition 2 (KL optimality)
V_raw = rng.standard_normal((d, K))
# Make concepts realistically correlated
V_raw[:, 1] = 0.65 * V_raw[:, 0] + 0.76 * V_raw[:, 1]
V_raw[:, 2] = -0.55 * V_raw[:, 0] + 0.50 * V_raw[:, 1] + 0.66 * V_raw[:, 2]
V = V_raw / np.linalg.norm(V_raw, axis=0, keepdims=True)
delta_single = np.array([2.5, 0.0, 0.0, 0.0, 0.0, 0.0])
delta_multi  = np.array([1.8, -1.2, 2.0, 0.0, 0.0, -0.7])

for delta in (delta_single, delta_multi):
    dh_add = ns["compute_steering_vector"](V, delta, "additive")
    dh_euc = ns["compute_steering_vector"](V, delta, "euclidean")
    dh_g1  = ns["compute_steering_vector"](V, delta, "md_g1.0", cov=cov)
    assert np.max(np.abs(dh_euc - dh_g1)) < 1e-10, "gamma=1 must equal Euclidean!"
    assert np.max(np.abs(V.T @ dh_add - delta)) > 0.2, "Expected additive cross-talk on correlated V"
    for m in ("euclidean", "md_lw", "md_g0.005", "md_g0.1", "md_g0.5", "md_clip_g0.1"):
        dh = ns["compute_steering_vector"](V, delta, m, cov=cov, cov_clipped=cov_clip, gamma_lw=g_large)
        err = np.max(np.abs(V.T @ dh - delta))
        assert err < 1e-10, f"{m} violated constraint: err={err}"

# Verify Proposition 2 vs scipy.optimize.minimize (exact Mahalanobis optimality)
gamma_test = 0.1
Sg = ns["shrink_covariance"](cov, gamma_test)
Sg_inv = np.linalg.inv(Sg)
dh_md = ns["compute_steering_vector"](V, delta_multi, f"md_g{gamma_test}", cov=cov)
dh_euc = ns["compute_steering_vector"](V, delta_multi, "euclidean")
e_md = 0.5 * float(dh_md @ Sg_inv @ dh_md)
e_euc = 0.5 * float(dh_euc @ Sg_inv @ dh_euc)
assert e_md < e_euc, f"Expected strict optimality: {e_md} < {e_euc}"
res_opt = minimize(
    lambda x: 0.5 * float(x @ Sg_inv @ x),
    x0=dh_euc,
    jac=lambda x: Sg_inv @ x,
    constraints={"type": "eq", "fun": lambda x: V.T @ x - delta_multi, "jac": lambda x: V.T},
    method="SLSQP",
    options={"ftol": 1e-14, "maxiter": 500},
)
assert res_opt.success and np.max(np.abs(res_opt.x - dh_md)) < 1e-4
assert np.linalg.norm(dh_md) >= np.linalg.norm(dh_euc) - 1e-10
print(f"[PASS] 5. Prop 1 & 2 exact: E_Mahal(MD)={e_md:.4f} < E_Mahal(Euc)={e_euc:.4f}, matches SLSQP to {np.max(np.abs(res_opt.x-dh_md)):.2e}.")

# 7. Primal-Dual check: Fisher LDA w_k = Sigma_gamma^{-1} d_k -> MD-Steer(W) stays inside span(D)
D_mat = V.copy()
W_lda = Sg_inv @ D_mat
W_lda = W_lda / np.linalg.norm(W_lda, axis=0, keepdims=True)
dh_dual = ns["compute_steering_vector"](W_lda, delta_multi, f"md_g{gamma_test}", cov=cov)
P_D = D_mat @ np.linalg.pinv(D_mat)
resid_span = np.linalg.norm(dh_dual - P_D @ dh_dual)
assert resid_span < 1e-11, f"Expected dh_dual in span(D), resid={resid_span}"
print(f"[PASS] 6. Primal-dual duality verified: residual outside span(D) = {resid_span:.2e}.")

# 8. Spherical rotation exact norm preservation (fp32 and bf16)
h_t = torch.randn(5, 7, d, dtype=torch.float32)
dh_t = torch.tensor(dh_euc, dtype=torch.float32)
h_rot = ns["apply_spherical_rotation_torch"](h_t, dh_t)
assert (h_rot.norm(dim=-1) - h_t.norm(dim=-1)).abs().max().item() < 1e-5
h_bf = h_t.to(torch.bfloat16)
h_rot_bf = ns["apply_spherical_rotation_torch"](h_bf, dh_t)
assert h_rot_bf.dtype == torch.bfloat16
assert (h_rot_bf.float().norm(dim=-1) - h_bf.float().norm(dim=-1)).abs().max().item() < 0.1
print("[PASS] 7. Spherical rotation preserves L2 norm in fp32 and bf16.")

# 9. Mock 4-layer CausalLM testing BOTH tuple and bare-Tensor layer outputs + KV-cache equivalence
class MockLayer(nn.Module):
    def __init__(self, d_m, return_tuple=True):
        super().__init__()
        self.return_tuple = return_tuple
        self.q = nn.Linear(d_m, d_m, bias=False)
        self.k = nn.Linear(d_m, d_m, bias=False)
        self.v = nn.Linear(d_m, d_m, bias=False)
        self.o = nn.Linear(d_m, d_m, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d_m, d_m * 2), nn.SiLU(), nn.Linear(d_m * 2, d_m))
        self.norm1 = nn.LayerNorm(d_m)
        self.norm2 = nn.LayerNorm(d_m)

    def forward(self, x, attention_mask=None, kv=None):
        h = self.norm1(x)
        q, k_new, v_new = self.q(h), self.k(h), self.v(h)
        if kv is not None:
            k_all = torch.cat([kv[0], k_new], dim=1)
            v_all = torch.cat([kv[1], v_new], dim=1)
        else:
            k_all, v_all = k_new, v_new
        B, Tq, D = q.shape
        Tk = k_all.shape[1]
        scores = (q @ k_all.transpose(-1, -2)) / math.sqrt(D)
        if Tq > 1:
            causal = torch.triu(torch.ones(Tq, Tk, dtype=torch.bool, device=x.device), diagonal=Tk - Tq + 1)
            scores = scores.masked_fill(causal, -1e9)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask[:, None, :Tk] == 0, -1e9)
        attn = torch.softmax(scores, dim=-1) @ v_all
        x = x + 0.2 * self.o(attn)
        x = x + 0.2 * self.mlp(self.norm2(x))
        new_kv = (k_all, v_all)
        return (x, new_kv) if self.return_tuple else x

class MockDynCache:
    def __init__(self, kvs):
        self.key_cache = [k.unsqueeze(1) for k, _ in kvs]
        self.value_cache = [v.unsqueeze(1) for _, v in kvs]
    def crop(self, n):
        for i in range(len(self.key_cache)):
            self.key_cache[i] = self.key_cache[i][:, :, :n, :]
            self.value_cache[i] = self.value_cache[i][:, :, :n, :]

class MockLM(nn.Module):
    def __init__(self, vocab=64, d_m=32, n_layers=4, return_tuple=True):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=d_m, num_hidden_layers=n_layers)
        self.emb = nn.Embedding(vocab, d_m)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([MockLayer(d_m, return_tuple=return_tuple) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_m, vocab, bias=False)
        self.return_tuple = return_tuple

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, cache_position=None, use_cache=False):
        x = self.emb(input_ids)
        new_kvs = []
        for i, layer in enumerate(self.model.layers):
            kv_i = None
            if past_key_values is not None:
                kv_i = (past_key_values.key_cache[i].squeeze(1), past_key_values.value_cache[i].squeeze(1))
            if self.return_tuple:
                x, nkv = layer(x, attention_mask=attention_mask, kv=kv_i)
                new_kvs.append(nkv)
            else:
                # Recompute kv separately when layer returns bare Tensor (like Qwen3)
                h_in = layer.norm1(x)
                kn, vn = layer.k(h_in), layer.v(h_in)
                nkv = (torch.cat([kv_i[0], kn], 1), torch.cat([kv_i[1], vn], 1)) if kv_i else (kn, vn)
                x = layer(x, attention_mask=attention_mask, kv=kv_i)
                new_kvs.append(nkv)
        logits = self.lm_head(x)
        pkv_out = MockDynCache(new_kvs) if use_cache else None
        return types.SimpleNamespace(logits=logits, past_key_values=pkv_out)

torch.manual_seed(0)
seqs = [list(rng.integers(1, 60, size=int(L))) for L in rng.integers(6, 15, size=20)]
pos_ids = [10] * 20
neg_ids = [11] * 20

for ret_tup in (True, False):
    lm = MockLM(return_tuple=ret_tup).eval()
    ok_kv = ns["verify_kv_cache_equivalence"](lm, seqs, pad_id=0, steer_layer=1, dh=dh_md, device="cpu")
    assert ok_kv, f"KV equivalence failed for return_tuple={ret_tup}"

    cached_all = ns["cache_last_token_all_layers"](lm, seqs, pad_id=0, batch_size=7, device="cpu")
    assert cached_all.shape == (20, 4, d)

    specs = [("base", None, None, "additive"), ("md", 1, dh_md, "additive"), ("sph", 1, dh_euc, "spherical")]
    r_kv = ns["eval_binary_mcq_many_specs"](lm, seqs, pos_ids, neg_ids, 0, 7, "cpu", specs, use_kv_cache=True)
    r_no = ns["eval_binary_mcq_many_specs"](lm, seqs, pos_ids, neg_ids, 0, 7, "cpu", specs, use_kv_cache=False)
    for k_sp, _, _, _ in specs:
        assert np.max(np.abs(r_kv[k_sp][0] - r_no[k_sp][0])) < 1e-4, f"Mismatch on {k_sp}"
        assert np.max(np.abs(r_kv[k_sp][1] - r_no[k_sp][1])) < 1e-4

    # Downstream leakage check: zero linear cross-talk at injection layer 1 for MD-Steer
    V_all = np.stack([V] * 4, axis=0)
    base_proj = np.einsum("nld,ldk->nlk", cached_all.astype(np.float64), V_all)
    dh_s0 = ns["compute_steering_vector"](V, delta_single, "md_g0.1", cov=cov)
    lk = ns["trace_downstream_leakage_many"](
        lm, seqs, 0, 7, "cpu", steer_layer=1,
        specs=[("md", dh_s0, "additive")], V_all_layers=V_all, base_proj=base_proj, use_kv_cache=True
    )
    mean_abs_dp, _ = lk["md"]
    # At injection layer (index 0): concept 0 == 2.5, concepts 1..5 == ~0 (fp16 cache tol ~1e-2)
    assert abs(mean_abs_dp[0, 0] - 2.5) < 5e-3
    assert np.max(mean_abs_dp[0, 1:]) < 5e-3, f"Unexpected layer-l* leakage: {mean_abs_dp[0, 1:]}"
    assert np.max(mean_abs_dp[-1, 1:]) > 1e-2, "Expected nonlinear re-emergence at later layer"

    # WikiText PPL + KL check
    chunks = torch.randint(1, 60, (6, 16))
    bwt = ns["compute_base_wt_logprobs"](lm, chunks, skip_tokens=2, batch_size=3, device="cpu")
    swt = ns["eval_wt_ppl_and_kl"](lm, chunks, bwt["base_last_lp"], 1, dh_md, "additive", 2, 3, "cpu")
    assert swt["kl_mean"] > 0 and swt["ppl"] > 1.0

    # Covariance estimator check
    covs, raw, snaps = ns["estimate_neutral_covariances"](lm, chunks, [1, 2], 2, 3, "cpu", track_raw_layer=1, subsample_targets=[30, 60])
    assert covs[1]["n_tokens"] == 6 * 14 and raw["n_tokens"] == 6 * 16 and 30 in snaps

    # MMLU check
    mm_kv = ns["eval_mmlu_many_specs"](lm, seqs, [0]*20, [10, 11, 12, 13], 0, 7, "cpu", specs, use_kv_cache=True)
    mm_no = ns["eval_mmlu_many_specs"](lm, seqs, [0]*20, [10, 11, 12, 13], 0, 7, "cpu", specs, use_kv_cache=False)
    for k_sp, _, _, _ in specs:
        assert np.array_equal(mm_kv[k_sp], mm_no[k_sp])

print("[PASS] 8. Mock CausalLM (tuple & bare-Tensor layers), KV-cache parity, leakage trace, WT-2 PPL/KL, MMLU, and OnlineCov passed.")
print("\nALL OFFLINE VERIFICATION TESTS PASSED SUCCESSFULLY.")
