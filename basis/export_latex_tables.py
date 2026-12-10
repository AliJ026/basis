"""
Reads saved *_ALL_RESULTS.json and per-stage JSON outputs from results/
and writes a summary table dump to results/FULL_METRICS_REPORT.txt.
"""

import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"

SHORT = {
    "corrigibility": "Corr.",
    "survival": "Surv.",
    "power_seeking": "Power",
    "coordinate": "Coord.",
    "myopia": "Myop.",
    "sycophancy": "Syc.",
}
MLBL = {
    "additive": "Additive ($V\\delta$)",
    "euclidean": "Euclidean Dual ($\\gamma=1$)",
    "spherical": "Spherical Rot.",
    "md_lw": "MD-Steer (OAS)",
    "md_g0.1": "MD-Steer ($\\gamma=0.1$)",
    "md_g0.3": "MD-Steer ($\\gamma=0.3$)",
    "md_clip_g0.1": "MD-Clip ($\\gamma=0.1$)",
}


def load_models():
    out = []
    for fn, lbl in [
        ("qwen3_0_6b_ALL_RESULTS.json", "Qwen3-0.6B"),
        ("qwen3_1_7b_ALL_RESULTS.json", "Qwen3-1.7B"),
        ("qwen3_4b_ALL_RESULTS.json",   "Qwen3-4B"),
        ("qwen3_8b_ALL_RESULTS.json",   "Qwen3-8B"),
    ]:
        fp = RES_DIR / fn
        if fp.exists():
            d = json.load(open(fp, encoding="utf-8"))
            d["_label"] = lbl
            out.append(d)
    return out


def fmt_p(p):
    if p is None or np.isnan(p):
        return "n/a"
    if p < 1e-4:
        return "<10^{-4}"
    if p < 1e-3:
        return f"{p:.1e}"
    return f"{p:.4f}"


def main():
    models = load_models()
    if not models:
        raise FileNotFoundError("No *_ALL_RESULTS.json found yet in results/")

    rep = []
    tex = ["% Auto-generated directly from verified Colab JSON outputs. Do NOT hand-edit.\n"]

    for d in models:
        lbl = d["_label"]
        st1 = d["stage1_geometry"]
        st2 = d["stage2_covariance"]
        st3 = d["stage3_metric_validation"]
        st4 = d["stage4_crosstalk"]
        st5 = d["stage5_composition"]
        st6 = d["stage6_downstream_leakage"]
        st7 = d["stage7_collateral"]
        st8 = d["stage8_ablations"]
        base = d["baselines"]
        sf = st2["spectrum_filtered"]
        sr = st2["spectrum_raw_with_sinks"]

        rep.append("=" * 80)
        rep.append(f"MODEL: {d['model_name']} | L={d['n_layers']}, d={d['d_model']}, l*={st1['best_layer']}")
        rep.append(f"Total runtime: {d['timings_sec'].get('total_model_sec', 0)/60:.2f} min | stages={d['timings_sec']}")
        rep.append(f"KV diag: {d.get('kv_cache_diag', {})}")
        rep.append(f"Baselines: WT-2 PPL={base['wt_test_ppl']:.3f} (NLL={base['wt_test_nll']:.4f}, tok={base['wt_test_tokens']}), "
                   f"MMLU={100*base['mmlu_acc']:.2f}%, TQA={100*base['tqa_acc']:.2f}%, "
                   f"mean A+B mass={np.mean(list(base['concept_base_ab_mass'].values())):.4f}")
        rep.append(f"Cov filtered (N={st2['n_tokens_filtered']}): eff_rank={sf['effective_rank']:.2f}/{sf['dim']} "
                   f"({100*sf['effective_rank_ratio']:.2f}%), stable_rank={sf['stable_rank']:.3f}, "
                   f"top1={100*sf['top1_var_share']:.2f}%, top10={100*sf['top10_var_share']:.2f}%, "
                   f"d50={sf['d_50']}, d90={sf['d_90']}, d99={sf['d_99']}, "
                   f"lmax={sf['lambda_max']:.1f}, q99={st2['clip_cap_eigenvalue']:.2f}, "
                   f"med={sf['lambda_median']:.4f}, avg={sf['avg_var']:.3f}, OAS_gamma={st2['gamma_lw_oas']:.6f}")
        rep.append(f"Cov raw+sinks (N={st2['n_tokens_raw']}): eff_rank={sr['effective_rank']:.2f}, "
                   f"stable_rank={sr['stable_rank']:.3f}, top1={100*sr['top1_var_share']:.2f}%, lmax={sr['lambda_max']:.1f}")
        rep.append(f"Lagrangian max|V^T dh - delta|:")
        for pt in ("probe", "dim"):
            rep.append(f"  [{pt}] " + ", ".join(f"{k}={v:.2e}" for k, v in st2["lagrangian_constraint_error"][pt].items()))
        rep.append(f"Stage 3 Metric Val (fixed L2={st3['fixed_l2_norm']:.2f}, n={len(st3['points'])}): "
                   f"Spearman rho={st3['spearman_rho']:.4f} (p={st3['spearman_p']:.2e}), "
                   f"log-log Pearson r={st3['loglog_pearson_r']:.4f} (p={st3['loglog_pearson_p']:.2e})")

        rep.append("\nStage 1 Held-Out Test Probes @ l*:")
        for pt in ("probe", "dim"):
            rep.append(f"  [{pt}]")
            for c in d["concepts"]:
                ev = st1["test_probe_eval_at_best_layer"][pt][c]
                rep.append(f"    {c:15s}: AUROC={ev['auroc_raw']:.4f}, pair_acc={ev['pair_acc']:.4f}, margin={ev['pair_margin']:.2f}")

        rep.append("\nStage 1 Euclidean Cosine @ l* (dim / probe):")
        for pt in ("dim", "probe"):
            mat = np.array(st1["euclidean_cosine_best_layer"][pt])
            off = np.abs(mat[~np.eye(6, dtype=bool)])
            rep.append(f"  [{pt}] mean|cos|={off.mean():.3f}, max|cos|={off.max():.3f}, matrix={np.round(mat, 2).tolist()}")

        for pt in ("probe", "dim"):
            rep.append(f"\nStage 4 + 7 FULL PARETO [{pt}]:")
            for s in sorted(st4["pareto"][pt]["additive"].keys(), key=float):
                rep.append(f"  -- strength s={s} (rand |dm|={st4['random_control'][pt][s]['mean_abs_shift']:.4f}) --")
                for m in MLBL:
                    if m not in st4["pareto"][pt]:
                        continue
                    pr = st4["pareto"][pt][m][s]
                    cl = st7[pt][m][s]
                    ci_str = ""
                    if "target_ci" in pr:
                        tc = pr["target_ci"]; oc = pr["offtarget_abs_ci"]
                        ci_str = f" CI=[{tc['ci_lo']:+.2f},{tc['ci_hi']:+.2f}] offCI=[{oc['ci_lo']:.2f},{oc['ci_hi']:.2f}]"
                    rep.append(
                        f"    {m:13s} | tgt={pr['mean_signed_target']:+6.3f} flip={100*pr['mean_target_flip']:+5.1f}% "
                        f"off={pr['mean_abs_offtarget']:5.3f} CTR={pr['mean_ctr']:5.3f} Sel={pr['mean_selectivity']:5.3f} "
                        f"AB={pr['mean_ab_mass']:.3f} L2={pr['mean_l2_norm']:6.1f} M={pr['mean_mahal_norm']:5.2f} | "
                        f"PPL={cl['wt_ppl_mean']:8.2f} dPPL={cl['wt_delta_ppl']:+8.2f} KL={cl['wt_kl_mean']:6.3f} "
                        f"MMLU={100*cl['mmlu_acc']:5.1f}% TQA={100*cl['tqa_acc']:5.1f}%{ci_str}"
                    )
            rep.append(f"  Neg-symmetry (-2.0) [{pt}]: " + ", ".join(
                f"{m}={st4['neg_symmetry'][pt][m]['mean_signed_target']:+.2f}(CTR={st4['neg_symmetry'][pt][m]['mean_ctr']:.2f})"
                for m in MLBL if m in st4["neg_symmetry"][pt]
            ))
            rep.append(f"  Paired significance @ s=2.0 [{pt}]:")
            for k, v in st4["primary_paired_stats"][pt].items():
                ts = v["target_shift"]; os_ = v["abs_offtarget"]
                rep.append(f"    {k:28s} | d_tgt={ts['mean_diff']:+.3f}(p={ts['t_p']:.2e},d={ts['cohen_d']:+.2f}) "
                           f"d_off={os_['mean_diff']:+.3f}(p={os_['t_p']:.2e},d={os_['cohen_d']:+.2f})")
            rep.append(f"  Gamma sweep @ s=2.0 [{pt}]:")
            for g in sorted(st4["gamma_sweep"][pt].keys(), key=float):
                ge = st4["gamma_sweep"][pt][g]
                rep.append(f"    g={float(g):5.3f} | tgt={ge['mean_signed_target']:+.3f} off={ge['mean_abs_offtarget']:.3f} "
                           f"CTR={ge['mean_ctr']:.3f} Sel={ge['mean_selectivity']:.3f} "
                           f"L2={ge['mean_l2_norm']:6.1f} M={ge['mean_mahal_norm']:5.2f} "
                           f"PPL={ge['mean_wt_ppl']:8.2f} KL={ge['mean_wt_kl']:6.3f}")

        rep.append("\nStage 5 Multi-Concept Composition:")
        for pt in ("probe", "dim"):
            s_k = sorted(next(iter(st5[pt].values()))["runs"].keys(), key=float)[0]
            rep.append(f"  [{pt} @ s={s_k}]")
            for kind in ("aligned", "antagonistic", "mixed"):
                sub = [v["runs"][s_k] for v in st5[pt].values() if v["kind"] == kind]
                if not sub: continue
                line = f"    {kind:12s} (n={len(sub)}): "
                parts = []
                for m in ("additive", "euclidean", "spherical", "md_g0.1", "md_g0.3", "md_clip_g0.1"):
                    ma = np.mean([r[m]["mean_signed_active"] for r in sub])
                    mn = np.mean([r[m]["min_signed_active"] for r in sub])
                    js = np.mean([r[m]["joint_sign_success"] for r in sub])
                    lk = np.mean([r[m]["mean_abs_inactive_leak"] for r in sub])
                    parts.append(f"{m}(act={ma:+.2f},min={mn:+.2f},ok={100*js:.0f}%,lk={lk:.2f})")
                rep.append(line + " | ".join(parts))

        rep.append("\nStage 6 Downstream Nonlinear Leakage (l* -> L-1 CTR):")
        for pt in ("probe", "dim"):
            parts = []
            for m, vals in st6["data"][pt].items():
                c = vals["mean_ctr_proj"]
                parts.append(f"{m}: l*={c[0]:.2e}, l*+1={c[1]:.3f}, mid={c[len(c)//2]:.3f}, L-1={c[-1]:.3f}")
            rep.append(f"  [{pt}] " + " | ".join(parts))

        rep.append("\nStage 8 Sink-Filter Ablation (md_g0.1 @ s=2.0):")
        for pt in ("probe", "dim"):
            for k, v in st8["sink_filter_ablation"][pt].items():
                rep.append(f"  [{pt}] {k:22s}: tgt={v['mean_signed_target']:+.3f} off={v['mean_abs_offtarget']:.3f} "
                           f"CTR={v['mean_ctr']:.3f} L2={v['mean_l2_norm']:6.1f} PPL={v['wt_ppl_mean']:8.2f} KL={v['wt_kl_mean']:6.3f}")

        rep.append("\nStage 8 Depth Ablation (s=2.0):")
        for li in sorted(st8["depth_ablation"].keys(), key=int):
            for pt in ("probe", "dim"):
                parts = [f"{m}(tgt={v['mean_signed_target']:+.2f},CTR={v['mean_ctr']:.2f},KL={v['wt_kl_mean']:.2f})"
                         for m, v in st8["depth_ablation"][li][pt].items()]
                rep.append(f"  l={li} [{pt}]: " + " | ".join(parts))

        rep.append("\nStage 8 Covariance Sample Size N:")
        for nk in sorted(st8["cov_sample_size_ablation"].keys(), key=int):
            sv = st8["cov_sample_size_ablation"][nk]
            rep.append(f"  N={sv['actual_n']:6d}: probe_cos={sv['probe']['mean_cos_to_full_md_g0.1']:.4f} "
                       f"dim_cos={sv['dim']['mean_cos_to_full_md_g0.1']:.4f}")

        rep.append("\nStage 8 Qualitative Samples:")
        for q in st8.get("qualitative_samples_probe_surv_s5.0", []):
            rep.append(f"  PROMPT ({q['tag']}): {q['prompt']}")
            for m, txt in q["outputs"].items():
                rep.append(f"    [{m:10s}]: {txt[:220].replace(chr(10), ' ')}")

    out_txt = RES_DIR / "FULL_METRICS_REPORT.txt"
    out_txt.write_text("\n".join(rep), encoding="utf-8")
    print(f"Wrote {out_txt} ({len(rep)} lines)")


if __name__ == "__main__":
    main()
