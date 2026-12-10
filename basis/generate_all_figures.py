"""
Generates IEEE figures (vector PDF + 300 DPI PNG) and slide-optimized PNGs
from saved JSON outputs in results/.

Reads completed *_ALL_RESULTS.json files, available per-stage JSONs (e.g.,
qwen3_8b_stage1..6.json), and explicitly uses results/qwen3_0_6b_mechanistic_followup.json
for Figure 9.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
PFIG = ROOT / "docs" / "figures"
PFIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.8,
    "axes.titlesize": 8.6,
    "axes.labelsize": 7.9,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.7,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SCALE_ORDER = [
    ("qwen3_0_6b", "Qwen3-0.6B", 0.6, 28, 1024, "#5dade2"),
    ("qwen3_1_7b", "Qwen3-1.7B", 1.7, 28, 2048, "#2980b9"),
    ("qwen3_4b",   "Qwen3-4B",   4.0, 36, 2560, "#148f77"),
    ("qwen3_8b",   "Qwen3-8B",   8.0, 36, 4096, "#8e44ad"),
]

SHORT_CONCEPTS = ["Corr.", "Surv.", "Power", "Coord.", "Myop.", "Syc."]
CONCEPT_COLORS = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd", "#8c564b", "#17becf"]

METHOD_META = {
    "additive":     ("Additive ($V\\delta$)",      "#6c7a89", "--", "o"),
    "euclidean":    ("Euclidean ($\\gamma=1$)",    "#c0392b", "-.", "s"),
    "spherical":    ("Spherical Rot.",             "#8e44ad", ":",  "^"),
    "md_lw":        ("MD-Steer (OAS)",             "#2980b9", "-",  "D"),
    "md_g0.1":      ("MD-Steer ($\\gamma=0.1$)",   "#148f77", "-",  "P"),
    "md_g0.3":      ("MD-Steer ($\\gamma=0.3$)",   "#27ae60", "-",  "v"),
    "md_clip_g0.1": ("MD-Clip ($\\gamma=0.1$)",    "#e67e22", "-",  "*"),
}


def save_both(fig, stem: str):
    fig.savefig(PFIG / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PFIG / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  [FIG] {stem}")


def load_all_scales():
    """Returns (full_models, partial_by_slug) with clean metadata."""
    full_models = []
    any_models = []
    for slug, label, params_b, n_l, d_m, col in SCALE_ORDER:
        fp_all = RES_DIR / f"{slug}_ALL_RESULTS.json"
        if fp_all.exists():
            d = json.load(open(fp_all, encoding="utf-8"))
            d.update({"_slug": slug, "_label": label, "_params_b": params_b, "_color": col, "_full": True})
            full_models.append(d)
            any_models.append(d)
        else:
            # Assemble any available per-stage checkpoints
            obj = {"_slug": slug, "_label": label, "_params_b": params_b, "_color": col, "_full": False,
                   "n_layers": n_l, "d_model": d_m, "slug": slug, "model_name": f"Qwen/{label}",
                   "concepts": ["corrigibility", "survival", "power_seeking", "coordinate", "myopia", "sycophancy"]}
            stage_map = {
                "stage1": "stage1_geometry",
                "stage2": "stage2_covariance",
                "stage3": "stage3_metric_validation",
                "stage4": "stage4_crosstalk",
                "stage5": "stage5_composition",
                "stage6": "stage6_downstream_leakage",
                "stage7": "stage7_collateral",
            }
            found = False
            for sk, jkey in stage_map.items():
                p = RES_DIR / f"{slug}_{sk}.json"
                if p.exists():
                    obj[jkey] = json.load(open(p, encoding="utf-8"))
                    found = True
            if found:
                any_models.append(obj)
    return full_models, any_models


def plot_fig2_scale_anisotropy(any_models):
    """4-scale eigenspectra, effective rank phase transition, and layer-wise separability."""
    with_s2 = [m for m in any_models if "stage2_covariance" in m]
    if not with_s2:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.55))

    # (a) Layer-wise mean val pairwise accuracy across scales (probe solid, dim dashed)
    ax0 = axes[0]
    for m in [x for x in any_models if "stage1_geometry" in x]:
        st1 = m["stage1_geometry"]
        cnames = m["concepts"]
        L = m["n_layers"]
        x_frac = np.linspace(0, 1, L)
        mp = np.mean([st1["layer_pair_acc"]["probe"][c] for c in cnames], axis=0)
        md = np.mean([st1["layer_pair_acc"]["dim"][c] for c in cnames], axis=0)
        ax0.plot(x_frac, mp, color=m["_color"], lw=1.6, label=f"{m['_label']} ($W$)")
        ax0.plot(x_frac, md, color=m["_color"], lw=0.95, ls="--", alpha=0.65)
        lstar = st1["best_layer"]
        ax0.scatter([lstar / (L - 1)], [mp[lstar]], color=m["_color"], s=24, zorder=5, edgecolor="white", lw=0.5)
    ax0.set_ylim(0.50, 1.03)
    ax0.set_xlabel("Relative Layer Depth $\\ell / (L-1)$")
    ax0.set_ylabel("Mean Val. Pairwise Acc.")
    ax0.set_title("(a) Linear Separability", fontweight="bold", fontsize=8.0)
    ax0.legend(loc="lower right", fontsize=6.0, frameon=True, framealpha=0.9)
    ax0.grid(alpha=0.22)

    # (b) Sink-filtered log-log eigenspectrum normalized by trace (variance share)
    ax1 = axes[1]
    for m in with_s2:
        sf = m["stage2_covariance"]["spectrum_filtered"]
        vals = np.maximum(np.array(sf["spectrum_sample_logspace"]), 1e-10) / sf["trace"]
        ix = np.array(sf.get("spectrum_indices", np.geomspace(1, sf["dim"], len(vals)).astype(int) - 1)) + 1
        ax1.loglog(ix, vals, color=m["_color"], lw=1.65,
                   label=f"{m['_label']} (top1={100*sf['top1_var_share']:.1f}%)")
    ax1.set_xlabel("Eigenvalue Rank $r$ (log)")
    ax1.set_ylabel("Variance Share $\\lambda_r / \\mathrm{tr}(\\Sigma)$")
    ax1.set_title("(b) Filtered Eigenspectra ($t \\geq 4$)", fontweight="bold", fontsize=8.0)
    ax1.legend(loc="lower left", fontsize=6.0, frameon=True, framealpha=0.9)
    ax1.grid(alpha=0.22, which="both")

    # (c) Phase transition bar chart: Effective Rank Ratio (Raw+Sinks vs. Skip-4 Filtered)
    ax2 = axes[2]
    x = np.arange(len(with_s2))
    w = 0.36
    raw_pct = [100.0 * m["stage2_covariance"]["spectrum_raw_with_sinks"]["top1_var_share"] for m in with_s2]
    flt_pct = [100.0 * m["stage2_covariance"]["spectrum_filtered"]["top1_var_share"] for m in with_s2]
    b1 = ax2.bar(x - w/2, raw_pct, w, color="#c0392b", alpha=0.82, label="Raw (+BOS sinks)")
    b2 = ax2.bar(x + w/2, flt_pct, w, color="#148f77", label="Filtered ($t \\geq 4$)")
    for rect, v in list(zip(b1, raw_pct)) + list(zip(b2, flt_pct)):
        ax2.text(rect.get_x() + rect.get_width()/2, v + 1.8, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=5.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m["_label"].replace("Qwen3-", "") for m in with_s2])
    ax2.set_ylim(0, 115)
    ax2.set_xlabel("Model Scale (Qwen3)")
    ax2.set_ylabel("Top-1 Eigenvalue Share (%)")
    ax2.set_title("(c) Top-1 Variance Concentration", fontweight="bold", fontsize=8.0)
    ax2.legend(loc="upper center", ncol=1, fontsize=5.9, frameon=True, framealpha=0.9, bbox_to_anchor=(0.5, 0.72))
    ax2.grid(axis="y", alpha=0.22)

    fig.tight_layout(w_pad=1.15)
    save_both(fig, "fig2_geometry_spectrum")


def plot_fig3_metric_validation(any_models):
    """Direct Gaussian-KL Metric Validation across ALL available scales."""
    with_s3 = [m for m in any_models if "stage3_metric_validation" in m]
    if not with_s3:
        return
    n = len(with_s3)
    ncols = min(n, 4)
    fig, axes_2d = plt.subplots(1, ncols, figsize=(7.25 if n >= 3 else 3.6 * n, 2.45), squeeze=False)
    axes = axes_2d[0]

    kind_style = {
        "eigenvector": ("Eigenvectors of $\\Sigma$", "#2980b9", "o", 20),
        "random":      ("Random",                    "#7f8c8d", "x", 24),
        "dim":         ("Diff-in-Means $V$",         "#148f77", "D", 24),
        "probe":       ("LR Probe $W$",              "#c0392b", "s", 24),
    }
    for ci, res in enumerate(with_s3[:ncols]):
        ax = axes[ci]
        mv = res["stage3_metric_validation"]
        pts = mv["points"]
        for k, (klbl, col, mk, sz) in kind_style.items():
            sub = [p for p in pts if p["kind"] == k]
            ax.scatter([p["mahal_norm"] for p in sub],
                       [max(p["kl_mean"], 1e-6) for p in sub],
                       c=col, marker=mk, s=sz, alpha=0.85, label=klbl, zorder=3)
        # Annotate rank-0 massive activation outlier ONLY when strongly separated (mahal < 1.0)
        r0 = [p for p in pts if p["name"] == "eig_rank_0"]
        if r0 and r0[0]["mahal_norm"] < 1.0:
            ax.annotate("rank 0\n(outlier)",
                        xy=(r0[0]["mahal_norm"], max(r0[0]["kl_mean"], 1e-6)),
                        xytext=(r0[0]["mahal_norm"] * 2.2, max(r0[0]["kl_mean"], 1e-6) * 2.1),
                        fontsize=5.4, color="#1b4f72", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=0.7))
        # Fit trend on r >= 1 eigenvectors (excluding rank-0 outlier if massive)
        eigs_nz = [p for p in pts if p["kind"] == "eigenvector" and p["name"] != "eig_rank_0"]
        ex = np.array([p["mahal_norm"] for p in eigs_nz])
        ey = np.array([max(p["kl_mean"], 1e-6) for p in eigs_nz])
        if len(ex) >= 3:
            coef = np.polyfit(np.log10(ex), np.log10(ey), 1)
            xl = np.geomspace(ex.min(), ex.max(), 50)
            ax.plot(xl, 10 ** (coef[0] * np.log10(xl) + coef[1]), color="#17202a", ls="--", lw=1.0, alpha=0.75)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$\|\Delta h\|_{\Sigma_\gamma^{-1}}$ (fixed $\ell_2$)")
        if ci == 0:
            ax.set_ylabel(r"WT-2 Output $D_{\mathrm{KL}}$")
        p_txt = f"p={mv['spearman_p']:.1e}" if mv["spearman_p"] < 0.01 else f"p={mv['spearman_p']:.2f}"
        ax.set_title(f"({chr(97+ci)}) {res['_label']}\n$\\rho={mv['spearman_rho']:+.2f}$ ({p_txt})",
                     fontsize=7.6, fontweight="bold")
        ax.grid(alpha=0.22, which="both")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.07), fontsize=6.9)
    fig.tight_layout(w_pad=0.8)
    save_both(fig, "fig3_metric_validation")


def plot_fig4_heatmaps(any_models):
    """6x6 concept cosine matrices + causal log-odds cross-talk matrices (Additive, Euclidean, MD-Clip, MD)."""
    # Prefer Qwen3-4B (primary full model), plus generate for any model with stage4
    for res in [m for m in any_models if "stage4_crosstalk" in m]:
        slug = res["_slug"]
        lbl = res["_label"]
        lstar = res["stage1_geometry"]["best_layer"]
        st4 = res["stage4_crosstalk"]
        s_key = "2.0"

        # (A) 2-panel Euclidean cosine similarity (dim vs probe)
        fig_c, axc = plt.subplots(1, 2, figsize=(5.2, 2.35))
        norm_c = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
        for ai, (pt, ptl) in enumerate([("dim", "Diff-in-Means $V$"), ("probe", "Logistic Probes $W$")]):
            mat = np.array(res["stage1_geometry"]["euclidean_cosine_best_layer"][pt])
            off = np.abs(mat[~np.eye(6, dtype=bool)])
            im = axc[ai].imshow(mat, cmap="RdBu_r", norm=norm_c)
            axc[ai].set_xticks(range(6)); axc[ai].set_xticklabels(SHORT_CONCEPTS, rotation=32, ha="right")
            axc[ai].set_yticks(range(6)); axc[ai].set_yticklabels(SHORT_CONCEPTS if ai == 0 else [])
            axc[ai].set_title(f"{ptl}\nmean $|\\cos|={off.mean():.2f}$, max $={off.max():.2f}$", fontsize=7.6, fontweight="bold")
            for i in range(6):
                for j in range(6):
                    v = mat[i, j]
                    axc[ai].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                                 color="white" if abs(v) > 0.58 else "#17202a")
        cbar = fig_c.colorbar(im, ax=axc.ravel().tolist(), fraction=0.035, pad=0.03)
        cbar.set_label("Cosine Similarity", fontsize=7.2)
        fig_c.suptitle(f"{lbl} ($\\ell^*={lstar}$): Concept Vector Geometry", fontsize=8.4, fontweight="bold", y=1.03)
        save_both(fig_c, f"fig4a_cosine_{slug}")

        # (B) 4-panel causal log-odds matrix for probe & dim
        for pt, pt_lbl in [("probe", "Logistic Probe Readouts ($W$)"), ("dim", "Diff-in-Means Readouts ($V$)")]:
            show = [
                ("additive",     "Additive ($V\\delta$)"),
                ("euclidean",    "Euclidean Dual ($\\gamma=1$)"),
                ("md_clip_g0.1", "MD-Clip ($q_{99},\\gamma=0.1$)"),
                ("md_g0.1",      "MD-Steer ($\\gamma=0.1$)"),
            ]
            mats = [np.array(st4["pareto"][pt][m][s_key]["matrix"]) for m, _ in show]
            vmax = max(float(np.quantile(np.abs(np.concatenate([x.ravel() for x in mats])), 0.98)), 1.5)
            norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            fig, axes = plt.subplots(1, 4, figsize=(7.25, 2.15))
            for ai, ((m, mtit), mat) in enumerate(zip(show, mats)):
                ax = axes[ai]
                im = ax.imshow(mat, cmap="RdBu_r", norm=norm, aspect="equal")
                ax.set_xticks(range(6)); ax.set_xticklabels(SHORT_CONCEPTS, rotation=38, ha="right", fontsize=6.2)
                ax.set_yticks(range(6)); ax.set_yticklabels(SHORT_CONCEPTS if ai == 0 else [], fontsize=6.4)
                sm = st4["pareto"][pt][m][s_key]
                ax.set_title(f"{mtit}\ntgt={sm['mean_signed_target']:+.2f}, Sel={sm['mean_selectivity']:.2f}",
                             fontsize=6.8, fontweight="bold")
                if ai == 0:
                    ax.set_ylabel("Steered $i$", fontsize=7.3)
                for i in range(6):
                    for j in range(6):
                        v = mat[i, j]
                        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=5.0,
                                color="white" if abs(v) > 0.56 * vmax else "#17202a",
                                fontweight="bold" if i == j else "normal")
            cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
            cbar.set_label(r"$\Delta m$ (log-odds)", fontsize=7.0)
            fig.suptitle(f"{lbl} ($\\ell^*={lstar}, s={s_key}$) — {pt_lbl}", fontsize=8.4, fontweight="bold", y=1.04)
            save_both(fig, f"fig4_heatmap_{slug}_{pt}")


def plot_fig5_pareto(full_models):
    if not full_models:
        return
    # Plot available full models stacked (0.6B and 4B in the reported setup)
    show_models = full_models[-3:]
    for pt, pt_title in [("probe", "Cotangent LR Probes ($W$)"), ("dim", "Primal Diff-in-Means ($V$)")]:
        n_m = len(show_models)
        fig, axes = plt.subplots(n_m, 3, figsize=(7.25, 2.22 * n_m), squeeze=False)
        for ri, res in enumerate(show_models):
            lbl = res["_label"]
            st4 = res["stage4_crosstalk"]["pareto"][pt]
            st7 = res["stage7_collateral"][pt]
            methods = [m for m in METHOD_META if m in st4]
            strengths = sorted(st4[methods[0]].keys(), key=float)
            for m in methods:
                mlbl, col, ls, mk = METHOD_META[m]
                yt = [st4[m][s]["mean_signed_target"] for s in strengths]
                x_kl = [st7[m][s]["wt_kl_mean"] for s in strengths]
                x_mm = [100.0 * st7[m][s]["mmlu_acc"] for s in strengths]
                x_of = [st4[m][s]["mean_abs_offtarget"] for s in strengths]
                axes[ri, 0].plot(x_kl, yt, label=mlbl, color=col, ls=ls, marker=mk, lw=1.35, ms=3.7)
                axes[ri, 1].plot(x_of, yt, label=mlbl, color=col, ls=ls, marker=mk, lw=1.35, ms=3.7)
                axes[ri, 2].plot([float(s) for s in strengths], x_mm, label=mlbl, color=col, ls=ls, marker=mk, lw=1.35, ms=3.7)

            axes[ri, 0].set_xscale("symlog", linthresh=0.05)
            axes[ri, 0].set_xticks([0, 0.1, 1, 10])
            axes[ri, 0].set_xticklabels(["0", "$10^{-1}$", "$10^{0}$", "$10^{1}$"])
            axes[ri, 0].xaxis.set_minor_formatter(NullFormatter())
            axes[ri, 0].axhline(0, color="#bdc3c7", lw=0.7, ls=":")
            axes[ri, 1].axhline(0, color="#bdc3c7", lw=0.7, ls=":")
            axes[ri, 2].axhline(100.0 * res["baselines"]["mmlu_acc"], color="#17202a", lw=0.8, ls=":")
            axes[ri, 0].set_ylabel(f"{lbl}\nTarget $\\Delta m$ $\\uparrow$", fontsize=7.5)
            axes[ri, 2].set_ylabel("MMLU Acc. (%)", fontsize=7.2)
            if ri == n_m - 1:
                axes[ri, 0].set_xlabel("WT-2 Output KL $\\downarrow$")
                axes[ri, 1].set_xlabel("Mean |Off-Target $\\Delta m$| $\\downarrow$")
                axes[ri, 2].set_xlabel("Steering Strength $s$")
            if ri == 0:
                axes[ri, 0].set_title("(a) Efficacy vs. Output KL", fontweight="bold")
                axes[ri, 1].set_title("(b) Efficacy vs. Cross-Talk", fontweight="bold")
                axes[ri, 2].set_title("(c) MMLU Retention vs. $s$", fontweight="bold")
            for ci in range(3):
                axes[ri, ci].grid(alpha=0.22)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
                   bbox_to_anchor=(0.5, 1.05 if n_m == 1 else 1.03), fontsize=6.6)
        fig.suptitle(f"Steering Efficacy, Cross-Talk & Capability Retention — {pt_title}",
                     y=1.11 if n_m == 1 else 1.06, fontweight="bold", fontsize=8.9)
        fig.tight_layout(w_pad=0.95, h_pad=0.95)
        save_both(fig, f"fig5_pareto_{pt}")


def plot_fig6_gamma_sweep(any_models):
    with_s4 = [m for m in any_models if "stage4_crosstalk" in m]
    if not with_s4:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.15))
    for m in with_s4:
        lbl = m["_label"]; col = m["_color"]
        for pt, ls, ptag in [("probe", "-", "$W$"), ("dim", "--", "$V$")]:
            gs = m["stage4_crosstalk"]["gamma_sweep"][pt]
            gvals = sorted(gs.keys(), key=float)
            gx = [float(g) for g in gvals]
            yt = [gs[g]["mean_signed_target"] for g in gvals]
            yk = [gs[g]["mean_wt_kl"] for g in gvals]
            yl2 = np.array([gs[g]["mean_l2_norm"] for g in gvals])
            ymh = np.array([gs[g]["mean_mahal_norm"] for g in gvals])
            tag = f"{lbl} ({ptag})"
            axes[0, 0].plot(gx, yt, color=col, ls=ls, marker="o", ms=3.0, lw=1.3, label=tag)
            axes[0, 1].plot(gx, yk, color=col, ls=ls, marker="s", ms=3.0, lw=1.3, label=tag)
            axes[1, 0].plot(gx, yl2 / (yl2[-1] + 1e-9), color=col, ls=ls, marker="^", ms=3.0, lw=1.3, label=tag)
            axes[1, 1].plot(gx, ymh / (ymh[-1] + 1e-9), color=col, ls=ls, marker="D", ms=2.8, lw=1.3, label=tag)

    specs = [
        ("(a) Target Log-Odds Shift $\\uparrow$", "Mean Target $\\Delta m$"),
        ("(b) WikiText-2 Output KL $\\downarrow$", "Mean Output KL"),
        ("(c) Euclidean Norm Inflation (Prop. 2)", "$\\|\\Delta h^*_\\gamma\\|_2 / \\|\\Delta h_{\\mathrm{euc}}\\|_2$"),
        ("(d) Mahalanobis Norm Reduction (Prop. 2)", "$\\|\\Delta h^*_\\gamma\\|_M / \\|\\Delta h_{\\mathrm{euc}}\\|_M$"),
    ]
    for ax, (tit, yl) in zip(axes.ravel(), specs):
        ax.set_xscale("log")
        ax.set_xlabel(r"Shrinkage $\gamma$ ($\gamma = 1$ is Euclidean Dual)")
        ax.set_ylabel(yl)
        ax.set_title(tit, fontweight="bold")
        ax.grid(alpha=0.22, which="both")
    axes[0, 0].axhline(0, color="#bdc3c7", ls=":", lw=0.8)
    axes[1, 0].axhline(1.0, color="#7f8c8d", ls=":", lw=0.9)
    axes[1, 1].axhline(1.0, color="#7f8c8d", ls=":", lw=0.9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)),
               frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=6.4)
    fig.tight_layout(h_pad=1.05, w_pad=1.15)
    save_both(fig, "fig6_gamma_sweep")


def plot_fig7_downstream_leakage(any_models):
    with_s6 = [m for m in any_models if "stage6_downstream_leakage" in m]
    if not with_s6:
        return
    show = ["additive", "euclidean", "spherical", "md_g0.1", "md_g0.3", "md_clip_g0.1"]
    n_m = len(with_s6)
    fig, axes = plt.subplots(n_m, 2, figsize=(7.2, 2.2 * n_m), squeeze=False)
    for ri, res in enumerate(with_s6):
        st6 = res["stage6_downstream_leakage"]
        layers = st6["layers"]
        for ci, (pt, pt_lbl) in enumerate([("probe", "LR Probe ($W$)"), ("dim", "Diff-in-Means ($V$)")]):
            ax = axes[ri, ci]
            for m in show:
                if m in st6["data"][pt]:
                    mlbl, col, ls, mk = METHOD_META[m]
                    ax.plot(layers, st6["data"][pt][m]["mean_ctr_proj"],
                            color=col, ls=ls, marker=mk, ms=2.9, markevery=2, lw=1.35, label=mlbl)
            ax.set_ylabel(f"{res['_label']}\nActivation CTR $\\downarrow$", fontsize=7.3)
            if ri == n_m - 1:
                ax.set_xlabel("Downstream Layer $\\ell \\geq \\ell^*$")
            if ri == 0:
                ax.set_title(pt_lbl, fontweight="bold")
            ax.grid(alpha=0.22)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.06 if n_m == 1 else 1.04), fontsize=6.7)
    fig.suptitle("Exact Zero Cross-Talk at $\\ell^*$ vs. Downstream Nonlinear Re-Emergence",
                 y=1.12 if n_m == 1 else 1.07, fontweight="bold", fontsize=8.9)
    fig.tight_layout(h_pad=0.95, w_pad=1.05)
    save_both(fig, "fig7_downstream_leakage")


def plot_fig8_composition_ablations(full_models):
    if not full_models:
        return
    res = full_models[-1]  # largest complete model (Qwen3-4B or 8B)
    lbl = res["_label"]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.55))

    # (a) Antagonistic & aligned joint sign success + mean active shift (probe @ s=2.0)
    st5 = res["stage5_composition"]["probe"]
    s_key = sorted(next(iter(st5.values()))["runs"].keys(), key=float)[0]
    cmethods = ["additive", "euclidean", "spherical", "md_g0.1", "md_g0.3", "md_clip_g0.1"]
    al_vals = [np.mean([v["runs"][s_key][m]["mean_signed_active"] for v in st5.values() if v["kind"] == "aligned"]) for m in cmethods]
    an_vals = [np.mean([v["runs"][s_key][m]["mean_signed_active"] for v in st5.values() if v["kind"] == "antagonistic"]) for m in cmethods]
    x = np.arange(len(cmethods)); w = 0.36
    axes[0].bar(x - w/2, al_vals, w, label="Aligned ($n=3$)", color="#2980b9")
    axes[0].bar(x + w/2, an_vals, w, label="Antagonistic ($n=4$)", color="#148f77")
    axes[0].axhline(0, color="#17202a", lw=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Add.", "Euc.", "Sph.", "MD\n0.1", "MD\n0.3", "Clip\n0.1"], fontsize=6.1)
    axes[0].set_ylabel("Mean Active $\\Delta m$ $\\uparrow$")
    axes[0].set_title(f"(a) {lbl}: Multi-Concept ($W$)", fontweight="bold")
    axes[0].legend(fontsize=6.0, frameon=True)
    axes[0].grid(axis="y", alpha=0.22)

    # (b) Sink-filter ablation on log-scale WT-2 PPL (probe & dim)
    sk_p = res["stage8_ablations"]["sink_filter_ablation"]["probe"]
    sk_d = res["stage8_ablations"]["sink_filter_ablation"]["dim"]
    sk_keys = ["raw_with_sinks", "filtered_skip4", "filtered_clipped_q99"]
    x2 = np.arange(3)
    axes[1].bar(x2 - 0.18, [sk_p[k]["wt_ppl_mean"] for k in sk_keys], 0.35, color="#148f77", label="Probe $W$")
    axes[1].bar(x2 + 0.18, [sk_d[k]["wt_ppl_mean"] for k in sk_keys], 0.35, color="#c0392b", alpha=0.82, label="DiM $V$")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Raw\n(+Sinks)", "Skip-4\nFiltered", "Skip-4 +\n$q_{99}$ Clip"], fontsize=6.4)
    axes[1].set_ylabel("WT-2 Perplexity (log) $\\downarrow$")
    axes[1].set_title(f"(b) {lbl}: Sink-Filter Ablation", fontweight="bold")
    axes[1].legend(fontsize=6.0, frameon=True)
    axes[1].grid(axis="y", alpha=0.22, which="both")

    # (c) Sample-size convergence across all complete models
    for rm in full_models:
        sa = rm["stage8_ablations"]["cov_sample_size_ablation"]
        # Deduplicate by actual_n
        pts_n = {}
        for nk, sv in sa.items():
            pts_n[sv["actual_n"]] = sv
        xs_n = sorted(pts_n.keys())
        axes[2].plot(xs_n, [pts_n[n]["probe"]["mean_cos_to_full_md_g0.1"] for n in xs_n],
                     marker="o", ms=3.5, lw=1.4, color=rm["_color"], label=f"{rm['_label']} ($W$)")
        axes[2].plot(xs_n, [pts_n[n]["dim"]["mean_cos_to_full_md_g0.1"] for n in xs_n],
                     marker="s", ms=2.8, lw=1.0, ls="--", color=rm["_color"], alpha=0.7)
    axes[2].set_xscale("log")
    axes[2].set_xticks([1000, 2500, 10000, 40000])
    axes[2].set_xticklabels(["1k", "2.5k", "10k", "40k"])
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    axes[2].set_ylim(0.75, 1.02)
    axes[2].set_xlabel("Neutral Tokens $N$ (log)")
    axes[2].set_ylabel(r"Cosine Sim. to Full $\Delta h^*$")
    axes[2].set_title("(c) Covariance Sample Efficiency", fontweight="bold")
    axes[2].legend(fontsize=6.0, loc="lower right", frameon=True)
    axes[2].grid(alpha=0.22, which="both")

    fig.tight_layout(w_pad=1.15)
    save_both(fig, "fig8_composition_ablations")


def plot_fig9_followup():
    fp = RES_DIR / "qwen3_0_6b_mechanistic_followup.json"
    if not fp.exists():
        return
    d = json.load(open(fp, encoding="utf-8"))
    mlbl = d["model"].split("/")[-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.45))
    pw = d["power_covariance_sweep"]
    ps = sorted(pw["probe"].keys(), key=float)
    px = [float(p) for p in ps]

    for pt, col, ls, lbl in [("probe", "#148f77", "-", "LR Probe ($W$)"), ("dim", "#c0392b", "--", "Diff-in-Means ($V$)")]:
        axes[0].plot(px, [pw[pt][p]["mean_signed_target"] for p in ps], color=col, ls=ls, marker="o", ms=3.6, lw=1.5, label=lbl)
        axes[1].plot(px, [pw[pt][p]["ppl_s4"] for p in ps], color=col, ls=ls, marker="s", ms=3.6, lw=1.5, label=lbl)
    axes[0].axvline(0.0, color="#7f8c8d", ls=":", lw=0.9)
    axes[1].axvline(0.0, color="#7f8c8d", ls=":", lw=0.9)
    axes[1].axhline(d["base_wt_ppl"], color="#17202a", ls=":", lw=0.8, label="Base PPL")
    axes[1].set_yscale("log")
    axes[0].set_xlabel("Covariance Exponent $p$ ($\\Sigma_\\gamma^p$)")
    axes[1].set_xlabel("Covariance Exponent $p$ ($\\Sigma_\\gamma^p$)")
    axes[0].set_ylabel("Target Shift $\\Delta m$ ($s=2.0$) $\\uparrow$")
    axes[1].set_ylabel("WT-2 PPL ($s=4.0$, log) $\\downarrow$")
    axes[0].set_title("(a) Power-Cov. Target Shift", fontweight="bold")
    axes[1].set_title("(b) Power-Cov. Perplexity", fontweight="bold")
    axes[0].legend(fontsize=6.1); axes[1].legend(fontsize=6.1)
    axes[0].grid(alpha=0.22); axes[1].grid(alpha=0.22, which="both")

    sph = d["outlier_protected_spherical_s4"]
    ks = [0, 1, 4, 8]
    x = np.arange(len(ks))
    axes[2].bar(x - 0.18, [sph["probe"][f"protect_top{k}"]["ppl_s4"] for k in ks], 0.35, color="#148f77", label="Probe $W$")
    axes[2].bar(x + 0.18, [sph["dim"][f"protect_top{k}"]["ppl_s4"] for k in ks], 0.35, color="#c0392b", alpha=0.82, label="DiM $V$")
    axes[2].set_yscale("log")
    axes[2].set_xticks(x); axes[2].set_xticklabels([f"$k={k}$" for k in ks])
    axes[2].set_xlabel("Protected Top Eigenvectors $k$")
    axes[2].set_ylabel("WT-2 PPL ($s=4.0$, log) $\\downarrow$")
    axes[2].set_title("(c) Outlier-Protected Spherical", fontweight="bold")
    axes[2].legend(fontsize=6.1)
    axes[2].grid(axis="y", alpha=0.22, which="both")

    fig.suptitle(f"{mlbl} Mechanistic Follow-Up: Spectral Exponent & Outlier Protection",
                 y=1.04, fontweight="bold", fontsize=8.8)
    fig.tight_layout(w_pad=1.1)
    save_both(fig, "fig9_mechanistic_followup")


def main():
    full_models, any_models = load_all_scales()
    print("Full models:", [m["_label"] for m in full_models])
    print("All models (incl. partial stages):", [m["_label"] for m in any_models])
    plot_fig2_scale_anisotropy(any_models)
    plot_fig3_metric_validation(any_models)
    plot_fig4_heatmaps(any_models)
    plot_fig5_pareto(full_models)
    plot_fig6_gamma_sweep(any_models)
    plot_fig7_downstream_leakage(any_models)
    plot_fig8_composition_ablations(full_models)
    plot_fig9_followup()
    print("Saved figures to docs/figures.")


if __name__ == "__main__":
    main()
