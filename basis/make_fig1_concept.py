"""
Generates publication-grade, mathematically EXACT Figure 1 (2-panel conceptual diagram):
  Panel (a): Cross-talk in 2D concept plane (K=2 correlated concepts: Additive vs Dual-Basis).
  Panel (b): Staying on the anisotropic manifold inside the null-space ker(v_2^T) (d=3 -> 2D slice):
             exact Euclidean Dual (gamma=1) vs. Mahalanobis Dual-Basis MD-Steer (gamma -> 0),
             showing exact feasible hyperplane, nested Gaussian covariance ellipses,
             tangency point, and continuous shrinkage path gamma in [0.02, 1.0].

Exports BOTH:
  - paper/figures/fig1_geometry_concept.pdf (vector, for IEEE LaTeX)
  - paper/figures/fig1_geometry_concept.png (300 DPI, for LaTeX fallback & PowerPoint slides)
  - slides/assets/slide_fig1_simple.png (clean, presentation-friendly version with highway labels!)
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_figure(simple_labels: bool = False, out_paths=()):
    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(7.15, 3.15) if not simple_labels else (11.6, 4.95),
        gridspec_kw={"width_ratios": [1.0, 1.28]},
    )
    fig.patch.set_facecolor("white")

    # ================================================================
    # PANEL (a): Cross-Talk Problem (K=2 correlated concepts)
    # ================================================================
    v1 = np.array([1.0, 0.0])
    cos_12 = 0.62
    v2 = np.array([cos_12, np.sqrt(1.0 - cos_12**2)])
    V = np.column_stack([v1, v2])
    delta = np.array([1.0, 0.0])

    dh_add = V @ delta                             # [1.0, 0.0] -> v2^T dh = +0.62 (leak!)
    dh_dual = V @ np.linalg.solve(V.T @ V, delta)  # [1.0, -0.79] -> v1^T=1, v2^T=0!

    ax1.axhline(0, color="#dde1e6", lw=0.7, zorder=0)
    ax1.axvline(0, color="#dde1e6", lw=0.7, zorder=0)

    # Target line v1^T dh = 1.0 (vertical x = 1)
    ys = np.linspace(-1.25, 1.15, 100)
    ax1.plot(np.ones_like(ys), ys, color="#1b4f72", ls="--", lw=1.2, zorder=1,
             label=r"Target: $v_1^\top \Delta h = \delta_1$" if not simple_labels else "Target line (Concept 1 = +1)")

    # Null-space line v2^T dh = 0
    xs = np.linspace(-0.4, 1.45, 100)
    ys_null = -(v2[0] / v2[1]) * xs
    ax1.plot(xs, ys_null, color="#148f77", ls=":", lw=1.4, zorder=1,
             label=r"Zero leakage: $v_2^\top \Delta h = 0$" if not simple_labels else "Zero side-effect line (Concept 2 = 0)")

    # Show orthogonal projection of dh_add onto v2 (leakage)
    leak_pt = (v2 @ dh_add) * v2
    ax1.plot([dh_add[0], leak_pt[0]], [dh_add[1], leak_pt[1]], color="#c0392b", ls="--", lw=1.0, alpha=0.8)
    ax1.annotate(
        "", xy=leak_pt, xytext=(0, 0),
        arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.0, alpha=0.55)
    )
    ax1.text(leak_pt[0]*0.42 - 0.16, leak_pt[1]*0.55 + 0.14,
             f"Leakage\n+{cos_12:.2f}" if not simple_labels else f"Unwanted\nleak (+{cos_12:.2f})",
             color="#c0392b", fontsize=7.0 if not simple_labels else 9.0, fontweight="bold", ha="center")

    # Concept basis arrows (faint)
    ax1.annotate("", xy=v2*1.05, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#5d6d7e", lw=1.2, alpha=0.65))
    ax1.text(v2[0]*1.07 + 0.04, v2[1]*1.03,
             r"$v_2$ (untouched)" if not simple_labels else "Concept 2\n(keep unchanged)",
             color="#34495e", fontsize=7.2 if not simple_labels else 9.0, va="center")

    ax1.annotate("", xy=v1*1.32, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#5d6d7e", lw=1.0, alpha=0.45))
    ax1.text(1.33, 0.06, r"$v_1$" if not simple_labels else "Concept 1",
             color="#34495e", fontsize=7.2 if not simple_labels else 9.0, ha="center")

    # Additive steering vector
    ax1.annotate("", xy=dh_add, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#7f8c8d", lw=2.3))
    ax1.scatter(*dh_add, color="#7f8c8d", s=34, zorder=5)
    ax1.text(dh_add[0] + 0.04, dh_add[1] - 0.15,
             "Additive\n" + (r"($v_1 \delta_1$)" if not simple_labels else "(causes cross-talk)"),
             color="#566573", fontsize=7.0 if not simple_labels else 8.8, fontweight="bold")

    # Dual-basis steering vector
    ax1.annotate("", xy=dh_dual, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#148f77", lw=2.4))
    ax1.scatter(*dh_dual, color="#148f77", s=38, zorder=5)
    ax1.text(dh_dual[0] + 0.06, dh_dual[1] + 0.08,
             "Dual-Basis\n(0 leak on " + (r"$v_2$)" if not simple_labels else "Concept 2)"),
             color="#0e6251", fontsize=6.9 if not simple_labels else 8.8, fontweight="bold", ha="left", va="center")

    ax1.scatter(0, 0, color="#17202a", s=26, zorder=6)
    ax1.set_xlim(-0.28, 1.66)
    ax1.set_ylim(-1.18, 1.08)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel(r"Projection along $v_1$" if not simple_labels else "Concept 1 direction")
    ax1.set_ylabel(r"Orthogonal component ($v_1^\perp$)" if not simple_labels else "Perpendicular direction")
    ax1.set_title("(a) Superposition & Linear Cross-Talk" if not simple_labels else "1. Fixing Side-Effects (Cross-Talk)",
                  fontweight="bold", pad=7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dbdb",
               fontsize=6.5 if not simple_labels else 8.2)

    # ================================================================
    # PANEL (b): Anisotropic Manifold Inside Feasible Slice (d > K)
    # ================================================================
    # Exact 2D subspace inside ker(v2^T) with anisotropic covariance Sigma
    ang = np.deg2rad(32.0)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    lam1, lam2 = 1.65, 0.14   # Anisotropic activation cloud ("highway")
    Sigma = R @ np.diag([lam1, lam2]) @ R.T
    avg_var = 0.5 * np.trace(Sigma)

    # Sample background neutral activations (visual cloud)
    rng = np.random.default_rng(7)
    pts = rng.multivariate_normal([0.0, 0.0], Sigma, size=260)
    ax2.scatter(pts[:, 0], pts[:, 1], s=7 if not simple_labels else 14, color="#85c1e9", alpha=0.33, edgecolors="none", zorder=0,
                label="Neutral activations" if simple_labels else r"Neutral states $h \sim (\mu_\ell, \Sigma_\ell)$")

    # Nested Mahalanobis ellipses (1-sigma, 2-sigma, 3-sigma)
    for k_sig, alp, lw_e in [(1.0, 0.55, 1.0), (2.0, 0.35, 0.9), (3.0, 0.22, 0.8)]:
        ell = Ellipse(
            xy=(0, 0),
            width=2 * k_sig * np.sqrt(lam1),
            height=2 * k_sig * np.sqrt(lam2),
            angle=np.rad2deg(ang),
            facecolor="none", edgecolor="#2e86c1", lw=lw_e, ls="-" if k_sig == 1.0 else "--", alpha=alp, zorder=1
        )
        ax2.add_patch(ell)
    # Label 1-sigma ellipse
    ax2.text(-1.15, -0.52, r"$1\sigma$" if not simple_labels else "Normal cloud\n(\"highway\")",
             color="#1f618d", fontsize=6.8 if not simple_labels else 8.8, ha="center")

    # Constraint inside slice: u1^T dh = delta1 (rotated so tangent point != Euclidean projection)
    u_ang = np.deg2rad(-24.0)
    u1 = np.array([np.cos(u_ang), np.sin(u_ang)])
    d1 = 0.78

    # Plot feasible line {x : u1^T x = d1}
    t_vals = np.linspace(-1.6, 2.3, 200)
    u_perp = np.array([-u1[1], u1[0]])
    line_pts = d1 * u1[None, :] + t_vals[:, None] * u_perp[None, :]
    ax2.plot(line_pts[:, 0], line_pts[:, 1], color="#1b4f72", ls="--", lw=1.25, zorder=2,
             label=r"Feasible set: $V^\top \Delta h = \delta$" if not simple_labels else "All exact zero-leak pushes")

    # Exact Euclidean dual solution (gamma = 1): shortest L2 segment
    dh_euc_2 = d1 * u1
    # Mahalanobis dual solution (gamma = 0.02): tangent to innermost ellipse
    gammas = np.geomspace(1.0, 0.01, 60)
    path_pts = []
    for g in gammas:
        Sg = (1.0 - g) * Sigma + g * avg_var * np.eye(2)
        sv = Sg @ u1
        path_pts.append(sv * (d1 / (u1 @ sv)))
    path_pts = np.array(path_pts)
    dh_md_2 = path_pts[-1]
    dh_md_mid = path_pts[np.argmin(np.abs(gammas - 0.15))]

    # Exact Mahalanobis energy of both
    S_inv = np.linalg.inv(Sigma)
    m_euc = np.sqrt(dh_euc_2 @ S_inv @ dh_euc_2)
    m_md  = np.sqrt(dh_md_2 @ S_inv @ dh_md_2)

    # Tangent Mahalanobis ellipse through dh_md_2
    ell_tan = Ellipse(
        xy=(0, 0),
        width=2 * m_md * np.sqrt(lam1),
        height=2 * m_md * np.sqrt(lam2),
        angle=np.rad2deg(ang),
        facecolor="#a3e4d7", edgecolor="#148f77", lw=1.3, alpha=0.22, zorder=1
    )
    ax2.add_patch(ell_tan)

    # Shrinkage trajectory from gamma=1 -> 0.01
    ax2.plot(path_pts[:, 0], path_pts[:, 1], color="#f39c12", lw=2.8, alpha=0.85, zorder=3,
             label=r"Shrinkage path $\gamma: 1 \to 0$" if not simple_labels else "Blending knob (γ)")

    # Euclidean vector (off-manifold)
    ax2.annotate("", xy=dh_euc_2, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#e74c3c", lw=2.3), zorder=4)
    ax2.scatter(*dh_euc_2, color="#e74c3c", s=38, marker="s", zorder=6)
    ax2.text(dh_euc_2[0] + 0.06, dh_euc_2[1] - 0.42,
             (f"Euclidean ($\\gamma=1$)\n$d_M={m_euc:.2f}\\sigma$ (off-manifold)"
              if not simple_labels else f"Euclidean push\n({m_euc:.1f}σ — off the road!)"),
             color="#b03a2e", fontsize=6.9 if not simple_labels else 8.8, fontweight="bold", ha="center")

    # MD-Steer vector (tangent to 1-sigma ellipse)
    ax2.annotate("", xy=dh_md_2, xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color="#148f77", lw=2.5), zorder=5)
    ax2.scatter(*dh_md_2, color="#148f77", s=44, marker="D", zorder=7)
    ax2.text(dh_md_2[0] - 0.12, dh_md_2[1] + 0.24,
             (f"MD-Steer (Ours)\n$d_M={m_md:.2f}\\sigma$ (tangent)"
              if not simple_labels else f"MD-Steer (Ours)\n({m_md:.1f}σ — stays on road!)"),
             color="#0e6251", fontsize=6.9 if not simple_labels else 8.8, fontweight="bold", ha="center")

    ax2.scatter(0, 0, color="#17202a", s=26, zorder=8)
    ax2.set_xlim(-1.85, 2.15)
    ax2.set_ylim(-1.25, 1.55)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel(r"Null-space coord. $e_1 \in \ker(v_2^\top)$" if not simple_labels else "Hidden-state direction 1")
    ax2.set_ylabel(r"Null-space coord. $e_2 \in \ker(v_2^\top)$" if not simple_labels else "Hidden-state direction 2")
    ax2.set_title("(b) Minimum-KL Projection on Anisotropic Manifold" if not simple_labels else "2. Staying on the Highway (Manifold)",
                  fontweight="bold", pad=7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#d5dbdb", fontsize=6.7 if not simple_labels else 8.5)

    fig.tight_layout(w_pad=1.6)
    for op in out_paths:
        fig.savefig(op, bbox_inches="tight", dpi=300)
        print("Saved:", op)
    plt.close(fig)


make_figure(
    simple_labels=False,
    out_paths=[FIG_DIR / "fig1_geometry_concept.pdf", FIG_DIR / "fig1_geometry_concept.png"],
)
