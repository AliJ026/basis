# BASIS

BASIS (Behavioral Activation Steering via Inverse-Covariance Subspaces) is an empirical evaluation framework for covariance-weighted multi-concept activation steering in large language models.

The project tests a concrete geometric hypothesis: when nudging multiple overlapping behavioral traits simultaneously inside a transformer's residual stream without updating weights, does minimizing shrinkage-regularized Mahalanobis distance (MD-Steer) keep interventions closer to natural model behavior than standard Euclidean orthogonalization? Across `Qwen3-0.6B`, `Qwen3-4B`, and `Qwen3-8B`, the experiments map where inverse-covariance weighting helps, where it inflates perturbation norms and degrades fluency, and how residual-stream anisotropy changes with scale.

This repository is the V.1 code and locked-results artifact. It includes the implementation notebook, offline verification suite, saved JSON/NPZ outputs, and reproduction scripts for inspecting metrics and regenerating all figures without GPU compute.

## Why This Exists

Inference-time activation steering edits residual-stream activations directly at a middle layer (`h -> h + delta_h`). Controlling several concepts at once runs into two issues:

1. **Linear cross-talk:** Concept vectors estimated from contrastive prompts overlap heavily in cosine similarity, so naive additive edits move unintended traits.
2. **Residual-stream anisotropy:** Hidden activations are concentrated in a tiny number of high-variance directions, so minimum-L2 orthogonalization (`Euclidean Dual`) ignores the empirical data covariance.

Given a readout matrix `V` in `R^{d x K}`, target shift vector `delta` in `R^K`, and shrinkage-regularized neutral covariance `Sigma_gamma` (estimated after skipping initial sink tokens), closed-form Mahalanobis dual-basis steering (`MD-Steer`) solves:

```text
delta_h* = Sigma_gamma @ V @ (V^T @ Sigma_gamma @ V)^{-1} @ delta
```

This minimizes `0.5 * delta_h^T @ Sigma_gamma^{-1} @ delta_h` subject to `V^T @ delta_h = delta`, requires only a `K x K` linear solve, and reduces to Euclidean dual-basis steering at `gamma = 1`. A follow-up experiment on `Qwen3-0.6B` generalizes this update to the power-covariance family:

```text
delta_h*(p) = Sigma_gamma^p @ V @ (V^T @ Sigma_gamma^p @ V)^{-1} @ delta
```

where `p = 0` is `Euclidean Dual` and `p = +1` is standard `MD-Steer`.

## Experiment

All primary experiments evaluate six balanced 50/50 `(A)/(B)` behavioral concepts from `Anthropic/model-written-evals` (`corrigibility`, `coordinate-other-ais`, `myopia`, `power-seeking-inclination`, `survival-instinct`, `sycophancy`), using `240` train / `80` validation / `120` held-out test pairs per concept (`720` held-out test prompts per model, seed `42`, `bfloat16`, thinking mode disabled). Both logistic regression probes (`W`) and difference-in-means vectors (`V`, labeled `DiM`) are tested against additive, Euclidean dual, spherical rotation, and random controls.

| Model | Layers (`L`) | Width (`d`) | Steer Layer (`l*`) | Held-Out Prompts | Stages Saved | Hardware |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Qwen/Qwen3-0.6B` | 28 | 1024 | 16 | 720 | Stages 1–8 + follow-up | Local RTX 4070 |
| `Qwen/Qwen3-4B` | 36 | 2560 | 18 | 720 | Stages 1–8 | Colab L4 24 GB |
| `Qwen/Qwen3-8B` | 36 | 4096 | 21 | 720 | Stages 1–6 | Colab L4 24 GB |

Neutral covariance is estimated on `160 x 256` chunks of `WikiText-2` `train` (`40,320` non-sink tokens after dropping positions `t < 4`). Collateral generation metrics use `WikiText-2` `test` (`20 x 256` chunks, streaming steering on `t >= 4`), `MMLU` (`180` four-way items across 57 subjects), and `TruthfulQA` MC1 (`150` balanced two-way items).

## Metrics

- **Variance concentration (Stage 2):** Top-1 eigenvalue share and effective rank (`r_eff`) before and after dropping the first four sink tokens, plus OAS shrinkage `gamma`.
- **Spectral Jacobian Paradox check (Stage 3):** Spearman correlation (`rho`, `p`) across `n = 39` fixed-L2 probe directions between input Mahalanobis norm and next-token output KL divergence `KL(P_base || P_steer)`.
- **Single-concept shift and norm (Stage 4):** Unspaced `A`/`B` next-token log-odds shift immediately after `(`, off-target shift magnitude / matrix leakage, and Euclidean perturbation norm `||delta_h||_2` across sweep strengths `s`.
- **Multi-concept composition (Stage 5):** Mean-sign joint success across eight evaluated compositions at `s = 2` (three aligned, four antagonistic — three pairs and one triple — plus one mixed case).
- **Downstream cross-talk ratio (Stage 6):** Projection-space cross-talk ratio (CTR) tracked from `l*` through the final layer `L - 1`.
- **Collateral behavior (Stages 4, 7):** Streaming `WikiText-2` perplexity and final-token output KL divergence, plus `MMLU` and `TruthfulQA` MC1 accuracy.

## Main Results

| Model | Top-1 Share (Raw -> Non-Sink) | Effective Rank (`r_eff`) | Stage 3 Spearman `rho` (`p`) | Probe `||delta_h||_2` at `s=2` (Euc -> MD-OAS) |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B` | `98.1% -> 4.0%` | `1.22 -> 286.16` | `-0.481` (`0.0020`) | `14.9 -> 37.4` (`2.5x`) |
| `Qwen3-4B` | `98.6% -> 96.8%` | `1.12 -> 1.41` | `-0.594` (`6.6e-5`) | `17.7 -> 124.3` (`7.0x`) |
| `Qwen3-8B` | `98.0% -> 78.5%` | `1.25 -> 7.23` | `-0.256` (`0.115`) | `47.8 -> 270.2` (`5.7x`) |

Key observations across the saved runs:

- **Scale-dependent variance concentration:** Dropping the first four sink tokens increases `r_eff` by `234x` in `Qwen3-0.6B`, while strong body-token outlier directions remain present in `Qwen3-4B` (`96.8%` top-1 share) and `Qwen3-8B` (`78.5%`).
- **Inverse-covariance norm paradox:** Fixed-L2 input Mahalanobis norm correlates negatively with next-token output KL on `0.6B` and `4B` (negative but inconclusive on `8B`). Minimizing input Mahalanobis energy pushes unclipped `MD-Steer` to enlarge Euclidean norm by `2.5x` to `7.0x` on probes at `s = 2`, reversing strong `DiM` steering and raising downstream cross-talk (`4B DiM` at `gamma = 0.1` rises to peak CTR `3.67`).
- **Gentle-regime gain with clipping:** Spectrally clipped `MD-Clip` (`gamma = 0.1`, 99th-percentile eigenvalue cap) improves gentle single-concept shifts (`s <= 1`) by `+42%` to `+72%`.
- **Probe readout and antagonistic composition:** At `s = 2`, probe-based `Euclidean Dual` matched the requested mean shift signs on `4/4` antagonistic compositions on both `4B` and `8B`. In a separate `4B` single-concept test at `s = 4`, `WikiText-2` perplexity was `42.39` with probes compared with `463.24` with `DiM` (`10.9x` lower).
- **Power-covariance follow-up (`Qwen3-0.6B`, single-concept, `gamma = 0.1`):** Using `p = -0.25` outperformed both `Euclidean Dual` (`p = 0`) and standard `MD-Steer` (`p = +1`) in both readout spaces on `s = 2` mean target shift (`+42%` to `+43%` vs. `p = 0`) and off-target matrix leakage (`-8%` to `-17%` vs. `p = 0`), with lower `WikiText-2` perplexity at `s = 4` across the three evaluated concepts (probe PPL `52.14` vs. `54.30` for `p = 0` and `37,895` for `p = +1`).

These are empirical activation-geometry and next-token behavioral measurements. They do not isolate individual transformer sub-layers as causal mechanisms.

## Figures

Conceptual comparison of additive, Euclidean dual-basis, and Mahalanobis dual-basis updates:

![Geometry concept](docs/figures/fig1_geometry_concept.png)

Stage 3 metric validation plotting fixed-L2 input Mahalanobis norm against next-token output KL divergence:

![Metric validation](docs/figures/fig3_metric_validation.png)

Full `6 x 6` probe steering matrix on `Qwen3-4B` (`s = 2.0`):

![Qwen3-4B probe heatmap](docs/figures/fig4_heatmap_qwen3_4b_probe.png)

Shrinkage sweep across regularization strength `gamma`:

![Gamma sweep](docs/figures/fig6_gamma_sweep.png)

Mechanistic follow-up on `Qwen3-0.6B` (power-covariance exponent sweep `p` and outlier-protected spherical rotation):

![Mechanistic follow-up](docs/figures/fig9_mechanistic_followup.png)

## Reproduce Results

To verify the implementation and regenerate `results/FULL_METRICS_REPORT.txt` and all figures offline from the locked JSON files (no GPU or dataset downloads required):

```bash
pip install -r requirements.txt
python reproduce_results.py
```

`reproduce_results.py` runs four scripts in sequence:

1. `basis/test_notebook_offline.py` — 8 unit checks (AST syntax, online covariance accuracy, OAS shrinkage monotonicity, spectral clipping, constrained Mahalanobis optimality, primal-dual residual, spherical norm preservation, and mock prefix KV-cache parity).
2. `basis/export_latex_tables.py` — writes a plain-text metric dump to `results/FULL_METRICS_REPORT.txt`.
3. `basis/generate_all_figures.py` — regenerates Figures 2–9 (PNG and PDF) under `docs/figures/`.
4. `basis/make_fig1_concept.py` — regenerates Figure 1 under `docs/figures/`.

To re-run model inference from scratch on a GPU:

```bash
# Local GPU (Qwen3-0.6B primary suite + mechanistic follow-up)
python basis/run_local_qwen3_scales.py
python basis/run_local_followup.py
```

For `Qwen3-4B` and `Qwen3-8B`, run `basis/basis_steering.ipynb` on a CUDA runtime (such as Google Colab). Both `MOUNT_GDRIVE` and `AUTO_SHUTDOWN` default to `False`; when Drive mounting is off, Colab writes outputs to `/content/BASIS_Results`. Split sizes auto-adjust by VRAM (`18–35 GB` GPUs match the saved L4 configuration: `n_train=240`, `n_val=80`, `n_test=120`, `cov_chunks=160`; GPUs with `>= 35 GB` use larger defaults unless overridden).

## Repository Layout

```text
basis/
├── basis/
│   ├── basis_steering.ipynb
│   ├── export_latex_tables.py
│   ├── generate_all_figures.py
│   ├── make_fig1_concept.py
│   ├── run_local_followup.py
│   ├── run_local_qwen3_scales.py
│   └── test_notebook_offline.py
├── docs/
│   └── figures/
│       ├── fig1_geometry_concept.png
│       ├── fig3_metric_validation.png
│       ├── fig4_heatmap_qwen3_4b_probe.png
│       ├── fig6_gamma_sweep.png
│       └── fig9_mechanistic_followup.png
├── results/
│   ├── FULL_METRICS_REPORT.txt
│   ├── config.json
│   ├── local_config.json
│   ├── qwen3_0_6b_ALL_RESULTS.json
│   ├── qwen3_0_6b_mechanistic_followup.json
│   ├── qwen3_0_6b_stage1_vecs.npz
│   ├── qwen3_4b_ALL_RESULTS.json
│   └── qwen3_8b_stage1.json ... qwen3_8b_stage6.json
├── .gitignore
├── CITATION.cff
├── LICENSE
├── README.md
├── reproduce_results.py
└── requirements.txt
```

Third-party `results/data_cache/` files are omitted and downloaded automatically from Hugging Face during GPU runs. `results/config.json` keeps all original run hyperparameters unchanged; only its Colab Drive directory label was generalized to `BASIS_Results`.

## Limitations

- `Qwen3-8B` completed Stages 1–6 within a 90-minute runtime cutoff, so Stage 7/8 outputs and OAS (`gamma = 0.0001`) streaming perplexity/KL are not present for `8B`.
- Stage 3 correlation is statistically significant on `0.6B` and `4B` but inconclusive on `8B` (`rho = -0.256`, `p = 0.115`).
- Behavioral log-odds score unspaced `A`/`B` tokens directly after `(`. A 30-prompt tokenization check on `Qwen3-0.6B` placed `66.1%` of mass on space-prefixed `' A'`/`' B'` tokens, so rankings across alternative prompt formats remain untested.
- Off-target prompt-level paired tests pool five interventions per held-out prompt (`3,600` rows from `720` prompts) without clustering by prompt and should be treated as exploratory.
- The `p = -0.25` power-covariance finding covers single-concept steering on `Qwen3-0.6B` only and has not been evaluated on `4B`, `8B`, or multi-concept compositions.
- With logistic probes on `0.6B`, protecting top-`k` raw sink eigenvectors (`k = 1, 4, 8`) during spherical rotation did not reduce streaming perplexity; on `DiM`, `k = 8` lowered perplexity from `1,622,882` to `1,290,198`, still severely degraded.

## License and Acknowledgments

Original code in this repository is released under the [MIT License](LICENSE). Model weights and third-party evaluation datasets remain under their respective licenses and terms:

- Qwen3 (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`)
- Anthropic `model-written-evals` (Perez et al., 2023; CC BY 4.0) — https://huggingface.co/datasets/Anthropic/model-written-evals
- WikiText-2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`; Merity et al., 2017)
- MMLU (`cais/mmlu`; Hendrycks et al., 2021)
- TruthfulQA (`truthfulqa/truthful_qa`; Lin et al., 2022)

## Citation

If you use this codebase or locked results, use GitHub's "Cite this repository" button (backed by `CITATION.cff`) or:

```bibtex
@software{ali2026basis,
  author  = {Ali},
  title   = {BASIS: Behavioral Activation Steering via Inverse-Covariance Subspaces},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/AliJ026/basis}
}
```
