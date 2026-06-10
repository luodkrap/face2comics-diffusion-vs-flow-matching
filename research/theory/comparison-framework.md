# Comparison Framework — Diffusion vs Flow Matching

> Replaces the earlier `research-plan-draft.txt` draft. Positions the core research question and the axes along which the two families will be compared.

## Research Question

> For the face-to-comics style-transfer task, how does Flow Matching compare to Diffusion along the quality-speed trade-off, and which conditions favor each?

## Hypotheses

- **H1 (speed)**: Flow Matching attains comparable FID / LPIPS at $\le 10$ NFE, whereas Diffusion needs $\ge 25$ NFE to reach the same quality.
- **H2 (quality ceiling)**: At high NFE (>50), Diffusion catches up or exceeds Flow Matching in FID, owing to stochastic corrections along the reverse path.
- **H3 (paired data advantage)**: Because the task provides paired $(x_{\text{photo}}, x_{\text{comic}})$, CFM with real pairs outperforms independent-coupling CFM.

## Evaluation Protocol

### Shared fixtures

- Dataset: HuggingFace `jlbaker361/face2comics-v1` (or equivalent) — 10 k paired images at 256 × 256.
- Sample budget: 100 generated images per configuration for evaluation.
- Random seed: fixed ($= 42$) for data split and noise.
- Hardware: Colab Pro — NVIDIA T4 / L4 baseline, A100 spot if available.

### Models

| Family | Checkpoint | Approx. params |
|---|---|---|
| Diffusion | `runwayml/stable-diffusion-v1-5` (Img2Img) | 860 M (U-Net) |
| Diffusion | `timbrooks/instruct-pix2pix` | 860 M (U-Net) |
| Flow Matching | `atong01/conditional-flow-matching` (TorchCFM) | 35 M (smaller) |
| Flow Matching | Rectified Flow public ckpt (if available) | TBD |

Parameter count mismatch is a confound — noted as a limitation; will mention in Discussion. A secondary experiment could train a matched-scale CFM model if time permits.

### Metrics

| Metric | Measures | Tool |
|---|---|---|
| FID | Global distribution match | `torchmetrics.image.fid` |
| IS (Inception Score) | Sample quality + diversity | `torchmetrics.image.inception` |
| LPIPS | Perceptual similarity to GT | `lpips` (VGG backbone) |
| NFE | Computational cost | Count U-Net calls per sample |
| Latency (ms / sample) | Wall-clock | `time.perf_counter()` averaged over 20 samples |

### Step sweep

For each model, sample at $T \in \{1, 4, 10, 25, 50\}$ (where applicable — 1-step only for rectified / distilled models). Plot each metric vs $T$ to produce the Pareto front.

## Reporting Axes

Results tables and figures will be organized along:

1. **Stochastic vs deterministic** (Diffusion SDE vs Diffusion ODE vs Flow Matching).
2. **Path geometry** (curved vs straight — visualized as trajectory plots in 2D PCA of samples).
3. **Low-NFE regime** (1, 4 steps) vs **high-NFE regime** (25, 50 steps).
4. **Qualitative**: side-by-side comics samples, human-judgeable preservation of identity.

## Known Confounders

1. Different pretrained models have seen different training data — pretraining leaks.
2. Conditioning mechanisms differ (Img2Img noise-injection vs CFM linear interpolation). A "fair" comparison requires matching conditioning strategies, which is infeasible with off-the-shelf checkpoints alone.
3. Colab runtime swaps GPUs unpredictably — latency measurements must be normalized or run in a single session per sweep.

## Deliverables

- `02-code/evaluation/metrics.py`: unified metric driver used by both families.
- `02-code/notebooks/01-diffusion-baseline.ipynb`: pretrained diffusion inference + metrics.
- `02-code/notebooks/02-flow-matching-baseline.ipynb`: pretrained flow-matching inference + metrics.
- `01-research/experiments/run-YYYY-MM-DD.md`: one markdown log per experiment run.
- Final: Results section of the paper with tables, Pareto figure, and qualitative panel.
