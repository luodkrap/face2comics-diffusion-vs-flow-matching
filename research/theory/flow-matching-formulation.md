# Flow Matching — Theoretical Formulation

> Working note for Phase 1. Cites Lipman et al. (2023), Liu et al. (2023), Tong et al. (2024).

## 1. Setup

Given $p_0$ (e.g. a standard Gaussian) and $p_1 = p_{\text{data}}$, flow matching learns a time-dependent vector field $v_\theta : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$ whose ODE transports $p_0$ to $p_1$:

$$
\frac{dx_t}{dt} = v_\theta(x_t, t), \quad x_0 \sim p_0 \;\;\Rightarrow\;\; x_1 \sim p_1.
$$

Unlike diffusion, there is *no* underlying stochastic process; training directly supervises the vector field.

## 2. Continuity Equation and Target Vector Field

A probability path $\{p_t\}_{t \in [0, 1]}$ evolves under a velocity field $u_t$ if and only if the continuity equation holds:

$$
\partial_t p_t + \nabla \cdot (p_t u_t) = 0.
$$

Lipman et al. (2023) show that if such a $u_t$ exists, training the network via

$$
\mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t \sim U(0, 1),\; x \sim p_t}\left[\left\|v_\theta(x, t) - u_t(x)\right\|^2\right]
$$

recovers the correct flow. The obstacle is that $u_t$ is typically intractable.

## 3. Conditional Flow Matching (CFM)

The key trick: condition on an endpoint (or a pair of endpoints) that admits a tractable per-sample path. Let $x_1 \sim p_1$ be a real data point. Define a per-sample path

$$
p_t(x \mid x_1) = \mathcal{N}(x;\; \mu_t(x_1),\; \sigma_t(x_1)^2 I),
$$

with a corresponding conditional velocity $u_t(x \mid x_1)$. Lipman et al. prove that

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, x_1, x \sim p_t(\cdot \mid x_1)}\left[\left\|v_\theta(x, t) - u_t(x \mid x_1)\right\|^2\right]
$$

has the *same gradient* as $\mathcal{L}_{\text{FM}}$. This makes training tractable: we only need an easy-to-sample per-example path.

## 4. Linear Interpolation Path (Independent Coupling)

The simplest conditional path:

$$
x_t = (1 - t) x_0 + t x_1, \quad x_0 \sim p_0,\; x_1 \sim p_1,
$$

with conditional velocity $u_t(x \mid x_0, x_1) = x_1 - x_0$. Loss becomes

$$
\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t, x_0, x_1}\left[\left\|v_\theta(x_t, t) - (x_1 - x_0)\right\|^2\right].
$$

**Interpretation**: train the network to predict the displacement from source to target. Trivially simple — no score, no noise schedule.

## 5. Rectified Flow (Liu et al., 2023)

The marginal over all random couplings $(x_0, x_1)$ produces a vector field that is *not* straight: trajectories cross. Integrating such a field needs multiple ODE steps. **Reflow** iteratively replaces the random coupling with the coupling induced by the current $v_\theta$:

1. Train $v_\theta^{(0)}$ on independent pairs.
2. Sample $x_1 = \text{ODE}(v_\theta^{(0)}, x_0)$ for fresh $x_0 \sim p_0$. Store pairs $(x_0, x_1)$.
3. Train $v_\theta^{(1)}$ on these deterministic pairs using the same linear CFM loss.

After one or two reflow iterations, trajectories are (nearly) straight, enabling **one-step sampling**: $x_1 \approx x_0 + v_\theta(x_0, 0)$. This is the mechanism behind the dramatic NFE reduction reported for SD3 / InstaFlow.

## 6. Optimal Transport Coupling (TorchCFM)

Tong et al. (2024) improve the CFM estimator by replacing the independent coupling with a mini-batch **optimal transport (OT) coupling**:

$$
\pi^* = \underset{\pi \in \Pi(p_0, p_1)}{\arg\min} \mathbb{E}_{(x_0, x_1) \sim \pi}[\|x_1 - x_0\|^2].
$$

Intuitively: pair each noise sample with its closest data sample within the batch. This yields lower-variance training signal and straighter trajectories from the start. `atong01/conditional-flow-matching` implements this.

## 7. Classifier-Free Guidance for Velocity Fields

**Primary reference**: Esser et al. (2024) SD3 [esser2024sd3], which applies the scheme at scale; the formulation is a direct transplant from Ho and Salimans (2022) [ho2022cfg].

### 7.1 Training trick

The velocity network $v_\theta(x_t, t, c)$ is trained with the same null-conditioning dropout used in diffusion CFG. During training, $c$ is replaced by a null token $\emptyset$ with probability $p_{\text{uncond}}$ (typically 0.10–0.20), producing an implicit unconditional velocity estimator within the same network.

### 7.2 Sampling-time modified velocity

At inference, the velocity is extrapolated in the conditional direction:

$$
\tilde{v}_\theta(x_t, t, c) = v_\theta(x_t, t, \emptyset) + w \cdot \left[v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset)\right].
$$

Collecting terms gives $(1+w)\,v^{\text{cond}} - w\,v^{\text{uncond}}$, identical in form to the score-based expression (§7 of the diffusion note). The ODE integrator then uses $\tilde{v}_\theta$ in place of $v_\theta$ at every step.

### 7.3 Theoretical bridge: score vs. velocity

Under the Gaussian conditional path of CFM (Lipman et al. 2023, App. B), the conditional score and the conditional velocity are related by an affine transformation. For the linear path $x_t = (1-t)x_0 + t x_1$, one can show:

$$
u_t(x \mid x_1) = \frac{x_1 - x}{\,1 - t\,},
$$

while the score of the marginal path satisfies $\nabla \log p_t(x) = -(x - \mu_t)/\sigma_t^2$. Because $\mu_t$ and $\sigma_t$ depend on $t$ through the schedule, the mapping between $u_t$ and $\nabla \log p_t$ is **time-dependent and non-constant**:

$$
u_t(x) = \alpha(t)\cdot\nabla_{x}\log p_t(x) + \beta(t)\cdot x + \gamma(t),
$$

where $\alpha(t)$, $\beta(t)$, $\gamma(t)$ are schedule-dependent scalar functions. The precise forms follow from matching the two Gaussian expressions; we omit the full algebra here (see Lipman et al. App. B for the conditional case).

**Implication**: shifting the velocity by a fixed multiple $w$ is *not* equivalent to shifting the score by the same multiple $w$. The effective guidance strength seen by the score is modulated by $\alpha(t)$, which varies across the integration interval $[0, 1]$. Consequently, the optimal guidance scale $w^*$ for velocity-CFG is not algebraically equal to $w^*$ for score-CFG; the relationship depends on the noise schedule and path coupling.

### 7.3a CFG difference cancellation and time-varying reweighting

**Context.** Section 7.3 established the affine relation for the *full* unconditional velocity field:

$$
u_t(x) = \alpha(t)\cdot\nabla_{x}\log p_t(x) + \beta(t)\cdot x + \gamma(t). \tag{A}
$$

The present subsection applies (A) specifically to the *CFG difference term* — the quantity that both score-CFG and velocity-CFG extrapolate — and derives the leading-order relationship between the two extrapolation operators. This is a distinct object from the full velocity field in (A); the two results are compatible and address different questions.

**Derivation (leading-order cancellation).** Write the conditional and unconditional velocities using (A):

$$
v^{\text{cond}}  = \alpha(t)\, s^{\text{cond}}  + \beta(t)\, x + \gamma(t),
\qquad
v^{\text{uncond}} = \alpha(t)\, s^{\text{uncond}} + \beta(t)\, x + \gamma(t),
$$

where $s^{\text{cond}} \equiv \nabla_x \log p_t(x \mid c)$ and $s^{\text{uncond}} \equiv \nabla_x \log p_t(x \mid \emptyset)$. Taking the difference:

$$
v^{\text{cond}} - v^{\text{uncond}}
= \alpha(t)\,\bigl[s^{\text{cond}} - s^{\text{uncond}}\bigr]
+ \underbrace{[\beta(t)\,x + \gamma(t)] - [\beta(t)\,x + \gamma(t)]}_{= 0}, \tag{B}
$$

so to leading order in the affine approximation,

$$
\boxed{v^{\text{cond}} - v^{\text{uncond}} \;=\; \alpha(t)\cdot\bigl[s^{\text{cond}} - s^{\text{uncond}}\bigr].} \tag{C}
$$

**Clarification re §7.3.** Equation (A) states that the *unconditional velocity field as a whole* carries a non-score-aligned drift $\beta(t)x+\gamma(t)$ not present in the score function. Equation (C) states that this same drift *cancels* when one takes the CFG *difference*. These are statements about different objects — the full field vs. the extrapolated difference — and are fully consistent.

**Nominal-$w$ reweighting.** The velocity-CFG extrapolation with nominal scale $w$ is

$$
\tilde{v} = v^{\text{uncond}} + w\,(v^{\text{cond}} - v^{\text{uncond}})
          = v^{\text{uncond}} + w\,\alpha(t)\,(s^{\text{cond}} - s^{\text{uncond}}).
$$

In comparison, the score-CFG extrapolation reads $\tilde{s} = s^{\text{uncond}} + w\,(s^{\text{cond}} - s^{\text{uncond}})$. The same nominal $w$ therefore provides guidance that is *time-variably reweighted* by $\alpha(t)$ relative to the score-CFG operating point. Because $\alpha(t)$ varies across the integration interval $[0,1]$, the effective guidance is neither uniformly stronger nor uniformly weaker than score-CFG at the same $w$; it is schedule-dependent in a way that prevents direct equivalence.

**Hedge.** This derivation rests on the affine approximation (A), which holds exactly only for the Gaussian marginal conditional path of Lipman et al. (2023) [lipman2023fm] and only to leading order. InstaFlow-0.9B [liu2024instaflow] operates in a latent space and uses a reflow-distilled schedule; the precise values, sign, and functional form of $\alpha(t)$ in that latent geometry are **not asserted here**. All conclusions are therefore qualitative: the $\alpha(t)$ reweighting argument explains the *direction* of the asymmetry at the level of a first-order approximation.

**Mechanism 1 — CFG flat plateau.** Two effects compound. First, the $\alpha(t)$ modulation means the velocity-CFG difference term does not scale identically with $w$ as in score-CFG; over a coarse sweep the effective guidance signal varies only mildly. Second, and more decisively, InstaFlow-0.9B is a one-step distilled model: score-CFG in a multi-step solver accumulates per-step conditional corrections across all NFE steps, whereas a single velocity evaluation cannot replicate this iterative steering. The combined effect is that the FID response curve over $w \in \{1, 3, 5, 7.5, 12\}$ remains nearly flat (407–426), consistent with the experimental finding.

**Mechanism 2 — Monotone degradation with NFE.** The reflow distillation procedure trains the velocity model to be accurate along the rectified, near-straight path from noise to data in a single step [liu2023rectifiedflow, liu2024instaflow]. Multi-step Euler integration (NFE = 4, 10) evaluates the velocity at intermediate times $t \in (0, 1)$ that lie off the one-step distillation training distribution. Inaccurate velocity estimates at these off-distribution intermediate times accumulate as integration error, degrading sample quality monotonically (FID: 219 → 378 → 421 as NFE: 2 → 4 → 10). The CFG reweighting factor $\alpha(t)$ is also evaluated at these off-distribution $t$, so the guidance contribution is amplified in a schedule-inconsistent way at each extra step, further worsening the degradation.

**Unified picture.** The same one-step distillation structure that makes InstaFlow-0.9B fast (Mechanism 1: single velocity evaluation, no iterative correction → CFG insensitivity) also makes it fragile to multi-step integration (Mechanism 2: off-distribution intermediate $t$ → accumulated error). The 25/25 `structural_artifact` classification in §IV §D is the sample-level manifestation of this unified mechanism: under-stylization at NFE=2 (insufficient conditioning signal) and geometric distortion at higher NFE (accumulated integration error) are both consequences of the same distillation constraint.

### 7.4 Empirical operating point

SD3 reports a sweet spot around $w \in [4, 7]$ for velocity-CFG at high resolution (Esser et al. 2024), compared to the SD1.5 default of $w = 7.5$ for score-CFG. The difference is suggestive but not conclusive without a controlled single-axis comparison.

### 7.5 Connection to our experiments

Our Phase 2 sweep — same scales $\{1, 3, 5, 7.5, 12\}$ on both SD1.5 (score) and Rectified Flow (velocity) — provides the controlled comparison.

## 8. Comparison with Diffusion

| Property | Diffusion (VP-SDE) | Flow Matching (linear CFM) |
|---|---|---|
| Stochasticity | SDE (noise in reverse process) | ODE (deterministic) |
| Target signal | Score $\nabla \log p_t$ | Velocity $u_t = x_1 - x_0$ |
| Path geometry | Curved (implicit via noise) | Straight (explicit) |
| Typical NFE | 25 – 1000 | 1 – 10 |
| Training variance | Depends on noise schedule | Low with OT coupling |
| One-step sampling | Requires distillation | Native after reflow |
| Guidance mechanism | Shifted score $(1+w)s^{\text{cond}} - w\,s^{\text{uncond}}$ | Shifted velocity $(1+w)v^{\text{cond}} - w\,v^{\text{uncond}}$ |

Fundamentally, flow matching *reformulates* the generative problem: instead of learning how noise becomes data through random walks, learn the direct velocity of the data.

## 9. For Face-to-Comics

The face-to-comics task has *paired data* — we have both the photo ($x_0$) and the comic ($x_1$). This is a gift for flow matching: the ideal coupling is already given, so independent CFM with the real pairs should work directly, and reflow is not needed to achieve straight paths.

For diffusion, we cannot exploit this pairing as cleanly; Img2Img uses the pairing only implicitly via the starting noise level.

**Hypothesis**: on paired data, flow matching should *outperform* diffusion in the low-NFE regime.

## 10. Open Issues

1. **Batch-OT scaling**: OT coupling needs batched Sinkhorn; batch size affects quality. What batch size in Colab?
2. **Condition injection**: how to inject the source face conditioning into $v_\theta$? Options: concat at input, FiLM, cross-attention. Need to decide before experiments.
3. **Numerical ODE solver**: fixed-step Euler vs adaptive Dopri-5. Adaptive solvers auto-set NFE, which complicates fair comparison.

## 11. References

- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., Le, M. (2023). *Flow Matching for Generative Modeling*. ICLR.
- Liu, X., Gong, C., Liu, Q. (2023). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*. ICLR.
- Tong, A., et al. (2024). *Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport*. TMLR.
- Esser, P., et al. (2024). *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (SD3). ICML. [esser2024sd3]
- Ho, J., Salimans, T. (2022). *Classifier-Free Diffusion Guidance*. NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications. [ho2022cfg]
