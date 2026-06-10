# Diffusion Model — Theoretical Formulation

> Working note for Phase 1. Cites Song et al. (2021), Ho et al. (2020), Sohl-Dickstein et al. (2015).

## 1. Setup

Let $p_0 = p_{\text{data}}(x)$ be the data distribution on $\mathbb{R}^d$, and $p_1$ a tractable prior (typically $\mathcal{N}(0, I)$). A diffusion model defines a continuous-time stochastic process $\{x_t\}_{t \in [0, 1]}$ that transports $p_0$ to $p_1$ (forward) and, once the score $\nabla_{x_t} \log p_t(x_t)$ is learned, transports $p_1$ back to $p_0$ (reverse).

## 2. Forward SDE

$$
dx_t = f(x_t, t)\,dt + g(t)\,dW_t, \quad x_0 \sim p_0,
$$

where $W_t$ is a standard Wiener process, $f$ is the drift, and $g$ is the diffusion coefficient. Two canonical choices:

- **Variance Preserving (VP-SDE, DDPM)**: $f(x, t) = -\tfrac{1}{2}\beta(t) x$, $g(t) = \sqrt{\beta(t)}$.
- **Variance Exploding (VE-SDE, NCSN)**: $f(x, t) = 0$, $g(t) = \sqrt{d[\sigma^2(t)]/dt}$.

In the VP case with a linear schedule, the marginal at time $t$ is Gaussian with closed form:

$$
p_t(x_t \mid x_0) = \mathcal{N}(x_t;\; \alpha_t x_0,\; \sigma_t^2 I),
$$

where $\alpha_t = \exp\!\left(-\tfrac{1}{2}\int_0^t \beta(s)\,ds\right)$ and $\sigma_t^2 = 1 - \alpha_t^2$.

## 3. Reverse-time SDE (Anderson 1982)

$$
dx_t = \left[f(x_t, t) - g(t)^2 \nabla_{x_t} \log p_t(x_t)\right] dt + g(t)\,d\bar{W}_t,
$$

integrated from $t = 1$ down to $t = 0$. Here $\bar{W}_t$ is a reverse-time Wiener process. The only unknown is the *score function* $\nabla_{x_t} \log p_t(x_t)$, approximated by a neural net $s_\theta(x_t, t)$.

## 4. Probability Flow ODE (Deterministic Sibling)

$$
\frac{dx_t}{dt} = f(x_t, t) - \tfrac{1}{2} g(t)^2 \nabla_{x_t} \log p_t(x_t).
$$

This ODE shares the same marginals $p_t$ as the SDE but is deterministic. It foreshadows flow matching: both yield sampling via ODE integration. However, in diffusion the ODE is derived as an afterthought of the stochastic process, whereas flow matching designs the ODE directly.

## 5. Score Learning via Denoising Score Matching (DSM)

The score of the *transition kernel* has a closed form in Gaussian cases:

$$
\nabla_{x_t} \log p_t(x_t \mid x_0) = -\frac{x_t - \alpha_t x_0}{\sigma_t^2}.
$$

The DSM loss matches the model to this quantity:

$$
\mathcal{L}_{\text{DSM}}(\theta) = \mathbb{E}_{t, x_0, \epsilon}\!\left[\lambda(t) \left\| s_\theta(x_t, t) + \frac{\epsilon}{\sigma_t}\right\|^2\right], \quad x_t = \alpha_t x_0 + \sigma_t \epsilon,\; \epsilon \sim \mathcal{N}(0, I).
$$

The weighting $\lambda(t)$ trades off emphasis across noise levels. DDPM implicitly uses $\lambda(t) = \sigma_t^2$, which corresponds to a variational bound on the data log-likelihood.

## 6. Sampling and NFE

Sampling runs a numerical solver on either the reverse SDE or the probability flow ODE. Each solver step evaluates $s_\theta$ once, so **NFE = number of solver steps**. Typical choices:

- DDPM ancestral: $T \in [500, 1000]$.
- DDIM (deterministic): $T \in [25, 100]$.
- Higher-order ODE solvers (DPM-Solver, DEIS): $T \in [10, 25]$.
- Distilled / consistency models: $T \in [1, 4]$, but these change the model, not just the sampler.

**Key observation**: quality typically degrades monotonically as $T$ drops, forming the diffusion family's quality-speed trade-off curve.

## 7. Classifier-Free Guidance (CFG)

**Reference**: Ho and Salimans (2022) [ho2022cfg].

### 7.1 Training trick

A single model $s_\theta(x_t, t, c)$ is trained jointly as both a conditional and an unconditional score estimator. During training, the condition $c$ is replaced by a null token $\emptyset$ with probability $p_{\text{uncond}}$ (typically 0.10–0.20):

$$
c \leftarrow \begin{cases} \emptyset & \text{with probability } p_{\text{uncond}}, \\ c & \text{otherwise.} \end{cases}
$$

This costs nothing beyond a single network capacity increase; no separate unconditional model is needed.

### 7.2 Sampling-time modified score

At inference, the score is linearly extrapolated away from the unconditional toward the conditional direction:

$$
\tilde{s}_\theta(x_t, t, c) = s_\theta(x_t, t, \emptyset) + w \cdot \left[s_\theta(x_t, t, c) - s_\theta(x_t, t, \emptyset)\right].
$$

Equivalently, collecting terms:

$$
\tilde{s}_\theta(x_t, t, c) = (1 + w)\, s_\theta(x_t, t, c) - w \cdot s_\theta(x_t, t, \emptyset).
$$

The two forms are algebraically identical; the second clarifies that the conditional score receives weight $(1+w)$, not $w$. We use the first (extrapolation) form throughout to avoid sign confusion.

### 7.3 Bayesian interpretation

The modified score implicitly samples from a sharpened posterior. By Bayes' rule, $\log p(x \mid c) = \log p(x) + \log p(c \mid x) - \log p(c)$. Differentiating and substituting, the modified score corresponds to:

$$
\nabla_{x_t} \log p_w(x_t \mid c) \propto \nabla_{x_t} \log p(x_t) + (w+1)\,\nabla_{x_t} \log p(c \mid x_t),
$$

i.e., sampling from $p_w(x \mid c) \propto p(x) \cdot p(c \mid x)^{w+1}$. Larger $w$ sharpens the likelihood term: higher conditional fidelity, lower diversity, eventual over-saturation.

### 7.4 Practical operating point

The `diffusers` library sets $w = 7.5$ as the default for Stable Diffusion 1.5 Img2Img. This value is empirically chosen; no closed-form optimum exists. The trade-off is monotone in $w$: increasing $w$ raises conditional adherence and reduces sample diversity.

### 7.5 Connection to our experiments

The CFG sweep in Phase 2 measures the FID/IS/LPIPS response curve as $w$ varies in our face2comics Img2Img pipeline.

## 8. Identity Preservation for Image-to-Image

For face-to-comics, unconditional sampling is useless — we need conditioning on the source face. Standard options:

- **Img2Img (Stable Diffusion)**: inject noise to the source image at timestep $t^* < 1$, then denoise down to 0. Controls stylization strength via $t^*$.
- **ControlNet / InstructPix2Pix**: explicit conditioning branch that injects the source image features throughout denoising.
- **CLIP-guided**: use a frozen CLIP encoder to align latents.

This project will start with Img2Img and ControlNet as primary baselines.

## 9. Open Issues for Fair Comparison

1. **Same backbone?** Comparing Stable Diffusion v1.5 vs. a TorchCFM model with a much smaller U-Net is unfair in either direction. We will prefer checkpoints with comparable parameter counts.
2. **Same conditioning mechanism?** Diffusion's Img2Img vs. Flow Matching's coupling-based conditioning are different signals. We will match by using the same paired $(x_0, x_1)$ setup where possible.
3. **What counts as NFE?** ControlNet introduces extra forward passes. We count the total number of U-Net calls per sample.

## 10. References

- Anderson, B. D. O. (1982). *Reverse-time diffusion equation models*. Stochastic Processes and their Applications.
- Ho, J., Jain, A., Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. NeurIPS.
- Ho, J., Salimans, T. (2022). *Classifier-Free Diffusion Guidance*. NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications. [ho2022cfg]
- Song, Y., et al. (2021). *Score-Based Generative Modeling through Stochastic Differential Equations*. ICLR.
- Sohl-Dickstein, J., et al. (2015). *Deep Unsupervised Learning using Nonequilibrium Thermodynamics*. ICML.
