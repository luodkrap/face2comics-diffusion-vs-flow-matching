# Key Papers — Face-to-Comics Study (t-011)

Ten canonical references for the project "Diffusion Models vs. Flow Matching for Face-to-Comics Style Transfer."
Citation keys match `refs.bib` in this directory.

---

## 1. `ho2020ddpm`
**Denoising Diffusion Probabilistic Models** | NeurIPS 2020 | Ho, Jain, Abbeel

1. **Problem/Setup:** Image generation via a latent-variable model defined by a fixed Markov noising chain and a learned reverse chain; training signal is a variational bound on the log-likelihood.
2. **Method/Key Idea:** The reverse model is parameterized as a noise-prediction network; the ELBO simplifies to a weighted sum of denoising score-matching losses at each noise level, yielding stable training.
3. **Contribution:** Reports FID 3.17 and IS 9.46 on CIFAR-10, establishes DDPM as the de-facto score-based baseline; the noise-prediction objective `epsilon_theta` is the foundation of all subsequent diffusion work.

**Why it matters to us:** Provides the score-based baseline architecture and training objective; our CFG comparison study starts from this formulation (score-field parameterization, `epsilon_theta`).

---

## 2. `song2021scoresde`
**Score-Based Generative Modeling through Stochastic Differential Equations** | ICLR 2021 (Oral) | Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole

1. **Problem/Setup:** Unifies discrete-time diffusion models and score-based generative models under a single continuous-time SDE framework for both forward noising and learned reverse processes.
2. **Method/Key Idea:** The forward process is a user-chosen SDE (e.g., VP-SDE, VE-SDE, sub-VP); the reverse SDE depends only on the time-indexed score `nabla_x log p_t(x)`, estimated by a neural network via denoising score matching.
3. **Contribution:** Derives probability-flow ODEs for deterministic sampling (NFE reduction), achieves state-of-the-art likelihood on CIFAR-10, and generates 1024x1024 images; establishes the theoretical scaffold for all continuous-time diffusion variants.

**Why it matters to us:** The score-field formulation `s_theta(x,t) approx nabla_x log p_t(x)` is the mathematical counterpart to the velocity-field `v_theta(x,t)` of flow matching — the core duality we analyze for CFG behavior.

---

## 3. `rombach2022ldm`
**High-Resolution Image Synthesis with Latent Diffusion Models** | CVPR 2022 | Rombach, Blattmann, Lorenz, Esser, Ommer

1. **Problem/Setup:** Pixel-space diffusion is computationally prohibitive at high resolution; the problem is how to retain generative quality while reducing the dimensionality on which the diffusion operates.
2. **Method/Key Idea:** An autoencoder (KL-regularized or VQ) compresses images into a lower-dimensional latent space; the DDPM process and cross-attention conditioning operate entirely in that latent space, not in pixel space.
3. **Contribution:** Achieves competitive FID on high-resolution synthesis (e.g., CelebA-HQ, LAION) at a fraction of the compute cost of pixel-space models; released as Stable Diffusion, the most widely deployed open diffusion backbone.

**Why it matters to us:** Our face2comics experiment uses Stable Diffusion (LDM backbone) as the diffusion-family baseline; latent-space CFG behavior here is directly compared to latent-space flow matching in our novel contribution.

---

## 4. `ho2022cfg`
**Classifier-Free Diffusion Guidance** | NeurIPS 2021 Workshop on Deep Generative Models | Ho, Salimans

1. **Problem/Setup:** Classifier guidance improves sample quality at the cost of requiring a separately trained noisy-image classifier; the question is whether guidance can be achieved without any classifier.
2. **Method/Key Idea:** A single model is trained jointly on conditional and unconditional objectives (with random label dropout); at inference, the score estimate is extrapolated as `epsilon_guided = epsilon_uncond + w * (epsilon_cond - epsilon_uncond)`, where `w` is the guidance scale.
3. **Contribution:** Demonstrates that FID/IS trade-offs equivalent to classifier guidance are achievable with no auxiliary classifier, using only the diffusion model itself; becomes the standard inference-time control mechanism for all production diffusion systems.

**Why it matters to us:** This is the primary mechanism under investigation — we study whether the same linear extrapolation formula, when applied to a velocity-field model, produces comparable or divergent quality/diversity trade-offs versus the score-based formulation.

---

## 5. `lipman2023fm`
**Flow Matching for Generative Modeling** | ICLR 2023 | Lipman, Chen, Ben-Hamu, Nickel, Le

1. **Problem/Setup:** Training continuous normalizing flows (CNFs) requires simulation of the ODE during training, which is slow; the challenge is a simulation-free objective that learns a probability path between noise and data.
2. **Method/Key Idea:** Introduces conditional flow matching (CFM): for each data sample x_1, a conditional probability path `p_t(x|x_1)` and its associated vector field `u_t(x|x_1)` are defined in closed form (e.g., Gaussian affine paths); the network `v_theta` is trained by regressing onto this conditional field without simulating the ODE.
3. **Contribution:** Achieves superior FID on ImageNet over prior CNF methods while training much faster; establishes CFM as the simulation-free alternative to diffusion score matching.

**Why it matters to us:** Defines the velocity-field paradigm `v_theta(x,t)` that underpins our flow-matching baseline; understanding how CFG-style guidance interacts with `v_theta` vs. `epsilon_theta` is the novel contribution of our paper.

---

## 6. `liu2023rectifiedflow`
**Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow** | ICLR 2023 | Liu, Gong, Liu

1. **Problem/Setup:** ODE-based generative models typically learn curved transport paths that require many NFEs to integrate accurately; the goal is to learn straight-line (or near-straight) flows that are exactly simulatable in one step.
2. **Method/Key Idea:** "Rectification" iteratively straightens the learned flow by re-coupling samples via the current model's ODE trajectories and retraining; the resulting straight-line flows can be distilled to 1- or 2-step samplers without adversarial training.
3. **Contribution:** Demonstrates high-quality image generation and domain transfer with very few NFEs; the reflow procedure provides a principled path from multi-step to few-step sampling.

**Why it matters to us:** Straight-line flows are the basis of SD3's architecture and directly relevant to our NFE/latency trade-off analysis between diffusion (many curved steps) and rectified flow (fewer, straighter steps) on face2comics.

---

## 7. `tong2024otcfm`
**Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport** | TMLR 2024 | Tong, Fatras, Malkin, Huguet, Zhang, Rector-Brooks, Wolf, Bengio

1. **Problem/Setup:** Conditional flow matching paths depend on the pairing between noise and data samples; arbitrary pairings yield curved flows and slower convergence, while optimal couplings should yield straighter, more efficient paths.
2. **Method/Key Idea:** Generalizes CFM by allowing arbitrary source distributions and proposes OT-CFM, which approximates the dynamic optimal transport map using minibatch OT couplings to reduce transport cost and straighten learned flows.
3. **Contribution:** OT-CFM trains more stably than standard diffusion and produces straighter flows, leading to faster inference; reported improvements in NFE efficiency on image benchmarks.

**Why it matters to us:** OT-CFM is the theoretically strongest flow matching variant we consider; its minibatch OT coupling is directly relevant to characterizing NFE vs. quality trade-offs in our paired face2comics setting.

---

## 8. `esser2024sd3`
**Scaling Rectified Flow Transformers for High-Resolution Image Synthesis** | ICML 2024 | Esser, Kulal, Blattmann, Entezari, et al.

1. **Problem/Setup:** Large-scale text-to-image synthesis requires jointly scaling model capacity and improving the sampling trajectory; prior work used U-Net backbones with fixed noise schedules ill-suited to transformer architectures.
2. **Method/Key Idea:** Stable Diffusion 3 combines rectified flow with a multimodal diffusion transformer (MM-DiT) that processes image and text tokens jointly via separate weight sets; logit-normal timestep sampling is introduced to focus training on harder denoising steps.
3. **Contribution:** Reports state-of-the-art performance on text-to-image benchmarks while scaling to large model sizes; establishes rectified flow transformers as the leading production architecture for flow-matching image synthesis.

**Why it matters to us:** SD3 is the primary flow-matching model family we instantiate for face2comics; understanding its CFG behavior (velocity-field guidance) vs. LDM's score-based CFG is the central comparison.

---

## 9. `heusel2017fid`
**GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium** | NeurIPS 2017 | Heusel, Ramsauer, Unterthiner, Nessler, Hochreiter

1. **Problem/Setup:** GAN training instability arises from mismatched learning rates for generator and discriminator; additionally, a reliable quantitative metric for generated image quality was lacking.
2. **Method/Key Idea:** The Two Time-Scale Update Rule (TTUR) uses different learning rates for G and D; as a by-product, Frechet Inception Distance (FID) is proposed — the Frechet distance between multivariate Gaussians fitted to real and generated Inception feature distributions.
3. **Contribution:** TTUR improves GAN convergence; FID becomes the de-facto standard evaluation metric for generative models because it correlates well with human perceptual judgment and is sensitive to both mode dropping and image distortion.

**Why it matters to us:** FID is one of our primary quantitative evaluation metrics; consistent use of the same FID implementation (InceptionV3 features, pool3 layer) is required to make our diffusion vs. flow matching comparison valid.

---

## 10. `zhang2018lpips`
**The Unreasonable Effectiveness of Deep Features as a Perceptual Metric** | CVPR 2018 | Zhang, Isola, Efros, Shechtman, Wang

1. **Problem/Setup:** Classical distortion metrics (PSNR, SSIM) correlate poorly with human perceptual similarity judgments; the question is whether deep network features can serve as a calibrated perceptual distance.
2. **Method/Key Idea:** LPIPS computes a weighted L2 distance between activation maps of a pretrained network (AlexNet, VGG, or SqueezeNet) at multiple layers; the weights are trained on a large-scale human two-alternative forced-choice dataset (BAPPS).
3. **Contribution:** LPIPS outperforms all prior metrics on perceptual similarity benchmarks across architectures and tasks; establishes deep-feature distance as the standard for evaluating image generation and translation quality.

**Why it matters to us:** Face2comics is a paired image-to-image task, so LPIPS directly measures perceptual fidelity between generated comics and ground-truth target images — more informative than FID alone for our paired evaluation protocol.
