# Rectified Flow Pretrained Checkpoint Selection — t-014
# Date: 2026-05-01
# Author: Coder agent (MEU4400 orchestra)

## Decision: XCLiu/instaflow_0_9B_from_sd_1_5 (InstaFlow-0.9B)

## Candidates Evaluated

### 1. torchcfm (Lipman/Tong CFM, MNIST/CIFAR-only checkpoints)

torchcfm provides a clean velocity-field API with optimal-transport coupling (Tong et al. 2024)
that matches our theoretical framing exactly. However, all released checkpoints are trained on
MNIST or CIFAR-10 at 28×28 or 32×32. There is no 512×512 face-domain pretrained weight.
Fine-tuning from scratch is out of scope given the Colab Pro compute budget (Section "compute"
in CLAUDE.md). Dismissed.

### 2. InstaFlow (XCLiu/instaflow_0_9B_from_sd_1_5) — SELECTED

InstaFlow (Liu et al., 2023b "InstaFlow: One-Step Is Enough for High-Quality Diffusion-Based
Text-to-Image Generation") is a rectified-flow distillate of Stable Diffusion 1.5. It is:

- 512×512 native, matching the face2comics dataset resolution exactly.
- Hosted publicly on HuggingFace as XCLiu/instaflow_0_9B_from_sd_1_5 (~0.9B params),
  accessible with a standard HF read token.
- Architecturally a diffusers pipeline (StableDiffusionPipeline backbone), so the scheduler
  can be swapped from the one-step distilled ODE to a multi-step Euler ODE (EulerDiscreteScheduler
  with timestep_spacing="linspace"), enabling a controlled NFE sweep.
- VRAM footprint in fp16: ~5 GB, comfortably within Colab Pro A100 (40 GB) and T4 (15 GB).

Limitation acknowledged: InstaFlow was distilled for one-step generation, so its velocity field
has been "rectified" toward 1-step straightness. When we force multi-step Euler (e.g., 4, 8,
20 steps) the additional steps are still valid Euler integration of the learned velocity field;
quality may plateau faster than a natively-multi-step model. This is documented in the notebook
and will be discussed in the paper's §Results.

SDEdit-style Img2Img: we inject noise to the source face at an intermediate timestep t*, then
integrate the velocity field forward under Euler steps. This is directly analogous to the SD1.5
Img2Img pipeline's `strength` parameter (strength = 1 − t*/T), enabling a fair paired comparison.

### 3. SD3 (Esser et al. 2024, flow_match scheduler)

SD3 uses a Rectified Flow objective with a Multimodal Diffusion Transformer (MMDiT) backbone.
It is a true velocity-field model at 1024-class scale. Issues:

- Default resolution is 1024×1024 (requires downsampling our 512×512 data, introducing an
  asymmetry with the SD1.5 baseline).
- Gated HuggingFace access (requires manual form submission, approval not guaranteed before
  the user's Saturday run).
- Peak VRAM in fp16 is ~18 GB for SD3-medium, leaving minimal headroom on T4 (15 GB), making
  it unreliable for Colab Pro's non-guaranteed A100 sessions.
- Model ID `stabilityai/stable-diffusion-3-medium-diffusers` requires the diffusers
  FlowMatchEulerDiscreteScheduler, which is not yet the default scheduler in the version of
  diffusers commonly available in Colab (≤0.27).

SD3 is a valid upgrade path for Phase 3 but not for the Saturday batch run. Dismissed for t-014.

## Summary Table

| Candidate        | 512×512 native | HF gated | VRAM (fp16) | Img2Img compatible | Selected |
|------------------|---------------|----------|-------------|-------------------|----------|
| torchcfm         | No            | No       | N/A         | No (toy only)     | No       |
| InstaFlow-0.9B   | Yes           | No       | ~5 GB       | Yes (SDEdit)      | YES      |
| SD3-medium       | 1024 (native) | Yes      | ~18 GB      | Yes (FM scheduler)| No       |

## NFE Formula for InstaFlow Multi-step Euler

    Euler steps: NFE = num_inference_steps
    Heun steps:  NFE = num_inference_steps × 2

For the Img2Img regime with strength s (0 < s ≤ 1):
    timesteps used = ceil(num_inference_steps × s)
    effective NFE  = ceil(num_inference_steps × s)      [Euler]
    effective NFE  = ceil(num_inference_steps × s) × 2  [Heun]

We use Euler throughout for t-014 and t-015 to match SD1.5's NFE = num_steps × strength.

## References

- Liu, X., Zhang, X., Ma, C., Peng, J., Liu, Q. (2023b). InstaFlow: One Step Is Enough for
  High-Quality Diffusion-Based Text-to-Image Generation. arXiv:2309.06380.
- Liu, X., Gong, C., Liu, Q. (2023a). Flow Straight and Fast: Learning to Generate and Transfer
  Data with Rectified Flow. ICLR 2023.
- Esser, P., et al. (2024). Scaling Rectified Flow Transformers for High-Resolution Image
  Synthesis. ICML 2024.
