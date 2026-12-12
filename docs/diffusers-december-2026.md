# Diffusers updates through December 9, 2026

MoDiff's ordinary installation pins Diffusers 0.43.0. There are 75 commits from that release to `7db8167bea15e9ee2db2dc23d0436ddfa6f719a8`. Ideogram 4.6 is the new media-generation pipeline in this interval. P-Image-OSS also appears in the comparison under its new name. It shipped as P-H3-Image in 0.43.0. [Release notes](https://github.com/huggingface/diffusers/releases/tag/v0.43.0) · [Complete comparison](https://github.com/huggingface/diffusers/compare/v0.43.0...7db8167bea15e9ee2db2dc23d0436ddfa6f719a8)

| Change | MoDiff surface | Verification or remaining work |
| --- | --- | --- |
| Ideogram 4.6 BF16 | Model Setup, Generate Image and Edit Image | Three opt-in Expert routes, five importable workflows, scene layout, ordered edit instructions and matching the first reference size. All three routes ran with the trained checkpoint on Linux and with a small local test checkpoint on Windows CUDA, EVO ROCm and Mac mini Metal. Setup offers the verified provider on all three platforms. The two 4K recipes use private local previews. [Workflows and setup](../examples/image/ideogram-4.6/README.md) |
| Ideogram local Magic Prompt | Private evaluation with a custom prompt rewriter | On December 12, offline tests on Linux ROCm verified both text generation and reference-aware editing. The image actions received the exact rewritten prompts and the worker removed the adapter before sampling. The bundled templates use the supplied prompt directly. [Scope of the private tests](../examples/image/ideogram-4.6/README.md#magic-prompt) |
| LTX-2.5 keyframe-aware decoding and LTX-2 split-device placement | Existing video stages | The official small-component decoder and transformer tests cover frame-index forwarding and keyframe embeddings. MoDiff's staged LTX route still needs a matching checkpoint and frame-position comparison before making a new quality claim. [Keyframes](https://github.com/huggingface/diffusers/pull/15244) · [Split devices](https://github.com/huggingface/diffusers/pull/15420) |
| MiniMax H3 and Kandinsky 6 CPU offload fixes | Existing Model Setup and prompt encoding | Small Qwen3-VL and Qwen2.5-VL encoders moved from CPU to CUDA and back through the real MiniMax text-encoding and Kandinsky image-conditioned prompt paths. Full-model memory and image quality need separate verification. [MiniMax](https://github.com/huggingface/diffusers/pull/15395) · [Kandinsky](https://github.com/huggingface/diffusers/pull/15504) |
| HunyuanVideo musubi-tuner LoRA, FLUX.2 scale/shift remapping, Kolors PAG and safer weight loading | Existing adapter stage | Three upstream tensor-conversion tests passed for FLUX Control, FLUX.2 and HunyuanVideo, including the final-layer scale/shift halves. End-to-end checks with trained LoRAs and Kolors PAG remain open. Preserve existing adapter licenses and model identities. [HunyuanVideo](https://github.com/huggingface/diffusers/pull/15346) · [FLUX.2](https://github.com/huggingface/diffusers/pull/15276) · [Kolors](https://github.com/huggingface/diffusers/pull/15350) |
| PAB, FasterCache and TaylorSeer cache contexts | Existing Runtime Settings | Upstream tests with small CogVideoX and Qwen components passed for all three caches. Qualify speed, memory and image quality per model and device. [Cache contexts](https://github.com/huggingface/diffusers/pull/14900) · [TaylorSeer](https://github.com/huggingface/diffusers/pull/15328) |
| Group offload for wrapper tensors, disk buffer preservation and reuse of pinned transfer buffers | Existing offload controls | All eight upstream accelerator buffer-parity cases passed on Windows CUDA, covering leaf/block, memory/disk and streaming on/off. Wrapper subclasses and peak-memory improvements need separate checks. [Wrapper tensors](https://github.com/huggingface/diffusers/pull/15383) · [Buffers on disk](https://github.com/huggingface/diffusers/pull/15333) · [Pinned transfers](https://github.com/huggingface/diffusers/pull/15396) |
| EntroPack, Comfy INT8 ConvRot and Comfy Kitchen INT8 attention | Quantization and attention settings | These need reviewed binary packages, compatible hardware, an appropriate checkpoint and a run that observes the actual provider. Ordinary setup does not install these packages. [EntroPack](https://github.com/huggingface/diffusers/pull/15385) · [ConvRot](https://github.com/huggingface/diffusers/pull/15209) · [INT8 attention](https://github.com/huggingface/diffusers/pull/15448) |
| Cosmos 3 tensor parallelism, conditional layers, mixed precision and distributed RNG | Model Setup and resource management | Multi-device execution needs placement and reproducibility checks on multiple compatible devices. [Cosmos parallelism](https://github.com/huggingface/diffusers/pull/15137) |
| FLUX.2 crop/overlay, DiffusionGemma masks, Anima checkpoint keys, RoPE copies and ROCm SDPA | Existing pipelines | The FLUX.2 inpaint test pipeline passed with a local chat template for its small test tokenizer. A separate pixel comparison found zero differences from the reference composite and zero changes outside the mask. Check the remaining model and GPU fixes before promoting the base dependency. The SDPA fix targets gfx1100. [Overlay](https://github.com/huggingface/diffusers/pull/15186) · [ROCm](https://github.com/huggingface/diffusers/pull/15291) |

Other commits update testing, documentation, training examples, shared internals and the upstream serving CLI. The classic Mochi pipeline was deprecated. Preserve existing MoDiff workflow loading when evaluating a future stable upgrade. [Mochi change](https://github.com/huggingface/diffusers/pull/15522)

## Earlier stable-release gaps

MiniMax H3 Image and Pika H3 Flex have existing MoDiff routes. Three other 0.43.0 families merit separate integration work. Each has a different input or execution contract.

| Family | Planned route and acceptance check |
| --- | --- |
| P-Image-OSS | Reuse Generate Image and Edit Image. Verify both direct prompts and the model's optional prompt upsampler, followed by ordered reference editing. [Upstream guide](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/docs/source/en/api/pipelines/p_image_oss.md) |
| Kandinsky S2V | Connect a source portrait and speech recording to Generate Video. Verify speech duration, chunk continuity and that the export carries the source audio. The model generates the video frames. [Upstream guide](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/docs/source/en/api/pipelines/kandinsky_s2v.md) |
| PAN 2 | Reuse text-to-video and image-to-video stages. Integrate the publisher's required prompt and output-video guardrails and test their refusal paths. [Upstream guide](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/docs/source/en/api/pipelines/pan2.md) |

## Comfy quantized checkpoints

The reviewed development version of Diffusers supports prequantized components
through `from_single_file` and `ComfyQuantizationConfig`. The checkpoint supplies
the per-layer storage format and scales. The model class also needs an exact
single-file converter. This path reads weights and has no graph importer.
[Diffusers quantization guide](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/docs/source/en/quantization/comfy.md)
and [converter registry](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/src/diffusers/loaders/single_file_model.py).

In an isolated Windows evaluation with Comfy Kitchen 0.2.43 the upstream
quantization suite passed 28 tests on the CUDA PyTorch build. In a separate
CPU build, 24 passed and four NVFP4/MXFP8 cases failed on unsupported CPU
swizzle. The suite alone does not establish accelerated kernel dispatch.
On an RTX 4080, small synthetic Z-Image safetensors in INT8 and INT8 ConvRot
loaded through the official converter. Each kept twelve quantized linear
layers and finished a finite forward pass. This does not qualify a trained
checkpoint or prove a speedup.

The [Ideogram Comfy distribution](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)
uses separate quantized diffusion and Qwen3-VL weights. The reviewed Diffusers
converter registry lacks the Ideogram transformer. The publisher's separate
[FP8 and NF4 variants](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev#model-zoo)
also lack a supported Diffusers path. Keep the existing BF16 profile. Before
exposing a quantized component on another profile, review its package and
artifact pins, loader and base compatibility, layer placement, offload and
reload, and compare a trained image with the baseline. No Comfy dependency
is installed by the ordinary MoDiff setup.
