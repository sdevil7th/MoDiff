# Diffusers updates through December 9, 2026

MoDiff's ordinary installation pins Diffusers 0.43.0. There are 75 commits from that release to `7db8167bea15e9ee2db2dc23d0436ddfa6f719a8`. Ideogram 4.6 is the new media-generation pipeline in this interval. P-Image-OSS also appears in the comparison under its new name. It shipped as P-H3-Image in 0.43.0. [Release notes](https://github.com/huggingface/diffusers/releases/tag/v0.43.0) · [Complete comparison](https://github.com/huggingface/diffusers/compare/v0.43.0...7db8167bea15e9ee2db2dc23d0436ddfa6f719a8)

| Change | MoDiff surface | Verification or remaining work |
| --- | --- | --- |
| Ideogram 4.6 BF16 | Model Setup, Generate Image and Edit Image | Three opt-in Expert routes, five importable workflows, scene layout, ordered edit instructions and matching the first reference size. All three routes ran with the trained checkpoint on Linux and with a small local test checkpoint on Windows CUDA, EVO ROCm and Mac mini Metal. Setup offers the verified provider on all three platforms. The two 4K recipes use private local previews. [Workflows and setup](../examples/image/ideogram-4.6/README.md) |
| Ideogram local Magic Prompt | Optional prompt preview in Generate Image and Edit Image | The operator reviews and enables a pinned private provider on the selected backend. It reuses the connected text encoder and can read ordered references. The bundled templates use the supplied prompt until the user applies a rewrite. [Setup and limits](../examples/ideogram_magic_prompt/README.md) |
| LTX-2.5 keyframe-aware decoding and LTX-2 split-device placement | Existing video stages | The official small-component decoder and transformer tests cover frame-index forwarding and keyframe embeddings. MoDiff's staged LTX route still needs a matching checkpoint and frame-position comparison before making a new quality claim. [Keyframes](https://github.com/huggingface/diffusers/pull/15244) · [Split devices](https://github.com/huggingface/diffusers/pull/15420) |
| MiniMax H3 and Kandinsky 6 CPU offload fixes | Existing Model Setup and prompt encoding | Small Qwen3-VL and Qwen2.5-VL encoders moved from CPU to CUDA and back through the real MiniMax text-encoding and Kandinsky image-conditioned prompt paths. Full-model memory and image quality need separate verification. [MiniMax](https://github.com/huggingface/diffusers/pull/15395) · [Kandinsky](https://github.com/huggingface/diffusers/pull/15504) |
| HunyuanVideo musubi-tuner LoRA, FLUX.2 scale/shift remapping, Kolors PAG and safer weight loading | Existing adapter stage | Three upstream tensor-conversion tests passed for FLUX Control, FLUX.2 and HunyuanVideo, including the final-layer scale/shift halves. End-to-end checks with trained LoRAs and Kolors PAG remain open. Preserve existing adapter licenses and model identities. [HunyuanVideo](https://github.com/huggingface/diffusers/pull/15346) · [FLUX.2](https://github.com/huggingface/diffusers/pull/15276) · [Kolors](https://github.com/huggingface/diffusers/pull/15350) |
| PAB, FasterCache and TaylorSeer cache contexts | Existing Runtime Settings | Upstream tests with small CogVideoX and Qwen components passed for all three caches. Qualify speed, memory and image quality per model and device. [Cache contexts](https://github.com/huggingface/diffusers/pull/14900) · [TaylorSeer](https://github.com/huggingface/diffusers/pull/15328) |
| Group offload for wrapper tensors, disk buffer preservation and reuse of pinned transfer buffers | Existing offload controls | All eight upstream accelerator buffer-parity cases passed on Windows CUDA, covering leaf/block, memory/disk and streaming on/off. Wrapper subclasses and peak-memory improvements need separate checks. [Wrapper tensors](https://github.com/huggingface/diffusers/pull/15383) · [Buffers on disk](https://github.com/huggingface/diffusers/pull/15333) · [Pinned transfers](https://github.com/huggingface/diffusers/pull/15396) |
| EntroPack, Comfy INT8 ConvRot and Comfy Kitchen INT8 attention | Quantization and attention settings | Two opt-in Comfy weight formats have a guarded component loader. INT8 attention and EntroPack still need their own integration and execution checks. Ordinary setup does not install these packages. [EntroPack](https://github.com/huggingface/diffusers/pull/15385) · [ConvRot](https://github.com/huggingface/diffusers/pull/15209) · [INT8 attention](https://github.com/huggingface/diffusers/pull/15448) |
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

The existing **Load Pre-quantized Diffusers Component** action can supply
the **Pre-quantized Transformer** input on the image pipeline loader. This
Expert path requires the activated, reviewed Diffusers provider with
[Comfy Kitchen 0.2.43](https://pypi.org/project/comfy-kitchen/0.2.43/).
The ordinary runtime and the Ideogram provider alone cannot execute it.
**This provider is a qualification candidate.** Installation and activation
are disabled in ordinary builds. Use the original base until the provider
is available. The following instructions describe the candidate and its
file selection for testing. Opening a workflow installs nothing.

| Component file | Exact base and class | Selected files before cache reuse |
| --- | --- | --- |
| [Z-Image Turbo INT8 ConvRot](https://huggingface.co/Comfy-Org/Z-Image-Turbo/blob/6fc90a3b1b653e935a0d175e260736de25b84df5/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors) | [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) · `ZImageTransformer2DModel` · `ZImagePipeline` | One 6.20 GB component and 15 base files, 14.43 GB total |
| [Qwen Image mixed FP8](https://huggingface.co/Comfy-Org/Qwen-Image/blob/1f12b17be14c89b026c51a91d67c32f84bb047bc/split_files/diffusion_models/qwen_image_fp8mixed.safetensors) | [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · `QwenImageTransformer2DModel` · `QwenImagePipeline` | One 20.53 GB component and 17 base files, 37.38 GB total |

Selecting the component repository in **Artifact** fills the relative
filename, revision, architecture, configuration and compute dtype.
Reopening a saved workflow preserves its fields. Use text-to-image,
BF16 compute, the `transformer` configuration subfolder,
default device placement and either resident weights or model CPU offload.
For Qwen, select the original Qwen Image base explicitly. The 2512 release
has a different checkpoint. Leave runtime quantization, layerwise casting
and regional compilation off. File sizes above describe storage only.
The selected base keeps the text encoder, tokenizer, VAE, scheduler,
pipeline index and transformer configuration. It omits the original
transformer weights and shard index.

Model Manager plans the transformer and its base in two requests. For
example, these read-only planning requests select Z-Image Turbo.

```http
GET /hf_download/plan?repo_id=Comfy-Org/Z-Image-Turbo
GET /hf_download/plan?repo_id=Tongyi-MAI/Z-Image-Turbo&prequantized_component=Comfy-Org/Z-Image-Turbo
```

For Qwen, use `Comfy-Org/Qwen-Image` and `Qwen/Qwen-Image` respectively.
To install after reviewing the space estimates, use the same parameters
with `POST /hf_download` for each request. The `prequantized_component` parameter
identifies the transformer replacing the base's original weights. Omitting
it on a base request preserves the ordinary model selection.

MoDiff verifies the exact repository, commit, relative filename, byte size
and SHA-256 before conversion. It checks the loaded layer markers and the
component identity again during assembly. The [component declarations](../modiff/comfy_quantization.py)
contain the hashes. Offline tests exercise the loader boundary and assembly
with small test doubles, including missing or changed metadata and files.
Neither of the trained checkpoints has a qualified output from this path.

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
also lack a supported Diffusers path. Keep the existing BF16 profile.
Before promoting either Comfy component to a default, test placement,
offload and reload with the trained weights, then compare a generated image
with its baseline. No Comfy dependency is installed by ordinary setup.
