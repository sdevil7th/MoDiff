# Attention selection and run evidence

LoRA changes also affect comparisons. For an in-place swap, the active slot must
cover the replacement's native PEFT targets and base dimensions. The reviewed
Diffusers loader cannot hotswap text-encoder weights. Load that adapter normally
and encode the prompt again. Comparing timings across different adapter weights
does not isolate an attention change.

The attention setting belongs to the denoiser's model loader or its connected execution recipe. **Automatic** delegates compatible calls to the installed runtime. **Use pipeline setting** preserves the Modular component's existing policy. Choosing a required provider saves its identity with the graph. Hardware availability belongs to the worker that executes it.

| Route | Selection and scope | What verification can show |
| --- | --- | --- |
| Modular Diffusers Denoise and reviewed whole-workflow sampling stages, including H3 Image | ModelsLoader supports inherit, automatic, native SDPA, math, PyTorch native Flash and NVIDIA cuDNN. An explicit provider needs compatible Diffusers processors in the selected denoiser. | First forward of each exercised UNet, transformer, second transformer or prior. Components unused by a conditional route have no observation. |
| Direct Diffusers image and video, including separate encoding and sampling stages | A connected Diffusers Execution Recipe supplies attention. The loader applies provider selection to its model and leaves an existing recipe authoritative. | Actual sampling in the image or video adapter. Prompt encoding, video/audio encoding, VAE decode, upscaling and composed output are outside this scope. |
| Direct Diffusers audio and 3D | These loaders also accept execution recipes. A supported diffusion denoiser uses the same provider validation. Other component architectures may lack a controllable processor. | First forward on a recognized denoiser component. Audio decoding, vocoding and 3D rendering are outside the trace. |
| Older Diffusers processors | A direct PyTorch SDPA call can run in Automatic. Known SD/SDXL and Sana Sprint routes reject an unsupported explicit native selection before model materialization. Other models check their loaded processor contract. Mochi's separately reviewed math mode retains its own scoped implementation. | Verification can identify the ATen implementation of a direct SDPA call. A successful automatic observation does not grant the model a provider selector. |
| Transformers tasks, prompt upsamplers and text or vision encoders | Each reviewed loader owns its existing library policy, including the model-specific ROCm vision policy. A denoiser-level selection has no authority over these components. | No denoiser provider claim for these stages. |
| Custom nodes, dynamic custom Modular blocks and execution outside the reviewed adapters | The node's reviewed implementation owns its behavior. | No generic denoiser observation. |

## Providers

Native Flash and cuDNN are separate Torch providers. A required native provider constrains compatible Diffusers processors on every targeted denoiser, including the second expert when present. Explicit component lists in Expert recipes retain their scope. The loader rejects an incompatible device, build or known model. An input-specific restriction can surface at its first attention call. For example, the pinned Diffusers native Flash function rejects an explicit attention mask. Switching to Automatic allows the runtime to handle that input.

External flash-attn, SageAttention, xFormers and other local Expert selections retain their individual package and processor requirements. A Hub provider additionally needs a reviewed, immutable executable artifact for that runtime. MoDiff refuses legacy IDs such as `flash_hub` before Diffusers can fetch a floating kernel release.

## Manual SD 1.5 attention

Use the direct Stable Diffusion 1.5 text-to-image workflow with the catalogued
`stable-diffusion-v1-5/stable-diffusion-v1-5` revision, FP16 and a fully
resident, original UNet. Set **Memory policy → Custom** with no offload, compilation,
adapters, quantization, denoiser caching, channels-last or casting. Leave the
attention component field blank or select just `unet`.

All three providers support 512 × 512. On Apple Silicon, Metal 4-head slicing
and Metal Flash also support 384 × 512. For 512 × 384, choose Metal Flash
or **Automatic**. Four-head slicing distorted some landscape images during
testing. Choose **Automatic** for other sizes.

1. For either Hub choice, use **Setup → Extra feature packages → Optional runtimes → Show other runtimes**. Install and activate the matching profile and restart the worker. Metal slicing needs no install.
2. Open **Attention → Choose exact provider** in the connected execution recipe. Select one of the providers below.
3. Sample with a fresh seed and inspect **Run details**. A native device probe alone cannot verify a Hub kernel or slicing. Choose **Automatic** to restore the usual policy. A workflow stores the request and never installs an environment.

| Exact provider | Runtime | What runs |
| --- | --- | --- |
| Metal · 4-head slicing | Apple MPS | Diffusers processes four heads per slice and upcasts attention scores. The automatic large-image memory guard still uses one head. |
| Metal Flash (Hugging Face) | Apple Silicon, macOS 26+, CPython 3.12, PyTorch 2.11.0 | [Metal Flash SDPA](https://huggingface.co/kernels/kernels-community/metal-flash-sdpa/tree/9b8cb52eb64920769795a1e40618faa018840910) |
| AMD AITER Flash (Hugging Face) | Linux x64, CPython 3.12, reviewed ROCm 7.2 PyTorch 2.9.1 and Triton 3.5.1 builds | [AMD AITER FlashAttention](https://huggingface.co/kernels/amd/aiter-flash-attn/tree/8a198c597373ea2beef2b17b283ba44568f0d456) |

The [artifact inventory](../data/hub-kernel-artifacts.v1.json) pins the
client wheels, build variants, revisions, sizes and digests. The installer
checks the signed metadata and variant offline. Execution verifies the
activated files and loads only that local variant. Discovery and Run cannot
fetch kernel code. Switching away restores the original processors.

For the Hub processors, MoDiff keeps Diffusers projections and normalization
and replaces the fixed-length, unmasked SDPA operation in a scoped context.
It pads unsupported head widths with zeros, retains the original scale and
trims the result. Unsupported calls stop the explicit run. Neither Hub profile
is eligible for automatic selection. On Windows, see
[Triton setup](optional-runtime-optimizations.md#choosing-an-accelerator-in-studio)
for compilation.

## Verified workflows

The following results came from completed workflows. Each observation covers the first real forward through the sampled denoiser. Use **Model Setup → Runtime settings → Attention → Verify on next run** to measure the selected model on another machine.

| Worker | Workflow | Selected attention | Observed provider |
| --- | --- | --- | --- |
| Windows, RTX 4080, Torch 2.11.0+cu128 | Stable Diffusion 1.5 | Automatic | PyTorch memory-efficient SDPA |
| Windows, RTX 4080, Torch 2.11.0+cu128 | Stable Diffusion 1.5 inpainting with separate source and mask images | Automatic | PyTorch memory-efficient SDPA |
| Windows, RTX 4080, Torch 2.11.0+cu128 | Qwen Image | Automatic / NVIDIA cuDNN, tested separately | PyTorch memory-efficient SDPA / cuDNN SDPA, respectively |
| Windows, RTX 4080, Torch 2.11.0+cu128 | ACE-Step v1.5 XL Turbo, 12-second stereo music | Automatic | PyTorch math SDPA |
| Windows, RTX 4080, Torch 2.11.0+cu128 | Wan 2.1 T2V 1.3B, 25 frames with separate encoding, denoising and decoding stages | Automatic | PyTorch memory-efficient SDPA |
| Linux, Radeon 8060S, ROCm | FLUX.2 Klein 4B | Automatic / required PyTorch native Flash, tested separately | PyTorch native Flash in both runs |
| Linux, Radeon 8060S, ROCm | FLUX.2 Klein 4B | PyTorch math | PyTorch math SDPA |
| Linux, Radeon 8060S, ROCm | Sana Sprint 600M | Automatic | PyTorch memory-efficient SDPA on the traced SDPA calls. Sana also uses linear attention. |
| Linux, Radeon 8060S, ROCm | CogVideoX-2B, 25-frame text-to-video | Automatic | PyTorch native Flash |
| Linux, Radeon 8060S, Torch 2.9.1+rocm7.2.0 | ACE-Step v1.5 XL Turbo, 12-second stereo music | Automatic | Both PyTorch native Flash and math SDPA occurred within the same forward. |

The RTX 4080 worker refused a required native Flash run because its Torch build lacked that provider. On the Radeon worker, the device check used native Flash on an unmasked sample and memory-efficient attention with an additive mask. The Sana loader refused a required native Flash run because its processor cannot enforce that selection. **Check this device** reports the worker's small operation tests. **Run details** reports the workflow's observation and its scope.

For the matched four-step Qwen workflow, Automatic and cuDNN differed by a mean of 1.50 RGB levels on a 0–255 scale. Six matched FLUX.2 Klein pairs had identical output bytes with verification enabled and disabled. Median elapsed graph time was 2.78 seconds with verification and 2.64 seconds without it on that workload. Reusing a finished image preserved the original run ID and left verification armed for the next fresh sample.

## Receipt

Queue the graph with the optional boolean `runtimeHints.verifyAttention`. The hint stays outside the node's argument and cache identities. The worker adds `attentionObservations` to the existing terminal task and `graph_completed` event when it has evidence. Read it through `GET /runs/{task_id}` under `task.attentionObservations`.

- `nodeId`, `stage` and `component` identify the executed sampler and denoiser component. `requested` identifies the component policy where known.
- `status: observed` means a recognized implementation-specific ATen operator actually ran. `providers` lists every recognized provider in the covered forward. `coverage: first_forward` limits the claim to that invocation. A mixed list does not establish why dispatch differed.
- `status: unverified` means the profiler could not identify a provider. Coverage distinguishes an opaque first forward from a component with no trace. Compiled and custom operators can be opaque. An ordinary fresh run without verification also has no measured provider.
- `status: cached` identifies exact node-output reuse. `sourceTaskId` points to the original retained execution when available. No sampling occurs during reuse and `providers` is empty.

Observation uses CPU-side operator events inside the first real denoiser forward. It saves no tensors or trace files, stops observing after that forward, and removes its hooks on success, failure or cancellation. A task retains up to 128 compact component observations for the final attempt. Older history entries retain their original evidence. Device checks, compilation probes and cache measurements are separate from these run observations.

For a verification request, `runtimeMeasurement.hostResources` can also report physical RAM available at the beginning and end of the timed execution attempt. On Windows, commit headroom has separate start and end fields. These are system-wide snapshots. `processReadBytesDelta` counts operating-system I/O attributed to the worker process. It cannot identify a drive or establish SSD throughput. Missing counters stay absent. GPU peak allocations and existing phase timings keep their normal scopes.
