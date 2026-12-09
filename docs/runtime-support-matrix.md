# Runtime support matrix

Native uv setup includes Transformers and PEFT on every target. Ordinary
generation uses eager PyTorch SDPA; Windows uses the default allocator and does
not require Triton. Compiler-dependent optimizations require an executed kernel
probe, and mandatory FlexAttention workflows check that capability before
loading weights. The CI matrix exercises native CPU setup on Linux, Windows,
and macOS; GPU and full-model claims still require the physical checks below.

| Profile | Tier | Automated proof | Physical proof |
|---|---|---|---|
| NVIDIA CUDA (Windows/Ubuntu x64) | Supported | Manifest, resolver, CPU-host contract | Required for release |
| Apple MPS (Apple Silicon) | Supported installer | Manifest and contract | Required per model |
| Intel XPU (Linux/Windows x64) | Preview | Manifest, installer, and XPU tensor contract | Required per model/device/driver recipe |
| AMD ROCm Linux, Ubuntu 24.04.3, gfx1150/gfx1151 | Supported stack | Detector fixtures | MoDiff model proof required |
| AMD ROCm Linux, Ubuntu 26.04 | Experimental | Detector fixtures | Local tensor and model proof required |
| AMD Instinct MI300X, Ubuntu 24.04, gfx942 | Preview | Separate SDK profile, resolver and installer/runtime contracts | Cloud device tensor and frontend model proof still required |
| AMD PyTorch Windows | Conditional, install blocked | Official-platform manifest and explicit guidance | Complete MoDiff SDK wheel lock and physical model proof required |
| CPU | Supported | Install and tensor smoke | Reference host required |

“Supported” describes installation/runtime qualification, not model performance. `/model_capabilities` remains the source of graph capability. Exact model, dtype, placement, optimization, driver, and hardware qualification is receipt-specific; an unqualified recipe may be runnable with a warning but must not be described as optimized.

## Physical release claims

Use the generated release-candidate report's `physicallyObservedProfiles` and
`physicallyQualifiedProfiles` separately from the installer tiers above. Keep
the actual OS, device index, backend, runtime, model pin and resource recipe on
each receipt. A successful Windows CUDA reference does not qualify Ubuntu CUDA
or a larger model. CPU execution on a GPU host does not qualify its GPU profile.

Conditional AMD/ROCm model evidence remains an observation under its captured
tier. It does not promote an experimental stack or another AMD device. Likewise,
macOS CI and an available MPS installer do not establish Apple Silicon model
execution. When an Apple, Intel or Instinct reference host is unavailable, list
its physical model qualification as unverified and keep the corresponding
release gate held. Do not infer a hardware pass from registry discovery,
installation, tensor-only tests, an output file without its original task, or
another machine's success.

For a Mac with limited storage, start with two small pinned snapshots. On a
16 GiB Apple Silicon Mac mini, the SmolLM2-135M text checkpoint used about
260 MiB on disk and the CIFAR-10 DDPM image checkpoint used about 137 MiB.
Both completed a real float32 graph on Metal. The DDPM recipe sampled a new
32 × 32 image in 20 steps. Diffusers draws its initial noise on the CPU for
this pipeline and moves it to Metal for sampling. The retained plan, task,
output and per-run memory measurements identify the device that ran the model.
After cancelling a DDPM job during denoising, the same worker completed a new
job and a repeat with the same seed produced byte-identical output.

For a first image in Auto on a 16 GiB Apple Silicon Mac, choose
**New workflow → Unconditional image** with the catalogued
`google/ddpm-cifar10-32` snapshot installed. The DDPM route runs on Metal in
float32 with resident weights. Its default samples one 32 × 32 image in
1,000 steps, without a text prompt. Auto checks the pinned snapshot, the
machine capacity and the available shared memory before Run. The standard
workflow headroom on the 16 GiB mini is 6 GiB. DDIM uses the same weights and
has a separate scheduler and qualification.

On the same Mac, a six-step DDPM diagnostic requested five placements through
the graph API. The image loader recorded resident Metal placement for all five.
Model CPU, sequential CPU, group CPU and group SSD offload hooks require
CUDA or ROCm in MoDiff. Studio blocked Run for each incompatible saved
workflow. When reviewing a graph submitted directly to the API, check the
loader's effective `fieldAccounting.fields.offload_mode.value`. The output's
`resolvedExecutionInputs.summary.offloadMode` can retain the requested mode.

Check the exact model and task in Auto before downloading a larger checkpoint.
For example, modular SDXL text to image requires a 32 GiB shared-memory tier
on Apple Silicon. The 16 GiB Mac failed that admission check even with the
weights installed. CPU and GPU share a single pool. The planner also checks
the working memory available at run time. An external model cache adds disk
space. Each admitted model still needs its own execution and memory evidence.

A cached dense checkpoint also does not establish a compatible low-bit
runtime. On this Mac, the SmolLM2-135M loader rejected bitsandbytes NF4
before model allocation because its reviewed route requires NVIDIA CUDA.
The reviewed Quanto and TorchAO FP8 recipes use GPU and offload configurations
outside this Mac's supported routes. No quantized inference on Metal was
qualified by these checks.

Hardware registration checks the run's measured device/backend against captured
host metadata, and requires complete original task, runtime and source evidence.
Retained results keep their original capture time and source. Missing evidence
is a recovery or qualification task; current metadata cannot replace an absent
historical observation. These boundaries preserve useful local test results
without making a release-wide model or memory-fit claim.

For pinned Spandrel upscalers, the opt-in media recorder inspects the loaded
model inside the inference device lease. It records devices, floating precision,
quantization markers, hooks and autocast. A video observation covers every
decoded frame only when the placement is consistent. A measured repeat that
reproduces the approved bytes and matches the original graph, input and weights
can qualify the observed family setting. Auto eligibility is checked separately.

Graph resource measurements use peak-accounting version 2. The serial worker
preserves accelerator high-water marks across per-node counter resets, including
offloaded generation followed by a small Preview. Resource fingerprints include
this version: earlier proof records remain on disk but cannot qualify the new
resource identity. An incomplete allocator observation omits the graph peak
rather than reporting the lower final-node value. Endpoint RSS samples are not
continuous process-memory peaks; dedicated VRAM and accessible shared memory
remain distinct. No cross-platform qualification follows from this accounting fix.

On Apple Silicon, each graph attempt samples PyTorch's live MPS tensor and
Metal driver allocations at the start, every 50 ms during execution, and at
the end. `sampledPeakAllocatedBytes` and `sampledPeakDriverAllocatedBytes`
are the largest observations in that interval. Brief allocations can fall
between samples. The receipt records the method, interval and sample count.
The allocator peak fields remain specific to backends with native counters.

## Model families and support boundaries

To qualify a memory configuration from a saved run, use its completed task
detail (`GET /runs/{task_id}`), submitted graph and original output. Queue
summaries can omit the workflow snapshot. Match the task, attempt, model
revision, executed precision and placement to the reviewed workload, then
check its elapsed time and peak device allocation. Record a fallback as a
diagnostic and leave the requested configuration open. A workflow pass and a resource recipe
pass answer different questions, and each measurement belongs to its original
machine.

The backend catalog and exact execution specifications determine available
routes. A family name does not authorize every upstream pipeline, arbitrary
composition, model switch, or resource configuration. Ordinary pipeline Blocks
contain ordinary nodes; only genuine Modular routes expose upstream hierarchy.

| Family | Implemented scope | Limits to retain when testing |
| --- | --- | --- |
| Qwen Image | Reviewed text-to-image, image-to-image, inpaint, ControlNet, Edit/Edit Plus, and Layered routes; typed Modular composition, iteration links, saved User Nodes, and explicit repairs | Fine geometry and material instructions can drift. Multi-reference editing is not pixel-exact preservation; RGBA layers do not promise perfect object isolation. ControlNet conditions must have the channels required by the selected encoder; Canny has an explicit RGB option while retaining its grayscale default. |
| FLUX | Native Modular FLUX.1, Kontext, FLUX.2, and Klein Base/Distilled routes; ordinary Fill, control, Redux, KV, and reviewed adapter paths | Dedicated Canny/Depth weights, separate ControlNets, ordinary Klein, and Klein KV have different contracts. Outpaint seams, masked details, colour adherence, and multi-reference dominance or duplicated subjects require visual review. Tiny attention/LoRA-scale effect tests do not establish full-weight native use with a loaded LoRA. |
| Audio | MiniMax Music3's native Modular hierarchy and ordinary ACE-Step, Stable Audio, LongCat AudioDiT, and AudioLDM2 adapters | Music, sound, lyrics, variation, and editing controls are task-specific. LongCat duration follows upstream VAE-frame quantization; do not pad a result to claim an exact duration. AudioLDM2 exposes candidate waveforms through Audio Variations. Successful delivery and repeatable hashes do not establish listening, lyric, seam, or publication approval. |

Use [ordinary image node guidance](../modules/DiffusersImage/README.md) for
FLUX entry selection, latent decode, attention arguments, and adapter inputs.
Use the [Modular guide](../modules/ModularDiffusers/README.md) for editable
upstream compositions and the [API reference](api-reference.md#studio-preview-state)
for captured execution inputs and measured output metadata.
The [audio workflow guide](audio-workflows.md) distinguishes integrated generation,
native Music3 stages, speech transcription, deterministic processing and selected
adapter authoring. Declared offload options and graph compatibility do not
establish per-model Windows memory fit or Automatic eligibility.

## Acceptance and remaining qualification

Keep one evidence row per exact route or template, with separate results for:

1. Registry and typed-contract compatibility against the pinned upstream source.
2. Native insertion, parameter edits, nested resize/expansion, wiring, Fix,
   Undo/Redo, Save/refresh, and User Node reinsertion.
3. Actual upstream component execution and adapter parity with small test models.
4. Full-weight frontend execution at the declared settings, including the edited
   composition, exact model revision, dtype, offload, seed, and captured inputs.
5. Independent repeat inference, distinguished from node-cache reuse.
6. Visual or listening assessment of the requested change and retained failures.
7. Hardware/resource qualification, Auto eligibility, model access/licensing,
   and publication approval, each recorded independently.

The family work includes scoped native and model-execution evidence, but it does
not establish universal quality, arbitrary composition support, cross-platform
resource safety, or a release-wide pass. FLUX strict detail/seam/reference quality,
full-weight native optional LoRA-scale demonstration, and exact resource recipes
remain separate acceptance work. Audio listening and publication decisions are
also independent of technical delivery. Historical migration and Gallery evidence
must satisfy their own current validators; do not infer approval from these docs.

Preserve creator settings during tests. Use explicit instance changes for resource
comparisons and record requested versus effective values. Keep dated run logs,
task IDs, media, hardware inventories, and handoff notes in private review storage;
share sanitized evidence through the relevant issue or pull request. Retained
results keep their original source identity and are not relabelled as a fresh run.
Follow the [engineering procedure](cluster-engineering-lessons.md) and the
[contributor validation commands](../CONTRIBUTING.md#validation).
