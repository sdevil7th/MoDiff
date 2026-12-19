# Accelerator installation

After either native or guided installation, Setup → Workflow setup checklist
shows the current base, selected model artifacts, additional feature packages
and system prerequisites together. Initial setup already includes Transformers
and PEFT. Model weights and gated-model access remain separate; optional runtime
installation and worker activation retain separate, explicit actions and verified
progress. See the [checklist and recovery guide](developer-setup.md#workflow-setup-checklist).

Developers can install with native `uv sync --locked --extra cpu`, `--extra cuda`, or `--extra xpu`. Apple Silicon uses `uv sync --locked` without an extra. Use the same extra with `uv run --locked`. Both native and guided setup install Transformers, PEFT and PyAV as base dependencies. See [developer setup](developer-setup.md) for direct commands, repair, and upgrades. The browser never installs drivers or mutates Python during discovery or planning.

Run `./install.sh` on Linux/macOS or `.\install.ps1` on Windows. The guided installer uses the operator's uv to provision Python 3.12 and stage the backend. It verifies package consistency, required imports, the PyAV H.264 codec, OpenCV optical flow and a real device tensor before promoting that environment. It preserves the previous environment for rollback. When building a sibling client, it provisions the verified Node 24 toolchain, runs `npm ci --include=dev`, downloads and verifies the pinned Template Gallery, and bundles those assets into the local client build. Hybrid NVIDIA/AMD machines must explicitly choose a profile.

Ordinary setup pins `diffusers==0.43.0`. The committed `uv.lock` records the
reviewed stable release and its official PyPI wheel hash. The staged installer
reinstalls only Diffusers from that verified locked wheel, without resolving its
dependencies again. Other packages, including Torch, retain their ordinary
cache behavior. Runtime readiness checks the actual installed release and APIs.
Historical catalog audits separately verify their immutable upstream source
revision; that checkout is not required to install or run the application.

### Install Ideogram 4.6 through Setup

The optional [Ideogram 4.6 provider](../data/diffusers-ideogram46-source-build.v1.json)
is available for Python 3.12 on Windows x86-64, Linux x86-64 and Apple Silicon.
The normal installation stays on Diffusers 0.43.0. No separate development
wheel or source checkout is needed.

1. Save your work and let the queue finish. Open **Setup → Workflow setup checklist → Extra feature packages → Show other runtimes**.
2. Choose **Official Diffusers Ideogram 4.6 source runtime → Install**. MoDiff verifies the official Hugging Face archive at commit `7db8167bea15e9ee2db2dc23d0436ddfa6f719a8` and assembles a hash-locked wheel without running upstream build scripts.
3. Choose **Activate**, confirm the worker restart and reconnect. Only one optional environment can be selected at a time. If you manage the worker yourself, restart it with the same managed directory.
4. In **Templates**, search for **Ideogram**. See the [five workflows and model requirements](../examples/image/ideogram-4.6/README.md). The two Expert cards use local previews when available. Model access, the BF16 download and any prompt rewriter are separate decisions.
5. To switch back, stop active and queued work, then choose **Rollback** to return to the previous selection or **Reset to base** when offered. Restart the worker. Saved graphs retain their settings and need their provider again to run.

Package installation, activation, the three image operations with small test
weights and rollback were checked on CUDA, ROCm and Metal. The full trained
checkpoint was exercised separately on Linux ROCm. Package availability does
not establish that the full model fits on a particular GPU. Do not combine
this provider with the separate developer evaluation variables below.

### MiniMax H3 and Pika on the stable installation

The exact public MiniMax H3, MiniMax H3 Image and Pika H3 Flex profiles
can use the locked Diffusers 0.43.0 base installation. Open **Setup** to
check the active worker. A different active provider must still be changed
explicitly. Saved profile IDs, reviewed model revisions, license checks,
Custom placement, and the required Pika adapter remain in force. The base
runtime supplies Python code. Each task still needs its own weights and
enough memory and storage for loading and offload.

[The compatibility suite](../tests/test_h3_stable_compatibility.py) compares
the actual workflow, block and conditional definitions for MiniMax H3 Image
and Pika H3 Flex. MiniMax H3 video in 0.43.0 makes the sampler step count
optional and omits historical state keys from discovery. MoDiff preserves
the existing explicit step count. The CPU tests exercise all three H3 Image
paths, both video models with text, keyframes and references, stereo audio
and the effect of Pika's required adapter. They use miniature generated
weights. Trained output, resource use and hardware support require independent
runs. See the [dependency review process](../CONTRIBUTING.md#review-affected-workflows-before-promoting-a-library-upgrade).

### Explicit Diffusers source evaluation

The `huggingface-diffusers-h3-image-875373a` provider binds
MiniMax H3 Image to official Diffusers commit
`875373ac7f5856071e345a3e394c74efccc6b9e6`. Its source-build contract
pins the upstream archive and the byte-exact wheel. Windows and Linux x86_64
passed the isolated package install, activation, API workload and rollback checks
on clean source `84514dfe52ebe91f0be6ce5a709ff0ff5a83a855`. Those systems offer
explicit installation and activation. H3 Image uses the shared image workflow
nodes for text, single-reference and ordered-reference generation. Its fixed
six-head sampler exposes dimensions, seed and minimum generation area. Expert
execution requires a reviewed runtime, exact model files and resource checks.
Full-weight hardware and output qualification are recorded separately. The full checkpoint has separate
[MiniMax model terms](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/492fd8c4eca666f1085f57e30738c1e0d86b3439/LICENSE).

The separately declared `huggingface-diffusers-video-d0b9b1b` optional provider
has passed isolated package/API, tiny CPU compatibility and rollback checks on
Linux x86-64. Installation and activation are enabled only on that target;
other targets remain disabled candidates. This is not H3/Pika model or GPU
qualification.
Its [source build contract](../data/diffusers-video-source-build.v1.json) binds
official Hugging Face Diffusers commit
`d0b9b1b5a540e5f9df2f8ec236347bf9c5aa7d1f`, which adds Pika H3 Flex, to one
deterministically assembled `0.42.0.dev0` wheel. Assembly runs no upstream build
hooks. The version string is upstream's development version; it is not the
published `0.42.1` release. This source includes the component-library allowlist
and distribution-metadata requirement resolution from the upstream security fix.
The installed artifact's library allowlist and requirement-resolution negative
checks also passed without importing a test repository's Python. Selected
workflow pruning and both six-step scheduler shifts were checked without weights.

This declaration does not change the ordinary release pin, the existing FLUX3
evaluation wheel or a running process. It grants no model downloads, execution,
hardware, Auto, template or Gallery qualification. Pika's selected mandatory
adapter and fixed six-step sampler require their own execution/artifact review;
publishing a runtime entry cannot substitute for that work. Use the isolated
qualification tool against a clean native base before considering target
installation or activation. Keep the current testing runtime available until
the candidate passes compatibility and preservation checks.

Source evaluation uses a separate environment. Choose one profile from the
[reviewed wheel manifest](../data/diffusers-evaluation-runtime.v1.json).

| Evaluation profile | Official source commit | Wheel | Bytes |
| --- | --- | --- | ---: |
| `flux3-7ecb1e1` | `7ecb1e1b4fe500be7fb7381a7bb79a24d7fa3941` | `diffusers-0.41.0.dev0-py3-none-any.whl` | 6,306,536 |
| `ideogram46-7db8167` | `7db8167bea15e9ee2db2dc23d0436ddfa6f719a8` | `diffusers-0.44.0.dev0-py3-none-any.whl` | 6,644,298 |

The manifest records each exact source tree and wheel SHA-256. The commands
below show the FLUX.3 profile. For [Ideogram 4.6](../examples/image/ideogram-4.6/README.md),
use the profile and filename from its row. Use the target environment's complete
dependency lock. Transfer the exact wheel to the other machine and verify its size
and hash before installation. Rebuilding the same source revision does not
establish the admitted wheel's byte identity. Its `py3-none-any` tag permits
transfer between Windows and Linux, but does not establish compatible model
dependencies or accelerator kernels. Prepare and review the target machine's
complete dependency environment first, using its own ROCm/CUDA/CPU profile;
do not copy another machine's virtual environment, CUDA lock or optional overlay.

Install the verified artifact into that separate environment without replacing
its dependencies or compiling bytecode. With pip, use `--no-deps --no-compile`.
With uv, set `UV_COMPILE_BYTECODE=false` and use `--no-config --no-deps` as below.
Keep the wheel at the same absolute path used for installation: validation
compares the installed `direct_url.json` to that selected file. A previous
installation containing bytecode requires a clean evaluation installation.
The selectors only validate; they do not download, install or activate packages.

After verifying the transferred wheel, substitute its absolute path and the
evaluation interpreter in these Windows commands:

```powershell
$env:MODIFF_DIFFUSERS_EVALUATION_PROFILE = 'flux3-7ecb1e1'
$env:MODIFF_DIFFUSERS_EVALUATION_WHEEL = 'D:\reviewed-artifacts\diffusers-0.41.0.dev0-py3-none-any.whl'
$env:UV_COMPILE_BYTECODE = 'false'
$env:PYTHONDONTWRITEBYTECODE = '1'
uv --no-config pip install --python .\.venv-evaluation\Scripts\python.exe --no-index --no-deps --reinstall --link-mode copy $env:MODIFF_DIFFUSERS_EVALUATION_WHEEL
if ($LASTEXITCODE -ne 0) { throw 'Evaluation wheel installation failed.' }
& .\.venv-evaluation\Scripts\python.exe -B main.py
```

On Linux, including an SSH session with the reviewed ROCm environment:

```bash
export MODIFF_DIFFUSERS_EVALUATION_PROFILE='flux3-7ecb1e1'
export MODIFF_DIFFUSERS_EVALUATION_WHEEL='/absolute/reviewed-artifacts/diffusers-0.41.0.dev0-py3-none-any.whl'
export UV_COMPILE_BYTECODE=false
export PYTHONDONTWRITEBYTECODE=1
uv --no-config pip install --python .venv-evaluation/bin/python --no-index --no-deps --reinstall --link-mode copy "$MODIFF_DIFFUSERS_EVALUATION_WHEEL" &&
  .venv-evaluation/bin/python -B main.py
```

Every evaluation process must disable bytecode writes (`-B`, including workers
and compatibility probes). The supervisor preserves `-B` in its worker command,
and compatibility probes launch with `-B`; the environment flag also protects
other Python children. Validation checks the selected wheel, installed
distribution and import origin, the complete installed package body census, and
the absence of links, reparse points and bytecode files. Unknown profiles,
changed artifacts or files, editable/source-path imports and mismatched origins
fail closed. Fresh optional-runtime validation rechecks the same identity;
install and activate any optional profile normally against this exact base.
Do not borrow another environment's overlay or inject its `site-packages`.

Successful runtime validation establishes exact installed-library identity. It
does not qualify model output, hardware fit, quantization kernels, Auto routes,
templates or LoRA behavior. Record those proof levels separately. To return to
ordinary setup, close the evaluation process, remove both evaluation selectors
from the launch environment, and launch the ordinary stable environment.

Streamed group CPU offload needs host memory for retained CPU tensors and
pinned transfer copies. MoDiff now reserves two complete component copies,
using the larger of unique native storage and registered logical tensor bytes,
and keeps the existing 8 GiB available-RAM floor after that reservation. Unknown
storage, tensor subclasses and unmaterialized tensors select the existing
synchronous group hooks. The bounded census reads registered native state;
it does not call model traversal overrides or custom resource suppliers.

This changes transfer scheduling only. Precision, generation settings and the
requested group placement remain unchanged. It is a conservative execution-time
staging check, not a full Auto capacity budget or proof of physical fit. Runtime
measurements still distinguish physical available RAM, process commit and CUDA
allocator counters, especially under Windows WDDM. The upstream behavior is
documented in [Diffusers group offloading](https://huggingface.co/docs/diffusers/en/optimization/memory#group-offloading).

With sequential CPU offload, HunyuanDiT reads four projection layers' weights
inside its attention pool. MoDiff loads these layers together for the pool's
forward call and offloads them again afterward. This applies to the denoiser
and ControlNet when they contain the same Diffusers pool. The remaining layers
follow the pipeline's normal sequential hooks. See the `preload_module_classes`
option in [Accelerate CPU offload](https://huggingface.co/docs/accelerate/package_reference/big_modeling#accelerate.cpu_offload).

MiniMax Music 3 uses five weight-bearing components. With group offload, the
language model and depth decoder transfer individual layers synchronously as the
audio token loop calls their embeddings and output heads. The condition encoder
and denoiser transfer groups of layers. The vocoder stays on the GPU because its
weight normalization reads convolution weights before layer offload hooks run.

When optional built-in evidence capture is active, a successful stock modular
model loader records the placement it observed. Each component reports the group
hook's transfer method or the device holding its parameters and buffers. The
observation describes loading. Timing, peak memory and output quality come from
the subsequent workload. The receipt omits local offload paths.

Useful modes:

- `--dry-run` or `--system-check`: explain the plan without changing anything.
- `--resume`: continue from the external `.modiff/install-state.json` journal.
- `--repair`: rebuild and validate the managed environment.
- `--non-interactive`: never invoke sudo/UAC; return structured required actions.
- `--backend-only`: skip sibling client installation and Node provisioning.
- `--guide`: print help for every stable setup error code.
- `--json`: return the same phases and structured steps for automation.

Guided setup creates a relocatable Python environment before promoting it from
`.venv.next` to `.venv`. Shell activation and installed commands such as `hf`
then use the promoted interpreter, including after a rollback. If an older
guided installation still reports a missing `.venv.next` interpreter, run the
same accelerator setup with `--repair` to recreate its launchers.

On Windows, both PowerShell launchers preserve native progress written to
stderr when output is redirected (for example,
`.\install.ps1 -Accelerator auto *> install.log`). They use the native exit
code to detect failure; a successful progress message must not abort setup.
`run.ps1` still refuses to start the worker when profile validation fails.

The Windows supervisor starts the virtual environment's base Python directly
with CPython's `__PYVENV_LAUNCHER__` handoff set to the managed venv executable.
This retains the venv's interpreter identity and installed packages while making
the supervised PID the actual model worker. Queue recovery, emergency Stop and
worker replacement must all refer to that same PID; launching the Windows venv
redirector instead introduces a child process and breaks that ownership check.
This variable is set only in the supervised child's environment, not as an
operator setting. Other platforms and non-venv launches are unchanged. See
[CPython's executable and virtual environment discovery](https://github.com/python/cpython/blob/3.12/Modules/getpath.py).

Worker and supervisor queue publication share a bounded Windows retry for atomic
replacement: at most five attempts with four 10 ms delays for access/sharing
violations. This lets a concurrent snapshot reader finish without dropping the
pending progress or terminal update. The previous file stays intact until its
replacement succeeds; permanent errors remain visible. Other platforms and
unrelated I/O errors are not retried. See
[Windows file-sharing modes](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew).

After copying a checkout between operating systems, rerun the destination's
installer. Virtual environments and app-local tool binaries are platform-specific:
a Linux `.venv/bin/python` cannot satisfy Windows' `.venv/Scripts/python.exe`.
Setup selects uv from the operator's PATH, or a usable legacy app-local copy.
There is no exact uv version requirement; use `uv self update` for standalone uv
or your package manager's upgrade command. Platform-specific Node/npm archives
retain their reviewed hashes. Failed guided setup reports a resume command for
the current platform that preserves an explicitly selected accelerator and
backend-only setup.

Install uv using its [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/)
and make it available on PATH before starting a fresh guided setup. The scripts
do not download uv automatically. If uv is missing or cannot run, resolve that
prerequisite and retry the same setup command; a staged installation can continue
with the printed resume command.

Executable profiles are `nvidia-cuda`, `amd-rocm-linux`, `amd-instinct-rocm-linux` (preview), `intel-xpu`, `apple-mps`, and `cpu`. Choose Intel explicitly with `--accelerator intel`; Auto selects it when a supported Intel GPU is detected and no higher-priority NVIDIA/AMD profile applies. The XPU profile is preview-only and requires a successful `xpu:0` tensor before launch. The manifest retains `amd-pytorch-windows` as a conditional target, but installation remains blocked until MoDiff pins the complete official Windows SDK wheel set instead of guessing dependencies. Strix Halo on Ubuntu 24.04.3 uses the AMD ROCm 7.2/PyTorch 2.9.1 profile. The separate Instinct preview below targets MI300X/gfx942, not Ryzen. Ubuntu 26.04 is experimental and requires `--allow-experimental`; non-interactive Auto otherwise selects CPU. WSL and unqualified accelerators fall back to CPU.

On macOS, the `cpu` and `apple-mps` profiles use the same MPS-capable PyTorch wheel. The managed profile remains authoritative: selecting `cpu` validates and records a CPU tensor even though the wheel contains MPS support, while selecting `mps` requires an available MPS device and validates on `mps:0`.

### Runtime targets and physical release qualification

An installation profile's support tier describes the declared runtime target.
It does not establish that every model, memory policy or template has passed
physical release qualification. The release report separately requires current
model, graph, source, runtime, output, timing and memory evidence. Unit tests,
hosted CI and a successful tensor check cannot replace that model evidence.

Retained real-model evidence has been registered as a physical observation on
Radeon 8060S under the conditional Linux/ROCm profile. That observation retains
its original source and capture time and does not promote AMD's tier or qualify
other models. CPU and NVIDIA release coverage still requires complete registered
receipts. On a physical 16 GiB Apple Silicon Mac mini, the native locked uv
installation passed MPS device validation. The shipped SmolLM2-135M text graph
also completed a fresh diagnostic prompt on `mps:0` using the pinned float32
weights. Its terminal record includes the device and allocated memory.
Release qualification still requires the resource candidate and measured peak
for the same run. See [the runtime support matrix](runtime-support-matrix.md).
Other preview/conditional targets retain their stated limits. Keep all declared
targets in the release denominator while these gaps remain.

The hardware recorder checks the actual measured device/backend and GPU index,
not merely the host's available accelerators. Current health resource hashes
and task execution hashes remain separate, bound through retained source and
runtime evidence. A CPU run on a GPU-equipped host cannot qualify that GPU.
See the client's [Gallery evidence procedure](https://github.com/sdevil7th/MoDiff-client/blob/fix-ui-ux-issues/docs/template-gallery-assets.md)
for the original-task requirements when registering retained observations.

Integrated AMD and Intel devices use shared system memory. Hardware discovery records accessible, dedicated, shared, and planning memory separately; Auto budgets from local/planning capacity instead of treating a large GTT or unified-memory aperture as equivalent discrete VRAM. MPS and XPU use direct device residency because CUDA-oriented Diffusers CPU-offload hooks are not portable to those backends.

Missing `video`/`render` membership, `/dev/kfd`, DRM render nodes, a successful `rocminfo` GPU agent, or the minimum kernel is blocking. Allowlisted administrator actions show their exact effect and require immediate confirmation. The installer saves state before offering a reboot and always prints the resume command.

The installer never changes firmware/BIOS or memory settings. It never executes commands received from the browser or backend API. Declined or unqualified GPU preparation offers the supported CPU command without deleting the GPU setup journal.

## FLUX.3 Klein Windows qualification

This offline experiment targets a GeForce RTX 4080 on `cuda:0` with the
[reviewed Klein revision](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/8454017f9ebaada30c998fccd9f67a80c7580f68).
First install the complete **FP8r** selection in the cache configured for
this backend. Check the model terms and access in Hugging Face. The selection
uses 20 files totaling 15,494,480,749 bytes. Keep ordinary Auto placement
enabled for everyday use.

For a dedicated qualification process, launch from the checkout in a new
PowerShell session with the locked Windows CUDA environment and paired UI.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:MODIFF_FLUX3_WINDOWS_QUALIFICATION = '1'
.\.venv\Scripts\python.exe main.py
```

Open the [FP8r 512×512 example](../data/graphs/experimental/flux3-distilled-modular-pipeline/text-to-image--flux3-klein-fp8r512-text-to-image.json).
Select **Custom** (Expert), keep CPU weight loading and BF16 computation,
enable **Auto Offload** and select **RAM/CPU group offload**. Keep the
five connected stages, one 512×512 image, 16 steps and the 8192 sequence
field. Use a single prompt of up to 704 UTF-8 bytes and a seed from 0 to
4294967295. Additional adapters and component overrides are unsupported.

The worker verifies the complete pinned file set and checks available
system RAM, Windows commit headroom and GPU memory. Accelerate reads only
the current text-encoder layer from the original Safetensors shards through
`pread`. The packed denoiser and VAE keep their ordinary Group CPU policy.
Stop the process and close that PowerShell session to return to normal
startup. These settings do not enable an Auto recipe.

To test with tiny local weights only, run
`python -m pytest -q tests/test_flux3_windows_qualification.py` in an
ordinary development shell. The CPU fixture checks the loader, tied
embeddings and repeated prompt encoding. A trained-model qualification also
requires a complete local run and an exported workflow replay.

## FLUX.3 Klein Metal qualification

On Apple Silicon, run the offline checks from the locked development environment.
They compare small synthetic models with resident and file-backed weights.

```sh
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 MODIFF_RUN_FLUX3_TINY_MPS=1 \
  python -m pytest -q tests/test_flux3_metal_dispatch.py tests/test_flux3_mmap_dispatch.py
```

The separate qualification path requires `MODIFF_FLUX3_METAL_QUALIFICATION=1`,
`HF_HUB_OFFLINE=1` and disabled MPS fallback at backend startup. It accepts
only the reviewed Expert text-to-image graph on `mps:0` with the complete
[Native snapshot](https://huggingface.co/black-forest-labs/flux-3-image-klein/tree/8454017f9ebaada30c998fccd9f67a80c7580f68),
one 256×256 image, 16 steps and a 128-token limit. Accelerate stages BF16
weights from the original files and keeps the VAE and query/key norms in FP32.
Both unified RAM and Metal working-set headroom are checked. Auto and ordinary
Studio placement remain unchanged. The synthetic tests cannot establish
pretrained model fit or qualify a Mac for release.

## Instinct MI300X cloud preview

The separate `amd-instinct-rocm-linux` profile targets `gfx942` on a
provider-prepared Ubuntu 24.04 host. Use Python 3.12 and the reviewed app-local
PyTorch 2.10.0 / ROCm 7.14 SDK. Validate the actual host driver/kernel against
[AMD's driver/runtime compatibility matrix](https://instinct.docs.amd.com/projects/amdgpu-docs/en/latest/compatibility/compatibility-matrix.html);
an advertised provider ROCm version alone is insufficient. This is a preview
runtime contract, not a claim of completed MI300X model qualification.

For script-free setup, use the exact
[direct uv commands](developer-setup.md#instinct-sdk-setup-on-linux): create the
venv, install the reviewed requirements with their adjacent `.uv.toml`, run
`uv pip check`, and invoke that environment's Python for preflight and `main.py`.
No managed-install receipt is required. Runtime detection uses the actual single
dedicated device and installed package metadata; it does not read
`MODIFF_RUNTIME_PROFILE` as a profile-selection override. Torch/HIP and every
reviewed SDK package pin must match, and required/prohibited package policy and
a real `cuda:0` tensor must pass. No model is downloaded by those checks.

The guided installer remains an alternative:

```bash
./install.sh --accelerator amd-instinct --backend-only --system-check --json
./install.sh --accelerator amd-instinct --backend-only --non-interactive
```

The first command is read-only. The second stages a fresh managed environment;
it does not reuse or overwrite the provider's global Python environment. The
profile pins Torch, torchvision, torchaudio, Triton and the gfx942/ROCm Python
SDK packages from AMD's index. Its adjacent `.uv.toml` is part of the runtime
contract: it permits fallback from AMD's public index on a missing-package
HTTP 403 while retaining default first-index selection and TLS verification.
This does not relax Hugging Face access or license checks. It does not invoke the Ryzen driver's installer
or inject the local Ryzen `/opt/rocm` library path. A real `cuda:0` tensor,
`gfx942` architecture, pinned Torch/HIP versions and package checks must pass
before the new environment is promoted. `--accelerator amd` also selects this
profile when `rocminfo` reports gfx942. Other Instinct architectures and mixed
GPU architectures are not automatically admitted.

Keep the application bound to `127.0.0.1` and access it over an SSH tunnel.
Use separate data and Hugging Face caches for cloud runs. Pull model revisions
through the app's Hub flow; never copy local credentials/workflow history in a
source snapshot. Provisioning, downloads and idle time are billable. Back up
outputs before destroying the instance; powering it off does not stop billing.
See [the cloud qualification checklist](amd-cloud-qualification.md).

Native installs verify installed core packages and the pinned reviewed Diffusers
release and runtime APIs without requiring a Git or installer receipt. The committed uv lock records their
resolution. Guided/vendor-wheel profiles retain their manifest and observed
package checks. Repair native core packages with the same `uv sync` extra;
repair the Instinct stack with its explicit reviewed `uv pip install` command
or guided installer. Do not replace
a reviewed ROCm stack using a generic CPU/CUDA sync.

On Windows, macOS and Linux ROCm, the shared pre-Torch process policy uses
PyTorch's default allocator. This includes both reviewed Ryzen and Instinct
profiles; Linux CUDA retains expandable segments. All explicit modern and legacy
operator allocator settings are preserved. HIP virtual-memory allocation can
exhaust file descriptors before physical memory, so MoDiff does not enable
expandable segments on ROCm or raise process limits automatically. Record any
explicit allocator experiment separately from ordinary generation and prior
hardware qualification.

Normal image generation uses eager/native SDPA
without Triton. Optional compilation requires an executed kernel probe;
compiled-FlexAttention workflows check it before loading weights. Windows
compiler setup needs a PyTorch-compatible `triton-windows` distribution and
separate live GPU verification.

On a Windows RTX 4080 with Python 3.12, both pairs below passed MoDiff's GPU
probes in isolated compiler environments. Inductor compiled and executed a small
tensor calculation. Compiled FlexAttention matched the reference attention output.

| Windows base | Torch | Optional compiler tested |
| --- | --- | --- |
| Native uv CUDA | 2.11.0+cu128 | `triton-windows==3.6.0.post26` |
| Guided NVIDIA | 2.8.0+cu128 | `triton-windows==3.4.0.post21` |

Ordinary NVIDIA setup leaves this compiler optional.
These probes measure compiler availability. To see which attention provider
a model used, choose **Verify on next run** in its Attention settings.
See the [upstream Torch compatibility table](https://github.com/triton-lang/triton-windows#3-pytorch).

## Maintaining direct-wheel profiles

`scripts/lock_accelerator_wheels.py` recalculates SHA-256 hashes only for a
profile whose requirements file consists of direct HTTPS wheel URLs. It
rejects index-based, ordinary pinned, placeholder, and unknown profiles before
writing. Run it from the repository root, review every upstream URL first, and
then synchronize the reviewed digests in
`modiff/compatibility/accelerators.v1.json`:

```bash
python scripts/lock_accelerator_wheels.py --profile amd-rocm-linux
```

Changing a wheel URL or digest is a runtime-contract change. Rebuild that
managed profile and rerun the accelerator manifest, installer, preflight, and
physical-device qualification checks before release.

For `/opt/rocm`-based Linux profiles, invoke developer preflight and test commands through
`./scripts/with-runtime-env.sh`. The wrapper reads the installed profile and
applies the same native runtime-library environment used by `run.sh`; this is
required for ROCm wheels whose shared libraries live below `/opt/rocm`.
The app-local Instinct Python SDK uses the direct Python commands above and must
not receive Ryzen library-path injection.
