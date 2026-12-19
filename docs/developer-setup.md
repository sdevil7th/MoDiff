# Developer setup with uv and npm

Install Git and [uv](https://docs.astral.sh/uv/getting-started/installation/).
MoDiff does not require an exact uv version. uv provisions Python 3.12 from the
project configuration. Client development uses Node 24.12.x and npm 11.6.2.

Both setup paths are supported. Developers can use the direct uv/npm commands
below; users who want staged setup, validation and recovery can use the
[guided installation scripts](accelerator-installation.md). The installed app
serves its bundled client and does not require a separate Vite development server.

## Native setup and launch

Use the current `fix-ui-ux-issues` branch in both repositories for the interim
Windows candidate. Update both checkouts if you already have them. For a fresh
checkout:

```text
git clone --branch fix-ui-ux-issues https://github.com/sdevil7th/MoDiff.git MoDiff
git clone --branch fix-ui-ux-issues https://github.com/sdevil7th/MoDiff-client.git MoDiff-client
cd MoDiff
```

These updates have not yet been released on `main`. Record `git rev-parse HEAD`
in both checkouts when reporting a setup or runtime issue.

From the backend checkout, these commands work in Linux shells and Windows
PowerShell without invoking repository installer scripts:

```text
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m modiff.preflight --json --check-port 8088 --fail-on-error
uv run --locked --extra cpu python main.py
```

For NVIDIA, use `--extra cuda` in every command. For Intel, use `--extra xpu`.
On Apple Silicon, omit the extra. `uv sync --locked` and `uv run --locked python main.py` use the
PyPI wheel with MPS support. CPU is useful for API/UI development; it does not
make large models practical on machines with insufficient memory.

Diffusers is an ordinary published dependency pinned to the reviewed stable
release `diffusers==0.43.0`. The committed `uv.lock` records its artifact hashes. Native
setup consumes that lock, and the specialized installer installs its
hash-verified official Diffusers wheel. Changing a runtime version also changes
optional-overlay bindings and requires explicit validation before activation.
Upstream catalog revisions remain separate, immutable source-review evidence.
Transformers and PEFT are mandatory base libraries, so ordinary text-to-image
and LoRA workflows need no optional install or Activate step. Base setup also
installs the pinned PyAV wheel for LTX image conditioning. Preflight checks
that PyAV can load the H.264 encoder and decoder. Ordinary setup also supplies OpenCV for source motion tracking. The guided installer executes optical flow before promoting its staged environment. Accelerator extras route Torch and
its companion wheels to their matching official index. Basic CUDA setup does
not require xFormers, bitsandbytes, or a Triton compiler on Windows.

To compare accelerator behavior between native uv and guided setup, run
`python -m modiff.preflight --attention-device cuda:0 --json` with the chosen
environment's interpreter. The report names the installed Torch build, the
tested providers and their masked and unmasked results. The running app offers
the same check in Model Setup. Changing npm dependencies changes the client;
the selected Python worker supplies the attention implementations.
See [attention verification](optional-runtime-optimizations.md#check-which-attention-provider-ran).

Setup downloads Python packages, not model weights. Open <http://127.0.0.1:8088>
for the bundled app. Model downloads and gated-model access still use the normal
model-manager flow. Ctrl+C stops the supervised backend. On Windows and Linux, press it
once to let the worker finish cleanup. A second Ctrl+C forces the worker to
exit if cleanup is stuck.

On Linux the worker sets `IMAGEIO_FFMPEG_NO_PREVENT_SIGINT=1` unless the
launcher already supplied a value. ImageIO then starts FFmpeg without a
Python callback between fork and exec. That callback can hang a video load
after the accelerator runtime has started threads. FFmpeg shares the
worker's process group and can receive Ctrl+C during a decode or export.

Keep the same accelerator extra on sync and run: running without it can reconcile
away packages belonging to the selected extra. `uv sync` reconciles an existing
`.venv`; test a different accelerator in a separate checkout rather than replacing
a working GPU stack. AMD vendor-wheel environments retain the specialized
[accelerator installation](accelerator-installation.md) path. Do not run a generic
CPU/CUDA sync over a reviewed ROCm environment.

## Explicit uv pip alternative

For an environment managed with direct pip commands, choose the Torch backend
explicitly as well as the project extra:

```text
uv venv --python 3.12
uv pip install --python .venv/bin/python --torch-backend=cpu -e ".[cpu]"
uv pip check --python .venv/bin/python
```

On Windows, replace `.venv/bin/python` with `.venv/Scripts/python.exe`. For NVIDIA,
use `--torch-backend=cu128 -e ".[cuda]"`. Run that environment's Python directly:
`python main.py` after activation, or its full executable path. Do not mix pip
changes with `uv run` auto-sync unless those changes are declared in the project.

## Instinct SDK setup on Linux

For the reviewed MI300X/`gfx942` preview, use a fresh Python 3.12 environment and
the adjacent AMD index configuration. From the backend checkout:

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python \
  --config-file requirements/profiles/amd-instinct-rocm-linux.uv.toml \
  -r requirements/profiles/amd-instinct-rocm-linux.txt
uv pip check --python .venv/bin/python
.venv/bin/python -m modiff.preflight --json --check-port 8088 --fail-on-error
.venv/bin/python main.py
```

Launch the installed Python directly; a generic `uv sync` or auto-syncing
`uv run` can replace the vendor wheels. This SDK provides its own ROCm userspace:
do not inject a Ryzen `/opt/rocm` path or change provider drivers speculatively.
Clear inherited Python/library-path overrides that point at a different runtime.

An unmanaged installation needs no installer receipt or environment profile
selector. Runtime detection recognizes one visible dedicated `gfx942` device and
checks the reviewed Torch/HIP versions, SDK package pins and package policy,
mandatory base dependencies and a real device tensor. Explicit requested or saved
SDK selections remain authoritative. Mixed or unknown architectures are not
automatically selected as Instinct. Runtime readiness does not qualify model
outputs, memory fit, provider drivers or other GPUs. See
[accelerator installation](accelerator-installation.md#instinct-mi300x-cloud-preview)
and [cloud validation](amd-cloud-qualification.md) for host and evidence checks.

## Client development

From the sibling `MoDiff-client` checkout:

```text
npm ci --include=dev
npm run dev
```

With a local sibling backend already installed, npm checks source tracking and
fills in a missing OpenCV wheel from the same uv lock. It also migrates the
former Gallery headless wheel after caching both wheels for rollback. It preserves
the installed accelerator and a compatible NumPy. Environments with extensions
that require the headless wheel or the additional contrib APIs need a separate
MoDiff environment. For a remote backend, set
`MODIFF_CLIENT_ONLY=1` to install just the frontend. The guided installer sets
this automatically while building the client against its staged backend.

Keep the backend running and open the URL printed by Vite. `npm ci` consumes the
committed npm lock. `--include=dev` ensures Vite and TypeScript are available
when the shell sets `NODE_ENV=production`. `npm run check` runs the quality gate and builds `dist/`;
`npm run check:ui` runs browser regressions. Backend launch does not rebuild the
client. Before either validation gate, run `npx playwright install chromium`:
request/proxy unit tests also launch a browser. A fresh Linux host may additionally
need `npx playwright install-deps chromium`. See [CONTRIBUTING](../CONTRIBUTING.md) for backend test dependencies and
mirroring a validated production bundle while preserving `web/user/`.

## Workflow setup checklist

In the app, open Setup → Workflow setup checklist. Select the whole workflow,
Run Block, or Run through a node to inspect the same enabled dependency scope
used by Run. The checklist groups the base environment, selected model artifacts,
extra feature packages and system prerequisites. Inspection never installs
packages, downloads weights, executes connected suppliers or submits a run.
Computed selections remain unresolved until their ordinary execution boundary.

Transformers and PEFT belong to initial setup. Repair a damaged base using the
same accelerator installation procedure; do not install a historical core-only
overlay or run generic CPU sync over specialized ROCm wheels. Model weights and
gated-repository access are separate from Python setup. Existing complete model
selections are recognized; incomplete snapshots retain their repair action.
An unknown download size is displayed as unknown.

Additional managed runtimes use explicit Install/Repair, then explicit Activate
when offered. Installation finishes in a staged environment; activation restarts
the worker, and readiness requires verification of its exact active profile.
Setup follows the same durable job after reload or connection loss. Retry status
reads that job; it does not start another install. Only one optional environment
is active at a time. Several separate installs do not establish a compatible
combined environment: use a backend-declared combined profile when available.
Unavailable targets retain their support explanation rather than an Install
button. Driver/admin/reboot steps remain explicit system actions.

## Upgrades and repair

Standalone uv installations support `uv self update`; package-manager installs
must use their package manager. See [Astral's upgrade instructions](https://docs.astral.sh/uv/getting-started/installation/#upgrading-uv).
MoDiff accepts the operator's uv; there is no application-specific version pin.

For native accelerator profiles, after pulling application changes run `uv sync --locked`
with the same accelerator extra, then preflight and restart the backend.
Keep specialized Ryzen ROCm environments on their reviewed direct-wheel profile;
a generic sync can replace their Torch stack. Review dependency changes against
that profile before updating its environment. On Ryzen Linux, set `ROCM_PATH`
to the SDK prefix that matches the installed PyTorch wheel if multiple ROCm
versions are present. `HIP_PATH` selects the prefix when `ROCM_PATH` is absent.
Installation validation and the launcher add that prefix's `lib` directory.
The shell launcher, developer commands, supervisor and direct `python main.py --worker`
use the profile recorded in the active managed environment's `modiff-profile.json`.
This also works when an environment is reused from a second checkout. If a
reused Ryzen environment lacks that file, set `MODIFF_RUNTIME_PROFILE=amd-rocm-linux`
explicitly. Direct workers replace their process once before loading Torch
if the native loader needs a different library path. On the Ryzen Linux
profile they enable PyTorch's experimental AOTriton dispatch when the SDK
directory exists. Set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0` to opt out.
The setting permits a supported attention kernel. MoDiff's per-run attention
observation identifies the provider that actually ran for a given input.
Without either setting, they use the active system SDK at `/opt/rocm` or
`/opt/rocm/core`. Check inherited `LD_LIBRARY_PATH` for paths from older SDKs.
For the Instinct SDK, rerun its
explicit `uv pip install` and `uv pip check` commands above instead.
An intentional package upgrade uses
`uv lock --upgrade-package transformers --upgrade-package peft`, then sync and
validate. `uv lock --upgrade` upgrades all compatible dependencies and needs the
full contributor gate. Upgrading Diffusers requires an intentional edit to its
reviewed release pin, lock update, and compatibility checks. Historical catalog regeneration separately binds
its reviewed source revision; it must not pretend that revision is the installed
release. Source-audit tests acquire that exact source fixture independently of
setup, preflight, and runtime smoke. Compiled accelerator wheels also need
matching ABI versions.

A missing base library is repaired through the same native sync or reviewed
specialized profile, without optional activation. Additional optional packages retain explicit install and
activation, with progress through verification and worker replacement. Failed
or stale overlays must be repaired through their own runtime action; deleting
models, workflows, or output history is unnecessary.

Missing, unreadable or invalid package-version metadata leaves the base unverified
and names the affected package. Use the existing repair command for that
accelerator/profile, then verify the restarted worker. Inspecting the problem
does not install packages or alter the environment. Keep a specialized ROCm
installation on its reviewed repair path rather than running a generic CPU sync.

## Allocator and optional compilation

MoDiff uses PyTorch's default allocator on Windows, macOS and Linux ROCm. Linux
CUDA retains `expandable_segments:True`. The shared launch policy detects ROCm
from installed Torch package metadata before importing Torch; it applies to both
Ryzen and Instinct profiles. Explicit `PYTORCH_ALLOC_CONF`,
`PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_HIP_ALLOC_CONF` settings are preserved,
including an empty setting. Remove unsupported options if your build warns.

ROCm expandable segments can retain file descriptors for HIP virtual-memory
allocations and report an allocation failure while physical device memory is
still available. MoDiff does not enable them by default or change process limits.
If explicitly testing another allocator, use a fresh process and record the
allocator settings, file-descriptor limit/count and actual memory observations.
Prior hardware results remain tied to their recorded allocator policy.

Before importing Torch, Windows app launch also defaults `MIMALLOC_PURGE_DELAY`
to `0`. This asks Torch's bundled CPU allocator to return unused pages promptly:
its delayed purge can retain freed tensor memory while idle and leave too little
host RAM for a subsequent Auto plan. Immediate purging can cost allocation
performance. An explicit `MIMALLOC_PURGE_DELAY` value is preserved, including an
empty setting; changing it requires a fresh app process. This does not change
CUDA allocation policy, model offload settings or the host memory admission floor.
See the [allocator's documented environment options](https://github.com/microsoft/mimalloc/blob/048d969a1c5ee2fb89c226298f41ea38445546ef/readme.md#environment-options).

Windows startup also defaults `HF_ENABLE_PARALLEL_LOADING=0` for Diffusers and
`HF_DEACTIVATE_ASYNC_LOAD=1` for Transformers before model-library imports.
These supported library switches disable the libraries’ parallel and
asynchronous weight-loading paths. A bounded Windows reproduction retained CPU
allocations after loader threads exited and another thread freed the tensors,
even with immediate mimalloc purging. Serial loading can take longer, but
avoids that reproduced thread-order allocation pattern. Other platforms retain
MoDiff's parallel Diffusers default and do not change Transformers' async setting.

Each flag preserves an explicit operator value independently, including an empty
value. For example, to opt into both parallel loaders in PowerShell before launch:

```powershell
$env:HF_ENABLE_PARALLEL_LOADING = 'YES'
$env:HF_DEACTIVATE_ASYNC_LOAD = '0'
uv run --locked --extra cuda python main.py
```

Changing these flags requires a fresh backend process: Diffusers captures its
parallel flag during import. MoDiff does not override `HF_PARALLEL_LOADING_WORKERS`
or change model revisions, precision, graph controls, offload placement or memory
admission floors. Allocator tests and a successful original-model control do not
qualify all models or establish repeatability; retain separate actual model,
cleanup and repeat-run evidence for the chosen environment.

Standard eager image recipes use native SDPA without Triton. Optional
compilation requires an executed kernel probe. Some advanced model recipes
require compiled FlexAttention; those retain their compiler prerequisite check
before resolving or loading model weights. Windows compilation uses a compatible
[triton-windows toolchain](https://github.com/triton-lang/triton-windows), whose
PyTorch compatibility must be checked separately; package import alone does not
prove that kernels work. A failed probe leaves ordinary eager workflows usable.

## Verification scope

CPU CI runs native setup, preflight, tests, and the model-free service smoke on
Linux, Windows, and macOS. An unexecuted CI definition is not proof of a Windows
GPU run. Real model qualification must record the OS, accelerator, driver,
packages, model, and repeated successful outputs. See
[service prototyping](service-prototyping.md) for the model-free example.

The historical Windows application source pair before final packaging is backend
`1239d1cecd12a7318eb263ca17c34d4fc0445d14` and client
`c561a01395044fd71c1918e95fb9e9709d8e7601`. That 1 November 2026 review predates
the current setup commands.
