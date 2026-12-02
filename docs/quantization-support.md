# Quantization Support Matrix

In Studio, Qwen Image Layered's modular Expert 4-bit preset keeps the input,
output, timestep and first image-modulation projections at BF16. The remaining
eligible transformer and text-encoder weights use NF4 with single quantization.
Quantizing the first modulation projection can produce unusable layers. The
portrait qualification checks the foreground cutouts and their reconstruction.
Other Qwen presets retain their existing quantization settings.

The native `uv sync --extra cuda` installation includes Transformers and PEFT,
but does not require quantization packages or a Triton compiler. Quantization
remains an explicit optional choice. Current GGUF, Quanto, and media overlays
install only their additional packages and use the verified base model
libraries. Their Linux x86-64 installation checks execute small CPU operations;
they do not establish model, accelerator, Auto, or performance qualification.
The historical model receipts below describe the runtime that produced them.
The prequantized Qwen BQ4 Auto declaration remains Linux-only; installing this
Windows package does not grant Windows Auto model eligibility. Expert execution
keeps its existing immutable model and graph admission checks.
Windows x86-64 has a reviewed bitsandbytes 0.50.0 auxiliary wheel with explicit
managed installation and activation. Its tiny CUDA checks establish package/API
compatibility, not trained model, offload, memory-fit or Auto qualification. Other
auxiliary targets remain pending; the specialized reviewed NVIDIA installer
profile keeps its existing bitsandbytes contract.

This guide distinguishes code paths, model discovery, app delivery, and
qualification. A quantization method or model is **supported** only when MoDiff
can identify an exact model/revision, obtain the model and required runtime
through an explicit app flow, load it through an exact execution profile, and
reject incompatible hardware before Run. A source adapter, dropdown entry, Hub
catalog record, or upstream documentation link alone is not a support claim.

## User-facing support tiers

| Tier                | Meaning                                                                                                                                                          |
| ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Auto-qualified      | The app can select and download the exact artifact, its runtime is app-delivered, and MoDiff has reviewed runtime evidence.                                      |
| App-admitted        | The app can download the exact artifact and an exact execution profile admits it, but model/platform qualification is incomplete.                                |
| Expert contract     | An exact model/mode profile exposes the method and the selected application profile supplies its dependency. Each model/hardware recipe still needs live proof.  |
| Documented research | The artifact or upstream backend is inventoried, but the app does not yet provide a complete runnable loader/runtime path. It must not be presented as runnable. |

The app downloads Hub model snapshots only after an explicit Install action. A
model selection does not install Python packages. Base accelerator profiles and
reviewed optional runtimes are installed from Setup with consent; package-only
optimization entries remain disabled when their immutable dependency lock is
not available. The Setup > Optimizations panel links to the relevant upstream
documentation, but following a `pip install` example outside MoDiff does not
turn that environment into a supported MoDiff runtime.

## Current end-to-end model paths

| Model/artifact                                                                                      | Quantization            | Tier                                                     | App path and boundary                                                                                                                                                                                                                                            |
| --------------------------------------------------------------------------------------------------- | ----------------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `unsloth/Qwen-Image-2512-unsloth-bnb-4bit`                                                          | pre-quantized BnB 4-bit | Linux NVIDIA CUDA Auto declaration; Windows Auto refused | Studio Auto or Model Manager can request the immutable Hub snapshot. NVIDIA setup supplies `bitsandbytes`; the exact Qwen text-to-image profile admits this fallback. Other platforms remain blocked.                                                            |
| `black-forest-labs/FLUX.1-dev-FP8`                                                                  | native FP8 artifact     | App-admitted on declared CUDA/ROCm paths                 | The exact FLUX Dev profiles admit the official immutable alternate and Auto can request it as the lower-memory artifact. Each platform/model recipe still requires a current live resource receipt.                                                              |
| `black-forest-labs/FLUX.1-Kontext-dev-NVFP4`                                                        | native NVFP4 artifact   | App-admitted on NVIDIA Blackwell Linux                   | The exact Kontext edit/inpaint profiles admit the official immutable alternate. Preflight requires CUDA compute capability 10.0 or newer. It is not a generic FP4 fallback.                                                                                      |
| official Qwen Image and Qwen Image Edit-family repositories                                         | on-load BnB 4-bit       | Expert contract on NVIDIA CUDA                           | Exact Qwen profiles expose only `bnb_4bit`, with reviewed component selection and offload policy. It is not Auto-defaulted where prior kernel failures are known.                                                                                                |
| official FLUX Schnell, Dev, Krea, Depth, Canny, Redux, Kontext, Fill, and FLUX.2 Klein repositories | on-load BnB 4/8-bit     | Expert contract on NVIDIA CUDA                           | The NVIDIA application profile installs `bitsandbytes==0.50.0`. Exact model/mode profiles bound the choices; support is not inferred for arbitrary Diffusers pipelines.                                                                                          |
| `city96/FLUX.1-schnell-gguf` / `flux1-schnell-Q4_0.gguf`                                            | GGUF Q4_0               | Expert exact-file contract; Linux ROCm canary passed     | Model Manager downloads the pinned 6,770,707,360-byte file; Setup installs the reviewed GGUF optional runtime; the component node verifies SHA-256, loads `FluxTransformer2DModel.from_single_file`, and assembles only the pinned FLUX.1-schnell bfloat16 base. |
| `HuggingFaceTB/SmolLM2-135M-Instruct`                                                               | on-load BnB NF4         | Expert contract on NVIDIA CUDA                           | The exact text profile exposes `bnb_4bit`; the loader requires the pinned commit, bfloat16 compute, CUDA, NF4, double quantization, and the NVIDIA base profile's `bitsandbytes==0.50.0`.                                                                        |

No other quantized model currently meets the complete end-to-end support
definition. In particular, the official FLUX.2 Klein FP8 catalog entry is not
yet connected to an exact compatible-repository profile, and the community
Qwen Image Edit 4-bit artifact is not Auto-qualified.

For a private qualification run with built-in media evidence enabled, the
modular loader records observed bitsandbytes layers in its output ancestry
under `inferencePlacement.quantizedComponents`. Each component reports the
native quantizer class, counts of 4-bit layers, packed NF4 weights and nested
quantization states, compute dtypes, packed-weight devices and attached
model-offload targets from Accelerate or the Diffusers modular component manager.
Inspect the component counts alongside the
completed inference and its process memory measurement. A selected option in
the graph alone establishes only what the user requested.

On Windows NVIDIA CUDA, loading a freshly packed NF4 component for Model CPU
offload can temporarily reserve both its GPU allocation and its RAM copy.
MoDiff moves exclusively owned, already packed linear layers through the native
bitsandbytes CPU transfer and releases unused CUDA allocator segments between
batches. Diffusers then registers the complete component and installs its usual
execution hook. When the default Diffusers strategy chooses one of these
components to leave the GPU before another forward, MoDiff stages that outgoing
transfer the same way. At the end of sampling MoDiff uses the same native CPU
hook to release the graph's admitted NF4 denoiser. This leaves room for decoder
activations even when the VAE is already on the GPU following image encoding.
The attached hook brings the denoiser back for its next forward pass.
Sampling can leave an empty Diffusers hook registry on the model. MoDiff
checks for registered hooks before moving packed weights.
Shared weights and buffers, custom hooks,
external components and custom placement strategies retain their ordinary roles.

The only quantized Transformers-only path is the exact SmolLM2 BnB contract
above. Image/video-to-text, speech, and any-to-any loaders do not accept
quantization controls. `bnb_8bit`, GPTQ, AWQ, GGUF, and arbitrary
`quantization_config` input remain unavailable for Transformers nodes.

## Runtime quantization backends

| Backend/mode                     | Implemented loader API                                                 | App-delivered dependency                                                                     | Studio admission                                | Current disposition                                                                                                                                 |
| -------------------------------- | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bnb_4bit`                       | Yes, including separate Diffusers and Transformers component configs   | Yes in the NVIDIA CUDA application profile                                                   | Exact Qwen and FLUX profiles                    | Supported only at the tiers listed above.                                                                                                           |
| `bnb_8bit`                       | Yes                                                                    | Yes in the NVIDIA CUDA application profile                                                   | Exact FLUX profiles                             | Expert contract; no blanket model/platform claim.                                                                                                   |
| `quanto_float8`                  | Yes                                                                    | Auxiliary Quanto/Ninja overlay using native base libraries on Linux x86-64                   | Exact FLUX profiles when that overlay is active | Expert contract; current CPU installation check passed. Prior ROCm receipts are historical; each full model recipe still needs matching live proof. |
| `quanto_int8`                    | Backend generic loader only                                            | No                                                                                           | Not admitted by Studio profiles                 | Documented research.                                                                                                                                |
| `torchao_float8`                 | Yes                                                                    | No; the legacy `torchao` package entry has no reviewed immutable install lock                | Hidden as unavailable at runtime                | Not end-to-end supported.                                                                                                                           |
| `torchao_int8_weight_only`       | Backend generic loader only                                            | No                                                                                           | Not admitted by Studio profiles                 | Documented research.                                                                                                                                |
| `torchao_mxfp8`, `torchao_nvfp4` | Artifact-creation helper only                                          | No supported app environment                                                                 | Not admitted                                    | Research/qualification tooling, not a user runtime feature.                                                                                         |
| GGUF                             | Exact FLUX.1-schnell Q4_0 component loading and base-pipeline assembly | Exact app-delivered `huggingface-transformers-main-96fe6dce-peft-0.20.0-gguf-0.19.0` overlay | Exact component-node contract                   | Expert exact-file path with a Linux ROCm load/run receipt; other GGUF catalog entries remain research only.                                         |

The pinned Diffusers group-offloading implementation refuses TorchAO tensor
subclasses when an SSD offload path is selected. A CPU check using the official
TorchAO 0.17.0 wheel produced a real FP8 weight, then reproduced that refusal
before the first disk write. A larger GPU or a successful TorchAO import cannot
qualify this resource combination. Evaluate group offload to RAM as a separate
configuration. [Upstream implementation and rationale](https://github.com/huggingface/diffusers/pull/13276).

Quanto 0.2.7 can save frozen FP8 weights through the model's `state_dict`
alongside its quantization map. The documented `requantize` operation restored
both test layers and reproduced their output exactly. Diffusers' SSD group
hooks instead serialize each live parameter directly. The frozen Quanto tensor
has packed data and a separate scale, and the pinned hook fails when it asks
for a single storage pointer. In the same check, ordinary BF16 weights passed
two forwards after offloading to disk. The CPU and Radeon 8060S ROCm checks
both reproduced this failure. The ROCm check also ran the FP8 matrix product
and restored two frozen layers with identical FP8 bytes, BF16 scales and
output through Quanto's checkpoint interface. For FLUX Dev and FLUX Fill, use the
dense weights for SSD group offload, or use resident FP8 on a GPU with
sufficient memory for conversion. The two FP8-plus-SSD qualifications remain
open. [Quanto checkpoint serialization](https://github.com/huggingface/optimum-quanto#low-level-api)
and [Diffusers disk offload](https://huggingface.co/docs/diffusers/optimization/memory#offloading-to-disk).

Diffusers' pipeline quantization needs component-aware configuration. A
Transformers text encoder requires `transformers.BitsAndBytesConfig`, while a
Diffusers transformer requires `diffusers.BitsAndBytesConfig`. GGUF is also not
a pipeline repository substitution: upstream loads a quantized component from
a single file and assembles it with the remaining pipeline components. Treating
either case as a generic repository swap is unsafe.

### Explicit public FLUX 3 parent text-encoder NF4

The two immutable public FLUX 3 official-provider profiles have a separate
source-bounded Windows NVIDIA Auto declaration for an explicitly authored NVFP4
transformer plus parent text-encoder NF4 graph. It is not an Auto-qualified model
receipt. Fresh workflows and canonical templates retain their authored FP8r
format and unquantized parent text encoder; no new mode is silently selected.
The prompt-enhancer NF4 provider is a different model owner and does not satisfy
this parent component contract.

Use the existing **Quantization Config** node with the exact parent Hub model,
`subfolder=text_encoder`, `component=text_encoder`, `quant_type=bnb_4bit`,
`bnb_4bit_quant_type=nf4`, `bnb_4bit_compute_dtype=bfloat16`, double quantization
enabled and `skip_module_names=model.visual,lm_head`. Keep the legacy indexed
skip list empty, connect `quantization_config` to the parent loader's
`quant_config` input, and explicitly select the parent's `nvfp4` weight format.
Only the reviewed language Linear layers are quantized; the vision encoder and
output head stay dense. This per-component Transformers configuration is merged
with the official BFL transformer configuration rather than quantizing the
transformer a second time.

The bounded Auto recipe requires the reviewed activated provider and
bitsandbytes runtime, primary `cuda:0`, BF16 compute, model CPU offload, 512×512
output, batch one and no LoRAs or external components. Text-encoder NF4 cold
loading uses an explicit CUDA component placement while BFL cold loading remains
on CPU. Exact tensor/configuration census, conversion/staging reserves and actual
free RAM/VRAM checks remain mandatory. Existing one/two-reference edit limits,
prompts, layout, reference order, steps and seed are preserved. Arbitrary configs,
other component maps or private/legacy profiles receive no new admission.

The generic node remains explicit authoring; **Load Model Layers** is not needed
for this fixed recipe. The Studio Expert Quantization selector does not select
this ordinary graph Auto variant. See [Workflow Auto memory contracts](workflow-auto-memory.md)
for its dispatch/currentness and resource boundaries. Native cold Auto output
and visual acceptance remain separate from source and unit/transport checks.

### Installing and running the reviewed GGUF path

1. In **Setup > Optional runtimes**, install and activate **GGUF 0.19.0**.
   Transformers and PEFT remain in the base installation. The app verifies the immutable profile digest and
   wheel SHA-256, then restarts; do not install `gguf` into the base environment
   with an external `pip` command.
2. In **Model Manager**, request repository
   `city96/FLUX.1-schnell-gguf` at commit
   `f495746ed9c5efcf4661f53ef05401dceadc17d2`, selecting only
   `flux1-schnell-Q4_0.gguf`. The app reserves 6,770,707,360 bytes plus its SSD
   safety floor before downloading and verifies the cataloged file digest.
3. Add **Load Pre-quantized Diffusers Component**, keep its reviewed defaults,
   and connect `component` to the FLUX.1-schnell pipeline loader's
   `prequantized_transformer` input. Keep the base revision
   `741f7c3ce8b383c54771c7003378a50191e9efe9`, bfloat16 compute,
   `quantization_mode=none`, and no second quantizer.

The historical Linux ROCm canary loaded the component, assembled the base, completed
four denoising steps at 512×512, and persisted a reviewed image. This evidence
does not qualify arbitrary GGUF files, other component classes, or other
hardware targets or the updated native base without another model check.

## Quantized artifact inventory

`data/model-artifact-catalog.json` currently contains 22 quantized artifact
records: two Diffusers-BnB, four FP8, fifteen GGUF, and one NVFP4. The catalog is
an immutable discovery and review ledger, not an execution allowlist.

| Model type                         | Artifact                                     | Format              | Review status                                           |
| ---------------------------------- | -------------------------------------------- | ------------------- | ------------------------------------------------------- |
| `ZImageModularPipeline`            | `T5B/Z-Image-Turbo-FP8`                      | FP8                 | Community research                                      |
| `QwenImageModularPipeline`         | `unsloth/Qwen-Image-2512-unsloth-bnb-4bit`   | Diffusers-BnB 4-bit | MoDiff-qualified path                                   |
| `QwenImageEditModularPipeline`     | `ovedrive/qwen-image-edit-4bit`              | Diffusers-BnB 4-bit | Community option; not Auto-qualified                    |
| `QwenImageEditPlusModularPipeline` | `unsloth/Qwen-Image-Edit-2511-GGUF`          | GGUF 4-bit          | Popular unverified research                             |
| `QwenImageEditPlusModularPipeline` | `1038lab/Qwen-Image-Edit-2511-FP8`           | FP8                 | Popular unverified research                             |
| `QwenImageLayeredModularPipeline`  | `unsloth/Qwen-Image-Layered-GGUF`            | GGUF 4-bit          | Popular unverified research                             |
| `WanVACEPipeline`                  | `samuelchristlie/Wan2.1-VACE-1.3B-GGUF`      | GGUF 4-bit          | Community research                                      |
| `WanVideoPipeline`                 | `samuelchristlie/Wan2.1-T2V-1.3B-GGUF`       | GGUF 4-bit          | Popular unverified research                             |
| `WanImageToVideoPipeline`          | `QuantStack/Wan2.2-I2V-A14B-GGUF`            | GGUF 4-bit          | Popular unverified research                             |
| `WanTI2VPipeline`                  | `QuantStack/Wan2.2-TI2V-5B-GGUF`             | GGUF 4-bit          | Popular unverified research                             |
| `LTXVideoPipeline`                 | `QuantStack/LTXV-13B-0.9.8-distilled-GGUF`   | GGUF 4-bit          | Community research                                      |
| `AceStepAudioPipeline`             | `Serveurperso/ACE-Step-1.5-GGUF`             | GGUF 5-bit          | Popular unverified research                             |
| `FluxSchnellPipeline`              | `city96/FLUX.1-schnell-gguf`                 | GGUF 4-bit          | Exact Q4_0 component contract; Linux ROCm canary passed |
| `FluxDevPipeline`                  | `black-forest-labs/FLUX.1-dev-FP8`           | FP8                 | Official app-admitted alternate                         |
| `FluxKreaPipeline`                 | `QuantStack/FLUX.1-Krea-dev-GGUF`            | GGUF 4-bit          | Popular unverified research                             |
| `FluxKontextPipeline`              | `black-forest-labs/FLUX.1-Kontext-dev-NVFP4` | NVFP4 4-bit         | Official app-admitted Blackwell alternate               |
| `FluxFillPipeline`                 | `YarvixPA/FLUX.1-Fill-dev-GGUF`              | GGUF 4-bit          | Popular unverified research                             |
| `FluxDepthPipeline`                | `SporkySporkness/FLUX.1-Depth-dev-GGUF`      | GGUF 4-bit          | Community research                                      |
| `FluxCannyPipeline`                | `SporkySporkness/FLUX.1-Canny-dev-GGUF`      | GGUF 4-bit          | Community research                                      |
| `FluxReduxPipeline`                | `second-state/FLUX.1-Redux-dev-GGUF`         | GGUF 4-bit          | Community research                                      |
| `Flux2KleinPipeline`               | `black-forest-labs/FLUX.2-klein-4b-fp8`      | FP8                 | Official catalog entry; exact loader admission pending  |
| `Flux2KleinPipeline`               | `unsloth/FLUX.2-klein-4B-GGUF`               | GGUF 4-bit          | Popular unverified research                             |

## Upstream coverage and function documentation

MoDiff does not claim support for every model on the Hugging Face Hub. The Hub
is open-ended and many repositories require custom code. The bounded product
scope is:

- every top-level `*Pipeline` export in the exact pinned Diffusers source is
  classified in `data/upstream-coverage.v1.json`;
- each finite Transformers product semantic is classified there separately;
- every executable model/mode pair is bound to an exact execution specification
  and generic node/action contract; and
- the live `/nodes`, `/studio/model-capabilities`, and
  `/studio/execution-specifications` responses document the callable fields,
  types, modes, loaders, artifacts, and runtime requirements used by the app.

Internal helper functions, aliases, training APIs, and arbitrary Hub custom
code are not separate product features. They should be linked to upstream API
documentation when used, but they must not be counted as supported merely
because they are importable. The coverage ledger's `executable` status proves
source/graph admission only; live output, quality, license, hardware, Auto,
Gallery, and release qualification remain separate evidence.

Public Experimental examples with an exact declared native profile and its
immutable catalog artifact retain `contract-only` coverage when their canonical
reference is experimental. Publishing their previews does not promote that
reference to supported execution or change runtime and hardware qualification.
These previews also leave the pending canonical candidates and their hidden
authoring specifications in place. Candidate completion requires an executable
public-template reference, separately from experimental Gallery publication.

## Closure work

Remaining expansion work:

1. Deliver an immutable TorchAO runtime before making TorchAO selectable.
2. Add model-level live load/run/resource evidence before promoting the exact
   Quanto or Transformers BnB contracts beyond Expert, and qualify the reviewed
   GGUF recipe on additional hardware before widening its Linux ROCm scope.
3. Connect only reviewed pre-quantized repositories to exact compatible model
   profiles; catalog popularity must never create execution compatibility.
4. Record live load/run/resource receipts per model, mode, backend, and
   quantization recipe before promoting an Expert contract to Auto-qualified.
5. Keep the upstream coverage ledger and public API schemas synchronized with
   the exact pinned Diffusers and Transformers revisions.

Official upstream references:

- [Diffusers quantization overview](https://huggingface.co/docs/diffusers/main/en/quantization/overview)
- [Diffusers bitsandbytes](https://huggingface.co/docs/diffusers/main/en/quantization/bitsandbytes)
- [Diffusers GGUF](https://huggingface.co/docs/diffusers/main/en/quantization/gguf)
- [Diffusers TorchAO](https://huggingface.co/docs/diffusers/main/en/quantization/torchao)
- [Diffusers Quanto](https://huggingface.co/docs/diffusers/main/en/quantization/quanto)
- [Transformers quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)
