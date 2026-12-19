# Auxiliary runtime installation checks

The auxiliary-only profile definitions were checked on Linux x86-64 with
CPython 3.12 on 2026-10-06. These checks support installation and activation
actions on that target. They do not qualify an Auto route, image generation,
accelerator execution, model performance, Windows, or macOS.

The native application environment contained Torch `2.14.1+cpu`, Transformers
`5.18.0`, PEFT `0.21.2`, and Diffusers `0.41.0.dev0` from project-pinned commit
`fbf49e7f35857f76bc57b177e26f12b03687c668`. No mandatory model library was staged
in an auxiliary overlay.

For each enabled profile, the existing production installer ran in a temporary
operator data directory and managed root, with the current profile's exact spec
digest. It acquired the existing reviewed wheel locks, verified artifact hashes,
installed without dependencies, completed fresh-process validation against the
native base, and promoted the sealed overlay. After recording activation, a
fresh isolated (`python -I`) child invoked the ordinary startup overlay loader.
Torch, Transformers, and PEFT import origins were checked to remain in the native
application environment. The child performed the package checks below. The
selection was then rolled back and temporary operator data removed. No running
backend was restarted, model weights downloaded, or user data modified.

| Profile | Exact staged packages | Fresh CPU check | Result |
| --- | --- | --- | --- |
| GGUF | `gguf==0.19.0` | `GGUFReader` import and Diffusers `GGUFQuantizationConfig(compute_dtype=torch.float32)` construction | Passed |
| Quanto | `optimum-quanto==0.2.7`, `ninja==1.13.0` | Quantize a `Sequential(Linear(4, 4))` child to `qint8`, freeze it, and execute a finite `[1, 4]` output through the resulting `QLinear` | Passed |
| Gallery media | `opencv-python-headless==5.0.0.93`, `av==18.1.0` | OpenCV Canny on an 8×8 array; PyAV in-memory Matroska/FFV1 encode/decode of one grayscale frame with exact pixel round trip | Passed |
| bitsandbytes | `bitsandbytes==0.50.0` | Current native-base CUDA binary execution was unavailable | Actions remain closed |

The checked identities are:

| Historical workflow profile ID | Historical spec digest checked 2026-10-06 |
| --- | --- |
| `huggingface-transformers-main-96fe6dce-peft-0.20.0-quanto-0.2.7` | `sha256:b5cf3eaff6041fd898066eeebbc5606d21b6b60426f0d26c2237ef45e394c9cd` |
| `huggingface-transformers-main-96fe6dce-peft-0.20.0-gguf-0.19.0` | `sha256:a92395e7b3a652a2badbeb346d336de96819dc83e5698801825feef4aecf52ec` |
| `gallery-media-opencv-5.0.0.93-pyav-18.1.0` | `sha256:960fdf8febf502c1bafe8ac0ba0e0f06c8fba56622c5c3af41cd31e42fbcc4e7` |
| `huggingface-transformers-main-96fe6dce-peft-0.20.0-bitsandbytes-0.50.0` | `sha256:f70be9681e65f59bd428851ed296944d6ff9a8a099eab4f41ec3e105514da393` |

The IDs retain saved workflow references. Their old composite spec digests and
installation receipts do not authorize the new definitions. Exact artifact
seals, native base version/origin bindings, explicit installation, and startup
validation remain required. Other targets stay closed pending their own checks.
Future changes to these specs need fresh installation evidence; this snapshot
does not transfer qualification to a new library version or environment.

The focused metadata regression is
`python -m pytest -q tests/test_auxiliary_runtime_profiles.py` (14 passed). It
checks staged wheel scope, unchanged reviewed auxiliary artifact identities,
required project dependency floors, changed composite spec digests, and the
target action boundaries. The CPU computations above were separate production
installer checks, not mocked unit tests.

## Current video-conditioning runtime

The Gallery media profile installs OpenCV and uses PyAV 18.1.1 from the
ordinary MoDiff installation. PyAV withdrew 18.1.0 after finding that
decoding audio with custom channel layouts could corrupt memory.
Saved workflows keep the historical profile ID. The updated base requirement
changes the specification digest to
`sha256:ecc782d306a74a88464f30c3605a799d5572ec93b6fc2e464a76207c5c0ca495`.
Use normal setup or repair for the selected accelerator when updating an older
base, then revalidate its overlay. [PyAV release notes](https://github.com/PyAV-Org/PyAV/releases/tag/v18.1.1)

On Windows and Linux x86-64 with CPython 3.12, the earlier check for digest
`sha256:7c53a136178d7c037a9997f088887edd1b278046c79ea121b917b7ed1f916589` verified
the pinned OpenCV wheel, activated it in a fresh process, and rolled back to
the original base. Both hosts produced a non-empty Canny map and used the
base PyAV to decode a PNG with exact pixel equality. This qualifies optional
package installation on those two hosts. Each generative video recipe still
needs its own completed run and output review.

On 2026-12-01 the updated specification passed the managed OpenCV install,
activation, fresh-process Canny and pixel-exact PNG decode checks, and rollback
on Windows x86-64 and Linux x86-64. Separate checks decoded stereo audio back
to the original PCM samples with the patched PyAV base on both hosts.

The historical installation check above used a managed headless overlay. Current backend installation supplies OpenCV directly.
Opening a workflow or checking Auto readiness does not install it.

## Windows bitsandbytes package checks, 2026-10-14

The current Windows-enabled auxiliary spec digest is
`sha256:3905f3876edeb3a6cb79af897a3d04d8836d3a63573fec12ce3fccf4ddb67053`.
The October 6 table above records its historical checked definitions.

A separate Windows x86-64 run used CPython 3.12.11, Torch 2.11.0+cu128,
Transformers 5.18.0, PEFT 0.21.2 and Diffusers 0.41.0. Only the exact
`bitsandbytes-0.50.0-py3-none-win_amd64.whl` (37,961,095 bytes, SHA-256
`7f9ebf51d76a00341711cdd557af97555274b5aad3444975ff9927866a18bc11`)
was staged. The production managed installer authenticated its artifact and
installed-file seals, bound the native libraries and passed isolated validation.
Explicit activation loaded that owned overlay in a fresh process; rollback
returned another fresh CUDA-hidden process to the verified base with BnB absent.
The inactive audited installation was retained. No application worker was
restarted by this temporary package check.

On an NVIDIA device with compute capability 8.9, six tiny local cases passed:
raw 4/8-bit linear forwards and official Flux/CLIP 4/8-bit loading, local
serialization/reload, PEFT injection and finite tensor forwards. Peak Torch CUDA
allocated memory was 9,708,032 bytes. This is not a host-memory or reserved-memory
peak, quantization accuracy equivalence, pretrained-model compatibility, group
hook, cache-lifetime, generated-image, safety, Auto-fit or performance result.
No trained model was acquired. The evidence qualifies only this exact auxiliary
package delivery; model/device/dtype/resource admission and live qualification
remain separate. Only Windows x86-64 auxiliary actions change; all other target
records remain unchanged. The prequantized Qwen BQ4 Auto artifact is explicitly
Linux-only, preserving its historical reference behavior while refusing all
Windows Auto placements even after package activation or stored optimization
selections. This does not qualify the current Linux base for that model, and
Expert model admission remains separate.
