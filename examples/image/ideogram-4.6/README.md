# Ideogram 4.6 image workflows

These importable MoDiff examples use the existing Model Setup, Generate Image, Edit Image, Media Input and Preview stages. They use the BF16 development checkpoint with the optional official Diffusers provider. They require access to the gated model and acceptance of the publisher's terms. [Model card](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) · [Checkpoint license](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/3293483fef40536b15b2edbb9696ecb870432493/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL)

| Workflow | Input | What to look for |
| --- | --- | --- |
| [Letterpress at Dawn](letterpress-at-dawn.workflow.json) | Text | Two lines spelling “DAWN MARKET” in a two-colour poster. |
| [Porcelain in Cobalt](porcelain-in-cobalt.workflow.json) | A photograph of a ceramic object | The glaze changes to cobalt blue while the rim, lighting and background are preserved. |
| [Two References, One Still Life](two-references-one-still-life.workflow.json) | Two images selected in order | The first image supplies the shape and framing. The second supplies the palette and pattern. |
| [First Light on the Lake 4K](first-light-on-the-lake-4k.workflow.json) | A structured scene at 3840 × 2160 | A red wooden rowboat, a jetty and a boathouse have individual placement boxes. The morning light, camera and palette are editable. |
| [Golden Hull 4K](golden-hull-4k.workflow.json) | The full-size PNG from First Light | Repaint the red hull and its reflection yellow. Compare the seats, mooring line, trees and mountain detail with the source. |

1. [Install and activate the official Ideogram 4.6 runtime](../../../docs/accelerator-installation.md#install-ideogram-46-through-setup) in **Setup**. Restart the worker. The original verified developer evaluation environment also works.
2. Open a workflow JSON in the editor. To build one from scratch, choose **Custom memory** and select **Ideogram 4.6 dev** in the model picker. Choose text-to-image, edit or multi-image reference edit.
3. Select an available device in Model Setup. Use the model manager to request the pinned BF16 checkpoint. The selected files total 35,032,708,689 bytes. Review their terms and the model's use requirements before running.
4. The first three examples use 1024 × 1024. All five use 12 steps and seed 173. The 4K pair uses model CPU offload and tiled VAE processing. For the paired edit, save the full-resolution preview as PNG. Open Golden Hull and attach that PNG in **Source image**. A compressed screenshot changes the source and may change its size.

## Find the 4K pair in Templates

With the provider active, open **Templates** and search for **Ideogram**. **First Light on the Lake 4K** appears under **Image** and **Golden Hull 4K** under **Edit**. Each opens a new workflow in Custom memory. Opening a template does not start a download or a run.

First Light uses muted steel blues and pale silver reflections. Change the water under **Compose the scene** in both the background description and the palette. Golden Hull takes its water colour from the source image. If the card says **Choose a source image**, use the full-size First Light PNG or another lake photograph. Change the edit instruction to match your source.

Private previews are optional. A local reviewer can keep the original PNGs as `inputs/expert-templates/first-light-on-the-lake-4k.png` and `inputs/expert-templates/golden-hull-4k.png` beneath MoDiff's configured work directory. Only matching files populate the cards. A matching First Light file also fills Golden Hull's editable source. No image or private storage path travels with the bundled graph.

For a faster template browser over SSH, the matching 640 × 360 card previews can be placed in the same folder with the suffix `-preview.png` in place of `.png`. Each preview is verified independently. If the original First Light PNG is absent, Golden Hull asks for a source even when the card preview is present.

## Direct a scene or edit

In **Generate Image**, type an ordinary prompt or choose **Compose the scene**. Describe the setting and add objects or lettering. For exact words, choose **Text**. Add a position and drag on the canvas, or enter the four edges in thousandths of the image height and width. Add colours for the whole picture or individual elements. **Additional region boxes** can append object descriptions from the existing layout tool. Avoid describing a subject in both places unless you intend two subjects.

In **Edit Image**, choose **Direct the edit**. State the goal in one sentence. Under **Change**, add one task per change, then list what to **Keep**. For a recolour, describe the object change and the transition from the old colour to the new one under **Change the style**. Select the source files in order and identify them as image 1, image 2 and so on. The first image anchors the composition.

| Task group | Choices |
| --- | --- |
| Objects, characters and lettering | Change, move, add or remove. Removal of an object, character or lettering requires a single reference. |
| Style and viewpoint | Match a style or layout, change colours or perspective, vary or remove the background. |
| Local corrections | Change a detail, edit a UI or describe an area to fill. |
| Output framing | Refine detail, change resolution, reframe or give another instruction. Set the actual dimensions separately. |

**Match first image** lets Diffusers align references internally and restore the original dimensions. **Custom** uses the saved width and height. **Restore unchanged areas** uses OpenCV alignment when the output and first reference have matching dimensions. Turn it off for broad restyling. Changes become part of the prompt only on **Apply prompt**. **Cancel** discards the draft. **View JSON** exposes the exact structured input for inspection.

Placement and editing instructions are guidance. They cannot guarantee a hard pixel boundary, alpha cutout, exact wording or a fixed upscaling factor. This model has no separate negative prompt, CFG, mask or ControlNet path. Use a compatible inpaint or control workflow when the mask or guide must be a separate input. [Publisher prompting guide](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md) · [Diffusers pipeline](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/docs/source/en/api/pipelines/ideogram4_6.md)

## Continue editing

Choose **Continue editing** on an image Preview and select a retained version.
In Golden Hull, **Use as source** replaces the first input with that image.
Change the instruction before you run again. For a generated image without a
source reader, choose an editor under **Edit in** and select **Open new edit**.
To resume a saved result, open **Gallery** and choose **Restore workflow**.
Reopening the template alone starts a new history.

## Magic Prompt

The five examples send your prompt directly to the image action. A separate
private test on December 12, 2026 used an explicitly approved custom rewriter
with the [pinned publisher code and language head](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-prompt-enhancer/tree/5ef6adc5cf13499b92611e100b57c53d76f53838),
the base checkpoint's adapter and a pinned Qwen3-VL processor. Both generation
and editing ran offline on Linux ROCm. The image actions received the exact
rewritten captions after the worker removed the adapter. The edit used the
same source image for rewriting and sampling. Opening a template does not
install or enable this private extension.

## Limits and verification

Custom dimensions use multiples of 16, from 256 to 8192 per edge, at most 4096² pixels and a maximum aspect ratio of 6:1. Use up to eight ordered references within MoDiff's combined 16-megapixel input budget (16,777,216 pixels). Diffusers aligns each reference down to a multiple of 32. Check the aspect ratio after alignment.

These Expert recipes appear only when a verified Ideogram runtime is active. Their media stays local. They do not unlock Auto or publish media to the Gallery. The three modes ran on a trained BF16 checkpoint on Linux and on small random test weights on CUDA, ROCm and Metal. The latter tests exercise loading, wiring and output dimensions. They cannot establish trained image quality or 4K fit.

At 4K, offload and VAE tiling alone may be insufficient. The Linux test used a Radeon 8060S with memory-efficient masked attention enabled in an isolated ROCm process. On this build that required `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`. MoDiff does not enable that experimental setting by default. If the runtime reports an oversized attention allocation, start smaller or use a verified memory-efficient runtime.

### Restore selected details

Choose **Match first image** and leave **Restore unchanged areas** on for local edits. To protect a small new detail, draw a mask in Media Input and connect the mask output to **Keep edit mask**. White keeps the generated pixels. Black lets automatic detection decide. The mask applies after generation and cannot limit where the model paints.

Open **Advanced restoration** to tune the result. Start at the defaults.

| Setting | Default | What to adjust |
| --- | --- | --- |
| Change threshold | 15 | Raise it to bring back more source detail. Lower it when a subtle edit disappears. |
| Detection blur | 8 px | Reduce it to pick up finer differences. |
| Edge feather | 60 px | Increase it for a softer transition or set zero for a hard boundary. |
| Match shading | On | Turn it off when the new colours should stay exactly as generated. |

Turning off Advanced restoration uses the defaults and retains any mask. Turning off restoration skips the mask and all four settings. Tuning and masking require the output and first reference to have the same dimensions. [Reference workflow](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_ideogram_4_6_image_edit.json) · [Diffusers restoration](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/src/diffusers/pipelines/ideogram4_6/snapback.py)

## Reproduce the development wheel

From a new working directory on Windows with Git, tar and uv installed, build the wheel from an archive to preserve the upstream file bytes.

```powershell
git init upstream
git -C upstream fetch --depth=1 https://github.com/huggingface/diffusers.git 7db8167bea15e9ee2db2dc23d0436ddfa6f719a8
git -C upstream archive --format=tar --output=../diffusers.tar 7db8167bea15e9ee2db2dc23d0436ddfa6f719a8
New-Item -ItemType Directory source
tar -xf diffusers.tar -C source
$env:SOURCE_DATE_EPOCH = '315532800'
uv build --wheel --out-dir wheels source
Get-FileHash wheels/diffusers-0.44.0.dev0-py3-none-any.whl -Algorithm SHA256
```

The reviewed digest is `eb12f6db6767f129988cdcb11c4dde8b0a86bebb7b2fa0fa5baec177a9f61f42`. Use the matching wheel with the installation procedure above. To prepare an isolated dependency environment from a MoDiff checkout, set `UV_PROJECT_ENVIRONMENT` to a fresh path and run `uv sync --locked --no-install-project --extra cpu` for the CPU compatibility test. Select the corresponding platform extra for a GPU environment. Run MoDiff from its checkout with that environment's interpreter. The installed stable MoDiff distribution metadata pins the released Diffusers package.
