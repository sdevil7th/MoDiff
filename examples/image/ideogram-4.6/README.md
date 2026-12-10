# Ideogram 4.6 image workflows

These importable MoDiff examples use the existing Model Setup, Generate Image, Edit Image, Media Input and Preview stages. They use the BF16 development checkpoint with the official Diffusers source evaluation profile. They require access to the gated model and acceptance of the publisher's terms. [Model card](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) · [Checkpoint license](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/3293483fef40536b15b2edbb9696ecb870432493/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL)

| Workflow | Input | What to look for |
| --- | --- | --- |
| [Letterpress at Dawn](letterpress-at-dawn.workflow.json) | Text | Two lines spelling “DAWN MARKET” in a two-colour poster. |
| [Porcelain in Cobalt](porcelain-in-cobalt.workflow.json) | A photograph of a ceramic object | The glaze changes to cobalt blue while the rim, lighting and background are preserved. |
| [Two References, One Still Life](two-references-one-still-life.workflow.json) | Two images selected in order | The first image supplies the shape and framing. The second supplies the palette and pattern. |

1. Start MoDiff's separate evaluation environment with the verified `ideogram46-7db8167` profile. [Runtime setup](../../../docs/accelerator-installation.md#explicit-diffusers-source-evaluation)
2. Open a workflow JSON in the editor. To build one from scratch, choose **Custom memory** and select **Ideogram 4.6 dev** in the model picker. Choose text-to-image, edit or multi-image reference edit.
3. Select an available device in Model Setup. Use the model manager to request the pinned BF16 checkpoint. The selected files total 35,032,708,689 bytes. Review their terms and the model's use requirements before running.
4. For edits, open the image source card and select your own image or ordered reference files. Edit the instruction, set the output width and height, then run. The examples use 1024 × 1024, 12 steps and seed 173. Edit uses Diffusers' reference conditioning and OpenCV alignment. The base checkpoint uses one transformer pass per step.

These are private Expert examples. All three routes ran with small randomly initialized weights on Windows CUDA, EVO ROCm and Mac mini Metal. The three files also passed graph import/export checks and reopened in the packaged Windows app. Full-checkpoint quality, hardware fit and public showcase eligibility still need separate review. Local Magic Prompt requires a separately reviewed encoder, processor, adapter and Hub implementation. The templates use the supplied prompt directly. [Upstream pipeline and prompt guide](https://github.com/huggingface/diffusers/blob/7db8167bea15e9ee2db2dc23d0436ddfa6f719a8/docs/source/en/api/pipelines/ideogram4_6.md)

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
