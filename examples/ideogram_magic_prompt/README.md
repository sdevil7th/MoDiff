# Private Magic Prompt preview

This example adds an optional rewrite to the existing Generate Image
and Edit Image prompt editors. A preview runs the language model locally.
It can take several minutes. Review the suggestion before using it.

## Prepare the backend

1. Follow the [Ideogram 4.6 setup](../image/ideogram-4.6/README.md).
   Use Custom memory, the reviewed BF16 checkpoint and a CUDA or ROCm
   device. The private evaluation machine uses Linux ROCm. CPU and Metal
   rewriting are unsupported. The example needs permission to create
   temporary file symlinks and the versions in [requirements.txt](requirements.txt).
   Review these dependencies before enabling the package. Use a separate
   compatible test environment if the installed versions differ.
2. Review the publisher's terms and source. The two Python files run with
   backend permissions. They are absent from this repository. With approved
   access, use MoDiff's Models download flow or the
   [Hub download API](../../docs/api-reference.md) to cache the following
   files on the backend. Each link identifies the required revision.
   [artifacts.py](artifacts.py) lists the individual file digests.

   | Repository | Required files |
   | --- | --- |
   | [Base model](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/tree/3293483fef40536b15b2edbb9696ecb870432493) | In addition to the image model, select `magic_prompt_lora/adapter_config.json` and `magic_prompt_lora/adapter_model.safetensors`. |
   | [Prompt enhancer](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-prompt-enhancer/tree/5ef6adc5cf13499b92611e100b57c53d76f53838) | `block.py` plus `modeling_prompt_enhancer.py`, `config.json` and `diffusion_pytorch_model.safetensors` inside `prompt_enhancer_head/`. |
   | [Qwen3-VL processor](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) | `chat_template.json`, `config.json`, `merges.txt`, `preprocessor_config.json`, `tokenizer.json`, `tokenizer_config.json`, `video_preprocessor_config.json`, `vocab.json`. No Qwen weights are needed. |

3. From the backend checkout, run the command below with the backend
   interpreter. Replace the example cache location with the Hub cache
   shown in Models. The output folder must be new. Preparation verifies
   file hashes offline and creates a review copy without enabling code
   or copying weights.

   ```sh
   python -m examples.ideogram_magic_prompt.prepare \
     --cache-dir "$HOME/.cache/huggingface/hub" \
     --output "$HOME/MagicPromptSource"
   ```

4. In **Nodes → + Custom → Import → Local → Advanced options**, enter
   the absolute path to that new folder. Review the code and dependency
   versions on the named backend. Choose **Enable in library** only if
   you trust the whole package. If you change the files, review and reload
   the installed copy. See [Custom nodes](../../docs/custom-nodes.md).

## Compare a rewrite

Open an [image example](../image/ideogram-4.6/README.md) and enter a
short description in Generate Image or a change request in Edit Image.
Connect Model Setup and Media Input directly. To reuse pixels from a
previous generation, save them and choose that file in Media Input.
The preview avoids running other generators, custom suppliers or loops.
An edit uses the same first source and ordered references as the image
action. Use one image in ordinary editing, or up to eight in multi-reference
editing, within the combined 16-megapixel budget.

Preview **Magic Prompt**. Check added objects, camera instructions and
quoted text. Regenerate to try a different suggestion. Apply to use the
caption, then run the image workflow. Restore the original prompt for
comparison. Hold the image seed, dimensions, steps, model and input files
fixed. A preview never starts the image sampler.

The provider reuses the loaded text encoder, attaches the trained prompt
adapter only for the preview and removes it before returning the caption.
It refuses a pre-existing text adapter. The input limit is 8,192 characters.
Do not include private details you cannot retain in local workflow history.
Reopening a saved workflow cannot enable the provider on another machine.
