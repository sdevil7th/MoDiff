# Developing custom nodes

## Canvas Blocks or Python code

Use a **reusable Block** to keep a group of canvas nodes, their settings and
configured inputs/outputs for another workflow. Select nodes and choose **Create
block**, or use **Save as reusable Block…** on a compact stage group. **Expand
block** shows a saved Block's contents for ordinary canvas editing. **Edit stages** opens the operations inside a compact stage. Choose **Done editing**
to return to the same stage with your changes. Use **Convert to independent nodes…**
only when you want to remove the stage grouping.

Use a **custom Python node** when you need new executable behavior. Add/Load/Reload
authorizes that source; saving or opening a Block does not grant new code
permissions. A Block containing Python nodes still requires their existing source
and dependency approvals. See the [client authoring guide](https://github.com/sdevil7th/MoDiff-client/blob/fix-ui-ux-issues/docs/developer-first-node-ux.md).

## Add a Python node

### First node in a few minutes

1. Open **Nodes → + Custom → Create** and choose **Prompt Style**. Use a unique
   module name. Edit the Python label and preview the card at Standard and
   Minimum widths. **Connect source** simulates a string input. Disconnect it
   to recover the inline example. Download the draft to keep a local copy.
2. Choose **Test node**. Review the code and the named backend. **Enable and
   test** permits that Python code to run with the server account's permissions.
   MoDiff checks declared dependencies without installing them. The default
   sample returns `Ink painting, a lighthouse at night`. Change the style and
   choose **Run test** to try another input. Sample values stay out of the graph.
3. Choose **Place on canvas**. Connect **Text Value** to **Source text** and
   connect **Styled prompt** to **Export Data**. Run, save and reopen. The
   optional socket owns the value while wired. Disconnect to recover the
   previous **Text when unwired** value. Undoing placement leaves the library intact.

Other starters cover contrast, a region mask, audio gain, a frame range, a
number, a JSON field and joining prompts. **Modular Prompt** uses the bundled
Mellon-compatible package. **Component Input** needs a real connected VAE.
Connect **Model Setup → VAE** to **VAE from Model Setup**. Wire **VAE source**
to **Export Data** to see the source repository or managed model ID. The
socket accepts the VAE role on a managed model reference. A denoiser has the
same wire type and a different role. The starter reads reference metadata
without loading another model.
Use the workflow with the intended owner and memory policy for component or
manual nodes. Testing a data node never starts upstream generation. Samples
use small deterministic media, run in the existing queue and return named
outputs and elapsed time. They are not model qualification. Test code has
normal backend filesystem access and can have side effects. Avoid secrets in
drafts and sample inputs. The queue can retain the task until history expires.

### Import or share

- Drop a structured UTF-8 `.py` file (up to 2 MiB) on the canvas or choose
  **Import → Local → Choose Python file → Review source**. A drop opens review
  at the intended insertion point. Neither gesture enables Python.
- Use **Local → Advanced options** to copy an existing backend path. A package
  has `__init__.py` and `main.py`. A Modular Diffusers block needs both its
  configuration and a compatible Mellon or MoDiff sidecar. A weights repository
  alone cannot define a node. Files already in the backend's `custom/` folder
  appear in **Manage** without an import.
- Choose **Git** for an HTTPS repository or **Hugging Face** for a compatible
  Hub source. Git credentials and Hub access belong on the backend. Branches
  resolve to immutable commits. Offline Hub review requires the exact
  40-character lowercase commit and the complete cached source snapshot.
- With an SSH tunnel, the file picker reads from the browser machine. The
  review identifies the server and the installed path. Edits to the original
  upload do not propagate. Check each file under **Inspect code and versions**.
- **Enable in library** enables the whole package without placing a card.
  For **Enable and place**, choose one action if several are present. Consent
  covers the package. Use a separate name on collisions. Expired or replaced
  reviews must be inspected again. A changed workflow can still insert the
  enabled node later from **Custom nodes**, by category, label or search term.
- Share the source and dependency requirements separately from the workflow.
  On another machine, **Locate source** opens import for the original module
  name. Review the expected action and sockets before **Enable and restore**.
  For a disabled source use **Review and load**. No graph grants trust.

### Edit, reload or recover

In **Manage**, select the installed copy. Check the source path, differences
against its last approved files, installed dependency versions and affected
open or stored workflows. The stored search checks at most 512 local workflow
documents within 64 MiB. External files and other machines are outside its scope.
Use **Edit a copy** for a single-file draft. For packages, edit the installed
files on the backend, keep the original keys and choose **Recheck**. Changing
a label can preserve a wire. Removing a declared key, changing its type or
adding a mandatory field can break saved graphs. Resolve the conflict or use
another module name. Dynamic declarations may require explicit activation
before their interface is visible.

Finish queued work before **Load**, **Reload**, **Disable** or restore.
Code and dependency changes invalidate execution. A failed import remains
disabled. Use **Restore approved copy** only after saving any edits elsewhere.
It replaces changed files when the inspected file set matches the last approved
copy. It leaves execution disabled until you review and load again. If a file
is unreadable or cannot be parsed, repair it at its installed path first.
Disabling keeps the files. Restart the backend to clear residual Python effects.

### Review and test API

`POST /custom_modules/review` accepts the selected source and module name.
The server holds at most four pending snapshots for up to 15 minutes each.
`POST /custom_modules/retire` cancels a token. Explicit
`POST /custom_modules/activate` requires the single-use token, current
`codeHash` and `consent: true`. The legacy explicit Add API is still available.
Use `POST /custom_modules/{name}/history` to inspect the current files.
Restore requires the inspected and approved hashes and explicit confirmation.
`POST /custom_modules/test` accepts an enabled data module's name, action,
code hash and values. Follow its task ID at `GET /runs/{id}`. Read the
terminal status before relying on the bounded sample preview. Never resubmit
a test or activation automatically after losing the connection.

## A small ordinary node

The repository includes a runnable example at `examples/custom_nodes/PromptTools`.

For a model-independent image-processing example with multiple outputs, see
[`LightPaletteDirector`](../examples/custom_nodes/LightPaletteDirector/README.md).
It produces an RGB art-directed image, a grayscale region mask and diagnostics
for a downstream image/inpainting workflow. The [modularity demo](modularity-demo.md)
shows how to connect it to native stages and a whole-pipeline generator.
To author the same node yourself, create a folder below the checkout (all paths
in this guide are repository-relative) containing these three files.

`main.py`:

```python
from modiff.NodeBase import NodeBase


class PromptPrefix(NodeBase):
    """Add a reusable prefix to a prompt without loading any models."""

    label = "Prompt Prefix"
    searchTerms = ["prepend text", "prompt prefix"]
    category = "Text"
    resizable = True
    params = {
        "text": {
            "label": "Prompt",
            "type": "string",
            "display": "textarea",
            "default": "a quiet observatory",
            "fallbackFor": "prompt_input",
        },
        "prompt_input": {
            "label": "Prompt Input",
            "type": "string",
            "display": "input",
            "required": False,
            "description": "Optional connected prompt. When connected, this replaces the inline Prompt value.",
        },
        "prefix": {
            "label": "Prefix",
            "type": "string",
            "display": "textarea",
            "default": "Watercolor:",
        },
        "result": {"label": "Prompt", "type": "string", "display": "output"},
    }

    def execute(self, text, prefix, prompt_input=None):
        prompt = prompt_input if prompt_input is not None else text
        return {"result": f"{prefix} {prompt}".strip()}
```

`__init__.py`:

```python
from .main import PromptPrefix  # noqa: F401
```

`modiff_extension.json`:

```json
{ "runtimeRole": "data" }
```

Use `fallbackFor` only on an editor with a matching optional typed input.
One editor may own a socket. The key is explicit and the implementation still
selects the wired value in `execute`. Existing declarations keep their behavior.

To add and test it without a model:

1. Open **Nodes → + Custom → Import → Local → Advanced options**.
2. Enter `examples/custom_nodes/PromptTools` as the backend source; select **Review source** and then **Enable in library**.
3. Expand **Custom nodes**, then add **Prompt Prefix** to the canvas.
4. Add **Text Value** and **Export Data**. Connect Text Value.Output →
   Prompt Prefix.Prompt Input → Export Data.Data (using Prompt Prefix.Prompt).
5. Set Export Data to `text`, file `{PATH:data}/exports/PromptPrefix_{HASH:6}.txt`;
   enter `a lighthouse at night`, keep `Watercolor:`, then Run.
   The result is `Watercolor: a lighthouse at night`.
6. Edit the installed source path shown in Manage nodes, then select **Reload**.
   Insert a fresh node if port names/types changed.

For a single-file node, use the same class in a `.py` file and add
`MODIFF_RUNTIME_ROLE = "data"` at module scope. Optional
`MODIFF_REQUIREMENTS = ["package>=version"]` declares dependencies.
No `__init__.py` is needed for this form. Files must be UTF-8, at most 2 MiB,
and declare NodeBase classes with typed fields and an `execute` method returning
the named output dictionary. Arbitrary Python scripts are rejected.
Packages still use `main.py` and `__init__.py`; extra files belong in a package.

For typed media examples, use `examples/custom_nodes/LightPaletteDirector/`
(decoded image plus a reusable region mask) and
`examples/custom_nodes/AudioEnvelope.py` (trim, gain and equal-power fades).
The audio example accepts a bounded waveform, keeps its sample rate and channel
layout, and copies samples before processing. Connect Load Audio → Audio Envelope
→ Preview Audio; start with a three-second clip and −6 dB gain. These processors
work after any compatible model's decoded media output, not its latents.

A custom class can declare `searchTerms` as a literal list of up to 32 nonempty strings, each at most 96 characters. The library and canvas search use them after enable or reload. These terms only describe the action.

Set `resizable = True` on the class when the node should show a resize handle.
Use `display: "textarea"` for a multi-line inline editor. A field can render only
one display at a time, so a node that needs both an inline prompt and a connectable
prompt socket must declare two keys, as `text` and `prompt_input` do above. The
execution method decides which wins. Use `display: "input"` (or legacy
`isInput: True`) for an input socket and `display: "output"` for an output socket.
A `type` by itself does not make a configuration field connectable. Modular
sidecars' `input_names` and `model_input_names` declare their sockets directly.

### Port types and compatibility

Port types are nominal payload contracts, not Python annotations. Give the two
ends the same narrow type used by the built-in producer or consumer you intend to
connect. The common public types are:

| Payload                      | Use this `type`                                                    |
| ---------------------------- | ------------------------------------------------------------------ |
| Prompt or other text         | `string`                                                           |
| Integer, decimal, or switch  | `int`, `float`, `bool`                                             |
| One or more images           | `image`                                                            |
| Video or audio               | `video`, `audio`                                                   |
| Diffusion latent payloads    | `latent` or `latents`—copy the exact peer spelling                 |
| Prompt/image embeddings      | `embeddings` or the exact specialized peer type                    |
| Generic tensor               | `tensor`                                                           |
| Modular model component      | `diffusers_auto_model`                                             |
| Modular component collection | `diffusers_auto_models` or `diffusers_modular_pipeline_components` |
| Deliberately generic value   | `any`                                                              |

`str` and `text` normalize to `string`; `boolean` normalizes to `bool`; `integer`
normalizes to `int`; and `double`/`number` normalize to `float`. Other names are
exact after lower-casing and namespace removal: for example, `latent` and
`latents` are intentionally different. A list of names such as
`["image", "video"]` is a union. `any` and missing types accept a concrete peer,
but custom nodes should avoid them unless their runtime code truly validates all
accepted values.

The compatibility implementation is maintained in the client at
`src/theme/connectionTypeCompatibility.ts`; connector colors and the reviewed
common vocabulary are in `src/theme/connectionTypes.ts`. The registry is open to
new nominal types, so this table is guidance rather than a closed enum. Inspect
the intended built-in peer in the Nodes library and copy its exact type. Client
tests cover aliases, unions, exact mismatches, direct connect, reconnect, and
connection-search filtering. The checked-in PromptTools integration test keeps
this guide's direction, textarea, resize, and execution example synchronized with
the backend.

Literal class metadata and module-level literal constants can be previewed
without imports. Dynamic metadata, `MODULE_MAP`, and `MODULE_PARSE` are resolved
only after approval. The executable classes must be available from `main.py`.
Import errors, including missing dependencies, remain visible in Custom nodes.

Edit the **installed source path** shown in Manage nodes. Staging copies a
folder; it does not create a link back to the original example or checkout.
Use **Reload**; the backend binds authorization to the current code hash. Reload
invalidates this module's cached nodes and their transitive cached consumers,
preserving unrelated owners. A same-size quick edit and edits to relative helper
modules load fresh code. Changed code cannot run using its previous approval.
If you change field names or types, insert a fresh node and reconnect it as needed;
reload refreshes the registry but does not rewrite saved graph parameters.

Source resolution, inspection and listing remain available while a workflow runs.
Staging, enabling, disabling and reloading require an idle system: running,
queued or active metadata work returns a correction to
finish that work first. If an HTTP client disconnects after an approved import
starts, it cannot stop arbitrary Python safely; the execution lease remains held
until the operation finishes, including its separate metadata lease. Generic
field updates wait until the registry mutation finishes. Refresh sources to see the result. Failed imports
leave the module disabled with diagnostics. Python globals, native libraries,
threads and other import side effects may require a backend restart; disabling
or reloading cannot undo arbitrary code.

## Modular Diffusers blocks

Add `examples/custom_nodes/ModularPrompt` to try a model-free upstream
`ModularPipelineBlocks` class. The same layout can be published on the Hub and
staged with its exact commit. Required files are:

- `modular_config.json` with `auto_map.ModularPipelineBlocks: "block.ClassName"`.
- `block.py` and any package-relative Python helpers.
- `mellon_pipeline_config.json` or `modiff_pipeline_config.json`, containing the
  `node_params.custom` typed UI, `input_names`, `model_input_names`, and
  `output_names` contract.

MoDiff validates and translates the existing Diffusers/Mellon metadata. The
custom-source adapter treats an omitted `model_input_names` as an empty list,
as Mellon does, while still rejecting invalid declared values. Normalization
does not rewrite the staged source or the exact bytes covered by approval.
After code approval, a block with pretrained component requirements and no declared
model inputs receives one **Models** socket. Connect **Pipeline Components** from
**Load Models**. Its tooltip lists the required component names. This interface
comes from the approved Python block, so it is not available in the import-free
sidecar preview. Existing sidecar fields and explicit model sockets are preserved;
insert a fresh node after upgrading if a saved instance lacks the new socket.

The approved entry point is imported in its own package, constructed with the native
Diffusers `from_config`, and executed through native `init_pipeline` and pipeline
calls inside the existing graph executor. It does not use upstream's shared
`diffusers_modules.local` alias, which can collide between local blocks/helpers
and retain stale bytecode. The upstream remote-code disable environment setting
still blocks activation.

Sidecar input/output names must match the actual imported block. Fields named
`out_<name>` map to upstream output `<name>`. Components must come from connected
MoDiff loaders and the existing ComponentsManager. This adapter does not silently
download or load a model from a block's default repository. Use the generic
Load Models node to select and load model components first. Framework
construction starts fresh pipeline state while connected weights remain shared.
All Modular Load Models routes publish their already-loaded component bundle.
Inactive optional components stay absent. Runtime validation checks actual component
types, including supported upstream Auto factories, rather than pipeline-family
names. A compatible class does not guarantee compatible tensor dimensions or tasks.

Stage `examples/custom_nodes/ModularImageReconstruction` for an executable example:
connect a decoded image to **Image** and the loader's **Pipeline Components**
to **Models**. Put it inside a Block and expose **Amount** as a control through
Configure Interface (0 to 1). Connect its Image output to Preview Image.
This block reuses an `AutoencoderKL` through its normal forward/offload hooks and
blends the reconstructed image with the source (0 retains the source, 1 uses the
reconstruction). It consumes no random generator and creates no model loader.
It honors the VAE's declared half-precision `force_upcast` setting for its forward
call and restores the original dtype even after an error.
Its component type is compatible with multiple image pipelines; VAEs of different
classes still require a suitable block implementation. Image dimensions must be
appropriate for the connected VAE's spatial scale.

When all pretrained component types resolve to installed official Diffusers or
Transformers classes, enabling the block also registers **Load Models — [block
name]**. This source-specific supplier uses the same component manager and node
executor as ordinary loaders; it does not add a model-family implementation.
It appears only after approval, alongside the block in Custom nodes.

Use it when the block needs additional weights, such as an annotator's model and
processor. Each component picker lists only installed Hub repositories whose
indexed component configuration declares the approved block's expected class;
an unrelated cached pipeline is not a compatible component merely because it is
downloaded. Select a Hub repository, exact lowercase 40-character revision,
subfolder and optional weight variant for each component. Download those revisions
in Models before Run: this loader is cache-only and never installs packages or
executes model-repository Python. Select precision, device and offload policy, set
the workflow's Memory policy to **Custom**, and connect its **Pipeline Components**
output to the block's **Models** input. Existing connected model sockets continue
to work. Compatible loaded components are shared; source configuration changes
invalidate reuse without replacing another workflow's component.

Custom node port labels and field keys are local presentation names, not global
type identities. Connection discovery uses the declared `type`, direction and any
reviewed built-in capability metadata available at the endpoints. A custom node
that declares an overly broad or inaccurate type may still connect and then fail
its own runtime validation; extension authors should use the narrowest stable type
shared by the intended producer and consumer.

Signal-aware custom ports can also publish `signalCompatibility`. Use
`{"required": true, "values": {"PipelineClass": ["capability"]}}` on a
consumer when its broad transport type is valid only for named signal identities.
When several component roles share that transport type, declare
`connectionRole: "role_name"` on the producer and add `"role": "role_name"`
to the consumer's `signalCompatibility`; the editor then rejects, for example,
a scheduler object wired to a denoiser input even when both came from the same
pipeline class.

When one output changes component kind with a scalar selection, publish
`connectionRoleSelector: {"field": "model_type", "values": {"controlnet": "controlnet_component"}}`
instead of giving every kind the same static role. The editor resolves only an
unconnected scalar field against that bounded declared map. Missing, unknown,
connected or malformed selections cannot satisfy a role requirement. For
example, Auto Model Loader's ControlNet choice can connect to a ControlNet
consumer; its VAE and transformer choices cannot.

For structured pipeline signals whose value contains an `actions` mapping, use
`{"required": true, "action": "$node"}` to require a non-empty entry for the
current node action (and, when the signal has a current `mode`, membership in that
action's mode list). A producer that supplies this contract declares a `signal`
on its connector; a pass-through node relays it with
`onSignal: {"action": "signal", "target": "output_field"}`. These declarations
are used for search, direct connect, reconnect and later signal changes. They do
not replace runtime validation of opaque values, tensor layouts or custom code.

Source approval is not resource qualification. Additional custom model suppliers
require Custom memory even when the processing block declares connected-component
resource use. Arbitrary Python component classes, local weight directories and
remote model code are not handled by this supplier; an approved block can still
accept compatible components from existing loaders. Model/type compatibility and
the upstream block's tensor/task semantics remain distinct.

The executable Hub entry point is **+ Custom → Import → Hugging Face**.
Existing contract-only saved Blocks remain separate from executable custom code.

## Dependencies and memory policy

`requirements.txt`, project dependencies in `pyproject.toml`, and requirements in
`modular_config.json` are shown with installed versions. Missing, incompatible or
unparseable declarations block enable. Direct URLs and pip command options require
manual review. Nothing installs packages automatically. Review imports too:
undeclared dependencies cannot be inferred completely from Python source.
Use the contributor runtime procedure for dependency changes; do not install into
or modify a sealed optional-runtime overlay. Reinspect after changing packages.

The code hash binds copied source files and declared installed dependency versions;
it is not a lock of every transitive package, an attestation of Python side
effects, or model qualification.

An optional `modiff_extension.json` declares one resource role:

| `runtimeRole`          | Behavior                                                                                               |
| ---------------------- | ------------------------------------------------------------------------------------------------------ |
| `data`                 | Author declares no model loading; the enabled node can run with Automatic memory.                      |
| `connected_components` | Author declares reuse of connected models; Automatic memory requires a connected reviewed model owner. |
| `manual` (default)     | Resource use is unmanaged; select Custom memory in either workspace.                                   |

Review this declaration with the code. It is an operator-approved extension
contract, not a measured memory guarantee. Automatic memory does not execute custom code
during inspection or grant new execution permissions. Arbitrary custom suppliers
of dimensions/model identities still need manual resource settings; they are not
promoted to the built-in preplanning evaluator. Automatic memory retains model owners in a
graph containing custom code rather than assuming that Python has released every
reference. Insufficient combined memory remains a blocker.

## Image prompt previews

An enabled custom action can offer a prompt rewrite in Generate Image
and Edit Image. See the [offline example](../examples/ideogram_magic_prompt/README.md).
Use a literal `params.pipeline.promptPreview` declaration with
`schemaVersion: 1`, a display `label`, and the exact `pipelineClass`,
`modelId`, `revision`, `profileId`, `modes`, `deviceTypes`, `dtypes`,
`maxReferences`, `maxPromptCharacters` and `maxCaptionCharacters`.
The declaration describes a capability. Validate the real pipeline and
inputs again inside the action.

The existing graph queue runs the provider with the connected
`pipeline` (image_diffusion_pipeline), `prompt` (string), `width`,
`height` and `seed` (integers). The optional `reference` (image) input
receives the edit's ordered source images. Compare the incoming count to
`expected_references`, the number of selected files, before rewriting.
The prompt editor sends zero for generation. A manually inserted custom
node may use the default of −1 to derive the count from its input.
The output must be one
`caption` (string). Use a fresh node ID for each preview, observe its
own task, read the successful result at `GET /cache/{node}/caption/0`
as UTF-8 text and release just the temporary node. The image action
consumes the accepted text on its next run. Only the operator's explicit
custom code approval grants execution on the selected backend.

## HTTP flow

All code mutations use POST, are bounded, and retain the local single-user server
boundary. Local staging accepts a path on the backend machine. Source preview and
approval state are local administrative data; do not publish machine paths or
approval files in workflow packages.

The UI uses `POST /custom_modules/add` with
`{"kind":"local","source":"examples/custom_nodes/PromptTools","name":"PromptTools","consent":true}`.
For `hub`/`git`, revision is optional and resolved internally. For a dropped file,
use `{"kind":"file","name":"MyNode","content":"<UTF-8 Python>","consent":true}`.
The response includes the enabled module and refreshed catalog. This is a trusted
code mutation, not validation-only. Import failure does not roll back arbitrary
Python side effects. Dependencies are never automatically installed.

The lower-level inspection/lifecycle endpoints remain available for tooling.
For a Hub source, optionally `POST /custom_modules/resolve` with
`{"source":"https://huggingface.co/owner/repo","revision":"main"}`. The response's
`source` contains the normalized repository ID, `requestedRevision` and immutable
`revision`. Pass that exact identity to installation. This optional read-only
lookup does not stage files, import code or acquire the execution lease. Only Hub
model repositories are supported here, not Dataset/Space, file or subfolder URLs.

1. `POST /custom_modules/install` with
   `{"kind":"local","source":"examples/custom_nodes/PromptTools","name":"PromptTools"}`.
   Use `kind: "git"` or `"hub"` and `revision` for remote staging.
2. `POST /custom_modules/PromptTools/inspect` returns its current `module.codeHash`,
   files, dependencies and preview without importing Python.
3. `POST /custom_modules/PromptTools/enable` with
   `{"codeHash":"<exact inspected hash>","consent":true}`.
4. Use `custom.PromptTools.PromptPrefix` through the normal graph API. After source
   edits, inspect again and POST the new hash and consent to `/reload`.
5. `POST /custom_modules/PromptTools/disable` disables future execution and releases
   affected caches; files and model downloads are preserved.

`GET /custom_modules` and `POST /custom_modules/refresh` list sources without
reloading. Moving-branch `/update` returns an actionable rejection: stage a new
exact revision under a new name, review, then explicitly replace graph nodes.
The backend's `custom/.extensions.json` holds local approvals outside each source
package; a source cannot import its own approval by including that filename.
