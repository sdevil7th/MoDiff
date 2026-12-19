# Workflow authoring and model selection

Creator opens Templates. Developer opens Workflows. Both use the same editable
nodes, Blocks, execution path and independent memory policy.

## Choose a node on an empty canvas

Start with Process Image, Process Audio, Process Video or Process Text/Data for a
deterministic media operation. Select the operation on the card. For generation,
start from the task to get the connected model setup, inputs, generation and output
that its adapter supports. A mask, independent control source, optional upscale
or second soundtrack has its own editable connection.

Search for a specialist such as Gaussian Blur or Decode Latents when you need
its precise controls or an intermediate result. Dragging from a port offers
compatible specialists. **Show implementation nodes** opens the broader library.
When an output has no compatible destination, the picker can offer another
output on the same node and name a destination for it. For example, a native
depth map can offer its preview image for an image processor. **Use … output**
switches the starting socket. Choose a destination to add the node and wire,
or press Escape to leave the workflow as it was. A search with no results
can be cleared to recover the matching destinations for the original socket.
On an empty canvas, **Include catalog Blocks** adds prebuilt compositions to the
unfiltered picker. A matching name or compatible wire also finds them. Saved
Blocks stay accessible under their authored names.

Fresh examples use one Video Input for a file and its normalization, including
when the prepared clip feeds an edge processor. Prepare Mask combines loading
and aligning a mask. Composite can include foreground sizing, padding and cropping.
A video-to-video workflow with separate footage and motion guidance has two Video
Input cards. Their file pickers identify the source video and the control video.
A saved loader from before per-action video metadata can restore controls when
its library, adapter, schema and ordered modes still match the current registry.
A separately consumed intermediate remains accessible. Opening an existing user
document respects the presentation saved in that document.

## Preview an image batch

**All images** passes on the full batch. **Image indices** chooses what the
**Selected images** socket sends. Enter `0` for the first image, `2,0` for the
third followed by the first, or leave the field empty to select the whole batch.
When the incoming wire carries latents, connect a **VAE** and choose the
**Decode device**. A wire carrying decoded image pixels needs no decoding.

### Check a draft before running

A fresh task opens on the first missing model, source, or prompt. Use **Workflow stages** in
Studio to move between visible cards. Pick a card to focus it, or use Fit to see the whole
graph. Opening a saved tab preserves its own layout. A preview shows a result in the editor.
Add a connected **Export** stage when you need a media file.

When Run is blocked, open the status in Studio. Each required input appears once even
when both the file check and the graph check find it. Two inputs with the same name
can still need two separate files. **Choose model** opens the model picker on a visible
owner. **Choose source image** and **Choose mask** open the relevant backend file
picker. The folder list shows the server workspace. Choose **Upload from this device**
to copy a local file to the server, or drop it on the **Media Input** card. For a nested
or ambiguous input, use **Inspect node** and expand its Block. Recheck after switching
tabs or changing the graph. Auto checks memory separately before dispatch.

An unbound draft starts with an empty model, revision, execution profile and checkpoint
variant. Choose an exact model for the task or connect a compatible supplier. An
independent **Checkpoint variant** control, when present, refines the selected model.
Opening the picker never downloads weights or approves terms.

**Check the active task.** A tab keeps its workflow name. Connecting a source to
**Encode Inputs** can change the active task from text generation to an image edit.
**Generate Edited Image** sets sampling and decodes the result. Use **Encode Inputs**
for the prompt and image, or **Edit image and guides** on the source to crop or draw.
Removing a source leaves the edit task active so you can replace the image. If you
want a text-only workflow, open the blocked Run status. When one compatible task
can remove the missing input, preview the change and review the settings before
applying it. Otherwise use **Model Setup → Change model / task**.
The text task keeps the previous image encoder in its inactive draft. Connecting
an image again restores compatible settings. If the saved runtime settings
cannot be restored together, review the new defaults or cancel the connection.

**Check the weight format.** One model revision can offer several formats.
If another compatible format is installed, choose **Review installed weights**.
For manual placement, use **Custom memory** and explicitly select the installed
format. Changing the memory policy alone keeps the existing format. Check that
the device has enough memory for your selection before starting a run.

**Templates** keeps the search and filters while you inspect a recipe. In a comparison,
focus the divider and press Left or Right to move it, or Home and End for a single
side. **Back to templates** returns to the card. A missing comparison offers a retry.
In an empty Gallery, **Import media** uploads a file to the connected backend.
**Browse templates** opens the recipe browser. The toolbar Export menu also offers
workflow and result packages, graph files and services.

## Start a workflow

In Developer, search for an action or filter by Image, Audio, Video, 3D, or Text &
Utilities. Click a task once to create connected nodes. Select the model on the
loader and edit the prompt or parameters on the graph. Creating a graph does not
load models or install packages. Custom node source review remains available at
the bottom of the chooser and through Nodes → Custom nodes.

The backend resolves a task against published execution profiles. It prefers the
last explicitly selected compatible model when its exact artifacts and runtime
are available. For new image tasks, eligible FLUX 3, MiniMax H3 Image, FLUX.2
and FLUX.1 models have priority in that order. Within each group and for other
tasks, Studio prefers a composable route, then the lower estimated memory
requirement. Templates and saved graphs open with their authored models.
Automatic memory checks the existing read-only resource planner. Custom memory
leaves that choice to the operator. No selection loads weights or changes creative defaults. If no
route qualifies, the connected draft has an empty required model field. Select a
model there before running. Run independently rechecks inputs and resources.
Remembered selections are bounded local authoring preferences, not execution approval.

An operator-selected reviewed evaluation installation may expose additional
private models for explicit Expert authoring through the backend's separate
`evaluationAuthoring` contract. Its exact private profiles and registered tasks
remain unqualified and unavailable to Auto, templates and Gallery. Ordinary
release discovery does not expose this namespace. Graph creation still uses the
existing starter and nodes, with runtime and artifact checks repeated at execution.

Composable routes show Model Setup, Encode Inputs and Generate. Inspect Implementation
shows the underlying loaders, encoders, sampler and decoder. Tasks can need additional image, mask,
conditioning or audio operations. Whole-pipeline routes expose Generate/Edit
operations instead; those nodes do not claim independently replaceable denoising.
Qwen-Image 2.1 uses its supported whole-pipeline route with the compatible
installed Diffusers release. Its historical source review remains separately
pinned.

Curated fresh image recipes can request an exact backend `authoringRecipeId` on
the ordinary operation-starter endpoint. Its optional hash-covered `authoring`
record uses the existing role, edge and semantic form-binding tuples, plus
primitive `initialValues` triples. The backend binds the recipe to the reviewed
pipeline, task, execution profile and base specification. It declares retained
attention/VAE settings, the real Guider's CFG control and FLUX's separate embedded
scale. Qwen masked recipes explicitly select the owned whole-v1 compatibility
policy; outpainting declares the canvas utility and image/mask wires directly.
These are creation defaults, not a second executor or model-loading path. Clients
materialize ordinary nodes, seed untouched unconnected values and then apply
the authored form values. Existing authored or connected settings are preserved.
Requests without a recipe retain the ordinary developer starter defaults and
response envelope. Opening or running a saved graph never requests these defaults
or rewrites that graph. Unknown recipe IDs and mismatched pipeline/task/profile
selections fail closed.

Fresh Model Setup drafts expose the selected model's declared component weight
formats through the existing loader control. Native remains the fallback default;
an optional `defaultWeightFormat` may select another format only when it matches
one unique exact default repository/revision download selection. Public FLUX 3
fresh drafts recommend FP8r/BF16 and 512-square; existing authored workflows are
unchanged. Models with only Native keep the control hidden. This read-only schema projection
constructs no loader, changes no registered or saved node definition and grants
no runtime, fit or Auto qualification. Execution revalidates the selected format
and exact model artifacts through the ordinary loader.

Canonical example-library generation publishes ordinary executable leaves using
the existing projection for MoDiff's declared visual stage groups. Current public
control values, typed wires, operation ownership and stage roles are preserved;
user/custom Blocks are retained. This export mode validates the existing Block
hashes before projection and applies portable-data cleanup afterward. Ordinary
Save/export and the active canvas retain their grouped Block definitions. The
generator does not edit or rehash immutable nested definitions to sanitize them.
Pair-only regeneration also retains the published device fallback defaults on
unchanged, unambiguously matched executable nodes, rather than substituting the
generator host's defaults. Authored device values and fresh field schemas remain
intact; ambiguous matches or incompatible preserved defaults reject regeneration.

## Generic stage design

Use one ordinary, task-generic node for a stage that performs one executable
action. Model Setup owns the selected model and its advanced placement
controls. Input nodes name each required role. A whole-pipeline action can
appear as Generate, Edit or Inpaint with the ports from its backend contract.
An independent upscale, mask, composite or output remains directly editable.

Combine stages visually when the same owner controls them and their intermediate
result has no other consumer. For example, Load and Normalize can share a video
input stage when all consumers want the normalized clip. Denoise and Decode can
share Generate when the latent stays within that stage. An external latent or
source connection keeps that endpoint available. Show the effective connected
parameter once and preserve its editable fallback for use after disconnect.

Show the conditioning model picker and revision when the selected image
route uses them or a typed input supplies that selection. An inactive saved choice stays
available when the workflow returns to a conditioning route.

Label each socket by what it supplies or returns. For example, image composition
has separately named overlay and base inputs, and generation reports actual
dimensions separately from requested width and height. Use the same role names in
the canvas and inspector. Keep the field identities and connector types stable so
saved workflows and custom nodes can still wire to them.

An action that requires compiled placement metadata belongs to its registered
Block authoring route. Its execution identity stays resolvable for existing
workflows. When reviewing an operation selector, inspect each mode's applicable
fields and retain the values of inactive editors. A connected field still needs a
visible socket so it can be inspected and disconnected.

Use Blocks for reusable graphs, repeated shots and real nested control flow.
Keep saved definitions and their original interfaces. Verify both the intended
fresh Creator flow and a saved workflow, with the same ordered actions,
parameter values, typed bindings and deliverable outputs for presentation changes.

## Group nodes into a reusable Block

Select nodes and choose **Create block**. New definitions use Block V2 and can
contain existing Blocks such as Encode Inputs. Their nested contents, values and
crossing connections are retained. Existing saved definitions are not rewritten.
Creation errors appear inside the dialog. Public sockets and controls remain
available; the dialog lets you choose controls and rename ports.

Connection validation follows executable nodes inside containers. A loader and
denoiser grouped around an external encoder can exchange values without creating
an execution cycle. Required input checks also inspect these internal nodes; a
missing model connection blocks Run and identifies the affected node or Block.

When changing a model inside a Block, the change preview may retire untouched,
automatically derived outputs that the new route cannot provide and nobody uses.
Connected outputs, configured interfaces and preview bindings remain protected.
Incompatible contracts require repair before the change can be applied.

Scalar inputs declared with an editor (text, number, toggle or choices) retain
both their editor and optional socket. A connection supplies the execution value
and disables the literal editor; disconnecting restores the saved fallback.
The source is shown when available. Model and media inputs retain their sockets.

For a custom graph using Auto memory, **Graph ready · Auto check at Run** means
static graph checks passed. Run checks the exact backend resource plan before
submission. Use **Resources → Check Auto execution plan** to inspect it earlier.
Installed model files alone do not qualify a recipe; Custom memory retains your
chosen settings without claiming Auto qualification.

## Change the model

### Image Model Setup adapters

**Add LoRA** requires the selected image model's current backend capability,
execution profile, exact repository/revision pair and registered adapter sockets
to agree. Missing, refreshing or unsupported metadata disables the action with a
reason; opening and applying an adapter draft both recheck it. A LoRA socket alone
does not declare model support. The profile's optional `repository_revisions`
metadata contains bounded, unique pairs for its declared repositories; older
metadata remains readable but does not authorize new adapter edits.
An optional selected-profile `adapterAuthoring` policy can explicitly permit
editing adapters for its declared task, exact base-model pair and registered
adapter node. That permission is separate from aggregate model support and
runtime qualification. An optional `requiredControls` map constrains the
actual model owner before Add, Edit or Move. The current conditional Super
image route requires NONE/Auto Offload disabled/CPU weight staging, no
quantization or external components, and remote code disabled. Redux editing
requires effective NONE, no quantization/prequantized component, and declared
`device_map=none`. A declared pure execution recipe may override placement; a non-`none` raw
loader device map still wins over the recipe. Unbound `null` inputs qualify
only through the current registered optional-input schema. Missing,
malformed, unknown or ambiguous controls disable editing with a reason; no
field or execution recipe is inserted to obtain permission. Auto can use
only an already admitted candidate satisfying these controls. These checks
do not enable model execution or satisfy Cosmos safety/runtime readiness.
Without it, native aliases retain the canonical
pipeline's adapter restrictions. Malformed or mismatched policy disables edits.
Separate policies cover the dense pinned FLUX.1-dev, FLUX.1-schnell and
FLUX.1-Krea-dev native text-to-image profiles, FLUX.1-Kontext-dev editing, and
FLUX.2-klein-4B text-to-image and editing. Each permits only its own reviewed
repository/revision pair; sharing a pipeline class does not transfer permission.
Multi-reference authoring uses the current backend owner's explicitly declared
edit execution mode, with the actual task and profile still checked. Saved graph
hints cannot grant that mapping. Compatible FP8/NVFP4 models, Klein Base/KV and
unrelated tasks receive no permission from these policies. Existing runtime
routes and qualification remain unchanged. Add also checks the owned-row limit. Reaching that limit
leaves permitted existing rows editable and reorderable.

Existing unsupported adapters stay visible with their values and connections.
Their editors and ordering controls remain disabled; **Remove** can repair the
graph through the ordinary Undo transaction, subject to shared supplier and
sealed interface checks. Opening a saved graph never discards adapters or regroups
its stages. Reviewed whole-image adapters preserve the owner-to-generation scope
through their actual pipeline sockets rather than becoming operation stages.

Fresh native image recipes group their declared image decoder and connected
Preview into **Image Output**, including decoders whose backend operation uses
the generic `diffusion.decode_latents` identity. This changes presentation only;
the executable decoder, output fields and Preview edge remain intact.

### Export a weighted LoRA

**Merge Diffusers LoRA Artifact** requires a component with PEFT's weighted
merge and adapter export APIs. Select the transformer or UNet that holds
**all** the source adapters. Loading an adapter on a text encoder does not
make it available on the denoiser. A component can support mixing weights
at inference time without supporting export.

Use a fresh output directory and a new adapter name without dots or path
separators. MoDiff writes the adapter and its merge manifest together.
With a PEFT wrapper, MoDiff removes the temporary merge from memory after
export and keeps the original adapters available for another mix.

### Guidance control visibility

Removing a Guidance row through Configure interface hides the row, not the
underlying operation or its effect. The current value is retained on its original
stage. Explicit removals are recorded by `{nodeId, fieldId}` in the optional
instance `presentation.removedControlBindings` list and survive reload and dynamic
field refresh. Re-exposing a control clears its removal record. Reusable-node
definitions can carry the same optional `removedControlBindings` list as initial
presentation; it is excluded from execution identity. Both client and backend
validate bounded, unique bindings. Historical omissions without a removal record
are not guessed to be deliberate removals, and opening a workflow does not rewrite it.

### Model selection

The **Model** row shows the current checkpoint. Open it to choose a different
one. The reset icon restores the model's defaults for unconnected prompts
and generation controls. The cable icon opens the available connection and grouping
actions. Hover or focus either icon to see its label. **Runtime settings**
contains the built-in loader controls for device placement and memory use.
A narrowed node shortens the displayed model name. Hover the selector or open
it to read the complete name.

The model field of a canonical loader opens **Choose model**.
Search by model or repository and optionally filter to Downloaded. Names precede
repository IDs; download status is a trailing badge. Selecting a row resolves the
backend starter and updates the owned operation graph through the normal graph
transaction. Edited compatible values and unrelated branches remain intact.
An untouched starter can change between composable and whole-pipeline routes
without leaving disabled old nodes: its internal edges and controls are checked
against a backend-resolved baseline, and its unique media preview is reconnected.
Edited values, custom wiring or ambiguous outputs use the preservation/review
planner. Schema or connection differences requiring review are shown before applying.
Undo/Redo and saved workflow reload use the same graph history and persistence.

Model-change **Needs attention** details open automatically for each selected
model requiring review. Read the incompatible values before Apply; the operator
can still collapse and reopen the section with the pointer or keyboard. Keeping
the current model leaves the graph unchanged. This presentation does not resolve
an incompatibility, waive validation or change the model-selection planner.

Legacy managed Task changes apply the existing fallback for an unavailable
default/CUDA device using the current backend runtime metadata before building
the graph. CPU offload settings normalize through the ordinary form policy;
authored prompts remain intact. Explicit unavailable XPU, MPS or unknown device
choices remain visible for validation. A newer document or creative edit still
cancels a pending graph operation.

A raw implementation/component loader has a picker restricted to compatible
installed artifacts. In a connected workflow, model selection derives the Pipeline
Type and applies both atomically. A raw implementation loader exposes Pipeline Type
only when no workflow/model-choice contract can infer it. Clicking a row
applies its repository to that field. **Manage model files** opens management;
copying a repository ID is not required for selection. Canonical switching does
not broaden a legacy loader's accepted runtime contract.

Model choices remain backend-declared. Standard and Modular routes for one
repository share a model row. The current implementation stays primary; otherwise
ready composable operations are preferred. Other implementations remain available
under the row's disclosure. An explicit successful selection is remembered per task.

**Restore model defaults** resets unconnected creative controls using the selected
profile's starter. Model ownership, memory settings, media and custom branches
remain intact; Undo restores the prior graph. Public Block model controls resolve
the owning internal loader before using the existing atomic Block transaction. Imported custom sources still require explicit review
and approval; opening a picker or choosing Developer does not enable code.

## Names, examples and library

Raw loaders use distinct names: **Load Image Pipeline**, **Load Audio Pipeline**,
**Load Modular Components**, and **Load Model Component**. Canonical workflows use
**Load Models**. Other corrected names include **Prepare Outpaint Canvas**,
**Generate Image with Control**, **Preview 4-Channel Latent**, and **Export Video Asset**.
Names are selected by execution identity, not guessed from class-name substrings.
Serialized identities and custom titles are preserved; previous built-in labels
remain searchable.

New resolved operation schemas receive task examples. FLUX Schnell, FLUX.2 Klein
4B, Z-Image Turbo, original Qwen Image, Stable Audio Open and AudioLDM2 have
concise creator-derived examples with source links. Earlier Qwen 2.1 examples remain intact. Other
mapped tasks use labeled MoDiff examples. Numeric settings continue to come from
reviewed execution profiles. This does not migrate saved prompts or replace edited
values. Full creator-example coverage and all legacy insertion paths remain tracked
work; the presence of a sample does not qualify a model's output.

The sidebar offers **Start**, **My workflows**, **Example workflows** and
**Recovery drafts**. Start uses the same task browser as the Developer launcher;
it creates a separate tab without replacing the current graph. Open workflow
shows My workflows. Lists remain bounded and paginated.

New documents autosave as recovery drafts. Explicit Save promotes them to My
workflows; a delayed autosave cannot demote a saved document. Existing documents
without an intent marker are treated as saved without rewriting their files.
Unknown historical documents are not reclassified or deleted.

Required media Load fields also participate in Run readiness, including literal
file-browser editors without a socket. Unannotated file editors on normally
validated nodes are mandatory; explicit optionality and dynamic skip-validation
remain respected without changing raw or saved definitions. A blank path, empty collection or blank
collection member blocks Run and directs the user to select a file; it does not
suggest creating another Load node. Optional file selectors remain optional.
This presence check does not establish that a path exists or is safe; backend
file boundaries and decoding validation still apply at execution.

Shared select, combobox and multiselect menus use an 18rem preferred cap, further
limited by available viewport space. The cap is passed through Headless UI's
anchoring constraint so its inline styles cannot override the intended limit.

## Verification boundary

Regression tests cover naming, task creation, model changes, edited prompts,
Undo/Redo, reload, cancellation and long option lists. Backend tests resolve
contracts without loading weights. These checks establish authoring behavior;
they are not all-model image/audio output qualification. Video output qualification
remains separate.

A recorded Windows Auto run on an RTX 4080 with 16 GiB VRAM and 32 GiB RAM
generated a 1024 × 1024 image in 50 steps with original Qwen-Image
(revision `75e0b4be04f60ec59a75f475837eced720f823b6`, BF16, SSD streaming).
An unchanged repeat reused every stage and returned identical image bytes.
Changing only the seed reused model loading and prompt encoding and produced a
different image. This evidence covers that configuration. Other Qwen variants,
loading modes, hardware and current builds require separate checks.

Native Modular execution has also been checked with Z-Image Turbo and FLUX.2
Klein 4B using the same generic graph. An unchanged Z-Image rerun reused all
nodes; changing its seed retained models and prompt encoding; changing its prompt
retained models. Switching to FLUX preserved the edited prompt and generated a
new image. This is representative execution evidence, not every-model coverage.
A first Run click immediately after switching and editing parameters failed to
submit during this check; a later click succeeded. That timing issue remains
under investigation; a fresh-session first-click repetition passed.

A later instrumented repetition of baseline, unchanged, seed, prompt and FLUX
model-switch runs submitted successfully on the first click in all five cases.
The original intermittent failure is retained as unresolved; this is diagnostic
evidence, not a claimed fix.

## Final representative authoring acceptance

The final production-build journey created a Z-Image Turbo text-to-image workflow
from the task browser, restored its creator-derived prompt and completed all five
independent Modular nodes on the first Run click. The workflow was explicitly
saved, a second workflow was created from sidebar Start, and the first workflow
was converted to a user Block. Its public model control then switched the same
Block to FLUX.2 Klein 4B and completed all five nodes on the first Run click. Both
1024×1024 outputs were visually reviewed: the restored Z-Image prompt produced
the intended portrait and the FLUX prompt produced a cat with the legible requested
sign.

That journey exposed one compatibility defect before it passed. A derived Block
interface can contain optional fields from its source model that the target model
does not implement. Model replacement now removes only unavailable fields that
were generated automatically, remain at their defaults, have no stored boundary
value and have no outside connection. Explicitly configured interfaces, connected
inputs, sealed controls and edited values continue to reject an unsafe switch and
use the existing review path. The focused operation-authoring suite covers both
the allowed and protected cases; the final client check, production build and
bundle limits passed. The mirrored backend web bundle matches the tested client
distribution byte-for-byte.

This is representative acceptance of task-first creation, defaults, save/draft
separation, Block ownership and cross-family Modular switching. It does not expand
the all-model image/audio qualification boundary above. The browser harness ended
with a bookkeeping assertion that expected the still-open recovery draft in the
mocked saved-document list; application execution, output capture and error checks
had already passed, and only the explicitly saved workflow had correctly been
written there.

## Private ancillary execution selections

An optional backend-authored ancillary operation selects a subset of the current
ordinary graph. Its exact parent authoring recipe and base execution spec have
separate content hashes. Explicit Preview targets the declared real leaf and its
actual dependencies; ordinary Run excludes only its declared Preview-only roles.
Stale or malformed claimed scopes refuse before preparation. Historical graphs
without this optional declaration retain their existing behavior.

These private contracts do not publish a model/profile, grant Auto admission,
authorize owner release or issue a proposal Apply receipt. Parent media sources
retain their actual order; successful decoding and normalized consumed media must
still be verified separately. Purpose metadata never authorizes global cleanup.

## Editing the operations in a stage

Open **Node help** to see what the stage does, the purpose of each exposed input and output, and where connected values go. The inspector’s **Docs** tab uses the same interface. A model component keeps its role color on its socket and wire. For example, **VAE override** supplies a decoder to the loader and **Loaded VAE** passes its result downstream. Custom node authors can describe each socket in their field declarations.

When Studio opens a saved stock workflow, its cards show the controls in the order declared for the operation. For example, a video prompt comes before callback settings. Model authors can supply the choices and captions for a field, including supported audio sample rates. Turning off **Sample** hides temperature, Top P and Top K for text generation. Turning it back on restores the stored values. A connected control remains visible. For an older image workflow, the selected model can add a secondary guidance setting. Its override opens the numeric control and uses the registered editor, including after the workflow is reopened.

On an empty canvas, opening Templates gives that dialog keyboard and pointer focus. Escape returns to the workflow chooser with its previous selections.

Use **Edit stages** to see and wire the operations inside a generated stage. **Done
editing** returns to the same node and preserves edits. The workflow instance can
carry the optional boolean `presentation.stageEditorOpen` so an explicit editor can
reopen on reload. The executor ignores presentation when resolving inputs and
operators. A legacy expanded flag on its own opens the normal single stage.
**Convert to independent nodes** previews the affected operations and requires a
separate confirmation before removing their wrapper.

## Connecting a media stage

A new Export, Preview, Upscale, or Control Map card can start with **From connected media**. Connect a typed output to choose an appropriate operation. An ambiguous output opens a choice. Replacing the input of an existing ordinary stage with another medium requires confirmation. Cancel keeps the old connection. Choose the upscaling model or edge algorithm on the resolved card. To use a different soundtrack, select **Export Video with Audio** and connect both inputs.

Choose **Detect local media** in Media Input for a local image, recording, or clip. A clip with sound starts in video mode. **Use the audio track** exposes its soundtrack. **Original clip** preserves timing and embedded sound, while **Video frames** supplies decoded pictures for processing. A Video Preview can play the original or create a temporary playback file from frames.

Secondary guidance in video, the Storyboard shot-seed override, and the attention LoRA scale each have an enabling switch. Turning it off hides the unused editor and preserves its saved value. A connected value or switch stays visible. **Duration (seconds)** on Compose Video and Export Video with Audio is the length of the output clip.
