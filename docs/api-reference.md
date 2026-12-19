# Local API Reference

MoDiff serves its bundled client and backend API from the same origin, normally `http://127.0.0.1:8088`.

This API is unversioned, unauthenticated, and intended for the trusted local MoDiff client. It is not a public multi-user API. Several routes mutate files, download models, import Python code, or execute graphs; read [SECURITY.md](../SECURITY.md) before writing another client or changing the bind address.

Every route enforces the local request boundary before its handler runs,
including read-only workflow, queue, and media metadata. The request Host and
connected peer must be literal loopback addresses (or `localhost`). A browser
request that supplies an Origin must use a loopback HTTP(S) Origin; the Vite
development origin on `localhost` is supported even when the backend URL uses
`127.0.0.1`. Originless native clients and ordinary browser navigations are
accepted only over loopback. Do not use an arbitrary DNS name that happens to
resolve to loopback.

## Route groups

`GET /listgraphs` returns an empty JSON array when the optional legacy `graphs`
directory is absent, just as it does for an empty directory. It does not create
the directory. Filesystem access failures still surface as errors.

| Area                    | Routes                                                                                                                                                                                                                                                                                                                                                                               | Purpose                                                                                                                                                                                                         |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Bundled client          | `GET /`, `/favicon.ico`, `/assets/*`, optional `/template-gallery/*`, `/user/*`, `/static/{module}/{file}`                                                                                                                                                                                                                                                                           | Serve the generated frontend and module UI assets. The Gallery route exists only for an explicit offline/local asset build; normal releases use an immutable public Hugging Face Dataset.                       |
| WebSocket               | `GET /ws`                                                                                                                                                                                                                                                                                                                                                                            | Session handshake, queue restoration, progress/events, field signals, and node updates.                                                                                                                         |
| Registry                | `GET /nodes`                                                                                                                                                                                                                                                                                                                                                                         | Return the live registered node contracts used by the bundled client.                                                                                                                                           |
| Execution               | `POST /graph`, `GET /queue`, `GET /runs/{task_id}`, `DELETE /queue/{task_id}`, `POST /stop`                                                                                                                                                                                                                                                                                          | Queue, inspect, remove, or interrupt graph work. A normally supervised backend replaces its worker when a blocking model call misses the cancellation grace period.                                             |
| Node state              | `POST /fields/action`, `GET /cache`, `GET /cache/{node}/{field}[/{index}]`, `DELETE /cache`                                                                                                                                                                                                                                                                                          | Run declared dynamic field actions and access/clear statically declared media or text cache fields. Connector, process-local, and other opaque outputs are not cache-servable.                                  |
| Files and graphs        | `GET /listdir`, `GET /listgraphs`, `GET /file`, `POST /file`, `GET /preview`, `GET /stream`                                                                                                                                                                                                                                                                                          | Browse the configured working directory, load/save graph files, upload media, and stream previews.                                                                                                              |
| Saved workflows         | `GET /workflows`, `GET/PUT/DELETE /workflows/{workflow_id}`                                                                                                                                                                                                                                                                                                                          | List, read, replace, or delete versioned workflow records below the configured data directory.                                                                                                                  |
| Media I/O               | `GET /media/capabilities`, `/media/probe`, `/media/export`, `/media/preview`                                                                                                                                                                                                                                                                                                         | Inspect a managed media identifier or return a cached, converted download/browser preview through the built-in deterministic media tools.                                                                       |
| Runtime                 | `GET /health`, `/runtime/status`, `/runtime/resources`, `/runtime/options`, `/system_stats`, `/runtime/gpu_processes`; `POST /runtime/gpu_cleanup`                                                                                                                                                                                                                                   | Read readiness, resource, option, and hardware state or request best-effort runtime cleanup.                                                                                                                    |
| Optimizations           | `GET /runtime/optimizations`, `/jobs/{job_id}`, `/receipts`; `POST /runtime/optimizations/install`, `/activate`, `/rollback`, `/enable`, `/probe`, `/qualify`, `/jobs/{job_id}/cancel`                                                                                                                                                                                               | Inspect runtime features and legacy package contracts, manage recovery, and record bounded local qualification evidence. Hashless package install and activation are unavailable.                               |
| Optional model runtimes | `GET /runtime/optional-runtimes`, `/jobs/{job_id}`; `POST /runtime/optional-runtimes/install`, `/activate`, `/rollback`, `/jobs/{job_id}/cancel`                                                                                                                                                                                                                                     | Publish additional optional-package contracts and durable install/activate jobs. Core Transformers/PEFT readiness is satisfied by a verified base installation.                                                 |
| Auto resource           | `POST /auto_resource/plan`, `POST /auto_resource/plans`, `POST /auto_resource/workflow`, `GET /auto_resource/history`, `DELETE /auto_resource/history`                                                                                                                                                                                                                               | Plan hardware-aware model recipes and manage local planner history.                                                                                                                                             |
| Models                  | `GET /huggingface/node-library`, `/huggingface/modular-conditionals`, `/huggingface/registered-block-v2`, `/huggingface/registered-block-interfaces`, `/model_capabilities`, `/model_artifact_catalog`, `/model_fingerprints`, `/local_models`, `/hf_cache`, `/model_cache/storage`, `/model_cache/diagnostics`, `/hf_hub`, `/hf_download/plan`; `POST /hf_download`, `/hf_token`; `DELETE /hf_cache/{hash}` | Discover reviewed first-party node definitions, exact compiled Block definitions, and unpruned Modular branch contracts; diagnose, space-plan, download, authenticate, fingerprint, and delete model artifacts. |
| Template Gallery setup  | `GET /template_gallery/status`, `/template_gallery/plan`; `POST /template_gallery/install`                                                                                                                                                                                                                                                                                           | Inspect, space-plan, and explicitly install or repair the byte-pinned Gallery payload through the local app.                                                                                                    |
| Media lifecycle         | `GET /media_assets`, `DELETE /media_assets`                                                                                                                                                                                                                                                                                                                                          | Inspect temporary media records or remove exact unpinned, task-scoped, or age-scoped files while no generation is active.                                                                                       |
| Custom modules          | `GET /custom_modules`; `POST /custom_modules/refresh`, `/add`, `/install`, `/{name}/inspect`, `/{name}/reload`, `/{name}/update`, `/{name}/disable`, `/{name}/enable`                                                                                                                                                                                                                | Discover sources; intentionally add/load/reload or disable content-bound custom code. See [custom nodes](custom-nodes.md).                                                                                      |
| Studio outputs          | `GET/POST /studio_outputs`, `PATCH/DELETE /studio_outputs/{output_id}`                                                                                                                                                                                                                                                                                                               | Persist and manage local Studio output metadata and copied media.                                                                                                                                               |
| Studio blocks           | `GET/POST /studio/blocks`, `GET/DELETE /studio/blocks/{block_id}`                                                                                                                                                                                                                                                                                                                    | Persist reusable local graph blocks.                                                                                                                                                                            |
| Composite migration     | `GET/POST /studio/composite-migrations/preview`, `GET /studio/composite-migrations`, `/recovery-audit`, `/{migration_id}`; `POST /studio/composite-migrations/apply`, `/{migration_id}/rollback`                                                                                                                                                                                     | Inspect redacted partial recovery evidence or explicitly apply safe V1/exact compiler-supplemented Cluster conversions with exact local backups and fail-closed recovery.                                       |
| Workflow shares         | `GET /workflow_shares`, `POST /workflows/share`, `GET /workflows/share/{share_id}`, `GET /workflows/share/{share_id}/media/{filename}`                                                                                                                                                                                                                                               | Create and render local workflow share packages and their copied preview media.                                                                                                                                 |

### Desktop approval window

`GET /web-bridge` serves a standalone approval window with fixed local
`/web-bridge.js` and `/web-bridge.css` resources. All three routes retain the
loopback checks above, disallow framing and caching, and stay outside optional
development CORS. The page requires the exact top-level URL
`http://127.0.0.1:8088/web-bridge` and an opener. It does not expose a remote
HTTP API. The [security policy](../SECURITY.md#connecting-modiff-web) describes
the disclosure and approval decisions.

Protocol version 1 allows only the exact origins
`https://modiff.sourav-das.in`, `https://sourav-das-modiff.static.hf.space`
and `http://127.0.0.1` on ports 4962, 4963, 5173, 5174 or 4750. The opener
sends `{type: "modiff:pair", version: 1, nonce}` to the exact desktop origin.
The page responds once to the exact opener and origin with
`{type: "modiff:challenge", version: 1, nonce}` and one transferred
`MessagePort`. Nonces and draft IDs are 32 lowercase hexadecimal characters.
Both windows show the first six characters of the nonce in uppercase.

All subsequent messages use that port. After the local user allows the
connection, Desktop sends `connected`, then an `inventory` message whose
`available` array contains only distinct installed and complete repository IDs
from `GET /hf_cache?compact=1`. A `refresh` requests a fresh inventory.
Declining sends `denied`. Either side can send `disconnect`.

A `draft` carries an `id` and a `json` string of at most 8 MiB in UTF-8.
Desktop accepts one pending Web export at a time, using the version 1
`modiff-workflow-share` package without outputs, restore snapshots or API
graph. Desktop acknowledges a reviewable package with `review` and the ID.
Cancel returns `cancelled`. **Open in desktop** opens a new local editor tab
and passes the file to the native JSON importer. Desktop sends `opened` only
after the editor confirms import into a new workflow tab. An `error` carries
the code `inventory`, `draft` or `open` and a valid draft ID when applicable.
If confirmation fails, check the editor before retrying via file export.
The bridge never submits a graph. Reattach missing media in the editor and
choose **Run** there when ready.

### Audio/video input previews

`GET /media/preview` resolves the selected media identifier within the existing
managed-file boundary. An audio preview or converted audio export can extract the
soundtrack from a video that contains an audio stream. The source file remains
unchanged and continues to probe as video. Silent video, an audio-kind probe of
a video, and original-file delivery as audio retain their strict type checks.

## Core response contracts

### Node cache recomputation and release

`GET /cache` returns `{ "error": false, "instance": "...", "cachedNodes": [...] }`.
It reads the current worker's exact process-local node-cache membership, matching
the WebSocket welcome snapshot. It does not inspect cached objects, wait for the
execution lease, load models or release resources. Membership is presentation
state, not proof of reusable outputs or workflow ownership. Clients must reject
snapshots from a replaced worker or reads superseded by a cache-release request
or acknowledgement.

`DELETE /cache` accepts `{ "nodes": ["node-id"] }`, a single node-id string,
or `{ "nodes": "*" }`. Invalid id shapes return HTTP 400. The response retains
`{ "error": false, "nodes": [...] }` and is sent after cleanup finishes.
Cache destruction runs off the HTTP event loop and waits for graph/field-action
ownership. Health, queue and ordinary metadata requests remain available while
large model objects are released. Cancelling the requesting connection does not
permit a replacement loader to race an already-started cleanup.
Modular cleanup drops only selected collection ownership and unshared components;
it does not offload discarded weights or rebuild unrelated models' hooks. A run
waiting for cache ownership reports `waiting_for_node_cache`; cancelling that
wait does not start model work afterward.

Release also removes cached consumers that retain the selected node's pipelines,
state or tensors, including transitive consumers. The response lists these cache
entries as well. Other component owners keep their weights and hooks; published
media and downloaded model files are unaffected. Moving an unchanged loader
between workflow node ids transfers its component collection and exclusive disk
offload ownership without rebuilding hooks or copying weights.

Use `{ "nodes": ["node-id"], "scope": "outputs" }` to request recomputation on
the next Run without destroying node instances, model owners or offload hooks.
The response is `{ "error": false, "scope": "outputs", "nodes": [...],
"retainedModelNodes": [...] }`: `nodes` lists invalidated result producers and
`retainedModelNodes` lists component owners whose output identities remain valid.
Root Block ids also cover their cached runtime descendants. Current previews
remain available; the normal executor propagates invalidation when the producer
reruns. This action waits for the same execution lease as release. It does not
run a graph, change its parameters, install weights or remove downloaded files.
Unknown scopes return HTTP 400. Omitted scope (or `"all"`) retains the existing
node-destruction behavior. Use `POST /runtime/gpu_cleanup` for idle process-wide
model release.

Node `executed` WebSocket messages include a bounded reason in `message`,
distinguishing unchanged inputs, invalidation, changed inputs/loaded implementation, and retained objects
with changed usage settings. CPU offload keeps weights available for reuse; it is
not a weight reload or a model release.

Cache identity is process-local. Validated execution inputs include model and
component revisions, adapters, dtype and resource settings; ordinary canvas
position, selection, collapse and view-mode metadata never enter node arguments.
Input snapshots detect edits to nested data, images, arrays and ordinary
versioned tensors without copying model weights. The existing Modular authority
checks still run before reuse. Replacing a loaded node class or callback invalidates
its output; editing a custom source file requires explicit code review and module
reload to load that code. Merely editing a file does not execute it.

Opaque objects remain bound to their producer's identity. Custom nodes that mutate
an opaque model must execute and publish the change through the normal graph;
untracked writes through tensor `.data` or external native pointers are not a
supported cache invalidation mechanism. Upstream recomputation invalidates its
consumers even when it returns the same model object.

Expanded Modular steps fork the preceding Pipeline State and mutable pipeline
components, including schedulers and guiders, while retaining neural weights and
their manager. Generator continuations start at the saved stream position without
advancing the cached snapshot. Branches and retries therefore cannot mutate a
preceding stage's reusable state. Failed/cancelled graph attempts discard runtime
caches before another attempt can use them. Completed model-call traceback frames
are released after capturing diagnostics, so exceptions retained by futures cannot
keep the failed attempt's tensors alive. Suspended queue coroutines remain intact.

Graph model work and teardown use a dedicated worker thread to bound accelerator
workspaces retained per thread. HTTP/control requests remain independent, and
downloads retain the configured model-I/O serialization policy. Auto retains
owners when their combined envelope fits and uses the existing owner-release
schedule otherwise; actual free memory is checked before the next owner loads.

### Managed file identifiers

`GET /listgraphs` returns an empty array when the legacy graph directory has
not been created. Listing never creates that directory; access and IO errors
remain failures.

`POST /file` stores uploads below the configured data directory and returns a
portable `@data/<relative-path>` identifier, such as
`@data/images/source.png`. Pass that opaque identifier unchanged to graph
inputs and to `/file`, `/preview`, `/stream`, and `/media/*` routes. It is
data-root-relative, contains no absolute host path, and works when `data_dir`
is outside `work_dir` or on another Windows drive. The backend rejects `..`,
malformed namespace values, and symlink escapes. Existing work-root-relative
values such as `data/images/legacy.png` remain readable when they resolve
inside a configured root.

Executor-produced audio/video previews inside configured `audio`/`videos`
folders are copied to retained Studio storage under the data root before
publication. Their preview URLs use `@data` identifiers and remain available
after execution caches are released. The 256 MB media retention limit applies.
HTTP file and workflow-share requests still cannot read arbitrary paths in
those output folders; traversal and resolved symlink escapes remain rejected.

### Runtime status

`POST /runtime/workflow-setup` is a read-only prerequisite inspection, not graph
admission or an execution endpoint. Send `{schemaVersion: 1, graph: {nodes,
paths, loops?}}` using the ordinary lowered API export and selected Run scope.
The body is limited to 8 MiB plus 1 KiB; duplicate JSON keys, unsupported outer
keys, non-finite values, malformed dependency ordering and scopes exceeding
2,048 nodes/paths or 32,768 total path entries return HTTP 400. The existing
workflow graph material also retains its own 8 MiB limit.

The response contains `schemaVersion: 1`, the current `instance`, `graphHash`
(the existing workflow hash), `requirements: [{nodeIds, requirement}]` and
`executionBlocker`. A null blocker means the combined optional-runtime check
passed for this scope. Otherwise the string is the same explanation that
submission returns. When a required runtime package has a different installed
version, the message identifies the reviewed runtime, required version, source
commit when applicable, and observed version. When the server cannot verify
these details it keeps the generic blocker. The check applies in both
Automatic and Custom memory.
It does not approve missing model files or establish memory fit. The runtime
advertises this field with `workflowSetupExecutionCheck: true` in
`GET /runtime/status`. Submission independently checks the current graph.
`requirement` is the existing seven-field optional runtime contract. Exact
contracts are grouped; connected values are omitted from static inspection,
not executed or replaced with authored defaults. Client runtime hints cannot
authorize a package or execution path. Discovery consults no custom suppliers,
performs no installation and creates no task. Base-environment status, current
model-cache observations and system prerequisites retain their existing APIs.
Run independently repeats its ordinary guards; this response grants no resource,
model, hardware or publication qualification.

`GET /health` and `GET /runtime/status` use the same readiness handler. The response includes:

- `ready` and `error` summary flags.
- `workerControl` advertises whether this worker has a supervisor and its
  actual loopback control origin: `{available: true, address:
"http://127.0.0.1:<port>"}`. Direct workers return `{available: false,
address: null}`. The browser uses this address for emergency queue polling
  and Stop; it does not infer a listener from the backend port. Older backends
  without this field retain a bounded legacy probe with retry backoff.
- Backend `instance` identity.
- Immutable `backend_source` process-start identity. Its fingerprint is also
  carried as `runtimeFingerprint.backendSource` on execution-completion
  receipts so qualification tooling can reject a stale worker after source
  files change.
- Python and required-package status. The required package list matches
  preflight. The `packages.av` check verifies PyAV's `libx264` encoder and
  H.264 decoder. An unavailable package or codec appears in
  `missing_required_packages` and makes `ready` false.
- Registered module counts.
- Server and relevant configuration state.
- Queue summary.
- Normalized `hardware` data. Idle status refreshes current memory counters;
  active inference uses its cached hardware snapshot to avoid accelerator
  probes. `hardware_snapshot_state` distinguishes `current_idle`,
  `cached_while_running` and `cached_during_cleanup`. During cache teardown,
  readiness uses the exact validated runtime snapshot and already observed
  packages. Missing or stale validated metadata or unavailable package
  observations return a structured
  `runtime_cleanup_busy` response with HTTP 409; callers can retry after cleanup.
  The runtime identity remains the startup/run identity.

Compact queue/history entries expose `runtimeFingerprint` as the execution
fingerprint from the full completion receipt, not its `resourceFingerprint`.
The latter identifies resource-cache/admission conditions and is not proof of
the executing runtime. Legacy records lacking an execution identity remain
unidentified; consumers must not invent provenance from a resource-only hash.

`GET /system_stats` returns the normalized hardware snapshot directly. The current schema includes `schema_version`, `system`, `torch`, `devices`, `default_device`, and `disk`. Callers should tolerate additive fields and individual probe errors.

`GET /runtime/resources` returns a short-lived schema-versioned sample of the
MoDiff process, storage roots, detected accelerators, active device, and current
run. Accelerator shared/dedicated memory classification follows the hardware
probe when it identifies the topology; capacity-ratio heuristics are only a
fallback for unknown topology. A large dedicated accelerator must not be
reported as shared memory merely because its VRAM approaches host RAM capacity.
Storage capacity remains available as `usedBytes`, `freeBytes`,
`totalBytes`, and `percent`; `activePercent` is interval I/O active time for the
disk backing the MoDiff data path. On Windows it is sampled from the physical
disk idle/query counters used by the operating-system performance telemetry.
Unsupported or inaccessible activity counters return `null` rather than
substituting capacity used. `GET /runtime/options` returns the live node option descriptors after
device and package compatibility filtering. Both are observations, not proof
that a real model workload completed.
The optional `storage.destinations` map reports the configured Hub download cache
(`modelCache`), managed Studio output directory (`outputs`), and default Diffusers
disk-offload root (`offload`). Each entry contains its path and free bytes on its
backing volume, or null when the measurement is unavailable. Several destinations
can share one device. Reading capacity does not create the target directory.

The local Hub inventory exposes `metadata_only` when snapshot inspection finds
no model weights in any checked snapshot and no active download. A partial
or damaged weight download is reported as incomplete. Snapshot size alone
does not establish completeness or runtime compatibility.



Current registry fields may include `runtimeOptions: "availability"` for
server-owned precision, attention and quantization status, or `"choices"` for
physical device enumeration. These are presentation policies from the current
registry, including controls exposed through a Block's declared bindings and
mirrors. Availability refresh preserves authored enum membership; device choices
follow the current host. Saved values, definitions and authority receipts are
unchanged. Imported metadata cannot opt into either policy. Dynamic
`optionsSource` providers retain their existing authority, and unsupported
choices remain disabled; this metadata does not install or qualify anything.

Concurrent resource polls share one in-flight snapshot and JSON serialization
off the HTTP event loop. A slow probe must not occupy a separate worker for
each waiting browser request; health and other control handlers need that
worker capacity. Cancelling one request does not cancel the shared sample for
other callers. This preserves the existing sample cache and response schema;
it does not guarantee that every native probe releases the Python GIL.

Cache teardown marks the existing guard before the model callback drains earlier
resource probes. Resource, readiness and system-stat builders recheck that guard
in their worker, including builders surviving HTTP cancellation. They avoid
new accelerator probes during destruction. The cleanup callback retains fresh
before/after CUDA diagnostics under the existing resource lock.

While a queue task is active, resource monitoring and GPU diagnostic snapshots
do not call the model process's Torch allocator or refresh its hardware probes.
Those native calls can hold the GIL while waiting for the allocator, delaying
HTTP and progress even from a background thread. Cached topology remains
visible, but allocator/peak counters are `null`, with
`allocatorStatsStatus: "paused_during_execution"` on resource accelerators
(`allocator_stats_status` on CUDA diagnostic snapshots). The resource popover
explains this explicitly. CPU/RAM/storage and OS GPU utilization remain sampled.
Unambiguous single-card AMD sysfs counters also provide current device memory;
unavailable or ambiguous device memory is `null`, never a cached value labelled
as current or an invented zero. Idle sampling resumes after execution, and
terminal run measurements still capture the real allocator peaks on the
execution path. Resource cache entries are invalidated on run transitions.

### Contract-only Diffusers capabilities

`GET /huggingface/node-library` returns the schema-v6 immutable first-party
Diffusers Cluster Node catalog derived from the pinned no-weight Modular
workflow snapshot. A Cluster Node contains one reviewed upstream
pipeline/workflow definition, but is not named a pipeline in the node UI. Each
definition identifies its exact pipeline class, blocks class, workflow,
hierarchy, inputs, outputs, components, integration status, and content hash.
Schema v6 publishes a deduplicated `blockDefinitions` collection with the
exact declared block inputs, variadic `kwargs_type` inputs, outputs, required
inputs, per-block components, configs, and content hashes. Each Cluster
definition references its aggregate workflow contract through
`rootBlockDefinitionId` and its visible child contracts through ordered
`blockPlacements` whose
`path` is an exact segment array. The array is authoritative: upstream permits
a top-level block name to contain a dot, so `legacyPath` is display and
compatibility metadata and must not be split to infer nesting.
`GET /huggingface/modular-conditionals` is the separate schema-v1 companion for
the original, unpruned `pipeline.blocks` trees. It preserves all conditional
containers, branch alternatives, trigger-input order, defaults, complete
presence/absence selection tables, rejected input combinations, and the
selected branch/active leaf trace for each advertised workflow predicate. The
snapshot covers the same 34 pipeline classes and 94 workflows without changing
their existing resolved definition identities. Clients use this contract only
when they need to display or edit upstream alternatives; normal Cluster
materialization may continue to use the smaller resolved node-library graph.
Schema v6 also publishes 321 deduplicated `blockRoleAdapters` for all 50
contract-only workflows and the five definitions that previously had only an
equivalent standard route. They map exact content-addressed block definitions
to reusable semantic roles (including the workflow root) and retain
`executionClaim: structural_adapter_only`; they do not select a model artifact
or claim that the block is executable. Nine exact `containerStateAdapters`
record the loop-local initialization, iteration cardinality, published state,
and progress semantics required by the 12 Helios, MiniMax Music, and Wan
Animate custom-container workflows.
For exact workflows already represented by MoDiff's reviewed generic action
truth, `graphAdapterContracts` also declares the action-role sequence and state
edges. These contracts remain discovery metadata; an entry still requires a
separate materializer, execution profile, artifact qualification, and runtime
evidence before it can run or enter Auto.
Schema v6 also attaches schema-v4 `executionAdmissions` to the explicitly
reviewed publication candidates. Each admission binds one exact Cluster
definition, graph-adapter contract, Studio execution-spec hash/profile, and
immutable artifact revision. It also declares the complete Studio binding-source
set, the exact mapping from upstream Cluster inputs to those sources, and the
remaining sources that a Cluster instance may persist as execution-parameter
overrides. Artifact, pipeline-class, repository, revision, and fixed literal
sources are sealed and cannot be instance overrides. Candidate admissions
additionally declare the ordered dynamic field actions
(`onChange`/`onSignal`) and binding value source needed to ask the existing
generic Modular Diffusers nodes for their exact backend-owned field schemas.
The admission carries backend-sealed values and exact auxiliary model
dependencies, so a client cannot replace the base artifact, pipeline class, or
Qwen ControlNet repository/revision through generic binding values.
The generated registered-Block catalog currently contains 94 admitted static
joins: 86 Diffusers joins and eight Transformers composites. The Diffusers
joins include official Modular Diffusers workflow definitions and reviewed
Studio execution composites; all eight Transformers joins are reviewed Studio
execution composites represented by the same source-neutral V2 contract.
Every admission still has `executable: false`: admission and V2 insertion prove
the graph contract, while installed artifacts, runtime/resource readiness, and
an actual qualification run remain separate evidence.
The reviewed pin currently contains 94 Modular Diffusers Cluster definitions,
additional Diffusers Studio execution composites, and eight Transformers
Studio execution composites. Its unpruned Modular registry contains 632 exact
definitions: 598 placed upstream definitions and 34 pipeline roots. Definitions
also carry their exact graph-adapter contracts; consumers must read those
contracts from the generated catalog instead of depending on a duplicated
documentation count.
The four ACE-Step modes use `studio_execution_composite` definitions with
`direct-diffusers-audio` recipes, ordinary audio loader/generator/processing/export
nodes, and the same Block V2 compiler. They are not native Modular hierarchies.
For standard composites, `pipelineClass` identifies the Studio model type (for
example `AceStepAudioPipeline`), while `blocksClass` pins the actual Diffusers
class (`AceStepPipeline`). The sealed class binding must match the latter and
the exact execution profile. Public audio paths are adapted through Audio.Load;
public output is the reviewed Audio.Export file. Graph admission does not confer
runtime, listening, publication or Auto qualification.
Definitions from different model families implementing the same task reference
one shared task-contract ID, such as
`diffusers.task.text_to_image.v1` or `diffusers.task.image_to_video.v1`.

Every schema-v6 definition has `executionClaim: discovery_only`. The catalog is
structural metadata, not evidence that a model is installed, runnable,
qualified, or eligible for Auto. Reading it does not import Diffusers,
Transformers, or Torch and does not load or download model weights. Built-in
definitions have `surface: diffusers_cluster_nodes`, `ownership: library`, and
`mutable: false`; custom blocks remain User Nodes under `/studio/blocks`.

`GET /huggingface/registered-block-interfaces` returns a schema-1 read-only
index of the public sockets of every validated compiled catalog entry. Each
entry contains `catalogDefinitionId`, `catalogDefinitionContentHash`,
`admissionId`, `compiledDefinitionContentHash`,
`compiledDefinitionCanonicalSha256`, and `inputs`/`outputs` arrays of
`{portId, valueType}`. `valueType` is a string or a union of strings. The
response is `{schemaVersion: 1, error: false, entries: [...]}`. Invalid local
catalog data returns HTTP 500 with `error: true` and a message.

The picker uses this compact index for typed suggestions only when all source,
admission and compiled pins agree with its registered route. It does not infer
ports from an internal graph or execute field actions to discover them. This
endpoint returns no graphs, parameter values, runtime qualification or code
consent. Selecting a suggestion still fetches and validates the full definition
below; final canvas connection validation remains authoritative. Browsing this
index does not import model runtimes, contact the Hub or download weights.

`GET /huggingface/registered-block-v2?definition_id=...&admission_id=...`
returns one build-time generated `BlockDefinitionV2`, its initial instance
values, recursive internal layout, and canonical SHA-256 for the exact
schema-v6 definition/admission pair. The backend revalidates all definition,
manifest, admission, graph, interface, and canonical hashes before serving a
detached copy. The browser repeats the source identity and canonical SHA-256
checks before graph mutation. This request never imports a model runtime,
executes a node field action, accesses the Hub, or downloads weights.

Catalog visibility is not execution authority. An admitted definition is shown
as **Graph qualified** and made clickable/draggable only when its exact
registered route and compiled catalog entry agree. Reviewed Modular Diffusers
definitions without an executable admission may still be inserted as
source-neutral structural V2 Blocks with no Run or Auto authority. No fresh
insertion creates a legacy `cluster` renderer or invokes the legacy hidden
dynamic-field compiler. That compiler exists only at the explicit V1 recovery
boundary, where the archived/equivalence receipt rules still apply.

The generated catalog is maintained from the authoritative backend registry
and current route pins. From `MoDiff-client`, run
`npm run catalog:block-v2:generate` after any node schema, definition,
admission, route, or Modular hierarchy change. `npm run
catalog:block-v2:check` independently recompiles all routes and byte-compares
the checked-in compressed catalog; it is part of both primary validation
gates. The generator uses a private temporary directory and removes it on
success or failure.

Publication flags remain independent of insertion. The exact checked-in
evidence audit and blocker semantics are documented in
`docs/huggingface-cluster-publication-evidence.md`; run
`scripts/audit_huggingface_cluster_publication.py` to verify them without
loading a model or mutating a workflow. In particular, a route-specific output
approval grants only `liveProof`, and schema-v2 approvals must also bind the
current registered `BlockDefinitionV2` content hash and canonical SHA-256.
Legacy schema-v1 approvals are preserved as non-authorizing history and require
fresh owner review after a Block identity change. Family-level resource
coverage cannot grant exact-route Auto authority. New approvals can be staged
with `scripts/stage_huggingface_cluster_promotion_receipt.py`; the command
validates one
current frontend provenance document and its exact media bytes, requires an
explicit workspace-owner approval flag plus all seven lifecycle confirmations,
and emits only a deterministic, non-installing atomic candidate bundle. The
post-promotion manifest and Block pins come from the client route audit's
explicit `MODIFF_POST_PROMOTION_ADMISSION_ID` candidate mode, because changing
`liveProof` changes the manifest hash embedded in the Block source. The bundle
keeps the executed pre-promotion route and proposed post-promotion route
separate and includes any dependent historical compiler-mapping candidate. It
never edits the authority ledger or infers approval, time, comment, or
lifecycle evidence. The
separate
`routeQualifications` lane must bind
the admission, registered `BlockDefinitionV2` content hash and canonical
SHA-256, Studio execution specification, and immutable artifact revision; it
also binds every immutable admission dependency and the retained proof's full
executed model-set hash. Legacy reports without the lane normalize to an empty
unbound lane, and existing family measurements are never upgraded by
inference. It still does not grant Auto without a distinct publication authority. Local
review media cannot grant Gallery publication.

### Studio composite block persistence

`GET/POST /studio/blocks` and `GET/DELETE /studio/blocks/{block_id}` retain the
legacy `UserBlockDefinition` V1 contract during the compatibility window and
also accept the canonical user-owned `BlockDefinitionV2` contract. V2 stores
the exact graph, explicit or one-time-derived boundary, ordered controls,
creator suggestions, preview bindings, provenance, ownership, and canonical
graph/definition hashes. The backend validates and round-trips those fields; it
does not infer new ports, replace instance values with defaults, or silently
rewrite content hashes. Public `portId` values must be unique across both
boundary inputs and outputs because the shared connector map and React Flow
root-handle namespace use one ID space; client and backend validators reject a
cross-direction collision.

Library-persisted V2 `definitionId` values start with an ASCII letter or digit
and contain at most 80 ASCII letters, digits, underscores or hyphens. These are
opaque identities, not slugs: a trailing underscore is preserved, and `name`
and `name_` identify different records. Registered catalog identities follow
their separate in-memory schema and are not writable through this endpoint.

An existing semantic graph node may optionally carry a versioned
`containerInterface: { schemaVersion: 1, boundary, controls, previews? }`. Its explicit
ports and default-free controls are scoped to that exact placement subtree;
bindings, types, direction, duplicate targets, shared logical IDs and current
crossing-edge coverage are validated by both runtimes. It is included in graph
and definition hashes. It is not a nested `BlockInstanceV2`, does not create a
second value store, and does not change the root effective interface. Workflow
saves preserve the declaration in the effective graph; reusable User Node
saves preserve it in the definition graph. Local controls use existing field
values/root overrides, never local `values` or `defaultValue` authority. A
configured subtree saved independently promotes its local interface to the
new User Node root and snapshots current values. Omission preserves existing
hashes; incompatible older readers reject the new optional field. The shared
cross-runtime fixture is `tests/fixtures/block_container_interface_v1.json`.

Media input bindings may target an explicitly matching `filebrowser` string
field (image/video/audio `fieldOptions.fileTypes`); this is the same rule used
for root execution boundaries. A video picker may declare decoded frames as
`list[PIL.Image.Image]`/`Sequence[image]`. A shared path control can therefore
have a string value type while its media input retains the media type, provided
the complete target set is identical and every target satisfies that file rule.
Unrelated strings and wrong-modality pickers remain incompatible.

Optional local `previews` use the existing `BlockPreviewBindingV2` shape and
bind only type-compatible preview/output fields within that container's subtree.
Each surface chooses at most one primary preview. The owning instance has one
ordered `previewStates` inventory: root definition bindings first, then first-seen
local bindings in graph-node order, deduplicated by node/output port. Shared
sources must agree on media type; local primary selection is not copied into a
new inventory binding. Root views show root bindings, and local views show their
own bindings while reading that same run state. No local media/value state is
serialized in the declaration. The strict paired hash/API fixture is
`tests/fixtures/block_container_previews_v1.json`. Omission keeps old hashes.
Deleting/replacing nodes validates retained preview references, and independently
saving a local Block promotes its selected previews to the new User Node root.
The nested Configure Interface UI edits this existing optional declaration;
omitting `previews` during an interface edit preserves its current selection,
while explicit `[]` clears that local selection. This does not delete media or
alter the root definition's previews. Root `effectiveInterface` still consists
of boundary and controls only: it does not accept a local-preview payload.
An exact media preview widget (`ui_image`, `ui_video`, `ui_audio`, or `ui_text`)
may transport its value as URL/URI/path/string/base64 or omit a scalar type.
Its display still has to match the selected preview modality; ordinary output
fields require their declared compatible media type.

Semantic graph nodes may also carry a canonical `parentNodeId` for ordinary
node/User-subtree ownership. It must resolve to a group or an exact upstream
non-leaf block in the same graph; dangling, cyclic, self, leaf and conflicting
upstream parents are rejected. This does not fabricate upstream provenance or
create a nested instance. Local-interface scopes use the same parent relation.
Save/Get preserve the field exactly; independent subtree saves remove only the
external parent reference. Omission preserves earlier hashes; older readers
must fail closed. The paired validator/hash/API fixture is
`tests/fixtures/block_parent_node_v2.json`.

One logical input or control may explicitly fan out to several internal
fields through `mirrorBindings`. The primary binding remains required;
mirrors are canonical, unique, type-compatible targets and are included in
definition/interface hashes. Mirrors are supported for public inputs and body
controls only—public outputs remain single-binding. The client projects one
saved value atomically to every declared target, shows one public socket or
control, expands its root bridge to the complete target set, and expands one
external input edge into deterministic execution edges. Registered routes
must declare the exact fan-out and prove that initial/default values agree;
neither the client nor backend infers it from matching names or values.

The route is a User Node store. A definition whose source is the registered
Diffusers or Transformers catalog, or whose ownership is registered, is
rejected. Registered definitions remain read-only catalog data even though
they share the same V2 definition schema and are required to converge on the
same canvas behavior. Hub imports must use an exact immutable repository
revision. Nested composite definitions are rejected for both V1 and V2.
`BlockInstanceV2` is not stored by this route. Under the V2 workflow contract,
the workflow record embeds each instance snapshot, values, effective graph,
effective interface, layout, preview state, and authorities so one insertion
cannot reset or mutate another. The effective interface contains the ordered
boundary/controls plus definition-base and effective hashes; older V2 records
without it deterministically migrate to the embedded definition interface.
Workflow normalization now canonicalizes any already-V2 root from that
embedded instance and removes derived V2 projection children and edges. The
exact live route table currently sends all 90 registered admissions through
this V2 representation: 82 Diffusers and eight Transformers, including all
three admitted speech routes. No currently graph-qualified admission falls
back to the legacy Cluster renderer; each route remains independently pinned
to its reviewed definition, immutable artifact, Studio execution receipt,
compiled definition content hash, and canonical-definition SHA-256.

The client exposes three explicit V2 persistence choices. **Keep only in this
workflow** writes no reusable definition. **Save as new User Node** posts a new
user-owned definition containing the instance's exact effective graph,
existing explicit interface, suggested inputs and preview bindings, direct
parent provenance, and current values as defaults wherever a declared control
can represent them. **Update existing User Node** uses the same preservation
contract but is available only for a mutable user-owned source and can never
overwrite registered catalog data. Since `BlockPortV2` has no `defaultValue`,
either reusable-definition operation fails closed if an instance value belongs
to a public boundary input that is not also a declared control; the value may
still remain embedded in that workflow instance.

V2 definition saves are optimistic in the Node Library and roll back on an API
failure. After an acknowledged response, the client verifies the exact
normalized definition and checks that the initiating instance did not change
semantically while the request was pending. Only that target instance is then
rebased; sibling instances and snapshots in other open workflows retain their
embedded definitions. Saved V2 User Nodes appear alongside V1 User Nodes and
can be clicked or dragged into a graph, producing a new independent top-level
`BlockInstanceV2`. Focused store/runtime tests cover rollback, semantic races,
sibling/open-workflow isolation, and reinsertion. A mocked browser lifecycle
also exercises all three visible save choices, node adoption, workflow
Save/refresh, and the rebased updated instance. The complete release browser
suite remains a separate gate rather than an unimplemented persistence feature.

The synchronized executable contract lives in
`MoDiff-client/src/studio/blockSchemaV2.ts` and
`MoDiff/modiff/block_definition_v2.py`; `/studio/blocks` dispatch is in
`MoDiff/modiff/server.py`. Both canonicalizers must produce the same exact
`block-graph-v2-*` and `block-definition-v2-*` hashes. The registered catalog
compiler is `MoDiff-client/src/studio/registeredBlockAdapterV2.ts`; it converts
one exact graph-qualified Diffusers or Transformers admission and complete
materialized skeleton into the common definition/instance contract while
keeping mutable values, internal layout, generated previews, progress, and UI
state out of reusable-definition hashes. Legacy `huggingFaceCluster*` binding
and receipt options are compiler inputs only and are removed after their
meaning is represented by explicit V2 controls, boundary, values, and source
metadata. Exact Modular Diffusers semantic nodes may carry the optional
hash-covered `modularDiffusers` object documented by the normative composite
contract. It identifies infrastructure versus a pinned upstream block and
records the exact pipeline/workflow/block placement needed for deterministic
runtime lowering; it does not store parameter values or layout. Catalog-copied
upstream nodes retain `sourceDefinitionId`, `sourcePlacementPath`, and
`sourceExecutionScope` together. The editable `placementPath` records where
that instance now lives; the immutable source triplet records what reviewed
block/subtree was copied. Insert/replace composition recipes are therefore
derived without class-name or path guessing. The backend applies those recipes
to the pinned unpruned `pipeline.blocks` tree and invokes upstream
`init_pipeline()` on that edited tree. It must not reselect a conditional branch
using its original path after the user has moved that branch's child.
The rebuild receipt carries `inspectionScope: "edited_unpruned_tree"` and
`executable: false`; its component/input inventory includes inactive branches,
not just the current graph's execution requirements. Runtime execution instead
checks the components and inputs required by each connected step. A structural
rebuild receipt is not a model-execution or publication claim. Upstream workflow IDs,
placement-path segments, component names, and graph-field bindings preserve
their exact Python identifiers and may begin with `_` (including the
`__unpruned__` catalog sentinel and fields such as `_auto_resize`). Public
node, port, control, and suggestion IDs retain the stricter public-ID grammar.
A V2 field or
hash change must update all affected client/backend
types, validators, canonicalizers, adapters, fixtures, this API reference, and
the normative contract in one change. When it affects V1 reading, the client
`migrateUserBlockDefinitionV1` and backend
`migrate_user_block_definition_v1` adapters must also change together and
produce the same graph/definition hashes. Run
`MoDiff/scripts/verify-block-v2-contract.sh` as the combined client/backend
contract gate, including reusable-definition persistence and V1 migration/
recovery; set
`MODIFF_CLIENT_ROOT` only when the client checkout is not the backend's sibling
directory.

`MoDiff-client/src/studio/compositeBlockCapabilitiesV2.ts` computes transient
instance/save actions and is not persisted as definition data or execution
authority. Structural editing and Configure Interface are enabled only for a
valid definition/instance pair and the relevant workflow/workspace permission.
The shared connector path derives public sockets from the instance
`effectiveInterface` and commits admitted same-owner internal edge additions,
removals, and reconnections to `effectiveGraph` copy-on-write. Eligible
deletion, disconnected adoption, adoption of an edge already routed through a
declared root port, compatible node replacement, and move-out through an
existing public port are atomic, undoable, authority-invalidating semantic
edits of the same root. An exact Modular Diffusers container dragged from the
left catalog first materializes as a V2 fragment; when dropped into an
expanded compatible Block, its complete ordinary subtree is copied, rebased,
and flattened into that root's effective graph. No nested Cluster/User node is
persisted, and its immutable source definition/path/scope remains hash-bound.
Nested composites, incompatible bindings, arbitrary
external crossings, and removal of a connected public port fail visibly before
mutation. A compatible replacement for a preview or sealed-control owner uses
an identity-preserving path: the protected semantic node ID and immutable
binding remain unchanged, every referenced field must retain its type and
direction, previews must retain their media/display role, and stale preview
media/task state is cleared. Arbitrary crossing uses the explicit flow
disconnect → move → Configure Interface → reconnect; the editor never invents
a public boundary from topology.

Configure Interface edits ordered inputs, outputs, and body controls in the
workflow instance. Binding candidates come from the effective internal graph;
the validator checks node/field existence, direction, value type, stable port
identity, shared input/control binding, control order, interface hashes, and
sealed controls. An edge-impact preview disables Apply when a connected port
would be removed. Save-as-new/update promotes the exact effective graph and
effective interface into the user-owned reusable definition; registered source
definitions remain immutable.

The same editor reorders entries and manages the additive `mirrorBindings`
contract for public inputs and editable controls. It offers only compatible,
non-duplicate internal consumers, writes mirrors in canonical order, does not
offer output fan-out, and keeps sealed-control mirrors read-only.

Interface relabel/reorder preserves existing mirror bindings when the primary
binding is unchanged. Explicit primary rebinding clears them until the user
declares the new complete fan-out. Replacement, deletion, sealed-control
checks, execution export, and interface hashing inspect the primary and every
mirror together; a partial or divergent fan-out fails closed.

The implemented pure V2 canvas projector/controller is
`MoDiff-client/src/studio/blockRuntimeV2.ts`. Its React Flow roots, controls,
connector views, child nodes, bridge edges, copy-on-write reducers, and
execution expansion are derived from one embedded `BlockInstanceV2`; they are
not additional persistence contracts. `normalizePersistedFlowState` in
`MoDiff-client/src/stores/useFlowStore.ts` invokes its persistence
canonicalizer for V2 roots. The runtime fails closed for malformed or stale
projections, missing declared bindings, unsupported node/handle/type semantics,
duplicate identities, and projection-ID collisions. Its current 24 focused
tests cover single-authority persistence, projection validation, mirrored
value/edge fan-out, root-to-root fan-out, and identical collapsed/expanded
execution expansion.

The schema, backend definition store, registered compiler, capability resolver,
pure runtime/projector, and V2 persistence canonicalizer are implemented.
Already-V2 roots also render through the `BlockNode` React Flow entry and one
shared `BlockNodeFrame`, with V2 controls, connector trays, resize behavior,
expansion, and refresh projection derived from the embedded instance. Public
connector lookup, connection type/color handling, pane drop, connection
mutation, connection status, and signal propagation also consume the explicit
V2 boundary instead of a second root-parameter schema. External connections
remain attached to the durable root; projection children are restricted to
same-instance internal edges.

The root's public input/output trays stay mounted when a Block is expanded.
Expansion does not retarget durable external edges to replaceable projection
children; it adds internal nodes and bridge links while the same stable root
handles remain available for surrounding-workflow composition.

API export and run readiness now expand already-V2 roots into the same concrete
internal graph for collapsed and expanded views. Run-target resolution maps a
root to its primary (or first declared) preview child, and malformed V2 graphs
produce a blocking `composite_execution_graph_invalid` issue instead of
leaking a wrapper into backend execution. Matching WebSocket progress resolves
back to the durable collapsed root, while a generated `update_value` for an
exact declared preview binding updates only that instance's preview media,
task, and status. It never writes an output into root `data.params`, a reusable
definition, sibling instances, or graph undo history. Registered catalog
insertion is now V2 for all 90 exact admissions in the live route table. Fresh
insertion fetches one precompiled, hash-pinned definition from
`/huggingface/registered-block-v2`; it does not create a hidden transient
compiler graph, run field actions, load a model, or access the Hub. The legacy
dynamic-field compiler is retained only behind the explicit V1 recovery
boundary. Catalog-only definitions are structurally insertable through the
same renderer but carry no execution or Auto authority, and a direct
route-mismatched executable insertion fails before creating a durable root.
Routed V2
instances use the instance-scoped Auto authority contract described below;
structurally or publicly customized instances remain independently runnable in
Expert/manual mode but fail closed in Auto. The catalog is not considered
broadly integrated until every exact admission passes that same compiler and
boundary gate. All three V2 persistence choices are implemented, including
registered-update rejection, rollback/race handling, target-only rebasing, and
click/drag reinsertion of saved V2 User Nodes. The validated instance-only
effective-interface contract and Configure Interface editor are now wired. A
mocked real-pointer browser lifecycle covers compatible replacement,
incompatible atomic rejection, public-edge adoption, explicit interface mirror
fan-out, internal/external reconnection, move-out through an existing public
port, undo/redo, Save/refresh, and re-expansion. Preview- or sealed-control-owner
replacement follows the stricter identity-preserving compatibility contract;
it never rebinds an immutable preview or sealed control to the dropped node's
identity.

A move-out gesture records the source Block before replacing its projected
child with an ordinary top-level node. For the remainder of that pointer
gesture, target discovery excludes only that source Block (including its
legacy User Node, V2 root, and projected-child views). This prevents the newly
materialized node from being immediately adopted back into the Block it just
left, while preserving direct move-out-and-drop into a different expanded
Block. The complete transition remains one undoable copy-on-write operation.

Expert/manual readiness preserves the issue's declared blocking policy. A
model, environment, hardware-fit, package, backend, or media finding
deliberately demoted to a non-blocking Expert warning must remain visible and
actionable in Graph Fix through its explicit **Models**, **Setup**, or
**Gallery** route. It must not disable **Run**, and Graph Fix must not silently
install, repair, or select anything. A malformed concrete V2 execution graph
remains a blocking `composite_execution_graph_invalid` error in Expert mode.

An explicitly required V2 media boundary bound to an empty file picker without
an enabled incoming producer is likewise mechanically incomplete:
`block_media_input_missing` remains blocking in Expert. The client checks the
resolved execution field (including defaults and mirrored/nested bindings), not
only the collapsed card. It targets the visible leaf or owning Block and its
field when available. **Fix → Open required input** is navigation only; it never
fabricates a mask, chooses a file, mutates the saved graph, or changes the
definition hash. Optional/disabled inputs and satisfied connections are excluded.
This check does not claim file-existence, conditional-state or tensor-shape
validation; those retain their existing backend and readiness contracts.

See the
[composite-node contract](composite-node-contract.md)
for the normative `BlockDefinitionV2`/`BlockInstanceV2`, hashing, copy-on-write,
migration, and schema-maintenance rules.

### Legacy composite inventory and Block V2 migration

The backend retains the deterministic, read-only operator inventory for the
JSON stores used by the workflow and User Node APIs:

```bash
./scripts/with-runtime-env.sh ./.venv/bin/python \
  scripts/inventory_legacy_composites.py --data-dir /path/to/data
```

It inspects only `user-workflows/*.json` and `studio/blocks/*.json` beneath the
selected data directory and prints JSON to stdout. `--compact` prints canonical
one-line JSON. `--fail-on-errors` prints the same complete report and exits 2
when any error-level issue is present. The CLI has no output-file option and
the inventory module itself remains read-only.

The current report contract is:

```json
{
  "schemaVersion": 1,
  "kind": "legacy_composite_migration_inventory",
  "mode": "read_only_dry_run",
  "boundary": {
    "readsSavedWorkflowJson": true,
    "readsReusableBlockJson": true,
    "writesFiles": false,
    "convertsRecords": false,
    "deletesRecords": false,
    "mergesRecords": false,
    "authorizesRecovery": false,
    "containsPromptAndParameterValues": true
  },
  "sourceLayout": {
    "workflows": "user-workflows/*.json",
    "reusableBlocks": "studio/blocks/*.json"
  },
  "summary": {},
  "workflows": [],
  "reusableBlocks": [],
  "issues": [],
  "reportHash": "sha256:..."
}
```

Each workflow report inventories legacy Cluster roots/derived children, V1
`userBlockSnapshot` roots/children, already-V2 roots/projections, and ambiguous
mixed-authority records. Composite entries retain IDs and source references,
prompt/parameter values, overrides and V2 instance values, canvas size and
position, persisted presentation, declared/projected ports and bindings,
derived-child IDs, external edge endpoints/handles, and reusable-definition
resolution. Reusable block entries classify V1 versus V2, include graph
node/edge IDs and counts, ports, prompts, parameters, source ancestry, and the
strict V2 validation outcome. Summary counters, sorted issue records, source
SHA-256 values, and `reportHash` support deterministic review.

The scanner rejects symlink sources, bounds file counts and byte sizes, parses
strict UTF-8 JSON without non-finite constants, and reports malformed or unsafe
records. It does not scan the registered catalog; those references are marked
external. A matched User Node record is informational because the embedded
workflow snapshot remains the later migration authority. Ambiguous/missing
references and malformed topology require human review.

Reports contain persisted prompt and parameter values. Treat stdout and any
operator-created redirection as sensitive plaintext. The report is not a
backup, executable readiness evidence, conversion authority, or permission to
delete or merge records. The inventory implementation remains
`modiff/composite_migration_inventory.py` with non-mutation fixtures in
`tests/test_composite_migration_inventory.py`.

`GET /studio/composite-migrations/preview` builds a separate deterministic
conversion plan from the current exact source bytes. It returns a
`migrationId`, `planHash`, inventory/source-set hashes, candidate dispositions,
and before/after hashes for each file that would change. It writes nothing and
does not return prompt or parameter values. The preview converts only the
parts whose meaning is complete:

- V1 reusable User Node definitions use the same additive conversion rules as
  `migrateUserBlockDefinitionV1` in the client. Definition IDs, materialized
  boundary ports/bindings, graph nodes and edges, control defaults, preview
  bindings, and origin provenance feed the synchronized V2 hashes.
- V1 workflow instances retain the root ID, current input/control values,
  root position and size, internal node IDs/layout/data, effective internal
  topology, and external edge IDs. An external edge attached to an expanded
  child is rebound to the same declared public root port. Missing or ambiguous
  bindings block that workflow conversion instead of dropping an edge. Every
  newly persisted instance includes a materialized `effectiveInterface` equal
  to its migrated definition boundary/controls and the exact synchronized
  `block-interface-v2-*` base/effective hashes; it does not depend on the
  client's additive legacy-read fallback.

`BlockInstanceV2` may additionally contain `routeSelection` schema v1 for a
generic registered model selector. The active `definitionSnapshot` remains one
exact immutable route. `inactiveDrafts` are bounded non-recursive snapshots of
other immutable registered definitions and their workflow-local values,
effective graph/interface, and internal layout; they cannot carry an instance
ID, preview/task state, or authority receipt. Client and backend validators
reject selected-route duplication, key drift, mutable/user definitions,
recursive fields, unknown fields, and invalid nested hashes.

The shared Block renderer offers three explicit outcomes when the active route
has workflow-local customization: cancel, keep the exact active route as an
inactive workflow draft and switch, or save the active effective
graph/interface/values as a new User Node and then switch. The save-and-switch
operation writes the reusable User Node first, verifies the acknowledged bytes
and workflow operation context, and leaves the canvas instance byte-identical
until that save succeeds. It never overwrites a registered definition. Route
switching then clears previews and execution/resource authority and compiles
the selected immutable route normally. Only the selected route expands into
the executable node map; inactive drafts may remain in the separately stored
workflow snapshot for reproducibility.

- Legacy registered Clusters are listed as blocked by the default GET. The
  backend will not infer an executable definition from presentation children.
  Each blocked candidate includes the backend-computed `sourceSha256` and
  `legacyCompositeHash` needed to bind a client compiler witness to those exact
  saved bytes; the default request still returns no prompt or parameter values.
  `POST /studio/composite-migrations/preview` accepts only
  `{"compilerSupplement": ...}` and can mark a Cluster convertible when its
  exact registered compiler output passes every source, identity, pin,
  topology, interface, value, layout, and external-edge receipt below.
  Already-V2 records are unchanged.

The compiler supplement is versioned independently:

```json
{
  "schemaVersion": 1,
  "kind": "registered_cluster_v2_compiler_supplement",
  "compilerOutputs": [
    {
      "sourcePath": "user-workflows/example.json",
      "sourceSha256": "sha256:...",
      "conversions": [
        {
          "legacyInstanceId": "cluster-root-id",
          "legacyCompositeHash": "sha256:...",
          "admissionId": "diffusers.cluster-admission:...",
          "compiledDefinitionContentHash": "block-definition-v2-...",
          "compiledDefinitionCanonicalSha256": "sha256:...",
          "blockInstanceV2": {},
          "ownedNodeMappings": [],
          "portMappings": [],
          "valueMappings": [],
          "previewMappings": [],
          "absorbedInternalEdgeIds": []
        }
      ]
    }
  ]
}
```

Outputs and conversions must be unique and canonically ordered. The source
SHA-256 and `legacyCompositeHash` bind the compiler output to exact reviewed
bytes. `blockInstanceV2` is strictly normalized by the backend, must keep the
legacy root ID/position/size/expanded state, must use an immutable registered
definition, must not contain a structural fork or carried execution authority,
and must match both entries in
`REGISTERED_BLOCK_V2_DEFINITION_PINS`: the public content hash and canonical
SHA-256. Its manifest definition/revision/hash and admission ID must also equal
the legacy Cluster receipt.

`ownedNodeMappings` maps every derived legacy projection node one-to-one to a
semantic graph node and receipts its exact internal layout. `portMappings`
binds every legacy public or externally connected endpoint to an explicit V2
boundary port by semantic node/field binding, never by label. `valueMappings`
must account exactly once for every durable persisted root/child parameter
value and both legacy override stores; each destination value must compare
equal. A legacy parameter declared with `display: "output"` is not a durable
input value and MUST NOT be copied into `values` or graph parameters. A
non-null output media reference instead requires one exact `previewMappings`
entry whose V2 preview binding has the same `mediaReference`; absent, duplicate,
or value-changing preview receipts block the conversion. Null output values do
not require a receipt.
`absorbedInternalEdgeIds` must exactly list the projection-only internal edges
that the embedded V2 graph replaces. All unrelated nodes and edges remain
unchanged; every crossing edge retains its edge ID and outside endpoint while
the owned endpoint is rebound to the declared root port. Missing, duplicate,
stale, ambiguous, unpinned, or value-changing receipts remain visible blocked
candidates. Preview responses expose hashes and dispositions, never the
supplement's prompts or parameter values.

A collapsed legacy Cluster may persist root port or preview metadata whose
execution child is intentionally absent from the saved snapshot. In that one
case, both client and backend reproduce the historical child ID from the root
ID and an exact, unique pinned V2 `semanticRole`; they never infer a target
from a label, node order, pipeline class, or model family. A missing or
duplicate semantic role remains blocked.

`POST /studio/composite-migrations/apply` is the only apply route. A caller
must copy the exact preview identity and literal confirmation:

```json
{
  "migrationId": "block-v2-migration-0123456789abcdef01234567",
  "planHash": "sha256:...",
  "confirmation": "APPLY_BLOCK_V2_MIGRATION",
  "allowBlockedCandidates": true,
  "compilerSupplement": {}
}
```

The server recomputes the plan under the shared workflow/User Node persistence
lock. Stale source bytes return `409`; missing authority returns `403`.
`allowBlockedCandidates` is required when a reviewed plan contains blocked
Cluster or malformed candidates and means “apply only the explicitly listed
safe targets,” not “convert the blocked records.” No route silently deletes,
renames, or merges a record. When the preview used a compiler supplement, apply
must resend the exact supplement; omitting or changing it recomputes a different
plan and returns `409` before any journal or workflow write.

The Setup → Advanced diagnostics migration card has two supported supplement
paths. **Generate exact supplement** first refreshes the backend preview,
reads the referenced saved workflow documents, and runs the same hidden
registered Block V2 compiler/finalizer used by catalog insertion. It preserves
the generated JSON for inspection, POSTs that exact parsed object for a second
read-only preview, and resends the identical object only after explicit Apply
confirmation. Progress and cancellation are visible; a workflow switch aborts
the generation, compiler transients are always removed, and dirty workflow
tabs warn that generation uses saved backend bytes rather than unsaved canvas
state. The JSON textarea remains available for an externally produced exact
supplement. Neither path auto-applies.

Visible generation accepts either an exact-current receipt or one exact
checked-in historical semantic-equivalence authority. The authority ledger is
`data/legacy-cluster-semantic-equivalence-receipts.v1.json`; it is data-only,
strictly hashed, and currently intentionally empty. No receipt was inferred or
manufactured for the saved historical instances.

Each future receipt has this exact semantic shape (hash values abbreviated):

```json
{
  "id": "legacy-cluster-equivalence:...",
  "historical": {
    "manifestDefinitionId": "...",
    "libraryRevision": "40-character commit",
    "manifestContentHash": "sha256:...",
    "executionAdmissionId": "...",
    "studioExecutionSpec": {
      "id": "...",
      "contentHash": "...",
      "executionProfileId": "..."
    },
    "executionGraphHash": "sha256:...",
    "interfaceHash": "sha256:..."
  },
  "destination": {
    "manifestDefinitionId": "...",
    "libraryRevision": "40-character commit",
    "manifestContentHash": "sha256:...",
    "executionAdmissionId": "...",
    "blockDefinitionId": "...",
    "blockDefinitionContentHash": "block-definition-v2-...",
    "blockDefinitionCanonicalSha256": "sha256:...",
    "executionGraphHash": "block-graph-v2-...",
    "interfaceHash": "block-interface-v2-..."
  },
  "review": {
    "decision": "semantic_equivalent",
    "issuer": "...",
    "reviewedAt": "offset ISO-8601 timestamp",
    "notes": "..."
  },
  "receiptHash": "sha256:..."
}
```

Receipt IDs, receipt hashes, and historical tuples are unique. Multiple
independently reviewed historical identities may bind to the same exact
destination. Both receipt and ledger hashes cover the complete review body. The
client receives only a value-free authority summary, selects the exact pinned
destination route, compiles in an isolated transient using destination
authority, and adds only `{receiptId, receiptHash}` to the per-instance
supplement. The backend reloads the checked-in receipt and verifies its exact
historical manifest/admission/Studio-spec tuple plus the destination manifest,
`BlockDefinitionV2` content/canonical hashes, graph hash, and interface hash.
It then applies the existing exhaustive per-instance node/value/port/preview/
topology mapping checks. A receipt is review authority, not mutation authority.
The UI renders the old-to-new hash bindings, issuer, timestamp, and notes as a
read-only diff; Apply still requires the literal confirmation and the exact
supplement, and rollback still restores the byte-exact journal backup.

A historical manifest without a reviewed archived definition/equivalence
receipt and a Cluster with no execution receipt remain unchanged with explicit
diagnostics. The client never aliases an old manifest to a current route by
name. The final backend preview remains the source-byte,
canonical-definition-pin, mapping, and topology authority. The read-only
inventory CLI does not produce conversion authority and MUST NOT be used as a
substitute.

The read-only 2026-09-02 local inventory currently contains 375 legacy
registered Cluster instances across 102 immutable manifest identities.
Twenty-one instances match two current manifest/admission identities and
their Studio execution-spec tuples exactly. Of the remaining 354 instances,
343 retain complete admission plus Studio execution-spec identities and 11 do
not. A subsequent byte-exact retained-artifact review recovered seven complete
historical definition bodies: six bodies have exact saved admission/Studio-
spec agreement for 42 instances, while the HunyuanVideo 1.5 body covers three
instances but has no historical execution admission. The read-only audit now
classifies the six execution-complete identities as archived-manifest exact;
312 instances across 94 identities still require historical evidence. The two
newly historical Qwen instances require a separate reviewed mapping or
equivalence receipt after the current Qwen route reseal.

The schema-v4 recovery audit records the evidence axes independently instead
of collapsing them into one generic blocker. For every immutable identity it
reports the current-catalog comparison, embedded-manifest completeness,
execution-receipt completeness, presentation-projection counts, registered
archive/equivalence status, recovered Studio-spec partial evidence, precise
missing-evidence codes, and safe next actions. It still returns no workflow
path, instance ID, prompt, or parameter value. In the current local source
review:

- all 375 roots embed only `{id, libraryRevision, contentHash}` and zero embed a
  complete canonical definition body;
- 364 roots retain a complete admission/Studio-spec tuple, while 11 roots
  across three identities retain neither;
- nine expanded roots retain 63 presentation children, but those children do
  not authenticate the original boundary, conditionals, or execution graph;
- `data/studio/composite-migrations/` is absent, so there are zero migration
  journals and zero byte backups to inspect;
- the checked-in semantic-equivalence ledger contains zero receipts;
- the checked-in archived-definition ledger retains seven canonical bodies,
  registers six bodies for the read-only audit, and retains HunyuanVideo 1.5 as
  body-only with the explicit reason `historical_execution_admission_absent`;
  and
- none of the original 99 historical content hashes occurs in either Git history. The
  exact 3,334,820-byte 2026-08-24 live node-library response
  (`sha256:cddf3bd841f7243a3757883c1fba42d78b404cf6bc78b7b4893365db5d07ba91`)
  contains none of them. Seven complete bodies instead survive in later
  retained local live-node-library transcript records dated 2026-08-25 through
  2026-08-29. The checked-in ledger stores only their relative transcript
  record locations, byte counts, SHA-256 receipts, and public definition
  bodies—not raw transcript contents. Its complete canonical receipt is
  `sha256:dd57906b8ae746ff1d74cda1b8e1c145c1b589cbbf0d218ab3011e705db47a90`.

Two exact, ignored frontend qualification captures also retain 18 distinct
historical Studio execution-spec bodies. Their checked-in, SHA-256-wrapped
partial-evidence ledger matches 20 immutable manifest identities, 21 exact
manifest/admission/Studio-spec tuples, and 65 saved instances. The extractor
reads only `/nodes/studioModelCapabilities/*/studioExecutionSpecs/*`; it does
not copy full browser state, workflow names/paths, instance IDs, prompts,
parameter values, or media into Git. Each recovered body's historical
`studio-spec-v1-*` self-hash is rechecked, but that 32-bit FNV receipt is weak
integrity evidence—not manifest, artifact, compiler, execution, or semantic-
equivalence authority. The separate partial-review ledger is initially empty
and permits only `verified_partial_evidence` or `rejected_evidence`; either
decision remains explicitly non-authorizing.

The original 99 historical identities have a current catalog entry with the
same definition ID and upstream library revision but a different manifest
content hash. The resealed current Qwen route adds one more non-current saved
identity covering two instances. That overlap is useful review context, never
compatibility authority.
The six registered archived bodies improve the read-only evidence disposition;
they do not themselves provide mutation authority. Three checked-in compiler
mappings cover 15 of the 354 non-current instances across three immutable
identities. Those instances are mapping-ready for exact supplement generation;
the remaining 339 instances across 97 identities are still blocked. All 354
workflow instances remain byte-unchanged until the existing preview/compiler-
supplement/apply path receives exact per-instance preservation evidence and an
explicit Apply confirmation. This limitation does not block the 49
valid V1 reusable User Node definitions or their 46 workflow instances, whose
complete embedded graphs are handled by the additive V1-to-V2 migration.

Historical compiler mappings use the independent, strictly validated
`data/legacy-cluster-compiler-mappings.v1.json` ledger. A record binds one
registered archived body and its exact manifest/admission/Studio tuple to one
exact current manifest/admission and BlockDefinitionV2 content, canonical,
graph, and interface identity. Duplicate identities, archive drift, unknown
records, destination drift, and altered mapping hashes fail closed. The client
compiler supplement carries only the reviewed mapping ID/hash; preview and
Apply resolve the checked-in record again and require the generated V2 graph
and interface to match it exactly. Mapping authority is mutually exclusive
with semantic-equivalence authority. It does not bypass explicit preview,
literal Apply confirmation, byte backup, refresh persistence, recovery
journaling, or rollback. The ledger currently contains three exact mappings:
Wan 2.2 TI2V 5B, MiniMax Music 3, and Transformers CTC speech recognition.
They cover 15 saved historical instances, which are now eligible for an exact
compiler-supplement preview. Qwen and two SDXL mappings remain blocked until
historical instance values are proven not to alter the independently compiled
current destination schema; Hunyuan remains body-only.

For archived compiler mappings, every preservation mapping must target
`BlockInstanceV2.values`. A historical value is not allowed to target a graph
parameter, alter `definitionSnapshot`, or produce an `effectiveGraph` different
from the frozen registered definition graph. This keeps prompts and compatible
parameters instance-local and prevents one historical Cluster from publishing
dynamic schema for another instance. Values without an exact declared current
input/control target fail closed. Qwen and the two SDXL routes require this
clean-current-definition plus separate-value-adapter flow before their pending
mappings can be reviewed.

`scan_registered_cluster_recovery_audit()` exposes the same distinction as a
deterministic schema-v4 aggregate report without workflow paths, instance IDs,
prompts, or parameters. Its summary adds mapping-eligible instance/identity
counts and remaining-blocked historical instance/identity counts. These are a
fail-closed, disjoint accounting of all non-current historical instances:
currently `354 = 15 mapping-ready + 339 still blocked`. Mapping presence alone
never authorizes conversion or workflow mutation. A complete archived node-library definition may be
supplied to that audit. By default it loads only the six execution-complete
bodies from `data/legacy-cluster-archived-definitions.v1.json`; the seventh
body-only record remains non-registered and non-convertible. An embedded body
is reported as unreviewed and does not change recoverability until explicitly
registered. A historical content hash, current definition with the same name,
or expanded presentation projection never changes recoverability.
`GET /studio/composite-migrations/recovery-audit` returns this read-only report.
Its `partialStudioSpecEvidence` section exposes only validated matched public
spec bodies and source byte receipts, while every evidence/review record and
the top-level boundary state `authorizesConversion: false`. It is not accepted
by migration preview, compiler supplementation, Apply, rollback, or semantic-
equivalence validation.

Each `identities[]` entry contains exact `executionTuples[]`. A tuple's
`recoveredStudioSpec.status` is either `missing` or
`self_hash_valid_partial_evidence`; its `manualReview.status` is
`evidence_missing`, `unreviewed`, `verified_partial_evidence`, or
`rejected_evidence`. Reviewed rows include the checked-in review ID, reviewer,
timestamp, notes, and hash. These fields never change the identity's existing
`disposition`. The summary separately reports recovered body, manifest-
identity, exact execution-tuple, and instance counts plus verified/rejected
partial-review tuple counts. `localEvidence` reports the complete checked-in
ledger counts and hashes even when a body has no matching saved instance;
`partialStudioSpecEvidence` contains only bodies and reviews matched by the
current inventory.
The separate `huggingface-cluster-catalog-gates.v1.json` ledger binds all 28
currently catalog-only definitions to seven exact artifact/legal/runtime
reviews. Its eligible route count is zero; it is evidence for keeping routes
closed, not a substitute for an execution admission.

Run both read-only audits without writing a report file:

```bash
.venv/bin/python scripts/audit_huggingface_cluster_backlog.py --data-dir data
```

Reproduce the bounded Studio-spec evidence JSON from retained local captures
without writing repository files:

```bash
.venv/bin/python scripts/extract_legacy_cluster_studio_spec_evidence.py \
  --data-dir data \
  --source frontend-capture-2026-08-24-sdxl=/path/to/inserted-state.json.gz \
  --source frontend-capture-2026-08-25-smollm2=/path/to/configured-state.json.gz \
  --compact
```

Both gzip byte sizes and compressed/uncompressed SHA-256 receipts are pinned;
unknown, changed, oversized, malformed, or symlinked captures fail closed. The
command emits canonical JSON to stdout only. Raw captures remain ignored and
must not be committed.

A historical compatibility receipt must pin the complete source tuple
(`definitionId`, library revision, manifest hash, admission, Studio execution
spec/hash, and execution profile) and its destination `BlockDefinitionV2`. It
must be accompanied by an exact compiler supplement that records semantic
node, value, port, preview, and topology mappings and passes representative
persistence and execution tests.
Presentation children, matching labels, matching model IDs, and a current
catalog definition are never migration authority. A self-contained
materialized legacy graph may instead be preserved as a non-registered User
Node after a strict completeness check; a missing-receipt or incomplete
instance stays fail-closed.

Before the first replacement, the backend saves the exact original bytes for
every target below
`data/studio/composite-migrations/{migration_id}/backups/` and records all
before/after hashes in `manifest.json`. Same-directory temporary files and
atomic replacements are used per target. An identical completed apply is
idempotent. For supplemented conversions, the manifest also records the
value-free supplement hash and exact compiler identity/node/edge absorption
receipts; idempotent apply still requires that same supplement. An interrupted
multi-file apply is reported for recovery rather than resumed implicitly.

`GET /studio/composite-migrations` lists transaction status and
`GET /studio/composite-migrations/{migration_id}` reports each target as
`source`, `applied`, `missing`, or `conflict`, plus an aggregate `applied`,
`rolled_back`, `interrupted`, or `conflict` state. Rollback requires:

```json
{
  "confirmation": "ROLLBACK_BLOCK_V2_MIGRATION"
}
```

sent to
`POST /studio/composite-migrations/{migration_id}/rollback`. Rollback verifies
every backup and current target hash, is idempotent, and refuses to overwrite
an independently changed or missing file; there is no force option. A rolled
back plan can be applied again with the same explicit authority after its
sources are revalidated.

Setup → Advanced diagnostics now contains the recovery/preview UI. It strictly
validates every preview, candidate, exact target path, hash, journal, target
state, and mutation receipt before display. Preview/list requests are GET-only
and never apply automatically. Apply opens an explicit review dialog showing
the exact target and blocked paths; it remains disabled until the operator
types `APPLY_BLOCK_V2_MIGRATION` and, when blocked candidates exist, separately
opts into converting only the listed safe targets. Rollback first refreshes the
exact journal and requires `ROLLBACK_BLOCK_V2_MIGRATION`; there is no force
control. HTTP `403`, stale-plan/state `409`, and backend validation failures
remain visible in the card and notification, and preview plus journal state is
refetched after every successful action. Mocked client tests exercise the
parsers, request bodies, error messages, review gates, exact-path rendering,
and recovery list without invoking a real migration. A disposable browser test
covers generate → final preview → Apply → browser refresh → list/status →
rollback against a dedicated loopback backend and a temporary exact copy of one
mapping-ready single-root workflow. It verifies the original SHA-256 before
Apply and byte-for-byte equality after rollback; the source data directory is
never served or mutated. Run it from `MoDiff-client` with
`npm run e2e:migration:isolated`. Backend
registered-Cluster compiler handoff, validation, application, backup,
rollback, and HTTP coverage are complete. Transaction logic is in
`modiff/composite_migration.py`; focused conversion, transaction, conflict,
rollback, HTTP, and storage-lock tests are in
`tests/test_composite_migration.py` and
`tests/test_composite_migration_server.py`; the client contract/UI tests are in
`MoDiff-client/scripts/composite-migration-ui.test.mjs`,
`MoDiff-client/scripts/registered-block-v2-insertion.test.mjs`, and
`MoDiff-client/tests/e2e/studio-mocked/studio-mocked.spec.ts`.

`GET /model_capabilities` publishes reviewed but unqualified generic adapters
under `experimentalCapabilities`. A record whose `qualificationStatus` is
`contract_only` identifies one exact registered Diffusers pipeline class and
execution kind, its generic `backendPath`, exact `runnableModes`, reviewed
upstream workflow contracts, backend-owned parameter aliases, and mode input
contracts. Immutable `defaultRepo`/`revisionCandidates` appear only after a
separate artifact admission; pure upstream contract discovery deliberately
omits them.
It also reports `autoEligible: false`, `templateEligible: false`, and
`galleryEligible: false`.

Contract-only means that the loader/action and reviewed state-flow or fake-call
contract, as applicable, are present; it is not evidence of a completed model
run. These records have no
`executionProfiles` or `optionalRuntimeRequirement`, do not enter the primary
supported `capabilities` list, and cannot be selected by Auto. Expert users can
still inspect the same generic node fields from `/nodes`. Templates, resource
qualification, live media, and Gallery publication require later graph and
remote qualification gates.

### Generic operations and pipeline coverage

`GET /model_capabilities` publishes `operationContractSchemaVersion: 3`,
`operationContracts`, `pipelineSupportSchemaVersion: 1` and `pipelineSupport`.
These project the existing generic Modular configs, reviewed workflow adapters,
standard image/video/audio/rendered-3D adapters and optional-runtime profiles.
They do not add runtime actions or an alternate graph executor.

An explicitly selected, exact reviewed evaluation installation can additionally
publish `evaluationAuthoring`. This separate object has `schemaVersion: 1`,
`scope: "expert-authoring"`, `autoEligible: false`, `templateEligible: false`,
`galleryEligible: false`, `executionProfiles` and `pipelineSupport`. The arrays
contain only the evaluation contract's selected private, unqualified profiles
and their exact registered pipeline/task rows. Profiles retain `public: false`
and `live_proof: false`; repository revision sidecars use the same immutable
catalog binding described below. Each profile must match one private capability
with the same model and default repository, and cannot replace a pipeline with
public execution profiles. Search filters retain only matching model records
and their profile/task links; no matching evaluation profiles means no namespace.

The complete selected wheel and installed file census are verified before this
projection. Invalid runtime, profile or task metadata fails closed. Ordinary
release setup omits this object. It does not modify public execution profiles,
runtime aggregates, Studio specifications, Auto, templates or Gallery eligibility.
Clients may use it for explicit Expert graph authoring only. The ordinary starter
and executor still revalidate the selected profile, immutable artifacts, runtime
and resources. Discovery constructs no model/node, installs nothing and downloads
nothing; this metadata is not live model or hardware proof.

Image-producing execution profiles additionally publish `repository_revisions`
when their declared `default_repo`, `fallback_repo` or `compatible_repos` have
reviewed immutable catalog pins. This optional array contains at most 32 exact
`{"repo": "publisher/model", "revision": "<40 lowercase hex characters>"}` pairs,
with one entry per repository. Mixed-modality profiles qualify when a declared
mode produces an image. Other media profiles receive the same sidecar only when
an explicit reviewed adapter-authoring policy matches their output kind.
Unknown repositories and unrelated catalog artifacts earn no pair.
The same pairs appear in each capability's `executionProfiles` and the root
`diffusersExecutionProfiles` list. Select the pair for the actual profile and
repository; the legacy flat `revisionCandidates` display list cannot establish
that binding. `artifactSelections` retains its existing download-selection
contract. These pairs do not enable LoRA support, Auto, execution, live proof or
template/Gallery qualification; those existing contracts still apply.

An explicitly reviewed execution profile may additionally publish the optional
`adapterAuthoring` object. Its six required fields are `schemaVersion: 1`, `mediaKind` (`"image"` or `"audio"`),
`adapterNodeKey`, `tasks`, `maxOwnedAdapters` and `repositoryRevisions`. Tasks and
repository pairs are bounded and unique; each pair must agree with that profile's
current immutable catalog pin. The owned-row maximum is an integer from 1 to 32
for images and exactly 1 for the current direct audio transport.
A policy may also include a nonempty `requiredControls` object with at most 32
registered loader-control names. Names use lowercase identifier tokens up to
64 characters and exclude prototype keys. Values are exactly Boolean, `null`,
or trimmed, nonempty strings up to 128 UTF-16 code units; numbers, control
characters, and Unicode line/paragraph separators are refused. An absent map
preserves the six-field policy. A malformed or empty present map fails closed.
Publication verifies the declared controls against the current registered
loader metadata without constructing a node. Native adapter permission joins
`modules.ModularDiffusers.Lora` to `ModelsLoader` on `modular-diffusers`;
direct image permission joins `modules.DiffusersImage.LoadAdapter` to
`LoadPipeline` on `direct-diffusers-image`. Direct audio permission joins
`modules.DiffusersAudio.LoadAdapter` to `LoadPipeline` on
`direct-diffusers-audio`. Publication also checks the registered audio pipeline
input/output types, action compatibility and task-specific adapter support.

Current conditional policies select only the immutable Super text-to-image
pair and Redux editing pair. Super requires NONE placement, Auto Offload
disabled, CPU weight staging, no quantization/external components, and remote
code disabled. Redux requires effective NONE placement with Auto Offload
disabled, no quantization/prequantized component, and declared `device_map=none`.
The registered pure Diffusers Execution Recipe can override placement and
derive Auto Offload. A non-`none` raw loader `device_map` still takes priority
over the recipe; a recipe `device_map` applies when the raw value is `none`.
Unknown, connected, custom or ambiguous required controls do not earn a grant.
`null` means a registered optional input with no value or schema default,
including the ordinary display-only API descriptor, rather than a generic
equivalence between missing values and `null`. Auto candidates must satisfy
the same declared controls; Auto does not add an otherwise unadmitted NONE
placement or change precision/creative values to satisfy permission.
These controls do not establish readiness, memory fit or live qualification;
Cosmos mandatory safety and its existing delivery checks remain in force.

Separate declarations select `flux-dev:modular`, `flux-schnell:modular` and
`flux-krea:modular` for `text_to_image`; `flux-kontext:modular` for `edit_image`;
and `flux2-klein:modular` for `text_to_image` and `edit_image`. Each uses
`modules.ModularDiffusers.Lora` and only its own dense immutable model pair.
A shared pipeline class does not grant another profile or repository permission.
These declarations exclude compatible FP8/NVFP4 artifacts, Klein Base/KV
profiles and video adapter authoring. `tasks` lists reviewed execution
modes. A differently named authoring task must have an explicit current
model-owner `binding.executionMode` that belongs to both the selected profile
modes and policy tasks; without that field, only the exact task name is checked.

The separate `ace-step-audio:direct` policy permits one owned
`modules.DiffusersAudio.LoadAdapter` row for `text_to_audio`, `audio_variation`,
`audio_continuation` and `audio_repaint`, using only the reviewed ACE XL or
compatible Runware repository/revision pairs. It does not grant permission to
other audio pipelines or establish multi-adapter blending. Editing or replacing
the existing row remains possible at capacity; another Add is refused. Direct
audio adapter branches retain their separate Automatic resource-planning limit.
See [audio workflow stages](audio-workflows.md) for presentation and delivery.

The client joins this policy to the current selected operation, profile, literal
model/revision and registered typed adapter transport before enabling edits.
Absent policy preserves the existing capability/canonical support checks;
malformed or mismatched policy fails closed. Add rechecks the owned-row bound,
while permitted editing/reordering and safe removal keep their ordinary graph
transactions. The policy authorizes authoring separately from aggregate support,
Auto admission, installation, execution, live proof and publication. Imported
workflow metadata cannot replace current backend authority. The runtime still
validates artifacts, adapter compatibility, ownership and resources at execution.

An operation has `pipelineClass`, `task`, `operationId`, `nodeType`, `nodeKey`,
`blockName`, `decomposition`, `support: "declared"`, `workflowId`, `binding` and
`ports`. Identity is `(pipelineClass, operationId, task)`. Task-scoped bindings
are independently authorable; the retained `task: null` declarations describe
individual generic stages without claiming a complete task path.

| Decomposition | Meaning                                                              |
| ------------- | -------------------------------------------------------------------- |
| `block`       | Named upstream Modular stage; `blockName` is non-null                |
| `bundle`      | Existing component or typed media helper; no invented upstream stage |
| `loader`      | Existing Modular or standard loader for this task                    |
| `pipeline`    | Whole-pipeline call without editable Modular stages                  |

Canonical IDs include `diffusion.load_models`, `diffusion.encode_prompt`,
`diffusion.denoise` and `diffusion.decode_latents`. Specialized operations retain
separate identities for prompt rewriting, duration preparation, semantic
conditioning, reference assembly/encoding, media preparation/postprocessing,
video, synchronized video/audio, prediction maps, layer decomposition and
rendered 3D. Rendered 3D produces an orbit video, not a mesh. Reference assembly
uses the existing decoded-media helper, not a new file/URL loading path.

Saved Shap-E text-to-3D workflows can run with the two earlier published task
metadata formats. The backend uses the current field definitions for editing
and checks the connected pipeline's exact model and revision at execution.
Opening or running the workflow preserves the saved file and input settings.

`binding.pipelineClass` identifies the actual implementation. It may differ
from the selected `pipelineClass` for an existing reviewed standard fallback.
`binding.values` contains only the exact lightweight selectors needed by the
existing action, such as `model_type`, `pipeline_class`, `workflow_id` or
`block_path`. Full field defaults and output signals are resolved on demand.
An image model-owner binding may additionally publish `executionMode`, a bounded
lowercase mode identifier of at most 64 characters, when a reviewed task adapter
projects another task name onto an existing execution mode. For example, the
reviewed multi-reference image task uses `edit_image`. This metadata stays
outside `binding.values`, writes no executable parameter, and grants no runtime
route. Clients use the unique current backend owner contract; saved graph hints
cannot supply this authority. A present invalid value fails closed. The paired
client parser accepts this optional v3 extension and retains bindings without it.
Fallbacks retain public execution-profile task limits and reviewed local aliases.
A task with Modular stages retains one coherent Modular loader/stage path;
fallback generators are not mixed with that loader. Saved actions, including
historical aliases such as `GenerateLTX2`, remain executable without duplicate
canonical discovery entries.

Each port retains `name`, original `semanticName`, `direction`, `types`,
`required`, `hidden` and `roles` (`value`, `component`, or `pipeline`). Some
conditioning bundles carry both value and component roles. Output ports are not
required. Hidden fields can carry internal signals or optional controls.
Modular loader ports with no declared component are hidden, while the full
component bundle remains explicit.

The additional `semantics` object contains:

- `kind`: value, media, component, conditioning, latents, state, pipeline or opaque.
- `scope`: actual pipeline identity, or pipeline plus workflow for sealed stage
  state; plain values and decoded media have no model scope.
- `state`: the completed/required preceding stage for sealed workflow state.
- `owner`: `same_loader` for model-owned objects, otherwise `none`.
- `members`: declared component or stage input/output names and upstream types.
  These are descriptions, not inferred tensor dimensions or universal adapters.

Advisory matching rejects incompatible domains, component requirements and
state stages. Model-owned or opaque values still require runtime validation.
Equal socket types, names or shapes never prove cross-family conditioning or
latent compatibility. An unknown representation stays opaque. Existing
preflight and loader/state ownership checks remain authoritative.

Each `pipelineSupport` record carries the reviewed upstream coverage decision,
reason, equivalence targets, declared `upstreamTasks` and task-level bindings.
A task has `execution` (`adapter`, `declared`, `unavailable`), `decomposition`
(`stages`, `pipeline`, `none`), operation/profile IDs, `dependencies`
(`ready`, `blocked`, `unknown`) and exact `runtimeRequirements`.

`adapter` requires existing task operations and a matching loader execution
profile; it does not establish live inference, available weights or adequate
memory. Modular task support comes from reviewed workflow owners, independently
of Studio's narrower curated profile-mode menu. Dependency observation uses the
existing optional-runtime gate, including extra media requirements. A missing
runtime does not erase an adapter. `declared` retains schemas without an
executable profile; contract-only models do not become runnable. An upstream
task name with no exact operation binding remains unavailable even if a related
adapter task has a different name.

The checked `data/diffusers-operation-inventory.v1.json` accounts for all 330
pipeline exports at the pinned Diffusers revision, all declared AutoPipeline
mapping entries (including conditional registrations), and all reviewed Modular
workflow/task entries. Other exports retain `pipeline_call` as their call
surface and the existing explicit review decision. This audits named upstream
surfaces; it does not infer every possible mode from optional `__call__`
arguments. Local adapter aliases remain additional support records.
Regenerate/check without model downloads:

```bash
./scripts/with-runtime-env.sh .venv/bin/python scripts/generate_operation_inventory.py
./scripts/with-runtime-env.sh .venv/bin/python scripts/generate_operation_inventory.py --check
```

Discovery reads checked metadata without constructing nodes or pipelines,
resolving executable blocks, downloading models or installing packages. Query
filtering includes linked model classes and direct pipeline-class matches.
The bounded client parsers reject malformed/duplicate records, invalid support
references and unknown versions. Operation versions 1 and 2 remain readable;
version 1 normalizes `task: null` and `hidden: false`. Older backends may omit the
new catalogs. The version 3 response requires the matching updated client.

`POST /operations/resolve` is a read-only authoring request:

```json
{
  "pipelineClass": "AnimaModularPipeline",
  "task": "text_to_image",
  "operationId": "diffusion.denoise"
}
```

The response is `{ "schemaVersion": 1, "operation": <v3 contract>, "node":
<ordinary /nodes definition> }`. Invalid/unknown selections return HTTP 400.
The exact existing action receives its dynamic fields, selectors, canonical
label and selected loader output signals. This constructs no runtime node,
loads no weights, creates no graph or receipt, and grants no execution permission.
The user can insert the result through the normal graph node factory, connect
it and save it using the existing graph representation.

In Expert's Stages catalog, choose a pipeline and task, then click a canonical
operation to add one ordinary node. Adapter and runtime status remain separate.
Bound implementation entries are consolidated there; Advanced retains raw
nodes and aliases for inspection. Auto's Essentials catalog and existing saved
graphs retain their behavior. Changing picker selections does not change nodes
already on the canvas. In-flight insertion is cancelled when its selection,
active workflow or catalog view changes. Graph-wide changes use the explicit
preview and transaction described below.

`POST /operations/starter` accepts `pipelineClass`, a non-null `task`, and an
optional `executionProfileId` and `repository`, with `authoringRecipeId` available
only alongside an exact profile. No other keys are accepted. The optional identity
selects an exact public profile belonging to that loader and task, including its
reviewed model repository and immutable revision. This distinguishes models that
share a pipeline class (for example FLUX dev and schnell). The endpoint checks
that the resulting ordinary loader values resolve back to that profile; unknown,
unrelated or ambiguous selections fail before any node is constructed.
Omitting the identity preserves the existing pipeline/task defaults.
It returns schema version 1, the selected pipeline/task/workflow ID, `nodes` (each
containing its v3 `operation` and ordinary `node` schema), `edges`, `requiredInputs`, `sharedInputs`
and `upstreamBlocks`. Edges use canonical operation IDs temporarily as `source`
and `target`, and real field names as `sourceHandle`/`targetHandle`. The client
assigns ordinary canvas node/edge IDs at insertion; these authoring references
are never an alternate executable graph format or an execution receipt.

Stage operation ports include explicitly declared wrapper inputs as well as
upstream block inputs, model components and outputs. Wrapper transports remain
outside upstream block argument lists and retain their existing task publication
policy. For example, the optional Qwen component facade is published only for its
reviewed text-to-image task, not unscoped stage discovery or other tasks.
Native starter drafts preserve exact
declared stage-to-stage specification edges, including wrapper binding signals;
they do not infer tensor or conditioning compatibility. A consumed Guider socket
publishes its ordinary helper only when the selected pipeline config declares
guider options. Source and preview suppliers remain ordinary authoring inputs,
and execution still revalidates the complete owned graph before loading weights.

Fresh image templates can additionally select a reviewed `authoringRecipeId`.
The response then adds `authoring`: schema/canonicalization version 1, exact recipe
`id`, `baseSpecId`, `baseSpecContentHash`, permitted `executionProfileIds`, and the
existing Studio `roles`, `edges` and `bindings` tuple formats. `initialValues`
contains only `[role, field, primitive]` literals; it cannot select code, trust,
repositories, revisions or execution identities. `contentHash` uses the same
canonical JSON/UTF-16 FNV-1a procedure as Studio specs with the
`studio-authoring-v1-` prefix. This checksum detects stale authoring data; it is
not a signature or consent to execute external code.

`generic-native-image:v1` resolves one exact native image specification/profile
and derives the effective guidance binding from its actual starter. Retained
recipes separately declare reviewed initial controls and media utility wiring.
The client rejects an unsolicited, missing, mismatched or invalid recipe, checks
its base specification ID/hash, validates ordinary typed fields and connections,
and materializes one ordinary graph through the existing transaction. These
declarations apply only to fresh creation. Opening a saved workflow performs no
migration, and ordinary no-recipe starter requests keep their original shape.

New ordinary image, audio, video and rendered-3D operations initialize visible
controls from the selected profile's reviewed capability defaults. Video defaults
include frame count and dimensions; rendered-3D defaults include frame size.
Audio defaults include duration,
sample rate, steps, guidance and loader precision where declared; inactive
adapter controls keep their existing defaults. This initialization applies only
when creating nodes. Loading saved graphs or refreshing dynamic field metadata
does not replace edited values, and runtime validation still checks their limits.
Playback FPS remains an independent control on the video export node.

A v3 operation can declare `decomposition: "integrated"` and
`nodeType: "integrated"` when its existing action both owns and executes its
model. It is the starter's single model owner, with no synthetic loader or
component edges. The image-upscale binding resolves the existing Spandrel action
and its reviewed immutable file selector. Profile selection validates that exact
binding; it does not add undeclared pipeline/revision fields to the executable
node. Required source media stays explicit, and ordinary graph execution still
rehashes the selected artifact through the existing resolver.

Task-specific Modular operation ports include the reviewed workflow's required
media inputs, even when the reusable node schema makes a socket optional for
other tasks (for example an inpaint mask or a last video frame). The selected
operation and starter therefore agree on required media. This metadata describes
authoring requirements; backend runtime validation remains authoritative.

Connections reuse the reviewed workflow's exact state and component bindings,
including required component ports beyond the minimum admission edges. Shared
seed groups describe stages continuing one generator through native or sealed
state. The client keeps their ordinary values aligned and resolves random mode
once per group/run. Existing runtime seed/state validation remains authoritative;
these relationships are not receipts or hidden execution parameters.
Required auxiliary models and conditioning remain visible as unbound inputs;
standard pipelines remain a loader and whole call. Effective output dimensions
feed the decoder where the generic adapter declares them. This endpoint does
not construct nodes, install packages, download weights or mutate a workflow.
The Developer **Workflows** chooser uses these drafts for task-first model
selection and adds compatible ordinary output nodes from the live registry.
A preview is not execution evidence; missing inputs and runtime/model setup
remain visible. Creating a draft neither downloads nor runs a model.
Unknown/ambiguous selections return HTTP 400. Runtime, artifact, resource and
actual connected-object validation still happen through the existing executor.

When distinct public model identities share a standard loader and pipeline
class, a new operation binds the unique execution profile for the selected
identity and task. This preserves the distinction between a direct pipeline
and its reviewed Modular equivalent at optional-runtime dispatch. It does not
rewrite saved loaders or resolve multiple profiles for the same identity by
guessing; runtime profile and artifact validation still apply.

The client previews model/task changes before applying one history transaction.
Compatible user values and custom nodes survive; unsupported settings are retained
in an advisory annotation outside execution. A changed Python action gets a fresh
runtime ID, avoiding a stale cached field-action instance. Existing Blocks are not
converted; inspection and structural editing remain separate commands. Users
connect the final output to a Preview, Save or Export node to run their draft.

### Studio execution specifications

For migrated exact pairs, `GET /model_capabilities` publishes a
`studioExecutionSpecSchemaVersion: 1` marker, a bounded
`studioExecutionSpecModes` list, and one or more `studioExecutionSpecs` beside
the pair's `executionProfiles`. The mode list must match the specification modes
exactly: claimed modes fail closed when their specification is absent or
malformed, while unclaimed sibling modes remain on the reviewed migration path.
The root response also includes the same specification catalog. Each
specification binds one exact model/mode pair to its execution-profile ID,
loader module/action,
execution path, pipeline class, default repository, generic graph roles and
positions, typed edges, form bindings, ordered dynamic actions, and declared
Auto override fields. `contentHash` is the canonical
`studio-spec-v1-<8 lowercase hex>` checksum of every semantic field.

The server validates every node, parameter, input/output handle, connection
type, binding, and graph component against the live `/nodes` registry before
publishing the response. Unknown, incompatible, duplicate, or disconnected
contracts fail the capability request instead of falling back to a client
recipe. A managed submission includes a bounded
`runtimeHints.studioExecutionSpec` receipt containing exactly
`schemaVersion`, `id`, `contentHash`, and the specification role-to-node-ID
map. Graph admission checks that those exact nodes are executable and that all
declared edges and bindings remain present. The receipt and checksum are
consistency identifiers, not authorization tokens or live-model evidence.

New managed DDPM and Consistency image workflows use the ordinary attention
control. The backend recognizes the exact saved specification receipts for
these two routes and validates them against their original node roles and
wires. The saved attention selection remains explicit in the graph.

New AnimateDiff, AnimateDiff PAG, AnimateLCM, CogVideoX-2B and SanaVideo
text-to-video graphs default to automatic attention, which allows Diffusers
to use its compatible processors. An explicitly selected attention backend
remains part of the recipe. Saved managed receipts and their attention
settings are preserved, including the previous forced policy. In an older
saved video graph, choose Auto if the selected processor rejects forced
attention.

An execution profile may also publish `expert_cuda_policy` with
`schema_version: 1`. This bounded policy declares the CUDA dtypes that Studio
must block, the recommended replacement dtype, the projected offloaded and
resident VRAM budgets, and exact per-quantization resident overrides. The
policy is optional: when it is absent, the client does not infer one from a
model family or pipeline name. Studio consumes it only from the unique
execution profile named by the selected exact specification. Auto admission
continues to use the backend resource plan rather than this Expert-facing
estimate.

An execution profile may additionally publish
`expert_quantization_policy` with `schema_version: 1`. The policy declares the
exact Expert quantization and offload modes plus the generic Modular Diffusers
quantization node and its reviewed component configuration. Studio applies the
policy only when the selected specification names that exact execution profile;
direct execution paths continue to derive their required loader fields from the
specification bindings. Missing, malformed, or registry-incompatible policy
data never falls back to a model-family or pipeline-name rule.

An execution profile may publish `expert_quantization_modes` as a bounded,
unique list drawn from `bnb_4bit`, `bnb_8bit`, `quanto_float8`, and
`torchao_float8`. Studio exposes only those choices for the exact selected
model-and-mode specification; absence means that no Expert quantization
selector is advertised. The client does not infer choices from a model family
or pipeline name. This field proves schema admission, not package delivery or
live qualification. See the [quantization support
matrix](quantization-support.md) for the current app-installable boundary.

An execution profile may also publish `expert_mps_policy` with
`schema_version: 1`, a reviewed `qualification` (`unqualified` or
`experimental`), and a bounded fallback action. Studio presents this advisory
only in Expert mode on Apple MPS and only when the selected exact specification
names that profile. The policy remains non-blocking and is omitted for profiles
without a reviewed MPS advisory.

The current schema-v1 catalog covers the migrated Flux Schnell, Dev, Krea,
Flux2 Klein, Depth, Canny, Redux, Kontext, and Fill image pairs; Wan 2.2 I2V
and TI2V; Wan 2.1 text, video, and color-edit modes; all four LTX condition
modes; all four advertised Wan VACE modes; all four ACE-Step audio modes;
direct Qwen Image and Z-Image text-to-image; Qwen Image Edit direct inpaint,
direct outpaint, and Modular `edit_image`; and Qwen Image Edit Plus Modular
`edit_image` and `multi_image_reference_edit`; Qwen Layered Modular
`layer_decomposition`; and Qwen Image Modular `control_image`. This covers all
39 currently declared execution-profile pairs. Related pairs reuse generic
image, video, or audio topologies while keeping distinct exact profiles,
artifacts, resource policies, form bindings, and receipt identities.

The generic Diffusers image loader's schema-v1 signal also contains the exact
reviewed field overlay for its selected pipeline class and mode. Connected
generic Generate, Edit, Inpaint, and Control Generate nodes validate that whole
signal before updating optional control visibility. Switching the loader value
therefore refreshes the same generic node; clients do not infer image controls
from a model or pipeline name, and a stale or edited overlay fails closed.

ACE-Step text-to-audio,
variation, continuation, and repaint use the generic Diffusers runtime recipe, audio
loader/generator, source-audio loader where required, and audio export nodes;
continuation additionally seals loudness matching and joining. Repaint reuses
the source-audio route with its exact task and range bindings.
The generic ACE repaint adapter replaces only the selected half-open interval
on the requested delivery sample grid, preserving the source waveform outside
that interval and its full duration. When delivery and source rates differ,
the source is resampled before composition. Decoded channels must match and
the generated waveform must cover the complete selected interval. Ordinary
WAV export quantization still applies; this waveform-preservation contract does
not promise byte-identical PCM files or seamless perceptual transitions.
Qwen Image Edit inpaint seals the reviewed direct pipeline, source-image and
mask loaders, generic inpaint node, preview route, and exact form bindings.
Outpaint reuses that reviewed loader and generator while sealing the distinct
generated canvas/mask node and all boundary-placement bindings. Modular Edit
seals the reviewed Models Loader, prompt encoder, source-image VAE encoder,
denoiser, latent decoder, preview, typed route-state edges, and exact dynamic
form bindings issued for `QwenImageEditModularPipeline`.
Qwen Image Edit Plus reuses that reviewed seven-role Modular edit contract for
both advertised modes while publishing a distinct receipt per mode and binding
the `QwenImageEditPlusModularPipeline` profile and immutable default artifact.
Qwen Layered seals its seven-role source-image, prompt, VAE encode, denoise,
decode, and preview route with the reviewed layer-count and resolution bindings.
Qwen Image Control seals an eight-role graph with the pinned Qwen ControlNet
Union component loader, control-image adapter, typed ControlNet bundle, and
route-state chain through denoise and decode. Its Hub selector and immutable
revision are bound independently from the base Qwen Image artifact.
Wan VACE text-to-video seals the reviewed direct VACE profile and shared
quantization, runtime-recipe, video loader/generator, and export route. Video
inpaint and outpaint additionally seal the source-video normalization and
aligned-mask route with their distinct reviewed mask-growth policies.
Control-to-video seals its separate control-video loader, normalization route,
and exact width, height, and frame-count bindings without adding the source or
mask branches.

### Auto resource compatibility

`form.resourceMode` and runtime-hint `resourceMode` remain execution-policy fields:
`auto` requests automatic planning; `expert` uses explicit resource settings.
The client's global Auto/Expert authoring preference is presentation only and is
not an execution-policy input. Either view can use either saved resource policy.
Older client bundles still couple those controls; the wire values remain compatible.

Both planning endpoints gather runtime/model snapshots, evaluate candidates,
and serialize their responses off the HTTP event loop. A Model Manager batch
must not block health, library, or cancellation requests while planning is
pending. Plans do not authorize execution; submission still revalidates the
current runtime, artifacts, and graph admission.

For expanded Modular V2 execution, an explicit loader `workflow_id` is checked
against the immutable upstream workflow snapshot used by the catalog. The
loader passes that selection to the installed Diffusers workflow constructor
and exposes the complete selected component bundle to downstream Modular
steps. Synthetic fixed-sequence `default` identities are not forwarded as
upstream workflow names. Unknown families/routes are rejected; this structural
selection does not grant model access, license consent, Auto authority, or
publication qualification.

`POST /auto_resource/plan` and every item returned by
`POST /auto_resource/plans` use `schemaVersion: 2`. The top-level
`compatibility` object is the authoritative UI assessment for the current
model, operation, runtime, installed artifacts, accelerator, accessible
memory, and supported placement recipe. It contains:

- `state`: `ready`, `needs_model`, `needs_setup`, `expert_only`, or
  `unsuitable`.
- `severity`, stable `code`, concise `summary`, and explanatory `detail`.
- An optional structured `action` such as model install/repair, environment
  repair, Setup, or Expert review.
- `source: backend_auto_planner`.

Clients must not override this assessment with separate GPU-vendor, OS,
dedicated-VRAM, or shared-memory thresholds. A client waiting for this response
should report a pending compatibility check. Existing plan fields remain for
execution and backward compatibility.

`POST /huggingface/cluster/auto-authority` is the instance-scoped authority
step for a registered V2 Block after Auto has selected a ready exact recipe.
The exact request shape is `{schemaVersion: 1, instance, form}`. The backend
strictly validates the complete normalized `BlockInstanceV2`, resolves its
catalog definition, execution admission, immutable artifact, and planner result
again, and recomputes the public definition content hash, effective graph hash,
effective-interface hash, and interface-bound execution-parameter hash.
Client-supplied opaque hash text is not accepted as proof. Each routed compiler
output is pinned by both the public V2 FNV identity and a backend-owned SHA-256
of its canonical validated definition material.

The form must include every resource-impacting key (`width`, `height`, `steps`,
`numFrames`, `device`, `dtype`, `quantizationMode`, `autoOffload`, and
`offloadMode`), and any form field bound to a V2 control must equal that
instance value after the shared narrow scalar projection. Single-file media
fields accept the native upload's one-string list as that exact file path;
multi-file or substituted paths still fail equality validation. This does not
change the instance values, its execution hash, or filesystem validation.
A successful response is a short-lived, instance-local `auto`
receipt. Graph, public interface, value, artifact, recipe, runtime, admission,
canonical-definition, or resource-field substitution fails closed.
Structurally or publicly customized registered Blocks are intentionally not
eligible for Auto authority; they remain runnable in Expert/manual mode against
their concrete expanded graph. Auto qualification errors use an Auto-specific
message prefix so the UI does not misidentify them as Expert failures.
The current real frontend qualification is bounded to the exact Qwen Image
text-to-image route: its Expert and Auto runs completed against the pinned V2
definition and returned a frontend preview. This is evidence for that image
route, not a claim that current V2 video/audio routes or every registered
admission have completed a real model run.
Receipt `issuedAt` and `expiresAt` values use canonical UTC ISO-8601 spelling
with exactly millisecond precision (`YYYY-MM-DDTHH:mm:ss.sssZ`). The authority
producer must round-trip its completed receipt through the same strict
`BlockInstanceV2` validator used for saved workflows before returning it. A
successful HTTP response is not sufficient authority if the receipt cannot be
attached to, normalized with, and revalidated against the exact instance.

Every declared schema-version-2 Auto candidate, including
`selectedCandidate` and `nextCandidate`, carries one exact backend-owned loader
target:

- `autoResourceSchemaVersion` repeats the owning plan schema for durable
  history and retry binding;
- `executionProfileId` identifies the exact reviewed execution profile;
- `modelType` and `mode` identify the declared model/task pair;
- `loaderModule` and `loaderAction` identify the loader node contract;
- `executionPath` identifies the reviewed execution adapter; and
- `pipelineClass` identifies the profile's canonical pipeline implementation;
- `optionalRuntimeProfileIds` identifies the exact reviewed optional-runtime
  profiles owned by that execution profile; and
- `optionalRuntimeRequirement` binds their requirement schema, delivery mode,
  current-required flag, profile IDs, and execution-profile IDs; and
- `studioExecutionSpecContract`, when the pair is specification-owned, binds
  the versioned graph-specification ID, content hash, and execution-profile ID;
  and
- `modelDependencies` is an exact bounded list of `id`, `kind`, `repo`, and
  immutable `revision` receipts for auxiliary or internally loaded model
  artifacts required by that model/task pair. Pairs with none publish `[]`.

The response `modelRequirements` map is also exact-pair data. Its keys are
`<modelType>:<mode>`, and every value carries the same
`loaderModule`/`loaderAction`/`executionPath` target resolved from one unique
execution profile. A model-only aggregate is not returned because different
operations for one Studio model can intentionally use different loaders. Each
entry also carries the same exact `modelDependencies` receipt published on its
candidates.

For an Auto graph run, `runtimeHints.autoResourceCandidateId` must equal the
selected plan `id`, and `runtimeHints.autoResourceCandidates` must contain
exactly one same-ID entry with the same execution-affecting recipe and proof
state. Auto retry plans carry `candidateId`, `modelType`, `mode`,
`loaderModule`, `loaderAction`, `executionPath`, and `pipelineClass`; the worker
resolves `candidateId` back to that bounded candidate list and applies the
canonical candidate fields. It rejects missing, duplicate, stale, cross-pair,
cross-profile, unqualified, unsupported, or unreviewed retry candidates. When
no candidate-bound retry plan is supplied, Auto ignores a submitted
`resourceRetryModes` list and derives later offload modes from the selected
exact execution profile in canonical memory-pressure order. Expert mode may
still submit its bounded `resourceRetryModes` list. The worker also ignores
client `modelFamily` and `lowVramMode` classifiers; exact model/profile identity
and the selected recipe already carry the reviewed execution facts.

Immediately before Auto admission, the worker derives
`controlledArtifacts` from executable graph paths rather than trusting a
submitted receipt. Supported Modular, direct-image, and direct-audio LoRA nodes
are resolved through the exact Safetensors contract and contribute their
module/action, safe Hub-or-local content identity, adapter name, scale,
scheduler contract, replacement policy, and descriptor digest. Executable
Spandrel upscalers contribute their pinned Hub snapshot or rehashed local-file
identity, and the loader revalidates template-declared revision, size, and
SHA-256 immediately before loading. Soundtrack and lyric-video branches also
contribute the non-primary Diffusers pipeline's exact repository, immutable
revision, class, and descriptor digest; the selected primary loader is excluded
because its existing Auto artifact receipt already owns that identity.
Disconnected and no-op nodes do not contribute. The worker copies the derived
ordered list to the selected plan and every candidate before comparing them,
and a submitted `controlledArtifacts` field is discarded. Local absolute roots
are represented only by safe filenames/content digests and are not exposed in
public runtime events. A candidate whose readiness came from local history must
also have exact current schema-v8 history for this derived receipt; base-only
evidence is downgraded before Auto admission instead of being represented as
live proof. Qualification proof remains advisory for an otherwise valid
executable graph. Independently safe or passed candidates do not depend on that
local history check.

Controlled Hub LoRA and upscaler files retain their exact repository, immutable
revision and relative snapshot alias. Resolution uses the same finite cache
layout contract as pipeline execution: ordinary snapshot files, owned repository
blobs, shared `blobs/<two-hex>/<64-hex>` files, and a single owned flat repository
blob link directly to a shared file are supported. Foreign aliases, extra link
hops, linked cache directories and malformed shared paths are rejected. Hub blob
names are storage identities; they never replace verification of the actual
content SHA-256. LoRA files still require a valid Safetensors header, and declared
upscaler byte sizes remain mandatory when present. Resolution neither downloads
weights nor changes the cache.

Controlled Hub LoRA and upscaler lookup and validation use the same approved cache
roots as Model Manager, including explicit discovery roots when new downloads use
a separate configured cache. The selected alias must still belong to the exact
pinned repository and snapshot within one matching root; approval of another
cache does not permit links across cache roots or repositories. The configured
cache keeps lookup priority, and a failed content pin does not fall back to a
secondary copy.

Editing an image or video upscaler's Model selector resolves an installed Hub
file to its exact cached commit and records its SHA-256 and byte size in the
selection. Local selections receive the same content identity without a Hub
revision. This metadata-only field action does not download or deserialize a
model, and it cannot authorize custom code. A complete existing pin can still
be authored before its weights are installed. Missing unpinned files require
installation through Model Manager; the action never chooses the newest cached
snapshot as a fallback. Execution independently revalidates the resulting pin,
so changing a cache ref after authoring does not silently change the workflow.

Plan application considers only executable loader IDs referenced by graph
`paths`. Direct loaders must already expose the profile's exact
`pipeline_class`; modular `ModelsLoader` nodes must already expose the exact
`model_type`. Module/action equality alone, disconnected nodes, and class-name
substring inference never authorize a rewrite. A plan that matches zero exact
executable loaders, or whose matching loaders expose none of its requested
resource fields, fails closed. An exact target whose requested fields already
have the planned values is a valid idempotent application.

Auto admission and retry failures use bounded, non-echoing messages with the
`auto_resource` category. Relevant stable codes include
`auto_resource_pair_undeclared`, `auto_resource_pair_mismatch`,
`auto_resource_candidate_mismatch`, and `auto_resource_target_mismatch`.
Clients should refresh Auto for these failures; structurally valid manual
configurations remain available through Expert mode. Controlled LoRA
resolution failures use the same bounded non-echoing envelope with stable code
`controlled_artifact_mismatch` and never copy a submitted repository or local
path into the public error.

Local Auto history version 7 binds successful and failed evidence to the Auto
schema version, exact execution-profile ID, loader/path/class identity,
optional-runtime profile and delivery contract, artifact revision, optimization
recipe, specification-owned graph contract, immutable model-dependency
receipt, ordered controlled-LoRA receipt, workload shape, and runtime hardware
fingerprint. Evidence from an
older history schema or a replaced execution, optional-runtime, graph, or
model-dependency/controlled-artifact specification is retained on disk for
inspection but cannot promote a current candidate to `live_proven`. Because
the planner does not infer graph-authored controlled blocks, a nonempty
controlled-artifact history receipt is deliberately not reused by a later
base-only plan.

A specification-owned Auto candidate requires the matching
`runtimeHints.studioExecutionSpec` receipt at execution. The receipt maps the
reviewed roles to the submitted node IDs; the backend then verifies the exact
profile, node identities, typed connections, and form bindings against the
current specification before any node executes. A legacy pair with no backend
graph specification remains outside this receipt claim.

### Optional model runtime metadata

Diffusers execution profiles identify their declarative dependencies in
`optional_runtime_profiles`. Auto plans, model capabilities, and file items from
`GET /listgraphs` publish the corresponding `optionalRuntimeProfileIds` and
`optionalRuntimeProfiles`; candidates carry the IDs, and the root
`GET /model_capabilities` response also publishes the complete profile catalog.
Each exact execution-profile record and each resolved Auto, capability, or
workflow item also carries `optionalRuntimeRequirement`, a version-1 object
with exactly these seven fields:

- `schemaVersion`: literal `1`;
- `delivery`: `base` or `optional_overlay`;
- `requiredNow`: whether this exact executable contract currently requires the
  app-owned overlay;
- `profileIds`: zero to 32 unique optional-runtime profile IDs;
- `executionProfileIds`: zero to 32 unique execution-profile IDs;
- `state`: `base_satisfied`, `missing`, `wrong_version`,
  `present_unqualified`, `staged`, `active`, `busy_recovery_only`,
  `restart_required`, `repair_required`, or `unavailable`; and
- `reason`: a bounded lowercase snake-case code.

An item with no registered execution contract may publish empty ID arrays only
with `delivery: base` and `requiredNow: false`. An `optional_overlay`
requirement has non-empty ID arrays and becomes runnable only in `active`.
Active means the current worker and catalog both report the overlay active and
every required profile reports `contractState: qualified` and
`cutoverReady: true`. Missing, malformed, ambiguous, duplicate, oversized, or
inconsistent execution/catalog metadata resolves to `unavailable`, not active.

Transformers and PEFT are required base dependencies on every supported
platform and architecture. Core-only execution profiles publish
`delivery: base`, `requiredNow: false`, empty `profileIds`, and
`state: base_satisfied`; they do not require an optional Install or Activate
step. This requirement describes optional-overlay readiness. Base-package
readiness is checked separately by preflight and `GET /health` or
`GET /runtime/status`, which report Transformers and PEFT among the required
packages. For a native uv installation, repair missing or incompatible base
packages by repeating `uv sync` with the same accelerator extra used for setup,
then run preflight and restart MoDiff. Specialized AMD installations retain
their existing repair commands; see [Developer setup](developer-setup.md).

The optional-runtime catalog retains historical core-only profile records and
their exact artifact locks for inspection and migration. These profiles publish
`baseIncluded: true`, `installActionAvailable: false`, and
`activationAvailable: false`. Their recorded versions and target qualification
flags do not replace the current base dependency contract in `pyproject.toml`
and `uv.lock`.

Profiles that require additional optional packages retain explicit
target-specific delivery and activation contracts. Their metadata reports
`platform`, `machine`, qualification, and action availability; artifact locks
include the exact filename, official PyPI URL, SHA-256, byte size, Python target,
platform, and machine. Metadata-only package status is `missing`,
`wrong_version`, or `present_unqualified`; unreadable distribution metadata
fails closed as `wrong_version` with `metadataState: unreadable`. These
observations do not install anything during Auto planning, discovery, browsing,
or workflow open. An unknown or duplicate target fails closed rather than
selecting an overlay implicitly. See
[Optional runtime optimizations](optional-runtime-optimizations.md) for the
additional package contracts and historical qualification scope.

`GET /runtime/optional-runtimes` returns the same profile catalog plus bounded
overlay state, staged-environment summaries, and a redacted active job summary.
`overlay.processLoadStatus` is one of `base`, `active`,
`busy_recovery_only`, `repair_required`, or `restart_required`. Status listing
does not perform a full overlay hash or import optional packages. A live
runtime mutation gate serializes all graph admission and field actions. After
that mutation completes, persistent recovery or restart status blocks only an
exact execution contract whose `optionalRuntimeRequirement.requiredNow` is
true; base-delivered graphs and field actions remain runnable.

`POST /graph` checks executable loader nodes referenced by `paths`, and
`POST /fields/action` checks its authorized loader module, action, and values.
The worker repeats the check immediately before execution and again before a
loader module import or field callback. `runtimeHints` are never authority for
this decision. A blocked HTTP execution returns `409` with the fixed keys
`error`, `category: optional_runtime`,
`error_code: optional_runtime_<state>`, `message`, `recovery_hint`, and
`optionalRuntimeRequirement`. A worker failure uses the same bounded object and
may add only task/node identifiers; it does not expose tracebacks, host paths,
process details, or loader diagnostics.

The optional-runtime mutation routes use exact JSON objects:

- `POST /runtime/optional-runtimes/install` requires
  `{ "profileId": string, "specDigest": "sha256:<64 lowercase hex>",
"consent": true }`.
- `POST /runtime/optional-runtimes/activate` additionally requires a bounded
  `environmentId`.
- `POST /runtime/optional-runtimes/rollback` requires
  `{ "consent": true }`. Recovery can additionally send literal
  `"targetBase": true` to reset active and previous optional selections to a
  verified base runtime, even when a previous overlay no longer validates.
  This retains installed optional files and requires the same idle mutation
  gate, exclusive runtime lease, and restart when an overlay was selected or
  loaded. Missing or unverified base packages reject this reset.
- `POST /runtime/optional-runtimes/jobs/{job_id}/cancel` accepts an empty body
  or an empty JSON object. `GET` on the same job path is read-only.

Unknown or duplicate fields, non-object bodies, non-literal consent, malformed
identifiers/digests, oversized bodies, cross-kind jobs, and stale terminal jobs
fail closed. Valid install or activation requests for a `baseIncluded: true`
core profile return HTTP `409` with base-installation repair instructions before
reserving a lease, creating a job/staging directory, opening the network, or
starting a subprocess. Additional optional profiles reject unavailable or
unqualified actions at the same boundary; qualified, available actions follow
the job lifecycle below. A successful activation or rollback
requires a worker restart; an unsupervised process remains
`restart_required`. It releases the completed mutation gate: base-delivered
work remains runnable, while `optional_overlay` work stays blocked until the
worker restarts into the qualified active environment.

Install and activation return HTTP `202` with `{ "error": false, "job": ... }`
after persisting the operation, before lengthy fresh-process validation. The
bounded job adds `operation: install | activate`, `createdAt`, and `updatedAt`.
Activation progresses through `queued`, `running` (phase `validating`),
`restarting`, and `verifying` before terminal `ready` or `failed`. For an
unsupervised launch, status remains `restarting` with phase `restart_required`
and instructions to restart MoDiff. Activation cannot be cancelled; installation
retains its cancellation endpoint. Repeating the same pending activation returns
the existing job without scheduling a second mutation.

`GET /runtime/optional-runtimes` includes the latest persisted optional-runtime
job as `latestJob` (or `null`). Setup restores its progress and resumes polling
after a page refresh or worker outage. The replacement worker restores pending
activation receipts and verifies its exact loaded environment, profile digest,
qualified cutover contract, and runtime readiness before reporting `ready`.
An interrupted operation that did not load that environment fails verification;
a saved state pointer alone never reports successful activation. Job responses
expose fixed progress messages and redact paths, credentials, and subprocess
diagnostics. Core profiles delivered in the base installation publish
`baseIncluded: true` and appear outside optional installation controls.

### Saved workflows and media

For the local source editor's timeline inspection, editing and revision routes, see [Edit media on a source node](source-media-editing.md#http-interface).

The `/workflows/{workflow_id}` store is separate from the legacy file browser.
`PUT` validates the identifier and JSON payload, writes below the configured
data directory, and emits `workflow_updated`; `DELETE` emits
`workflow_deleted`. A `404` means the requested identifier has no saved record.

Workflow storage and response encoding run outside the HTTP event loop. The
shared Studio persistence lock still serializes writes with migration/rollback;
notifications remain coupled to completed writes even if the requesting browser
disconnects. `GET /workflows?view=summary` retains only bounded metadata in memory,
keyed by file identity/size/modification/change times. Changed, replaced, corrupt,
or deleted files are checked again; full graph snapshots are not cached here.

Model inventory discovery does not parse tokenizer vocabularies or tensor shard
index payloads to infer loader classes. Loader configuration metadata is still
read, and model installation/admission checks still validate the exact artifacts.
Batch Auto planning shares one lazily resolved optional-runtime catalog snapshot
within that request, not across requests or actual graph admission. None of these
optimizations installs packages, changes model defaults, or grants execution
authority.

The `/media/*` routes accept the same opaque managed file identifier returned
by `POST /file`. Probe returns normalized media metadata. Export and preview
may run bundled FFmpeg/image conversion and populate the ignored
`data/.media-exports` cache before returning a representation; callers should
treat them as potentially expensive even though the representation endpoints
use `GET`. They reject paths outside configured roots and return `422` for an
unsupported format or conversion failure.

`GET /media_assets` lists temporary media tracked by the runtime. `DELETE
/media_assets` accepts `scope` equal to `all_unpinned`, `task`, or
`older_than`; task cleanup also requires `taskId`, and age cleanup accepts
`olderThanHours`. Cleanup is refused while a graph is active and is not a
secure-erasure guarantee.

### Optional runtime optimizations

The optimization catalog is app-owned and compatibility-filtered; it is not a
generic package installer. Package profiles without complete immutable
artifact locks publish `canInstall: false` and `canEnable: false` and reject
install/activation before creating a job, lease, staged directory, network
request, or subprocess. Existing hashless environments are
`legacy_unqualified`, are never inserted into the worker import path, and may
only be deactivated to the base environment through the compatibility rollback
route.

Staged environments are promoted without replacing an existing destination and
are bound to the directory identity captured by the install lease. A bounded
durable promotion journal contains only the environment ID, phase, canonical
manifest/validation digests, and timestamp. Interrupted promotion is reconciled
under the same global install lease; ambiguous or malformed states fail closed
as repair-required and are not projected as runnable environments.

Runtime-only enablement changes local opt-in state when its capability permits
it; probing records only a compatibility result; qualification additionally
asserts that the exact workload output was reviewed. Public job and receipt
responses are fixed-schema projections and never return raw subprocess output,
commands, tokens, or absolute paths. These mutations remain trusted operator
actions. See [Optional runtime optimizations](optional-runtime-optimizations.md)
for the qualification boundary.

`GET /model_artifact_catalog` returns the checked immutable Hugging Face model
catalog. `?refresh=1` performs live Hub metadata lookup for the optional
`modelType` or `repo` filter; it does not turn an unreviewed repository into a
supported model.

### Node registry

`GET /nodes` returns:

```json
{
  "instance": "backend-instance-id",
  "nodes": {
    "modules.Image.Load": {
      "module": "modules.Image",
      "action": "Load",
      "label": "Load Image",
      "params": {}
    }
  }
}
```

The actual `params` schema is node-defined and can include display metadata, supported values, dynamic actions, input/output types, and model selectors. Use the live registry rather than hardcoding a parallel node schema.
An enabled custom image prompt provider can publish a versioned
[`params.pipeline.promptPreview` contract](custom-nodes.md#image-prompt-previews).
The client matches it against the connected loader. Importing a saved node
with this metadata cannot activate an extension.
For a new library pipeline loader, a reviewed default Hub repository includes
its catalogue revision in the initial field values. Saving immediately can
therefore preserve that revision even while field updates are still in flight.
This default does not rewrite a saved model selection or an operation binding.

Split Image into Tiles and Mask Composite require exactly one image on each
image input. They accept a single image or a one-item list or tuple from a
previous stage such as Merge Images. A larger batch needs an explicit selection.

### Graph execution and queue state

`POST /graph` accepts the API graph exported by the client. A submitted `sid` associates WebSocket events with the initiating session. A successful response includes a generated `task_id`; it means the graph was queued, not that execution succeeded.

Visual loop metadata may set `durable: true` only when its `Loop Result`
returns a retained file-backed video asset. Durable loops require both
`workflowTabId` and `runInputHash` in `runtimeHints`. After each successful
iteration the backend atomically checkpoints bounded asset metadata under the
runtime data directory; a replacement worker can resume the same exact input
without regenerating completed segments. Checkpoints reject in-memory media,
files outside MoDiff's retained-media directory, malformed identities, and
missing retained files. Successful graph completion removes its checkpoint;
failed or interrupted runs retain it for an exact-input retry.

Workflow-owned asynchronous requests should include `workflowTabId` and the
non-negative integer `workflowCanvasEpoch` in graph `runtimeHints` and in
`POST /fields/action`. Dynamic `node_definition`, `set_field_visibility`,
`set_field_value`, and `set_field_params` events echo these as
`workflow_tab_id` and `workflow_canvas_epoch`; graph events also carry their
task/client-run identity when available. Queued field-action completion uses
the same envelope. These messages are sent only to the originating WebSocket
session. Clients must ignore a field/schema mutation when its session,
workflow, run identity, or canvas epoch no longer owns the visible document.
The extra fields are additive so older single-document clients remain wire
compatible.

Nonqueued client field-action waits are cancelled when their workflow ownership
expires or browser navigation begins. This releases HTTP connections; it does
not interrupt Python callbacks or grant permission to drop their execution
lease. Queued user actions retain their acknowledgements. When a WebSocket
session disconnects, its pending signal lookups resolve with
`{"__MODIFF_ERROR": "websocket_closed"}` rather than waiting for the lookup timeout.
Other sessions' pending requests retain their ownership.

Reviewed nonqueued built-in field callbacks use presentation-only contexts.
These include Modular loader filters, component selectors, scheduler/guider/layer
schemas, generic operation schemas and the legacy Dynamic Block contract preview;
ordinary Diffusers image, audio, video and rendered-3D contract updates use the same
boundary. The exact allowlist is `modiff/field_metadata.py`, audited against the
public registry in `tests/test_field_metadata_catalog.py`.

These callbacks do not construct, mutate or destroy cached executable nodes, so
graph execution does not block their field updates. Each request gets fresh
presentation state and copied ordinary node declarations. Existing immutable
pipeline/component identities and verified custom-contract resolvers remain
unchanged; preview cannot authorize or import repository Python. Dynamic Block
label/schema messages carry the same request-scoped workflow and form identity
as ordinary field messages.

Metadata callbacks have a separate ordered lease that survives cancellation
until their threads finish. Runtime activation and custom-source mutations remain
unavailable while that lease is held; custom-source mutations also hold it until
imports finish. Authoritative field authorization and optional-runtime checks
still apply. Queued and custom-node callbacks retain the model ownership lease.
The explicit Quantization **Load Model Layers** action also remains serialized:
it constructs empty models under Accelerate and is not passive metadata.
A registry declaration cannot opt an arbitrary callback into the metadata path.

Client callers must also choose the correct local ownership scope. A normal
visible form edit is form-scoped and must reject a response after the form
epoch advances. A hidden registered-Block compiler action is canvas-scoped:
it may complete while its transient fields advance the form epoch, but it must
still reject a workflow/canvas replacement. Compiler callers propagate action
errors to the atomic insertion transaction; ordinary visible field callers
report the error in the UI without creating an unhandled promise. Hidden
compiler nodes and their incident edges are transient and never participate in
Auto policy, persistence, history, API export, or canonical definition hashes.

Diffusers audio loaders publish an exact schema-versioned `audio_contract`
signal for the selected pipeline class and task mode. Its `fieldParams` member
is the reviewed field overlay for the generic audio `Generate` node, including
visibility, required state, task choices, and duration bounds. The receiving
field action reconstructs the canonical contract and requires an exact match
before emitting `set_field_params`; it does not trust a stored or client-edited
overlay. Clients apply that backend-authored update generically and must not
derive audio fields from pipeline or model names.

`GET /queue` is the reconnect-safe task snapshot. It includes queued work, the
current task, structured node/phase progress when available, and a bounded set
of compact recent terminal receipts. Current and queued graph runs retain the
complete workflow snapshot needed for immediate restoration. Completed
workflow snapshots and run outputs are loaded on demand through
`GET /runs/{task_id}` instead of being repeated in every queue poll.

Run detail lookup reuses the history cache's task index to decode only matching
output records. The index only narrows candidates: task and client identities
must still agree across output, provenance and media records. Existing history
normalization, atomic writes and detection of external file changes apply; no
outputs or workflow snapshots are pruned to improve lookup speed.
Completion, cancellation, and failure are distinct terminal states.
Terminal receipts replace in-progress messages with their terminal status,
while explicit failure/cancellation diagnostics remain available. Clients
must give terminal status priority over progress fields in older receipts.
Progress counters and estimates belong to the current phase. A phase change
publishes nulls for omitted fields, and a component change clears shard counters
unless the new component reports them. An omitted measurement in the same phase
keeps its latest value. Phase durations remain available in `phase_timings`.

Successful queued graphs report durations in seconds in `runtimeMeasurement`.
Older workers may omit the wall-clock fields.

| Field | Interval |
| --- | --- |
| `wallSeconds` | From dispatch (`started_at`) through completion. Includes waits for cache or model access after dispatch, preparation and retries. Excludes time in the waiting queue. The terminal receipt updates the graph event's value through `completed_at`. |
| `attemptWallSeconds` | Wall time for the final successful execution attempt, including system sleep during that attempt. |
| `elapsedSeconds` | Monotonic time for the same attempt. This clock can pause during sleep on macOS. |
| `clockDiscontinuitySeconds` | Signed wall time minus monotonic time for that attempt, reported when the magnitude reaches one second. A system clock adjustment can also cause this difference. |
| `timingExcludedReason` | A cached generation, decode recovery or observed attention probe completed but did not contribute to Auto timing history or optimization comparisons. Values are `cached_generation`, `decode_recovery` and `attention_probe`. |

The `graph_completed` event's existing `executionTime` measures wall seconds
inside graph execution, including preparation and retries. Use the terminal
receipt's `wallSeconds` for the full duration after dispatch. Durations are
clamped at zero if the clock moves backwards. MoDiff keeps the output of a
run with a clock discontinuity and skips using its timing for Auto history
and optimization comparisons. Some systems count sleep on both clocks, so
the absence of this field alone cannot establish uninterrupted execution.

During graph execution the worker requests temporary idle sleep prevention
through Windows thread execution state, macOS `caffeinate`, or Linux
`systemd-inhibit` for idle handling. This is best effort. It leaves display
and persistent power settings alone. A missing or denied helper does not
block execution. The request ends when the executor finishes, including
after failure or cancellation, or when the worker exits. Set
`MODIFF_ALLOW_IDLE_SLEEP=1` on the worker to opt out.

For an eligible failed Hunyuan decode, `GET /runs/{task_id}` includes a
`recovery` record with `kind: "decode"`, current availability, the original
`vaeTiling` setting, and whether an explicit tiled retry is available.
`POST /runs/{task_id}/retry_decode` accepts the current session `sid` and
optional boolean `enableVaeTiling`. A successful response gives the new
`task_id` and its `recoveredFromTaskId`. A stale, unsupported, or already
queued retry returns `409`. The ordinary queue runs the reviewed loader,
decoder and retained video export for the new task. The original failed run
and its input identity remain in history. [Recovery scope](large-media-models.md#hunyuanvideo-15-720p)

`POST /stop/{task_id}` requests an interrupt only if that exact task is
running and there is no other queued work. A stale target or a waiting
task returns HTTP 409 without interrupting anything. Follow the selected
task until its terminal event before starting another preview. Never fall
back to the global `POST /stop` when a server lacks this endpoint.

`DELETE /queue/{task_id}` removes only the specified waiting task. Accepted
work becomes `cancelled` with the reason `Cancelled before execution.`, no
start time or output, and its original workflow/run identity retained in the
same bounded recent history and lazy `/runs/{task_id}` lookup as other terminal
runs. The worker's `POST /stop` fallback preserves the same receipts for queued
work it cancels. An active task cannot be removed by `DELETE` (`400`); an
unknown or already removed ID returns `404` without duplicating history.
Cancellation removes admission eligibility immediately; the serial worker
subsequently skips and drains the already queued entry without executing it.
Pending generated Preview slots for cancelled queued work become `cancelled`.
After a supervised worker replacement, retained terminal receipts likewise
settle only their exact pending task IDs (`failed`, `cancelled`, or
`completed_without_output`). Already delivered outputs and pending slots for
other task IDs remain unchanged.

Use the WebSocket for live progress and `GET /queue` to restore state after reconnect. Do not infer success only from an HTTP `200` returned by `POST /graph`.

### Studio preview state

Studio output history and the current preview are separate persisted concepts. `GET /studio_outputs` returns `outputs`, a monotonic `revision`, and `previewSlots`. A slot is scoped by `workflowTabId`, `nodeId`, and `fieldKey`; it carries `currentOutputId`, pending run identity, generation, status, and update time. Clients must use `currentOutputId` as the current-preview authority and treat the other matching records as history. They must not infer the current output from list order, a browser tab transition, or a saved canvas value.

History reads, response serialization, and complete mutation transactions run
outside the HTTP event loop. Concurrent GETs with the same limit share an
in-flight read, not a persistent cached revision. Writes retain their ordered
transaction lock until completion even if the requesting client disconnects.
Executor output preservation uses the same file lock; preview updates at queue
admission and completion also wait off-loop. These changes preserve the response
shape and output identity checks and do not delete retained media or history.
History writes encode one output record at a time before atomically replacing
the existing file. This avoids token-by-token Python writes for nested workflow
snapshots without allocating a second serialized copy of the entire history.
An encoding failure leaves the previous history document intact.

Successful `POST /graph` admission marks only generated preview fields present in that submitted graph as pending and returns `preview_slots` with `preview_state_revision`. The matching `task_queued` WebSocket event carries the same state for other connected clients. A generated `update_value` atomically persists its output and promotes it through `preview_slot`; a newer pending task cannot be displaced by a late output from the task ahead of it. Terminal events carry any failed, cancelled, or completed-without-output slot changes.

Deleting the current output clears its slot and never promotes an older history record. The backend retains every output referenced by a current slot even when applying normal history bounds. Version-1 output files are read by choosing the most recent scoped output as a one-time legacy current value; the next mutation writes the version-2 state.

Retained video `mediaItems` may also include `mediaMetadata` with
`source: "encoded-file"`, `width`, `height`, `frame_count`, `fps` and
`duration_seconds`, measured from the actual encoded file. Native sizing and
codec alignment can differ from requested controls. These measurements do not
rewrite the submitted workflow, form snapshot or captured execution inputs.
If probing fails, measurements are absent and a warning is logged; clients must
not label requested dimensions as measured output. Preserve the distinction
between requested settings, captured inputs and encoded media in display/export.

`Export Video` width, height and frame-count outputs use the same encoded-file
measurement after any encoder resizing. Codec, quality and macroblock settings
retain their existing behavior; a metadata probe failure does not discard the
successfully retained media.

Generated outputs may include `resolvedExecutionInputs` schema version 1. The
matching WebSocket `update_value` carries it as `resolved_execution_inputs`.
Its source is `backend-execution`; `taskId`, zero-based `attemptIndex`, and
output `nodeId` must match the output. `nodes` contains the successful upstream
node calls with their module/action, allowlisted `fields` and `omittedFields`.
Each field records its resolved JSON value and `literal`, `connected`, or
`override` origin; connected fields identify `sourceNodeId` and `sourcePortId`.
`summary` contains only unique compatible captured values. `ambiguousFields`,
`unavailableFields`, `uncapturedNodeIds`, and `truncated` disclose missing evidence.
Capture happens after connection/override resolution and NodeBase schema casting
and post-processing, immediately before its callback. Exact Modular adapters
replace it after their own input normalization with the fields actually consumed
by the selected upstream block. Model selectors record the effective pinned
repository/revision. Known PyTorch dtype values use their stable names; no
arbitrary objects are stringified. Records are committed only after success;
revalidated cache hits retain the successful snapshot that produced the cached
output. Post-processing is never replayed just to produce evidence. For a node
called repeatedly, this records its latest successful call for that task/attempt,
not an unbounded per-iteration trace. This is not
an assertion about internal library defaults, random seeds generated inside a
library, output quality, model licensing, or publication qualification.

Receipts containing builtin adapter descriptors add `summaryScopeVersion: 2`.
This optional projection version excludes `ModularDiffusers.Lora`,
`DiffusersImage.LoadAdapter` and `DiffusersAudio.LoadAdapter` records from the
primary-model summary, including its ambiguity and unavailable-field sets.
Their complete captured fields and omissions remain in `nodes`; an adapter's
revision must not hide or replace the base-model revision. Other model owners
and custom nodes retain ordinary ambiguity checks. Absence of this version keeps
legacy all-node aggregation exactly as recorded. The paired client validates
both vocabularies; old receipts are never rewritten or retroactively qualified.
Per-node and applied-adapter proof is still required to establish adapter use.

For concrete Modular graphs and reviewed ordinary image actions, the receipt can include `graphTasks`, a bounded
list of `{loaderId, pipelineClass, task}` records for captured model owners in the
output's actual ancestry. This is recognition of the owner's reviewed operation
and state-edge contract, separate from captured call arguments. `task: null`
means that graph does not select one unique public model task; it is not guessed
from a Block label or an authoring hint. Complete, unambiguous task evidence takes
precedence over the historical form's task label, without modifying that form.
Edited upstream compositions, identical task signatures and wrapper workflows
may remain unresolved. Neither recognition nor the history label grants execution,
model support or resource qualification. Workflow Auto uses the same recognition
when existing explicit mode/workflow bindings do not select a task, and still
requires its ordinary exact-profile, artifact and memory checks.

For a Modular workflow with a separate component loader, such as ControlNet,
the component's captured inputs stay in the per-node evidence. The loader
supplies weights and does not count as a pipeline stage or a second public
task. The main pipeline still needs a unique match to its reviewed stages
and state connections.

Successful ordinary video-stage calls additionally use `graphTasksVersion: 2`.
This optional owner-vocabulary version includes `DiffusersVideo.LoadPipeline`
alongside the existing image/Modular owners; the receipt stays `schemaVersion: 1`.
All three video stages must capture the same supported `executed_task` for their
exact selected pipeline. Missing, conflicting or foreign observations remain
unresolved. Absence of the version retains the legacy image/Modular vocabulary,
including older mixed video outputs. Saved receipts are not rewritten.
Video prompt values come from encoding, sampling records its actual controls,
and decoding records the final frame format; internal null text placeholders and
latent transport are not competing user settings. These observations do not
grant model, resource or publication qualification.

Ordinary image consumers capture `executed_task` at their validated call boundary.
Whole Diffusers image owners, Transformers depth/image-caption owners and built-in
image processors use that scoped evidence with their captured execution class.
Inpaint and outpaint remain distinct when the loaded pipeline carries its exact
mode; ambiguous legacy pipelines remain unlabeled. Mixed owners, missing records
and truncated evidence cannot borrow a task from the form. These history receipts
do not change Auto planning or establish support for another runtime.

The allowlist is maintained in `modiff/execution_input_provenance.py` and the
paired client `resolvedExecutionInputs.ts`. Capture never serializes arbitrary
model/tensor/media objects or credential fields. Per scalar string/list limits
are 16,384 characters / 16 scalar items; value payloads are capped at 64 KiB per
node, and node evidence at 256 nodes / 256 KiB per output, excluding bounded
summary/envelope overhead. Unsupported/oversize values are explicitly omitted.

Native loader calls capture the consumed `weight_loading_mode` as
`summary.weightLoadingMode` (`cpu` or `cuda`). The paired client validates that
enum and its agreement with captured node fields. It records the actual call,
including cache reuse, rather than guessing from the historical form.
These prompts/settings are sensitive local plaintext history under the existing
retention/export boundary. `POST /studio_outputs` cannot introduce a trusted
receipt; frontend enrichment preserves an existing backend receipt and its
resolved display values. An attempt to reattribute a captured output to another
task, attempt or node returns `409` before media normalization/write. Truncated
or invalid evidence cannot retain fallback fields labelled as captured settings.
The original workflow/form fallback remains unchanged
for restoration. Legacy outputs without receipts remain readable but must not
be labelled as captured runtime inputs. Form-only prompt/settings hashes and
exact-template claims are cleared when a resolved receipt is attached.

An upstream node record may additionally contain `fieldAccounting` with its own
`schemaVersion: 1`. This additive evidence does not widen or replace the existing
v1 `fields`, `summary`, or display semantics. The scopes include the ordinary
image loader, quantization and execution-recipe builders, unconditional image
generation, plain text-to-image generation, reviewed single-image edits, image
Preview, and the speech consumers.

`fields` accounts for explicitly allowlisted inputs as `consumed`, `inactive`,
`superseded`, or `metadata`. Scalar entries retain the bounded `inputValue`;
`value` is the actual call/configuration argument, or the inactive input. Thus a
resident loader can record authored device placement `none` and effective `cuda`,
and a connected recipe can supersede its authored VAE switches. Inactive settings
are not claimed to affect inference. Metadata records only the SHA-256 of an
exact adapter-owned image contract, without serializing arbitrary nested inputs.
Its mismatch holds evidence, without changing ordinary execution. Each bound
entry retains its current literal/connected/override origin, independently of
its disposition. Cache reuse retains the actual successful call evidence.

Plain text-to-image generation captures the requested controls before adapter
normalization and records the effective controls dispatched to Diffusers. PAG
scales count as consumed when passed to the upstream call. An adapter's native
prompt-length parameter is mapped back to the corresponding generic control.
Controls that the call skips retain their authored values as inactive. External
generators, pre-encoded prompts, custom schedules, latent outputs, and other
unreviewed call variants retain their legacy receipt scope.

`inputProjections` and `outputProjections` contain fixed plain configuration
projections with `kind`, `values`, and `sha256`. Their digest is SHA-256 of the kind,
a newline, and sorted compact ASCII JSON of the values. Input projections retain
the exact connected node/port or literal/override origin. Supported projections
include the disabled quantization marker, the scalar execution recipe, and the
bounded RGB image supplied to reviewed single-image edits. The image projection
records dimensions, byte size and a pixel hash before upstream preprocessing.
The input must be connected and free of run-time overrides for complete edit
accounting. The recorded dimensions describe the supplied image. The selected
pipeline and its effective arguments determine the eventual output size.
Enabled quantizers, nonempty mapping options, opaque values and unknown
configuration keys remain unsupported evidence. Consumers must join
producer and consumer identities/digests; a graph wire alone is not that proof.
Configuration arguments do not assert that an optional library feature was
implemented or applied by a model that lacks it.

`unaccountedFields`, `omittedFields`, and `complete` disclose coverage. Missing or
unknown submitted literals make the bound section incomplete, including values
filtered out before dispatch. Unknown values and runtime objects are never copied.
The section is capped at 32 KiB; if the combined bound node would exceed 64 KiB,
the full section is replaced with an explicit incomplete marker and legacy fields
remain unchanged. Whole-receipt sizing reserves legacy node records first, then
uses remaining space for optional accounting. `fieldAccountingStatus` (schema
version 1) reports `truncated: true` if any accounting section could not fit;
this never sets legacy `truncated`, evicts a legacy ancestor, or clears the v1
summary/task proof. Consumers requiring accounting must reject that status.

The two Hugging Face speech consumers account for the timestamp argument and
whether chunk length and stride reached Transformers. The sequence-to-sequence
consumer also accounts for its task and optional language hint. With
`MODIFF_CAPTURE_BUILTIN_MEDIA=1`, the consumers record the bounded frame-first
audio identity at their input before downmixing and clipping. This can be
matched to the connected audio loader output. Direct file arguments do not
produce consumer-side file evidence. The receipt contains no samples,
internal Transformers state, or transcript.

The ordinary direct SD 1.5 Inpaint action can account for the exact pinned Hub
pipeline's two PIL input arguments. It records the RGB source as
`decoded-image-v1` and the single-channel grayscale mask as `decoded-mask-v1`,
before Diffusers preprocesses either one. Both projections carry decoded
dimensions, byte sizes and pixel hashes. In an isolated capture they can be
joined to the two distinct Image Load node records and the exact submitted
input wires. The reader verifies those joins and the selected model revision.
The action still supports its existing input forms. Only the reviewed
single-image, single-mask configuration contributes this accounting.

Existing ancestry and task/attempt identity limits still apply. Completeness is
field accounting only: it grants no canonical execution, Auto, hardware, quality,
rights, publication or release qualification. A paired client/recorder must
explicitly implement and verify this new section before using it as proof.

The built-in `modules.ModularDiffusers.ModelsLoader` may additionally publish
`appliedAdapters` (schema version 1). This observes the genuine resolved adapter
tuple after official activation and scheduler application; ordinary dispatch
seals it only after loader/output completion and any native/selected-component
owner seal. It is separate from submitted graph controls and artifact preflight.
Custom owners and arbitrary suppliers cannot produce this evidence.

A complete section has `status: "complete"`,
`source: "backend-adapter-application"`, a 32-character lowercase-hex
`applicationId`, `observation: "activated" | "reused"`, ordered `adapters`, and
`stateSha256`. Each adapter contains `adapterName`, numeric `scale` (including
zero), opaque historical `descriptorSha256`, safe `artifact`, and `scheduler`.
Hub artifacts contain exactly `source: "hub"`, `repository`, immutable
40-character lowercase-hex `revision`, `weightName`, and content `sha256`;
local artifacts contain only `source: "local"`, `weightName`, and `sha256`.
`weightName` is the validated artifact-relative alias, including a repository
subdirectory when declared. It is distinct from the basename passed with the
private load directory; no filesystem root or resolved local path is exposed.
`scheduler` is null or `{className, configSha256}`. Its digest authenticates the
explicit descriptor override config, not unspecified upstream scheduler defaults.

The projection allows at most 32 adapters, 128-character identifier-like adapter
names (`[A-Za-z0-9_-][A-Za-z0-9_.-]*`), 128-character scheduler class identifiers,
256-character repository/relative weight names, finite scales in `[-20, 20]`,
and lowercase 64-character descriptor/content hashes. Existing stricter artifact
validators still apply. These evidence-only restrictions do not change accepted
loader inputs. Unsupported metadata reports unavailable instead of serializing
paths, URLs, credential-like names, arbitrary objects, or supplier results.
The canonical adapters payload is capped at 32 KiB.

`stateSha256` is `sha256:applied-adapters-v1:` followed by SHA-256 of the UTF-8
existing Block-v2 canonical JSON for `{"adapters": [...]}`. That contract uses
ECMAScript number spelling and UTF-16 key ordering; scales `0.0`/`1.0` and `0`/`1`
produce identical state digests. Scheduler `configSha256` uses the same canonical
JSON with prefix `sha256:`. Historical descriptor hashing remains unchanged and
must not be reconstructed with a different number serializer.

A fresh successful application/removal receives a new application identity.
An unchanged cache hit retains that identity and reports `reused`, only when the
existing native/selected-component seal verifies the same valid owner. Fresh
observations outside that reusable owner scope do not grant later reuse proof.
Failed, partial, replaced or invalidated owners cannot retain a complete current
projection. A complete empty array means an observed successful empty application
or removal; absence never means that no adapters were applied.

Noncomplete sections have only `schemaVersion`, `status`, and `reason`.
`status: "unavailable"` uses `unobserved-application`, `owner-invalidated`,
`unsupported-owner`, or `unsupported-projection`. `status: "truncated"` uses
`record-size-limit`. Existing v1 and field-accounting evidence reserve their
budgets first; this optional section cannot evict their records or change their
summary/task semantics. Top-level `appliedAdaptersStatus` (schema version 1)
reports `truncated: true` if any new section could not fit the record or receipt.
Consumers requiring applied evidence must reject unavailable/truncated/absent
sections and join the actual owning node, task/attempt/ancestry, ordered graph
descriptors and artifact identities. The section proves an adapter application
observation only, not native media quality, resource fit, rights or publication.

Ordinary image actions replace the preliminary capture after adapter aliases and
optional call inputs are applied. Guidance aliases retain their original graph
wire's provenance. Prompts consumed by the adapter's internal embedding bridge
remain captured; externally supplied embeddings make the unused text controls
`null`. A supplied Generator does not establish the saved seed or its current RNG
state, and a custom sigma schedule does not establish the saved step count;
those receipt values are `null`, without changing the requested form snapshot.
Optional absent image/latent outputs do not invalidate a successful node cache.

Ordinary audio actions capture normalized steps and guidance from the active
adapter immediately before dispatch, retaining the original connected control's
provenance. Inactive controls for other audio adapters do not enter the receipt.
`audioDuration` records requested generation duration, and `sampleRate` records
the requested delivery rate after resampling, not the decoder's native rate.

`PATCH /studio_outputs/{output_id}` accepts exactly `{ "favorite": true }` or
`{ "favorite": false }`. Unknown fields, non-boolean values, and malformed bodies
return `400` without changing history. Execution receipts, task/node/attempt
identity, media references and captured settings are immutable through PATCH.
A valid favorite update for a missing output returns `404`.

### Errors

Most JSON failures include an `error` value and may include `message`, `category`, `error_code`, recovery guidance, task/node identity, runtime hints, memory state, or loader diagnostics. Error payloads are richer for graph execution than for older utility routes. Clients should preserve unknown fields and fall back to HTTP status plus human-readable text.

## File boundary

Relative file operations resolve against configured `[paths] work_dir`; runtime persistence normally lives under `[paths] data`. Browsing, previews, and streams resolve canonical paths and reject traversal, sibling-prefix tricks, and symlinks that escape their configured root. This containment is not user authentication; configure dedicated narrow directories and do not expose the service to untrusted clients.

Uploads are written under configured data subdirectories and share the configured HTTP request cap, which defaults to 1 GiB. A copied workflow-share preview is limited to 256 MiB. Public share responses expose their media URL, hash, filename, and content type without leaking backend absolute paths. Studio outputs, blocks, shares, planner history, and downloaded models are persistent local mutations even when initiated through the browser.

## Model and code trust

- `GET /model_cache/storage` reports `cacheFreeBytes`, `dataFreeBytes` and
  `sameDrive` (null when unknown). `indexedBytes` counts regular files under
  configured Hub model snapshots and blobs once per file identity, excluding
  links to other files and unfinished downloads. `indexedRepos` lists model
  IDs represented in that scan. Intersect this with model entries in the
  Hub inventory, which may also include datasets and other cache roots.
  `possibleDuplicateBytes` and
  `possibleDuplicateRepos` estimate repeated, separately stored blobs by ID
  and size. They do not establish byte equality or authorize removal.
  `partial` signals a truncated or unreadable scan. Use `?refresh=true` to
  refresh after a cache change. The endpoint accepts no filesystem target.
- `POST /runtime/attention-check` accepts a device such as `cpu:0`, `cuda:0`
  or `mps:0`. A busy worker refuses the check. Metal probes compare masked
  and unmasked results with CPU math and report only observed operators.
  A probe is separate from a denoiser trace and does not change a workflow.
- `GET /local_models`, `GET /hf_cache`, and `GET /model_cache/diagnostics`
  accept `refresh=true`. Concurrent refresh requests join one model-index
  actualization, and filesystem-heavy filtering, artifact validation, and
  diagnostics scans run outside the HTTP event loop. Hub inventory and cache
  diagnostics results are coalesced and cached only within the exact completed
  index generation. A requested refresh never falls back to a result from an
  older generation: if validation of the new generation fails, the request
  fails instead of reporting a previously installed model as ready. App-owned
  Hub downloads, cache deletions, and incomplete-download cleanup advance the
  same generation after their mutation completes.
  Full and compact `/hf_cache` records may additionally include
  `observed_selections` entries for reviewed
  catalog pipeline selections with a `modular_model_index.json` or
  `model_index.json` marker. Each entry checks exact file sizes and managed
  snapshot/blob containment in the one snapshot selected by normal loader
  cache precedence. Separate roots are never combined. Selected loader configs
  and shard indexes must parse as JSON objects within 1 MiB each. An oversized
  metadata file with a matching catalog size is inaccessible. These checks
  do not read or hash tensor payloads, install files, or qualify execution.
  Each entry identifies `revision` and `files` and reports `complete`, `state`,
  `totalBytes` and `downloadBytes`. An incomplete selection may list
  `missingFiles` from the catalog. Download bytes are the sum of missing or
  damaged files before transfer deduplication. An inaccessible selection
  has a null estimate. The following states guide the user action.

  | State | Meaning and action |
  | --- | --- |
  | `complete` | The required files are present at their expected sizes. Check runtime and memory separately. |
  | `absent` | Download this variant if desired. A shared file alone does not indicate a previous installation. |
  | `revision_missing` | Download the selected immutable revision. |
  | `partial` | Resume the incomplete selection described by the matching local download plan. |
  | `damaged` | Repair a size mismatch, malformed loader metadata, or a missing file from a previously verified installation. |
  | `inaccessible` | Recheck the managed cache and permissions before attempting a download. |

  For pipeline loaders that specify a revision alone, `observed_revisions`
  contains `revision`, `complete` and `state` for each reviewed commit. A usable
  snapshot passes the revision's shard and receipt checks and contains a
  catalog file set. This check permits absent repository documentation
  (`README.md` and `.gitattributes`) in existing snapshots without a download
  receipt. Always use the stricter `observed_selections` for an explicit
  file list. A missing receipt alone says nothing about the installed revision.

  On a machine without a cached repository, `GET /model_capabilities` can supply
  `weightFormatBytes`, mapping known formats to the byte totals of the exact
  published repository, immutable revision and file selection. These totals
  are storage sizes, independent of the memory planner.

  `planned_revision` and `planned_files` remain historical download-receipt
  fields. A current exact observation takes precedence over that receipt,
  including when an unrelated native selection is incomplete. Missing or
  invalid selected files remain unready; ordinary loaders still verify their
  required content. Artifact layouts without this additive observation retain
  their existing inventory contract.
- Studio requests `GET /health`, `GET /runtime/optional-runtimes`, and
  `GET /model_capabilities` alongside model discovery. Hardware/package probes,
  optional-runtime inspection, capability construction, and JSON encoding for
  those control responses run outside the HTTP event loop; simultaneous
  identical requests share one build. The multi-megabyte default capability
  response is serialized and cached before the HTTP listener opens, so normal
  Studio discovery never performs its JSON encoding while liveness requests
  are in flight. The stable runtime identity is seeded from the startup
  hardware probe, while `GET /system_stats` remains the off-loop dynamic
  hardware-statistics endpoint.
- `POST /hf_token` validates a token and writes it in plaintext to ignored `config.ini`.
- `POST /hf_download` accepts a JSON object with `repo_id`, optional `sid`,
  `repair`, `repair_source_repo_id`, a `files` string list, and an optional exact
  lowercase 40-character commit `revision`. Concurrent requests for one
  repository may join only when both the immutable revision and file selection
  match. When `revision` is omitted for a repository in the reviewed artifact
  catalog, the server selects that repository's immutable catalog revision;
  uncataloged user-selected repositories retain their existing Hub behavior. It
  can consume substantial network, disk, RAM, and accelerator resources. Every
  new app-owned task first resolves the same plan returned by
  `GET /hf_download/plan?repo_id=...`, requires a known immutable byte count,
  reserves that remaining size across the active queue, and preserves at least
  64 GiB free on the cache volume. An unknown plan fails with HTTP 503 and a
  plan that does not fit fails with HTTP 507; neither path deletes older models
  or starts a snapshot download. App-owned model and Gallery snapshot payloads
  use the standard Hub HTTP path so request timeouts and retries remain bounded
  while completed cache blobs stay intact. The app runs at most two of those
  transfers in total. Ordinary downloads may share that window; a model repair
  waits for active payload transfers to drain and blocks new ones while it
  validates and may replace an invalid target partial. The process-global Hub
  transport setting is restored to its exact prior value after each shared or
  exclusive window drains.
  Final Install/Repair validation checks each selected file's exact byte size
  when known, requested immutable snapshot identity, and managed cache/blob
  containment before telemetry or loader-config parsing. Unknown file sizes
  retain the existing presence-only policy; progress counters do not establish
  exact completeness. These checks run after an explicit transfer, not during
  browsing or polling, and do not implicitly hash model payloads.
- `GET /template_gallery/status` verifies an existing local Gallery against the
  app's immutable Dataset identity. `GET /template_gallery/plan` obtains and
  validates the pinned manifest, returns exact download/staging reservations,
  includes active model-download reservations, and preserves the same 64 GiB
  safety margin. `POST /template_gallery/install` accepts only `{}`, repeats
  that plan immediately before downloading, joins concurrent requests, shares
  the app's two-transfer limit, hashes every staged file, and atomically
  promotes the verified tree. It never deletes model-cache entries. Restart the
  backend after active downloads finish so a newly installed
  `/template-gallery/*` static tree is registered.
- `DELETE /hf_cache/{hash}` deletes selected cached model revisions.
- `POST /custom_modules/add` is the normal intentional Local/Python-file/Hub/Git import: resolve an immutable remote revision, validate, import and enable in one action with `consent: true`. Discovery never enables code. The lower-level `/install` staging and `/{name}/enable` APIs remain available for tooling; `/{name}/reload` binds the current inspected `codeHash` and explicit consent internally. Source/dependency drift blocks execution, and reload releases only the module and dependent caches. See [custom node development](custom-nodes.md) for requests, bounded file sizes and resource declarations.
- The historical contract-only Modular Diffusers nodes may expose `trust_remote_code` for stored-graph compatibility, but repository Python and standalone component loading with remote code are rejected before upstream construction. Custom Modular pipeline and Dynamic Block execution is limited to an exact cached 40-character Hub commit whose canonical `modular_model_index.json` resolves to MoDiff-reviewed installed Diffusers pipeline/block exports and pinned official Diffusers or Transformers components. MoDiff revalidates the repository identity immediately before copying the reviewed metadata into a private content-addressed snapshot. Local mutable repositories remain preview-only, and neither a preview nor a persisted checksum grants repository-code authorization.

HTTP reads and mutations require a literal loopback destination and peer. Browser requests with an `Origin` header must also use a loopback `http` or `https` origin; CLI HTTP clients without an `Origin` header remain supported over loopback. WebSocket upgrades use the same destination and peer boundary, browser clients must send a loopback Origin, and native clients without one are accepted only over a loopback connection. The initial `welcome.recent` list uses the same compact receipts as `GET /queue`; full completed workflow snapshots remain available through `GET /runs/{task_id}`. The separate supervisor control server binds to `127.0.0.1` and likewise rejects non-loopback browser origins.

## Compatibility

Stable product routes such as `/graph`, `/queue`, `/studio_outputs`, and `/workflows/share` should remain compatible with the separate MoDiff-client repository. Python integrations should use the `modiff` package, and backend routes do not use a package-name prefix.

### Workflow Auto plans

`POST /auto_resource/workflow` accepts `{ "schemaVersion": 1, "graph": { "nodes": {}, "paths": [] } }` with a nonempty existing executable graph and optional `loops`. It validates reviewed model profiles, artifacts and resource candidates without executing nodes or installing models.

The response includes `canAutoRun`, `issues`, `loaders`, `adapters`, `requirements`, `retainedRequirements`, `capacityRequirements`, `workingMemoryPolicy`, `available`, `sharedMemory`, `patches`, `graphHash`, `plannedGraphHash`, `resolvedFields`, `requiresPreparation`, `preparationNodeIds`, `deferredFields` and `schedule`. A pending data preparation plan is provisional: actual outputs must pass another plan before model allocation. Only existing `offload_mode`, `auto_offload` and supported native `weight_loading_mode` fields may be patched, including the authoritative offload field of a connected reviewed execution recipe; model identity, precision and creative inputs are preserved.

Every Automatic execution, including a managed Studio workflow, requires a whole-workflow planning receipt before runtime preparation. A primary-model `autoResourcePlan` alone is insufficient; missing receipts fail with `workflow_auto_plan_required`. Custom memory preserves explicit graph settings. A whole-workflow plan owns execution resource settings and is not overwritten by the primary-model candidate. It grants one graph attempt; primary-model retry recipes are not selected for that execution. A failure needs a fresh whole-workflow plan.

Requests carry `runtimeHints.workflowAutoPlan` with `schemaVersion: 1`, `graphHash` and optional `resourceControlGroups` (arrays of `{nodeId, field}` bindings for shared `offload_mode`, `auto_offload` or `weight_loading_mode` controls). The backend verifies the graph hash, prepares supported data-only suppliers through the existing executor when needed, validates mirrored settings, and replans from fresh outputs. It emits existing `auto_resource_plan_applied` events with optional `resourceUpdates` containing `{nodeId, field, value, previousValue}`. The client applies those updates only to the owning workflow with unchanged fields. `runtimePreparation.workflowAuto` in task receipts records resolved fields, applied updates, preparation nodes, schedule and actual releases.

Shared loaders count once. Independent loaders remain separate owners. Static Auto tiers declare `memorySemantics: "machine_capacity"`: their RAM and VRAM numbers are machine admission classes, checked against total capacity with the existing nominal-tier tolerance. `capacityRequirements` takes the maximum class across owners; those classes are never added together or treated as additional free working memory. Offloaded shared/unified accelerators retain the existing accessible-capacity policy. Disk requirements still describe actual free space.

Built-in direct Diffusers image, audio and video loaders construct independent
pipeline objects for different node IDs. Their graph-derived cleanup identity
therefore includes those owner IDs: switching to a different direct-loader
graph releases stale app-owned model caches before loading, even when its
artifact and settings match. An unchanged direct-loader graph can reuse its
resident pipeline. Existing Modular shared-component ownership remains
separate. Cleanup metadata grants no model or execution qualification.

`workingMemoryRequirements`, when explicitly declared by a reviewed recipe, describe working demand and are additive across independent owners. `requirements` and `retainedRequirements` report those working demands and the runtime headroom policy. A capacity-only recipe reports `workingMemoryPolicy: "runtime_headroom_policy"`: its model-specific working demand remains unmeasured. The existing free-memory floors apply once per workflow; they do not establish measured workload fit. A separately declared working contract reports `explicit_working_demand`. Neither policy upgrades artifact, execution, or performance qualification.

Dense native image candidates may additionally report
`parameterStorageLowerBound`: the exact installed revision and requested dtype,
per-component `components`, `totalBytes`, `largestComponentBytes`, and
`proofScope: "parameter_storage_lower_bound_only"`. It is obtained from bounded
local Safetensors metadata without loading models, importing their code or
downloading files. This minimum does not establish activation peaks or fit.

Native image admission also requires matching `parameterConversionReserve`
metadata with `proofScope: "source_requested_loading_overlap_only"`. It binds
source and requested payloads, conversion bytes, shard-layout hashes and serial
or conservative overlap to the same revision, dtype and component set. Missing
or invalid conversion evidence refuses the known native image loading route.
The record is a conservative storage envelope, not measured resident memory.

Owners can additionally report `parameterConversionRequirements` and
`parameterConversionAdditionalBytes` for transient CPU conversions beyond
retained storage. Supported `weight_loading_mode: "cuda"` candidates report
`parameterLoadingRequirements.vramBytes` and
`parameterGpuLoadingAdditionalBytes` separately from inference residency.
Cold CUDA loading reserves the largest complete component plus the existing
inference headroom. Only an exact complete warm owner waives the cold staging
and conversion additions. Dispatch and scheduled next-owner checks retain the
cold requirements after replacement. CPU is the default; graphs lacking this
ordinary advanced control are preserved without an inserted field. See
[Workflow Auto memory contracts](workflow-auto-memory.md) for eligibility,
source-conversion, disk-LoRA and pool-specific credit rules.

`weight_loading_mode: "ssd_stream"` is the exact-weight SSD streaming choice.
Auto may add it as a placement alternative when the original recipe and the
installed checkpoint layout support streaming. On Windows the plan also reports
the required and available `systemCommitBytes`. An explicit streaming selection
is refused when its exact artifact, requested operation or memory budget is
unsupported. The resolved execution inputs record the consumed loading mode.
See [SSD streaming coverage](workflow-auto-memory.md#stream-weights-from-ssd).

For these declared native image profiles, candidates may also include existing
CUDA placement alternatives. `placementAlternativeOf` identifies the unchanged
original candidate; each alternative has a stable placement suffix. Alternatives
preserve the model, immutable artifact, dtype, quantization and workload. A pinned
qualified offload selection stays binding. Missing validated dense storage
metadata does not create additional ready alternatives.

An already admitted default without cache preparation keeps its placement.
Projected-cleanup admissions cannot preempt a fully admitted exact complete
warm alternative. When resource admission fails or cache preparation is needed,
the planner evaluates at most 64 complete plans using only the profile's
declared alternatives and the same hardware and artifact snapshot. It returns
resource-field patches only for a fully admitted graph; a failed search returns
the original refusal without patches. This is bounded placement selection, not
measured fit or additional execution qualification.

Affected workflow owners report `parameterResidencyRequirements` separately
from capacity tiers, with `parameterResidencyPhase: "cpu_resident"` or
`"cpu_loading"`. Native CPU execution, model CPU offload and group CPU offload
retain component storage on the host. Fully resident accelerator placement first
loads the component bundle on CPU; incremental disk offload requires at least a complete
component during loading. Known storage is included in `requirements`; unknown
working demand keeps `runtime_headroom_policy` and its free-memory headroom.
An explicit complete working budget retains its existing meaning.

For declared unquantized native image owners on the primary dedicated NVIDIA
CUDA device, `parameterResidencyRequirements.vramBytes` also includes known
parameter storage: all components for resident placement, or the largest
component for model CPU offload. This minimum is checked against observed free
VRAM with the existing inference headroom and exact pool-specific live storage
credit. Group-offload GPU peaks remain unknown. Shared/unified memory, other
accelerators and other CUDA indices retain their existing planning behavior.

For a loading-only owner, `parameterLoadingAdditionalBytes` identifies the
known loading minimum beyond its declared RAM working demand. That additional
cold requirement can be waived only for the exact successful native owner whose
required ComponentsManager IDs, objects, collection and cached output remain
live. The server validates this using internal weak bindings; request fields or
summed CPU/GPU byte amounts cannot grant complete-owner reuse. Partial eviction,
replacement or a changed owner returns to cold loading. Disk placeholders do
not grant measured CPU storage credit.

For declared native image disk-offload LoRAs, reviewed mutation targets load
last and remain intact until the official Diffusers adapter loader, activation
and scheduler configuration finish. Their loading minimum is the larger of
the sum of those target components and the largest remaining component;
adapter conversion and runtime headroom are additional requirements. Missing
validated target storage cannot establish a smaller Auto loading budget.

A successful disk-LoRA owner binds the ordered immutable adapter descriptors,
resolved loader inputs, implementation, cached output and live component
ownership. An unchanged owner can remain warm. Adapter addition, removal,
replacement, strength or scheduler changes, changed loader inputs, partial
eviction, shared mutation targets and implementation changes require ordinary
owner preparation before loading. Unrelated caches and detached material
outputs retain the existing preservation rules. Conflicting adapter scheduler
overrides fail before owner release or allocation. These checks do not execute
arbitrary suppliers during planning or change audio/video adapter behavior.

Per-load Diffusers group-disk files follow the lifetime of their actual component,
submodules and installed hook/configuration users. The logical graph owner ID
stays unchanged; a SHA-256 storage name keeps opaque Block IDs local to the
offload cache. Scope/component path segments reject traversal and indirection.
A weak resource lease removes only its exact contained load directory after all
users are released and its filesystem identity remains unchanged. Shared or
retained hook users keep their files; detached media remains governed by the
existing release rules. Whole-runtime cleanup collects dropped references first
and preserves the disk root while live leases remain, reporting this through
its existing cleanup errors. The released-offload-file diagnostic counts files
removed by explicit root cleanup; it excludes files already reclaimed by lease
finalizers. After ordinary idle shutdown drains workers, cache ownership is
released through the existing cache lease and model executor before that
executor closes. Busy or undrained work and externally retained hooks preserve
their files. Forced termination can leave remnants for later explicit idle
cleanup; ordinary finalization does not prove crash reclamation.

Known dense group-disk owners also report `parameterDiskRequirements` with a
`diskFreeBytes` allowance for serializing the complete base component set.
`parameterDiskAdditionalBytes` is the amount above the existing declared disk
floor. Only an exact complete warm owner can waive this extra cold serialization;
the existing disk floor remains. Adapter conversion and working-memory budgets
do not establish exact serialized adapter storage.

Scheduled attempts start cold and carry
the same storage requirements into post-release capacity checks. These fields
do not change audio/video planning or grant model, memory or hardware
qualification.

Forced `_native_math` attention needs a declared working-memory budget when
Auto selects a machine-capacity recipe. This guard applies to both native
loader controls and a connected Diffusers Execution Recipe, including bounded
Primitive controls. Auto preserves the authored attention setting in its
resolved receipt; it does not silently replace an unbudgeted math policy.

The built-in Spandrel Upscaler can declare a separate `resourceOwnerKind: "auxiliary_model"` for the exact installed `amd/realesrgan-x4plus/RealESRGAN_x4plus.pth` revision `bda69abcaf525425b371622349e975245ae090c2`, SHA-256 `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`. This bounded contract covers a single reviewed native text-to-image DecodeLatents output up to 1024 by 1024, tile size 256, overlap 32 and downscale 0.5. The normal controlled-artifact resolver checks installed bytes without loading the model or downloading files. Other selectors, image suppliers or settings need their own reviewed bound or Custom memory policy; the unrelated x2 Expert profile is not substituted.

This auxiliary contract records known float32 weight/input/output storage and keeps the runtime headroom policy for unmeasured activations and loading transients. It has no invented machine-capacity class or measured performance qualification. The executor samples actual free memory immediately before auxiliary allocation, including retained-owner runs; projected cache reclamation is never free memory at that boundary. Both generation and upscaled Preview outputs remain part of the normal graph.

The reviewed Qwen control-image branch can also declare a separate auxiliary owner for `AutoModelLoader`: `InstantX/Qwen-Image-ControlNet-Union` at `b13036f066d6dee7c20513e263d3d673055e9de8`, BF16, empty variant/subfolder/class override, repository code disabled, primary CUDA device, and explicit `none` offload. Inspection verifies the installed immutable config, full weight SHA-256 and bounded Safetensors header without loading a model, querying CUDA or downloading files. Its 181 BF16 tensor storages contain 3,536,007,168 bytes. This known storage is budgeted with conservative host-loading storage and accelerator storage; activation peaks remain unmeasured and retain the runtime headroom policy. Hashing the 3.54 GB file adds read-only validation I/O to inspection and dispatch.

The auxiliary model must feed both the accepted Qwen 2512 ModelsLoader and that owner's Controlnet action, with the same VAE and sealed control/denoise/decode route. It remains live alongside the base owner through decoding and cannot be released early. A repeat run can credit only unique measured tensor storage belonging to the same valid loader cache identity; the executor rechecks that identity and storage immediately before the auxiliary node executes. Shared storage is counted once, conservative free-memory floors remain, and stale or missing ownership falls back to the cold allocation budget. Modified identities, placements, suppliers, branches or unsupported workload geometry fail closed. This declaration is not a measured fit, Windows qualification or performance proof.

Single/shared-owner caches remain reusable. Independent owners with explicit working budgets use a dependency-respecting lifetime plan when it lowers peak memory; the same executor releases completed model caches and checks actual free memory before each subsequent owner. Detached material outputs survive, shared ownership stays live, and opaque model/device outputs block unsafe release. Loops retain all participating owners until the loop finishes. Release notifications use `auto_resource_cleanup`.

Idle workflow planning samples actual available memory and verifies loader,
upstream-input, and cache identities before recognizing reusable owners. Only
unique measured tensor-weight storage reduces an explicit working-memory
budget or verified resident-storage minimum, in the memory domain where it
resides; inference headroom remains reserved. Capacity classes receive no
storage subtraction. A complete-owner loading exemption is separate from this
pool-specific storage credit. Process
RSS is not reclaimable model RAM. Shared/unified memory remains one physical
pool: accelerator requirements also count against host memory. Form/catalog
forecasts may additionally count idle allocator blocks (`reserved - allocated`),
but never treat live GPU weights as free memory.

Idle whole-workflow inspection uses the existing cache and model-I/O leases.
Busy inspection uses a previously validated runtime/hardware snapshot, performs
no accelerator probe or allocator operation, and asks the operator to plan again
if no current validated snapshot is available. Dispatch validates actual
readiness and capacity again.

For the declared primary dedicated-CUDA image scope, relevant GPU resource
pressure can trigger one `empty_cache` attempt under the existing owned model
thread and resource lock, followed by a fresh hardware sample and the same
complete planner. Its private budget spans one graph attempt and its replans;
idle HTTP inspection has its own bounded budget. Live owners stay registered.
Allocator reservation counters grant no workflow capacity credit. A failed
clear or insufficient observed free memory remains a refusal.
Eligibility requires a known GPU parameter minimum or an exact complete warm
native image owner with validated dense storage metadata. The latter can cover
unchanged group offload without inventing its GPU peak; cold group placement
does not acquire this warm-owner permission.

If measured application weights could satisfy the working demand or runtime headroom policy after release, the
workflow plan sets `requiresCachePreparation`. Execution releases those caches
and samples actual capacity again before loading weights; a forecast never
authorizes an allocation on its own. External pressure, retained references,
incompatible recipes, and insufficient inference headroom can still block Run.
Custom memory policy keeps explicit settings and does not acquire an Auto
capacity guarantee.

The exact `PipelineQuantizationConfigV2`, `DiffusersExecutionRecipe`, and `OutpaintCanvas` built-ins are reviewed data-only operations; `StitchImages` uses the existing Image Operations data contract. Planning never constructs a quantizer, executes a recipe, reads arbitrary supplier output, or loads weights. A connected recipe's device and offload controls are authoritative. Safe connected scalar controls are inspected or prepared through the existing executor. Per-component quantization and unsupported placement, compilation, cache, or memory-limit overrides produce explicit Custom-memory blockers instead of being ignored.

Native Models Loader attention and optional VAE controls are captured through
the same bounded scalar inspection and dispatch validation. Auto preserves these
settings; it does not select a different attention kernel. Native LoRA descriptor
chains must use exact `Lora.lora` → `Lora.previous_loras` connections and terminate
at `ModelsLoader.lora_list`. Auto inspects each pinned descriptor's byte/shape
budget once per receiving model owner, in executable order. Arbitrary list
suppliers, disconnected adapters, unresolved artifact controls and duplicate
adapter names do not establish a resource envelope.

To observe a locally authorized isolated backend's host memory, use the bounded read-only capture helper:

```bash
./.venv/bin/python scripts/capture_runtime_memory.py \
  --pid <backend-process-pid> --output /tmp/new-host-memory.jsonl \
  --duration-seconds 900
```

The output path must be new. Capture is limited to one hour and binds the process PID plus creation time. Timestamped OS available RAM, process RSS, optional PSS/USS, and swap observations can be correlated with queue/node events and the backend's existing graph allocator measurements. Samples are lower bounds on peaks, include external system pressure, and never become reclaimable-memory credit or a model fit/performance qualification. The helper imports no Torch and does not change caches, packages, model data, or the runtime.

Unknown model recipes, unreviewed custom/model-dependent resource suppliers, missing artifact evidence, nondefault accelerators and insufficient peak capacity produce explicit blockers. Expert preserves existing validation and explicit settings. Workflow receipts do not grant catalog, publication or model qualification authority.

Reviewed Modular workload inputs include `state_input__*`, `iteration_input__*`,
and constant resource entries in lowered `iteration_bindings`. Their original
API fields remain bound to dispatch validation. Resource values computed within
a loop need an established upper bound; without one, Auto reports a blocker and
Expert remains available. A missing candidate batch size covers only the legacy
single-item workload, never a larger batch. Larger batches require explicit
matching candidate evidence and resource requirements.

When preparation defers all patches, `plannedGraphHash` equals `graphHash`.
After preparation, the new hash includes precisely the applied patches. Built-in
`Tensor.SeededGenerator` and `Tensor.AttentionArguments` are data-only operations;
this does not admit arbitrary Tensor actions. Shared outer graph ancestors execute
once per attempt, so consumers share a Generator's advancing state. A new attempt
creates a fresh Generator. Explicit loop bodies retain their iteration semantics.

### Deterministic image transparency

Load Image derives its alpha mask from the file's original transparency before
applying the selected alpha-channel conversion. Palette PNG transparency and
RGB/grayscale PNG color keys count as transparency alongside explicit RGBA/LA
channels. Remove Alpha returns RGB without a retained transparency marker;
Ignore preserves the loaded image's original mode.

Adjust Image, Filter Image and masked compositing preserve that transparency.
Stitch Images composites it against the selected background. These operations
use Pillow's normal RGBA conversion and do not modify the input image.

Save Image fails with an actionable error if no selected image can be saved,
including empty input, unsupported formats and write failures. The original
encoder or filesystem exception remains its cause. A failed save is not cached
as a successful output; successful batch files retain their original order.

Unsharp Mask accepts whole-number radius controls from 1 to 63, including the
historical float representation. It retains the existing next-odd-kernel rule
for even values. Fractional, nonfinite and out-of-range radii fail before kernel
construction; creator defaults and saved control values are unchanged.

### Cached image pipelines and explicit dimensions

Ordinary image pipeline loaders resolve a pinned, local-only Hub selection to
its exact managed snapshot directory before calling Diffusers. This uses the
existing cache containment and immutable-revision validation. It avoids treating
unrelated weight folders in a repository as missing pipeline components. Diffusers
still validates the selected pipeline's required files; no download, alternate
revision, remote code, or serialization fallback is enabled by this resolution.
Individual component loaders and explicit local selections keep their existing
paths.

DreamLite Mobile's direct Edit adapter aligns tiled conditioning latents with
the dtype requested by the pipeline. Diffusers 0.43's tiny VAE stitches tiles
into a float32 buffer, which would otherwise promote the input to the denoiser.
The adapter keeps the selected VAE tiling and offload settings.

Direct pipeline mutation state is owned by the actual `LoadPipeline` node and
its ordered declared pipeline connections. Image `LoadAdapter` and audio
`LoadAdapter`, `SetAdapters` and `FuseAdapters` use this shared cache contract.
Several consumers may share one terminal mutation chain. A vanilla bypass or
different mutation branch on that same mutable pipeline is rejected before
model construction; use independent pipeline loaders for different policies.
An empty image adapter remains a passthrough and preserves any upstream policy.

Changing, removing or reassigning a mutation destroys the affected old/new
owners and their cached consumers before replacement allocation. Unrelated
owners and shared scalar suppliers remain resident, while completed material
media is detached and retained. Unchanged literal policies and prompt-only edits
keep compatible warm owners when loading and mutation controls are literal.
Changing loader construction controls, including VAE flags, also releases the
owner before replacement allocation. Reuse requires the same live loader/output,
implementation, registered model identities, successful complete mutation chain
and valid mutation caches;
explicit output-cache invalidation or a failed/partial mutation cannot qualify.
Literal adapter content identities are rechecked after chain dispatch before
the owner is marked reusable.

Connected loading or mutation controls are resolved only by ordinary node
dispatch and conservatively prevent warm-owner reuse, even when the connected
supplier itself remains a cache hit. The existing hinted connected
`LoadAdapter` artifact-receipt rejection remains unchanged. Undeclared pipeline
passthroughs and mutations inside loop bodies require a separately reviewed
ownership/iteration contract and fail before model construction. The existing
`ApplyPipelineRuntimeConfig.configured_pipeline` passthrough remains executable
with this conservative reload policy. Union inputs, alias fields and other
undeclared consumers of a canonical owned pipeline also prevent warm reuse;
inspection never executes them to infer ownership. These cache
markers do not grant Auto eligibility, resource credit or model qualification;
the existing downstream direct-adapter Auto rejection remains in force.

Hunyuan-DiT's generic image adapters accept explicit width and height from 512 to
2048 in 32-pixel increments, with a combined ceiling of 1,048,576 pixels. The
1024-square default and existing step limits remain unchanged. They disable the
upstream resolution-binning option so a valid requested size is not silently
replaced with the nearest preset. The same declared bounds reach node controls
and backend validation; this is an execution contract, not qualification of every
size or resource policy.

Pipelines without a step callback emit indeterminate generation progress
(`progress: -1`, without current/total step counts or an ETA). Callback-capable
pipelines retain measured per-step progress and the existing interruption checks.

Kandinsky 3, ERNIE Image and GLM Image also separate their 1024-square defaults
from valid explicit dimensions. Their adapters retain the same 1,048,576-pixel
ceiling and allow sides from 512 to 2048. Kandinsky retains 64-pixel alignment;
ERNIE and GLM retain 32-pixel alignment. Precision, guidance, token and step
contracts are unchanged. Image-to-image actions that derive dimensions from the
source image continue to do so; this does not add unused width/height controls.
