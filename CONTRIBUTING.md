# Contributing to MoDiff

MoDiff is an experimental local backend with a separately maintained frontend bundle. Contributions should preserve the local-only security boundary, existing graph/API compatibility, and reproducible dependency state.

Before starting, read [SECURITY.md](SECURITY.md) and the relevant guide in [docs/README.md](docs/README.md).

Before changing nodes, Blocks, graph persistence/execution, model qualification or
integrating another machine's work, read and follow
[Cluster engineering lessons and required procedure](docs/cluster-engineering-lessons.md).

## Development setup

For script-free `uv`/`npm` setup, use [Developer setup](docs/developer-setup.md).

Use Python 3.12 and the native CPU profile used by baseline CI:

```text
uv sync --locked --extra cpu
uv pip install --python .venv/bin/python -r requirements/test.txt
uv run --locked --extra cpu python -m modiff.preflight --json --check-port 8088 --fail-on-error
```

On Windows, use `.venv/Scripts/python.exe` in explicit `uv pip --python` commands.
For NVIDIA choose `--extra cuda`, for Intel `--extra xpu`, and on Apple Silicon
omit the accelerator extra. Use the same extra for sync and run. Keep specialized
AMD environments on their reviewed direct-wheel profile and use
`./scripts/with-runtime-env.sh` there; a generic CPU sync would replace their
Torch stack. Report hardware-specific validation separately.

Do not commit `config.ini`, `.env` files, model caches, generated outputs, local logs, virtual environments, or test caches.

## Historical source-audit fixture

Ordinary setup, startup, preflight and the tiny runtime/LoRA smoke use the
installed reviewed Diffusers release pinned in `pyproject.toml`. They require no upstream checkout.
Static catalog reproduction tests separately inspect the immutable revision
recorded in `data/modular-workflow-contracts.json`. Backend CI fetches that exact
official source into the ignored `.reviewed-upstream/` directory and sets
`MODIFF_DIFFUSERS_CATALOG_SOURCE` only for those checks. Ordinary runtime and
pytest imports keep the installed release. The three dynamic no-weight Modular
catalog CLIs alone launch a private audit child that imports the byte-verified
historical package, verifies its origin and version, and disables operator
config, credentials, custom extensions and downloads. It never installs that
source or changes the parent import path.

For a full local source-audit gate, obtain the same fixture outside the backend
checkout and set its package path. In a POSIX shell:

```sh
git init ../reviewed-upstream-diffusers
git -C ../reviewed-upstream-diffusers remote add origin https://github.com/huggingface/diffusers.git
git -C ../reviewed-upstream-diffusers fetch --depth=1 origin 7ecb1e1b4fe500be7fb7381a7bb79a24d7fa3941
git -C ../reviewed-upstream-diffusers -c core.autocrlf=false checkout --detach FETCH_HEAD
export MODIFF_DIFFUSERS_CATALOG_SOURCE="$(cd ../reviewed-upstream-diffusers/src/diffusers && pwd)"
```

On PowerShell, set `$env:MODIFF_DIFFUSERS_CATALOG_SOURCE` to the resolved package
path after the same Git steps. Regenerators verify the source revision and reject
an unavailable or different checkout. They preserve the historical catalog
revision and source hashes, while recording the current base-runtime dependency
contract separately. Updating catalog provenance is a separate reviewed change;
it must classify added and removed exports before regenerating contracts.

## Backend conventions

- Put backend framework implementation in `modiff/` and built-in node implementations in `modules/`.
- Preserve current HTTP/WebSocket and graph-storage contracts unless a deliberate migration includes client changes and contract tests.
- Keep hardware probes non-fatal and retain CPU fallback when CUDA or MPS discovery fails.
- Treat file access, custom-module installation, remote code, token handling, and mutating routes as security-sensitive changes.
- Avoid importing the full model registry from lightweight diagnostics such as preflight.

### Custom node development

For local/Git Python nodes and pinned Hub Modular blocks, follow [Custom node development](docs/custom-nodes.md). Stage and inspect without imports, explicitly enable the exact code hash, then review/reload after edits. Do not add an unconditional startup import or install dependencies from discovery. Test stale code, relative helper isolation, approval rejection, import diagnostics, and cache ownership through ordinary graph dispatch.

### Adding a node module

Built-in node packages live under `modules/<Name>/` and normally contain:

```text
modules/Example/
  __init__.py
  main.py
```

Use a thin initializer:

```python
from .main import *  # noqa: F401,F403
```

Define executable nodes in `main.py` as `NodeBase` subclasses. The registry inspects class metadata with the AST as well as live imports, so keep class-level `label`, `category`, `params`, and related metadata parser-friendly. Prefer module-level constants over environment-dependent expressions inside class metadata. Optional heavyweight dependencies should be imported as late as practical so an unavailable optional feature does not crash discovery of unrelated modules.

Add focused tests for registry visibility, constructor safety, field contracts, and any runtime behavior that can be validated without downloading a large model.

## Dependency changes

The selected file under `requirements/profiles/`, `pyproject.toml`, and `modiff/compatibility/accelerators.v1.json` jointly define the executable runtime contract. Keep direct wheel URLs hash-verified, keep remote source dependencies pinned to immutable revisions, and keep the reviewed Diffusers release pinned with its locked artifact hashes. Immutable catalog-source provenance describes inspected upstream code; runtime binding describes the distribution actually installed. A normal published wheel needs no Git checkout receipt. After an intentional dependency or profile edit, rebuild the relevant managed profile:

```bash
./install.sh --accelerator cpu --backend-only --repair
uv pip check --python .venv/bin/python
```

For native profiles, update the committed `uv.lock` using `uv lock --upgrade-package <package>` and sync the same accelerator extra. The lock records a reproducible resolution; ordinary libraries can use compatible ranges while Diffusers retains its reviewed release pin. Retain immutable sources and compiled wheel/ABI constraints where the integration needs them. Use the corresponding accelerator when a change affects CUDA, ROCm, XPU, or MPS. Update compatibility claims only when validation supports them.

MoDiff may integrate model libraries officially maintained and published by Hugging Face, but each library remains a separately reviewed execution dependency. Verify its upstream ownership, package provenance, license, supported version, loading behavior, and remote-code boundary. Hub hosting alone does not establish that a library or model is maintained by Hugging Face. Keep execution in the existing backend graph and expose task-generic contracts to the client.

Transformers and PEFT are required base dependencies. Verify ordinary image and LoRA readiness after setup without optional installation or activation. Keep imports lazy. Viewing a template, discovering nodes, or planning Auto must never install packages. Additional optional runtimes require an explicit install action outside graph execution and compatibility verification.

### Review affected workflows before promoting a library upgrade

Run `python -m scripts.runtime_upgrade_review` on the old and proposed trees
with their corresponding locked environments. The command prints a JSON
inventory and exits with an error on unreviewed changes. It does not install
packages, write a new baseline or load models. Compare the resolved execution
profiles, including saved identities, tasks, loaders, optional providers and
available base alternatives. A change to a shared lock can affect every route.
Check the diff of the actual inputs as well as the digest.

The [review record](tests/fixtures/runtime-upgrade-review.v1.json) binds the
base declarations, locked versions and artifacts, accelerator installation
profiles, execution consumers and optional package contracts. Each optional
profile records its purpose and when to test it again. Source exceptions bind
to the specific stable Diffusers release under review.

| Delivery | Interpretation |
| --- | --- |
| `historical` | Saved reference to packages now included in the base installation. Old target records confer no activation rights. |
| `base-or-provider` | Specific public execution profiles have a reviewed stable alternative. The original source identity remains available to saved workflows. |
| `required` | A loader still needs a verified provider or safety package. |
| `feature` | A separate feature, optimization or candidate has its own admission rules. A package name in an old profile ID may differ from the actual installed roots. |

The optional target list describes package qualification only. On a release
change, run the stable tests against each affected workflow and retain separate
proof for isolated providers. Compare real model results, memory use and
recovery on supported devices before enabling an execution route. Review the
exact dependency diff and update only the relevant records and retest reasons.
Keep immutable source receipts, saved profile identities and the historical
catalog separate. An unknown provider, a stale exception or a change to the
consumer list requires another review.

## Validation

The baseline backend checks are:

```bash
uvx --from ruff==0.12.7 ruff check . --select E9,F
uv pip check --python .venv/bin/python
./scripts/with-runtime-env.sh ./.venv/bin/python -m modiff.preflight --json --check-port 8088 --fail-on-error
./scripts/with-runtime-env.sh ./.venv/bin/python -m pytest -q -p scripts.runtime_upgrade_review
```

The wrapper applies the installed accelerator profile's process environment before Python imports Torch. On Windows, run `.venv/Scripts/python.exe` directly in the equivalent commands.

The CPU CI matrix uses the same pytest plugin. Missing, skipped, deselected or
expected-failing required stable probes fail the gate even when ordinary pytest
would exit successfully. Omit the plugin for focused subsets and explicitly
activated optional environments. Add coverage for new base consumers to
`REQUIRED` in [the review script](scripts/runtime_upgrade_review.py). Keep
model-weight, accelerator-only and exact source-provider checks separate.

Native field accounting distinguishes an empty image execution-profile selector
from a selected stage route. The whole-pipeline loader records an empty selector
as inactive; a bound stage profile is recorded only after its existing route
validation succeeds. This does not change model execution or grant qualification.
Keep the paired client's closed accounting validator and the normal-export DDIM
protocol fixture aligned when changing this optional evidence field. Retain old
incomplete native receipts rather than filling in their missing observations.

`pytest.ini` limits default discovery to the maintained `tests/` directory. Keep
preserved source snapshots and executable review helpers outside that directory;
ignored review archives must not run during the ordinary verification command.

To exercise tests requiring an **already installed and activated** optional
runtime, use the verified entry point instead of adding a sealed site-packages
directory to `PYTHONPATH` manually:

```bash
./scripts/with-runtime-env.sh .venv/bin/python scripts/test_reviewed_optional_runtime.py -q tests
```

It validates the active artifact-locked runtime through the normal startup
boundary, performs no installation, and disables bytecode writes in this process
and child generators. Generated `__pycache__` files inside a sealed overlay are
integrity drift, not files to whitelist. Keep base-gate and optional-runtime
results separate; skipped model-library tests are not execution coverage.

Pytest redirects the default extension store to a temporary directory before
collection so registry imports cannot execute or change the operator's installed
custom sources. Extension tests use explicit temporary roots. Subprocess tests
must also isolate extension discovery; they do not inherit Python monkeypatches.

The checked-in image readiness inventory uses a fixed Linux/x86_64 reference
target; `scripts/generate_image_prototyping_readiness.py --check` must reproduce
it on every host. This static inventory is not local runtime readiness. Live
execution profiles continue to resolve the current OS/architecture and installed
runtime through the normal readiness boundary.

On a host with Git Bash or a POSIX shell:

```bash
bash -n run.sh scripts/with-runtime-env.sh
```

Before reporting a live smoke test, confirm port `8088` is free or intentionally reuse the running process. A file-level inspection is not evidence that a model workflow completed; distinguish unit/contract tests, registry import checks, live backend HTTP checks, and real model-generation proof.

## Client-facing changes

The editable frontend source is not in this repository. It lives in the separate MoDiff-client checkout. Do not hand-edit minified files under `web/assets/`.

When a change affects the client/backend contract:

1. Update and validate the client source.
2. Run `npm ci --include=dev` and `npm run check` in MoDiff-client.
3. Mirror the contents of its generated `dist/` directory into this repository's `web/` directory, deleting stale generated bundle files while preserving backend-owned `web/user/` custom fields.
4. After the final mirror, verify the source coverage ledger with `scripts/generate_upstream_coverage.py --check` and the exact reviewed upstream fixtures and Gallery manifest. If regeneration is needed, use that generator and compare the semantic inventory: a bundle fingerprint refresh must not change workflow statuses, model pins or qualification claims. Verify dependent inventories in the order documented in [Cluster engineering lessons](docs/cluster-engineering-lessons.md), then run `python -m pytest -q tests/test_upstream_coverage.py` before the complete backend gate.
5. Verify that `/` and `/assets/index.js` are served by a fresh backend. Verify `/template-gallery/manifest.json` only for an explicit offline/local Gallery build; a remote-asset build intentionally omits that directory and route.
6. Include the matching backend and client commit identifiers in the change description when the repositories are published separately.

See [README.md](README.md#updating-the-bundled-client) for exact-mirror examples.

## Documentation and change descriptions

Update public documentation when commands, extras, routes, storage behavior, trust boundaries, or compatibility guarantees change. Keep claims proportional to the evidence actually run.

Put lasting guidance in the relevant API, runtime, module, or troubleshooting
guide and link it from `docs/README.md`. Keep dated execution trackers, private
task IDs, raw logs, screenshots, recordings, and handoff notes outside public
documentation. Local `reviews/`, `checkpoints/`, and `maintenance/` directories
are ignored; sanitized evidence can be attached to the issue or pull request.

Before committing, inspect `git status --short`, `git diff --cached --stat`, and
`git diff --cached --check`, then review the staged content. Ignore rules do not
remove already tracked files. Keep intentional fixtures, executable catalogs,
and the checked frontend bundle; do not confuse these required artifacts with
local reports, cache contents, or generated model output.

A useful change description includes:

- The user-visible problem and intended behavior.
- Backend/client compatibility impact.
- Security or data-migration impact.
- Exact validation commands and results.
- Remaining hardware, model-access, or live-runtime gaps.

## Visual node discovery

The backend publishes the versioned visual node catalog with the full node registry. Give each new user action a destination in the existing stage catalog and describe its action in language a user can search. Test the published mode against its real schema, both pickers, a typed wire and a saved graph. Preserve author titles, connection roles, model ownership and executable identities. Run the paired catalog tests from the backend and client repositories.

```text
python -m pytest -q tests/test_visual_node_catalog.py
node --test scripts/visual-node-catalog.test.mjs
```

### Custom workspace regression coverage

Use isolated extension and data roots. Check inert review and cancellation,
dependency drift, disabled reopen, a real sample, fallback recovery and
compatible and incompatible reloads. Keep one executable example for each
new authoring pattern. The paired suites are `tests/test_custom_workspace.py`
on the backend and `tests/e2e/live-backend/custom-workspace.spec.ts` on the
client. The browser suite requires an isolated matching live backend and
`MODIFF_RUN_CUSTOM_LIFECYCLE=1`. Only opt in to trusted first-party fixtures.
