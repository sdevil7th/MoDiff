"""Private, bundled examples for explicitly installed evaluation profiles.

Public templates, Auto and Gallery qualification are separate. Only a fixed
recipe ID can select a file. Preview and source media stay in the owner's
work directory and are optional on other installations.
"""

import hashlib
import json
from pathlib import Path

from modiff.diffusers_evaluation_runtime import selected_diffusers_evaluation_authoring_profile_ids
from modiff.model_artifact_catalog import require_catalog_revision


EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "image" / "ideogram-4.6"
PROFILE = "ideogram-46-dev:direct"
REPOSITORY = "ideogram-ai/Ideogram-4.6-dev"
REVISION = "3293483fef40536b15b2edbb9696ecb870432493"
RECIPES = (
    ("first-light-on-the-lake-4k", "First Light on the Lake 4K", "text_to_image",
     "Compose a mountain sunrise with a red rowboat, a timber jetty and soft blue-grey reflections.",
     "2371362f5eae9082b8f5831f5eee6f79d6ec660f9624dbe291b614cd5340a22e", None),
    ("golden-hull-4k", "Golden Hull 4K", "edit_image",
     "Repaint the rowboat and its reflection in warm gold while keeping the lake and morning light.",
     "94e9590f218752f7b1b3d70e32196bf33191a1f48f2dad62acfa52c0c0508329", "first-light-on-the-lake-4k"),
)
PREVIEW_HASHES = {
    "first-light-on-the-lake-4k": "6a1580bf000ff0b1fc602074e3a8939c185b5ae3f6cb4c2045664ecb21baf9ee",
    "golden-hull-4k": "a0761f6947b037061447794d4c2420d76f1c52bf16f88566c765a522d9118cec",
    "first-light-on-the-lake-4k-preview": "52e338a12c305864a410b84c9ec6cf30d6e7ae38311f2fd77e7ea828b2bf1a8a",
    "golden-hull-4k-preview": "7ed4bae97859aa1a4a1d8957460b0191716f24299246bc9190df7511d758b7c6",
}


def verified_bytes(root, relative, digest, *, workflow=False):
    """Bound reads, reject path escapes and tolerate Git's Windows JSON line endings."""
    if not digest:
        return None
    try:
        base = Path(root).resolve(strict=True)
        path = (base / relative).resolve(strict=True)
        limit = 512 * 1024 if workflow else 32 * 1024 * 1024
        if not path.is_relative_to(base) or not path.is_file() or path.stat().st_size > limit:
            return None
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except (OSError, RuntimeError):
        return None
    if len(data) > limit:
        return None
    if workflow:
        data = data.replace(b"\r\n", b"\n")
    return data if hashlib.sha256(data).hexdigest() == digest else None


def expert_templates(work_dir, key=None):
    """Return visible cards or open a fresh graph with an optional local input."""
    cards = []
    if (PROFILE not in selected_diffusers_evaluation_authoring_profile_ids()
            or require_catalog_revision(REPOSITORY) != REVISION):
        return cards if key is None else None
    media = {}

    def local_image(name):
        if name and name not in media:
            path = f"inputs/expert-templates/{name}.png"
            media[name] = path if verified_bytes(work_dir, path, PREVIEW_HASHES.get(name)) else None
        return media.get(name)

    for slug, title, mode, description, digest, parent in RECIPES:
        if key is not None and slug != key:
            continue
        data = verified_bytes(EXAMPLES, f"{slug}.workflow.json", digest, workflow=True)
        if not data:
            continue
        source = local_image(parent)
        if key is not None:
            graph = json.loads(data)
            if source:
                reader, = (n["data"] for n in graph["nodes"] if n["data"]["module"] == "modules.Image"
                           and n["data"]["action"] == "Load")
                reader["params"]["file"]["value"] = [source]
            return graph
        # Only the card can use a smaller preview. The edit always needs the exact full-size original.
        preview = local_image(f"{slug}-preview") or local_image(slug)
        cards.append(dict(id=slug, title=title, mode=mode, description=description, profileId=PROFILE,
                          repo=REPOSITORY, revision=REVISION, preview=preview, source=source))
    return cards if key is None else None
