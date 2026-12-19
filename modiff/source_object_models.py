"""Explicit, offline CPU assistance for a source edit, under the normal model lease.

Use only the reviewed Transformers classes. Check the complete processor inputs,
including git blob IDs for small files and LFS SHA-256 for tensor bytes.
"""

from dataclasses import dataclass
import hashlib
from pathlib import Path

from modiff.hf_cache_layout import resolve_snapshot_cache_file


@dataclass(frozen=True)
class SelectionModel:
    repo: str
    revision: str
    files: dict[str, tuple[int, str]]

    def snapshot(self, roots, *, verify=False):
        for root in roots:
            directory = Path(root) / ("models--" + self.repo.replace("/", "--")) / "snapshots" / self.revision
            if not directory.is_dir():
                continue
            try:
                for filename, (size, expected) in self.files.items():
                    file = resolve_snapshot_cache_file(
                        directory / filename, snapshot=directory, cache_root=root, repository=self.repo
                    )
                    if file.stat().st_size != size:
                        break
                    if verify:
                        with file.open("rb") as stream:
                            if len(expected) == 64:
                                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                            else:
                                digest = hashlib.sha1(
                                    f"blob {size}\0".encode() + stream.read(), usedforsecurity=False
                                ).hexdigest()
                        if digest != expected:
                            raise ValueError(f"Check the installed {self.repo} files in Models before retrying.")
                else:
                    return directory
            except OSError:
                continue
        return None


SEGMENT = SelectionModel(
    "facebook/sam2.1-hiera-tiny",
    "de431c4043854a71d8101e17995dfe596bf101a5",
    {
        "config.json": (5695, "e8fa1e6d6d31299bba32d2f5759c2d156c8a6bd1"),
        "model.safetensors": (155908064, "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7"),
        "preprocessor_config.json": (683, "8499e53cb79bf1786a890021550e6994b9808f39"),
        "processor_config.json": (95, "7556f607c3581a19f545de09d8b3fc98502b9f36"),
    },
)
LOCATE = SelectionModel(
    "IDEA-Research/grounding-dino-tiny",
    "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    {
        "added_tokens.json": (82, "f84095a3e2962f44bdd2f865e4333c35ae95d73f"),
        "config.json": (1644, "521abd71ae4ca275a31ea98bc68bd3e41450188c"),
        "model.safetensors": (689359096, "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"),
        "preprocessor_config.json": (457, "5cb45d963917ed130ce46a93204b349cbec21131"),
        "special_tokens_map.json": (125, "a8b3208c2884c4efb86e49300fdd3dc877220cdf"),
        "tokenizer.json": (711396, "688882a79f44442ddc1f60d70334a7ff5df0fb47"),
        "tokenizer_config.json": (1237, "ed97a84add5f9b2091e756765ad3ba087a345e17"),
        "vocab.txt": (231508, "fb140275c155a9c7c5a3b3e0e77a9e839594a938"),
    },
)


def cache_roots():
    from utils.huggingface import _hf_cache_locations

    return [path for _, path in _hf_cache_locations() if path]


def selection_setup():
    roots = cache_roots()
    return [
        {
            "repo_id": model.repo,
            "revision": model.revision,
            "files": sorted(model.files),
            "bytes": sum(size for size, _ in model.files.values()),
            "ready": bool(model.snapshot(roots)),
            "purpose": purpose,
        }
        for model, purpose in ((SEGMENT, "point"), (LOCATE, "name"))
    ]


def _locate(snapshot, image, phrase, threshold):
    from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor

    processor = GroundingDinoProcessor.from_pretrained(snapshot, local_files_only=True)
    model = GroundingDinoForObjectDetection.from_pretrained(
        snapshot,
        use_safetensors=True,
        local_files_only=True,
    ).eval()
    batch = processor(images=image, text=phrase.rstrip(".") + ".", return_tensors="pt")
    output = model(**batch)
    detected = processor.post_process_grounded_object_detection(
        output,
        batch.input_ids,
        threshold=threshold,
        text_threshold=0.2,
        target_sizes=[(image.height, image.width)],
    )[0]
    if not len(detected["scores"]):
        raise ValueError("No match. Try a shorter description, lower confidence or click the subject.")
    return detected["boxes"][detected["scores"].argmax()].tolist()


def _segment(snapshot, image, points, labels, box):
    import torch
    from PIL import Image
    from transformers import Sam2Model, Sam2Processor

    processor = Sam2Processor.from_pretrained(snapshot, local_files_only=True)
    model = Sam2Model.from_pretrained(snapshot, use_safetensors=True, local_files_only=True).eval()
    batch = processor(
        images=image,
        input_points=[[points]] if points else None,
        input_labels=[[labels]] if points else None,
        input_boxes=[[box]] if box else None,
        return_tensors="pt",
    )
    output = model(**batch, multimask_output=True)
    # Bound peak memory by projecting one candidate at a time at full resolution.
    for index in output.iou_scores[0, 0].argsort(descending=True).tolist():
        candidate = output.pred_masks[:, :, index : index + 1]
        mask = processor.post_process_masks(candidate, batch["original_sizes"])[0][0, 0]
        if torch.any(mask) and all(bool(mask[y, x]) == bool(label) for (x, y), label in zip(points, labels)):
            return Image.fromarray(mask.cpu().numpy().astype("uint8") * 255)
    raise ValueError("No outline fits these marks. Move the points farther from the boundary or try Magic Select.")


def predict_object(image, points, labels, phrase, threshold, *, roots=None, cancelled=lambda: False):
    import psutil

    roots = cache_roots() if roots is None else roots
    segment = SEGMENT.snapshot(roots, verify=True)
    locate = LOCATE.snapshot(roots, verify=True) if phrase else None
    if not segment or phrase and not locate:
        raise ValueError("Download the required object models in the source editor first.")
    # Detection and segmentation run sequentially. On the 16 GiB mini,
    # a 512 px named pick added 1.8 GiB at peak. Leave headroom for
    # the full-resolution projection and reclaim prior model cycles.
    import gc

    required = 3 * 1024**3 + image.width * image.height * 64
    gc.collect()
    if psutil.virtual_memory().available < required:
        raise ValueError("Free some system memory before selecting an object, or use Magic Select.")
    import torch
    from modiff.source_edit_worker import SourceEditCancelled

    with torch.inference_mode():
        rgb = image.convert("RGB")
        if cancelled():
            raise SourceEditCancelled()
        box = _locate(locate, rgb, phrase, threshold) if phrase else None
        if phrase:
            gc.collect()
        if cancelled():
            raise SourceEditCancelled()
        return _segment(segment, rgb, points, labels, box)
