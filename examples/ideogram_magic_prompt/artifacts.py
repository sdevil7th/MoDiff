"""Immutable offline input allowlist for the private prompt rewriter."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import tempfile

from modiff.hf_cache_layout import resolve_snapshot_cache_file


# Only these two reviewed files enter the custom extension's approval scope.
PUBLISHER = {
    "block.py": "28333efd1004cbebaedbc252507f1dce701729bc91a749d568a2d3025e1efb68",
    "prompt_enhancer_head/modeling_prompt_enhancer.py": "4ed1c6b0f022a6db227bab48c3403ac52cef1f2f573be8d2387dbf980b50203c",
}

# Other files in a snapshot can change a loader's choice of tokenizer, weights
# or chat template. Present just the verified set to the official libraries.
REVISIONS = {
    ("ideogram-ai/Ideogram-4.6-dev", "3293483fef40536b15b2edbb9696ecb870432493"): {
        "magic_prompt_lora/adapter_config.json": "aa5eafb6b5d0b05514ea83b27bd207ead404893c678de8062f3a26e425bfdad1",
        "magic_prompt_lora/adapter_model.safetensors": "a73f2f972b45270be668b60a94346869c9f9d57936a8e33961434390faf92f26",
    },
    ("ideogram-ai/Ideogram-4.6-dev-prompt-enhancer", "5ef6adc5cf13499b92611e100b57c53d76f53838"): {
        **PUBLISHER,
        "prompt_enhancer_head/diffusion_pytorch_model.safetensors": "df479c840799ef1f12808c770b4a4a06b9348736c502baf4ba3f06744e8db636",
        "prompt_enhancer_head/config.json": "203046baffde405094a9a3f73dffcab285121e0255e3fce1290ea821bf9c5790",
    },
    ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"): {
        "chat_template.json": "5c72a170d2a4a1a3bc5adad2e689ae28138a9700e5b8c96c0266331e86c0acce",
        "config.json": "5cd452860dc1e9c29dd71cc3cef7f39b338b7a40793f7a260655c2d3568f3661",
        "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
        "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
        "tokenizer.json": "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
        "tokenizer_config.json": "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
        "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
        "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    },
}


def verified_files(roots):
    """Find complete snapshots and verify actual bytes, not just blob names."""
    files = {}
    for (repo, revision), entries in REVISIONS.items():
        for root in roots:
            snap = Path(root) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
            if not snap.is_dir():
                continue
            try:
                group = {
                    name: resolve_snapshot_cache_file(snap / name, snapshot=snap, cache_root=root, repository=repo)
                    for name in entries
                }
            except FileNotFoundError:
                continue
            for name, file in group.items():
                with file.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != entries[name]:
                        raise ValueError(f"Check the installed {repo} file {name} before using Magic Prompt.")
            files.update(group)
            break
        else:
            raise ValueError(f"Install the reviewed Magic Prompt files for {repo} at revision {revision} in Models.")
    return files


@contextmanager
def verified_inputs():
    from utils.huggingface import _hf_cache_locations

    files = verified_files([path for _, path in _hf_cache_locations() if path])
    with tempfile.TemporaryDirectory(prefix="modiff-prompt-") as directory:
        root = Path(directory)
        for name, path in files.items():
            if name in PUBLISHER:
                continue
            alias = root / name
            alias.parent.mkdir(exist_ok=True)
            alias.symlink_to(path)
        yield root
