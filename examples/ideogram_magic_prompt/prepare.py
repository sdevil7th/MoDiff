"""Stage already downloaded, reviewed source offline. Never approve or import it."""
import argparse
import hashlib
from pathlib import Path

from .artifacts import PUBLISHER, verified_files


def prepare(cache_dir: Path, output: Path):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new folder for the review copy.")
    files = verified_files([cache_dir])
    package = {
        name: Path(__file__).with_name(name).read_bytes()
        for name in ("main.py", "artifacts.py", "requirements.txt", "modiff_extension.json")
    }
    package["__init__.py"] = b"from .main import ExpandPrompt, _check_publisher\n\n_check_publisher()\n"
    for key, digest in PUBLISHER.items():
        data = files[key].read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Source changed while preparing {key}.")
        package[Path(key).name] = data
    output.mkdir(mode=0o700)
    for name, content in package.items():
        with (output / name).open("xb") as stream:
            stream.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Local Hugging Face Hub cache root")
    parser.add_argument("--output", type=Path, required=True, help="A new private directory outside the checkout")
    args = parser.parse_args()
    prepare(args.cache_dir, args.output)
    print("Prepared a local copy for review. Enable only after inspecting it in Custom nodes.")
