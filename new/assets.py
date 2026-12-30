"""Package-relative model sets and SHA-256 checks. No inference dependencies."""
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"

V5 = {"v5_slim80ft_480x640.xml", "v5_slim80ft_480x640.bin"}
REFINE = {"shape_cls.onnx", "point24.onnx"}
OMNI = REFINE | {"search_noaux.onnx", "quality.npz", "c_fine.onnx"}
REQUIRED = {
    "slim": V5,
    "main": V5 | REFINE,
    "omni": OMNI,
    "retry": OMNI,
    "omni384": OMNI,
    "omni448": OMNI,
}


def verify(folder=MODELS, profiles=None):
    """Fail before loading an incomplete model set, including partial IR pairs."""
    folder = Path(folder)
    manifest = json.loads((BASE / "MANIFEST.json").read_text(encoding="utf8"))
    files = set().union(*(REQUIRED[p] for p in (profiles or REQUIRED)))
    errors = []
    for name in sorted(files):
        path = folder / name
        if not path.is_file():
            errors.append(f"missing {path}")
            continue
        record = manifest[name]
        if (
            path.stat().st_size != record["bytes"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
        ):
            errors.append(f"checksum mismatch: {path}")
    if errors:
        raise ValueError(
            "Model verification failed. Restore files from the same commit.\n" + "\n".join(errors)
        )
    return len(files)
