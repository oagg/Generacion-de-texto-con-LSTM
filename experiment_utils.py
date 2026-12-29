"""Small, explicit metadata helpers for inference-only experiments."""
import hashlib
import json
import platform
from pathlib import Path
import sys
import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment(device):
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "device": str(device),
        "cuda_version": torch.version.cuda,
        "cpu_threads": torch.get_num_threads(),
        "dependency_lock_sha256": file_sha256(Path(__file__).parent / "uv.lock")
        if (Path(__file__).parent / "uv.lock").exists() else None,
    }


def save_json(path, report):
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError("Report output must have a .json suffix")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fail rather than overwrite a previous experiment accidentally.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
