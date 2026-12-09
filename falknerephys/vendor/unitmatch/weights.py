"""
DeepUnitMatch weights: downloaded on first use, pinned to an upstream commit, hash-checked.

Lab-owned (not overwritten by tools/vendor_unitmatch.py). Weights are not committed to this
repo. Each model is fetched from a raw GitHub URL pinned to a commit, stored in a user cache,
and its SHA-256 is checked before every load. Loading uses ``torch.load(weights_only=True)``.

Cache location: ``$FALKNEREPHYS_CACHE/unitmatch`` if set, else ``~/.cache/falknerephys/unitmatch``.
To work offline, copy the file there by hand; the hash check still applies.
"""
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

_RAW = "https://raw.githubusercontent.com/EnnyvanBeest/UnitMatch/{commit}/UnitMatchPy/DeepUnitMatch/utils/{name}"

MODELS = {
    # Upstream default since July 2026 (new architecture with channel-position bias).
    "2026-07": {
        "commit": "b1444a17840ce7485ec650dd75e14210af57be76",  # v3.7.0
        "upstream_name": "model",
        "size": 22_149_339,
        "sha256": "a389658c15dc6079f41f8e74df31ed5bdf6de26b5d72ace6a17be2cf56b6208e",
    },
    # The model the lab's earlier vendored copy shipped (upstream 963f131, 2025-05-27).
    # Use it to reproduce results from before the v3.7.0 re-vendor.
    "pre-july-2026": {
        "commit": "b1444a17840ce7485ec650dd75e14210af57be76",
        "upstream_name": "model_PreJuly2026",
        "size": 21_746_148,
        "sha256": "c6e186a25f65a719d897e027540ebbc9af9cfc5f714228465b428bf2590d5af3",
    },
}
DEFAULT_MODEL = "2026-07"


def cache_dir():
    root = os.environ.get("FALKNEREPHYS_CACHE")
    base = Path(root) if root else Path.home() / ".cache" / "falknerephys"
    return base / "unitmatch"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(model=DEFAULT_MODEL, download=True):
    """Return the local path of a verified model file, downloading it if needed."""
    if model not in MODELS:
        raise KeyError(f"Unknown DeepUnitMatch model {model!r}; choose from {sorted(MODELS)}")
    spec = MODELS[model]
    path = cache_dir() / f"deepunitmatch_{model}_{spec['sha256'][:12]}.pt"

    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} not found (download disabled)")
        url = _RAW.format(commit=spec["commit"], name=spec["upstream_name"])
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading DeepUnitMatch model {model!r} from {url}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            with urllib.request.urlopen(url, timeout=120) as r:
                shutil.copyfileobj(r, tmp)
        got = _sha256(tmp.name)
        if got != spec["sha256"]:
            os.unlink(tmp.name)
            raise RuntimeError(f"Downloaded model {model!r} has SHA-256 {got}, expected {spec['sha256']}")
        os.replace(tmp.name, path)

    got = _sha256(path)
    if got != spec["sha256"]:
        raise RuntimeError(f"{path} has SHA-256 {got}, expected {spec['sha256']}. Delete it to re-download.")
    return path


def load_model(model=DEFAULT_MODEL, device="cpu"):
    """Load a verified DeepUnitMatch encoder for inference (weights_only=True via lab patch 007)."""
    from falknerephys.vendor.unitmatch.DeepUnitMatch.testing import test
    return test.load_trained_model(device=device, read_path=model_path(model))
