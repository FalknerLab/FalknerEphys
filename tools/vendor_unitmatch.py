"""
Re-vendor UnitMatch into falknerephys/vendor/unitmatch/.

    python tools/vendor_unitmatch.py <path-to-UnitMatch-checkout>

The checkout must be at the commit pinned in UPSTREAM_COMMIT (check out the tag first).
Steps, all deterministic:

1. Delete the vendored UnitMatchPy/ and DeepUnitMatch/ packages (lab-owned files in
   falknerephys/vendor/unitmatch/ such as weights.py, VENDORED.md and patches/ are kept).
2. Copy the selected upstream files (no weights, no paper/experiment code).
3. Write PRISTINE.sha256 with the SHA-256 of every copied file as upstream ships it.
4. Rewrite absolute imports of the two upstream top-level packages:
       UnitMatchPy.*    -> falknerephys.vendor.unitmatch.UnitMatchPy.*
       DeepUnitMatch.*  -> falknerephys.vendor.unitmatch.DeepUnitMatch.*
5. Apply patches/NNN-*.diff in order with `git apply`. Any failure stops the script.

See falknerephys/vendor/unitmatch/VENDORED.md for the upgrade procedure.
"""
import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

UPSTREAM_URL = "https://github.com/EnnyvanBeest/UnitMatch"
UPSTREAM_TAG = "v3.7.0"
UPSTREAM_COMMIT = "b1444a17840ce7485ec650dd75e14210af57be76"

REPO_ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = REPO_ROOT / "falknerephys" / "vendor" / "unitmatch"
VENDOR_PKG = "falknerephys.vendor.unitmatch"

# (upstream path relative to the checkout, destination relative to VENDOR_DIR)
COPY_TREES = [
    ("UnitMatchPy/UnitMatchPy", "UnitMatchPy"),
    ("UnitMatchPy/DeepUnitMatch/utils", "DeepUnitMatch/utils"),
    ("UnitMatchPy/DeepUnitMatch/testing", "DeepUnitMatch/testing"),
    ("UnitMatchPy/DeepUnitMatch/train", "DeepUnitMatch/train"),
]
COPY_FILES = [
    ("UnitMatchPy/DeepUnitMatch/__init__.py", "DeepUnitMatch/__init__.py"),
    ("UnitMatchPy/LICENSE", "LICENSE"),
]
# Never copied: weights are downloaded and hash-checked by weights.py.
SKIP_NAMES = {"model", "model_PreJuly2026", "__pycache__"}
MANAGED = ["UnitMatchPy", "DeepUnitMatch", "LICENSE", "PRISTINE.sha256"]

IMPORT_RE = re.compile(r"^(\s*)(from|import)(\s+)(UnitMatchPy|DeepUnitMatch)\b", re.MULTILINE)


def git(*args, cwd):
    return subprocess.run(["git", "-c", f"safe.directory={Path(cwd).as_posix()}", *args], cwd=cwd,
                          check=True, capture_output=True, text=True).stdout.strip()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("upstream", type=Path, help="UnitMatch git checkout at the pinned commit")
    args = ap.parse_args()
    src = args.upstream.resolve()

    head = git("rev-parse", "HEAD", cwd=src)
    if head != UPSTREAM_COMMIT:
        sys.exit(f"Upstream checkout is at {head}, expected {UPSTREAM_COMMIT} ({UPSTREAM_TAG}).")
    if git("status", "--porcelain", "--untracked-files=no", cwd=src):
        sys.exit("Upstream checkout has local changes; use a clean checkout.")

    # 1. remove what this script manages
    for name in MANAGED:
        p = VENDOR_DIR / name
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()

    # 2. copy
    copied = []
    for s, d in COPY_TREES:
        for f in sorted((src / s).rglob("*")):
            if f.is_dir() or SKIP_NAMES.intersection(f.relative_to(src).parts):
                continue
            copied.append((f, VENDOR_DIR / d / f.relative_to(src / s)))
    copied += [(src / s, VENDOR_DIR / d) for s, d in COPY_FILES]
    for f, dest in copied:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)

    # 3. pristine hashes
    lines = [f"{sha256(f)}  {dest.relative_to(VENDOR_DIR).as_posix()}" for f, dest in copied]
    (VENDOR_DIR / "PRISTINE.sha256").write_text(
        f"# UnitMatch {UPSTREAM_TAG} ({UPSTREAM_COMMIT}), files as shipped upstream, before import rewrite and patches\n"
        + "\n".join(sorted(lines, key=lambda l: l.split("  ", 1)[1])) + "\n", encoding="utf-8")

    # 4. import rewrite
    n_rewrites = 0
    for _, dest in copied:
        if dest.suffix != ".py":
            continue
        text = dest.read_text(encoding="utf-8")
        new, n = IMPORT_RE.subn(rf"\1\2\3{VENDOR_PKG}.\4", text)
        if n:
            dest.write_bytes(new.encode("utf-8"))  # keep upstream line endings
            n_rewrites += n

    # 5. patches
    rel_vendor = VENDOR_DIR.relative_to(REPO_ROOT).as_posix()
    patches = sorted((VENDOR_DIR / "patches").glob("[0-9][0-9][0-9]-*.diff"))
    for p in patches:
        try:
            git("apply", "--whitespace=nowarn", f"--directory={rel_vendor}", str(p), cwd=REPO_ROOT)
        except subprocess.CalledProcessError as e:
            sys.exit(f"Patch {p.name} failed to apply:\n{e.stderr}\nRefresh or drop it, then re-run.")

    print(f"Vendored {len(copied)} files from UnitMatch {UPSTREAM_TAG} ({UPSTREAM_COMMIT[:7]}), "
          f"rewrote {n_rewrites} imports, applied {len(patches)} patches.")


if __name__ == "__main__":
    main()
