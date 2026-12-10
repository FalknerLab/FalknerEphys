"""Install the CUDA build of torch that matches this machine, for Kilosort4 GPU sorting.

pip installs the CPU-only torch by default, and the CUDA builds live on separate indexes
(download.pytorch.org/whl/cuXXX) that requirements.txt can't point at. Which build works
depends on the machine: the driver caps the CUDA version, and the GPU's generation decides
which builds have kernels for it. This script reads both from nvidia-smi, picks a build,
installs it into the environment of the Python that runs it, and checks that a CUDA kernel
runs.

Every machine gets the same torch version (TORCH_VERSION), so sorts stay comparable across
the lab; only the CUDA build differs. See docs/reviews/2026-12-09-dependency-audit.md and
docs/reviews/2026-12-08-kilosort4-pinning.md.

Usage (from the env that will sort, e.g. ks4-sort or FalknerEphys):

    python tools/install_ks4_torch.py            # show the plan, ask, install, verify
    python tools/install_ks4_torch.py --dry-run  # show the plan and pip command only
    python tools/install_ks4_torch.py --yes      # no prompt
    python tools/install_ks4_torch.py --verify   # only check the torch already installed

Standard library only: it has to run before torch is right.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

# One torch version lab-wide. 2.14.1 is the newest that exists for both cu126 and cu130 on
# Python 3.12 (2.15.0 exists only as cu132), so it covers old GPUs and RTX 50xx alike.
TORCH_VERSION = '2.14.1'
INDEX = 'https://download.pytorch.org/whl/{tag}'

# (tag, minimum driver CUDA version, minimum compute capability, first unsupported capability)
# Ordered by preference: cu126 runs on the most GPUs and older drivers. Blackwell (10.x, 12.x)
# needs CUDA 12.8+, and CUDA 13 dropped Maxwell, Pascal and Volta (below 7.5).
BUILDS = [
    ('cu126', (12, 6), (5, 0), (10, 0)),
    ('cu130', (13, 0), (7, 5), None),
]

VERIFY_CODE = r'''
import json, torch
out = {"torch": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available(), "gpus": []}
if out["available"]:
    for i in range(torch.cuda.device_count()):
        g = {"index": i, "name": torch.cuda.get_device_name(i)}
        try:
            x = torch.randn(512, 512, device=f"cuda:{i}")
            g["kernel_ok"] = bool(torch.isfinite((x @ x).sum()).item())
        except Exception as e:
            g["kernel_ok"] = False
            g["error"] = str(e).splitlines()[0]
        out["gpus"].append(g)
print(json.dumps(out))
'''


def find_nvidia_smi():
    found = shutil.which('nvidia-smi')
    if found:
        return found
    for p in (r'C:\Windows\System32\nvidia-smi.exe', r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'):
        if os.path.isfile(p):
            return p
    return None


def query_gpus(smi):
    """GPUs and the highest CUDA version the driver supports, from nvidia-smi."""
    rows = subprocess.run([smi, '--query-gpu=index,name,compute_cap,memory.total,driver_version',
                           '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout
    gpus = []
    for line in rows.strip().splitlines():
        idx, name, cap, mem, drv = [s.strip() for s in line.split(',')]
        major, minor = (int(v) for v in cap.split('.'))
        gpus.append({'index': int(idx), 'name': name, 'cap': (major, minor), 'mem_gb': float(mem) / 1024,
                     'driver': drv})
    banner = subprocess.run([smi], capture_output=True, text=True, check=True).stdout
    m = re.search(r'CUDA Version:\s*(\d+)\.(\d+)', banner)
    driver_cuda = (int(m.group(1)), int(m.group(2))) if m else None
    return gpus, driver_cuda


def fits(build, gpu, driver_cuda):
    _, min_cuda, min_cap, max_cap = build
    return (driver_cuda >= min_cuda and gpu['cap'] >= min_cap
            and (max_cap is None or gpu['cap'] < max_cap))


def choose_build(gpus, driver_cuda):
    """First build that supports every GPU; else the best for the largest GPU, with a warning."""
    for b in BUILDS:
        if all(fits(b, g, driver_cuda) for g in gpus):
            return b, None
    biggest = max(gpus, key=lambda g: g['mem_gb'])
    for b in BUILDS:
        if fits(b, biggest, driver_cuda):
            others = [g['name'] for g in gpus if not fits(b, g, driver_cuda)]
            return b, f"{b[0]} doesn't support {', '.join(others)}; Kilosort will skip those GPUs."
    return None, None


def no_build_message(gpus, driver_cuda):
    need = min(b[1] for b in BUILDS)
    lines = [f"No torch {TORCH_VERSION} CUDA build fits this machine."]
    if driver_cuda < need:
        lines.append(f"The driver supports CUDA up to {driver_cuda[0]}.{driver_cuda[1]}; these builds need "
                     f"{need[0]}.{need[1]} or newer. Update the NVIDIA driver, then re-run this script.")
    for g in gpus:
        if g['cap'] < min(b[2] for b in BUILDS):
            lines.append(f"{g['name']} (compute capability {g['cap'][0]}.{g['cap'][1]}) is too old for current torch.")
    return '\n'.join(lines)


def plan_build():
    """
    The torch build for this machine: ``(tag, notes)``.

    ``tag`` is 'cu126' or 'cu130' when a CUDA build fits the GPU and driver, else 'cpu' (no
    NVIDIA driver, or none of the builds fits: the notes say why and what to change). On
    macOS the tag is 'mac', which means the plain PyPI wheel. ``notes`` are lines to show.
    """
    if sys.platform == 'darwin':
        return 'mac', ['macOS: no CUDA; using the standard PyPI torch build.']
    smi = find_nvidia_smi()
    if smi is None:
        return 'cpu', ['No NVIDIA driver found (no nvidia-smi): CPU build. Kilosort4 will sort on the CPU.']
    gpus, driver_cuda = query_gpus(smi)
    if driver_cuda is None:
        return 'cpu', ["Could not read the driver's CUDA version from nvidia-smi: CPU build."]
    notes = [f"Driver {gpus[0]['driver']}, supports CUDA up to {driver_cuda[0]}.{driver_cuda[1]}"]
    notes += [f"  GPU {g['index']}: {g['name']}, compute capability {g['cap'][0]}.{g['cap'][1]}, {g['mem_gb']:.0f} GB"
              for g in gpus]
    build, warning = choose_build(gpus, driver_cuda)
    if build is None:
        return 'cpu', notes + [no_build_message(gpus, driver_cuda), 'Falling back to the CPU build for now.']
    if warning:
        notes.append(f'Warning: {warning}')
    if any(g['mem_gb'] < 8 for g in gpus):
        notes.append('Warning: Kilosort needs 8 GB of GPU memory or more (12 GB recommended).')
    return build[0], notes


def torch_requirement(tag):
    """``(requirement, index_url or None)`` that installs TORCH_VERSION for a plan_build tag."""
    if tag == 'mac':
        return f'torch=={TORCH_VERSION}', None
    return f'torch=={TORCH_VERSION}+{tag}', INDEX.format(tag=tag)


def verify(python):
    res = subprocess.run([python, '-c', VERIFY_CODE], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Could not import torch:\n{res.stderr.strip()}")
        return False
    info = json.loads(res.stdout.strip().splitlines()[-1])
    print(f"torch {info['torch']} (CUDA build: {info['cuda'] or 'none, CPU only'})")
    if not info['available']:
        print("CUDA is NOT available to torch: Kilosort will sort on the CPU, which is much slower.")
        return False
    ok = True
    for g in info['gpus']:
        status = 'OK' if g['kernel_ok'] else f"FAILED ({g.get('error', 'non-finite result')})"
        print(f"  cuda:{g['index']} {g['name']}: test kernel {status}")
        ok &= g['kernel_ok']
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--dry-run', action='store_true', help='show the plan and pip command, install nothing')
    ap.add_argument('--yes', action='store_true', help="don't ask before installing")
    ap.add_argument('--verify', action='store_true', help='only check the torch already installed')
    args = ap.parse_args(argv)

    env = os.environ.get('CONDA_DEFAULT_ENV') or os.path.basename(sys.prefix)
    print(f"Python: {sys.executable}  [env: {env}]")

    if args.verify:
        return 0 if verify(sys.executable) else 1

    tag, notes = plan_build()
    print('\n'.join(notes))
    if tag not in ('cu126', 'cu130'):
        print('No CUDA build to install. Nothing installed.')
        # A GPU with no fitting build (old driver or GPU) is a problem to fix; no GPU is not.
        return 1 if (tag == 'cpu' and find_nvidia_smi() is not None) else 0

    req, index = torch_requirement(tag)
    cmd = [sys.executable, '-m', 'pip', 'install', req, '--index-url', index]
    print(f"\nPlan: {req}\n  {' '.join(cmd)}")
    if args.dry_run:
        return 0
    if not args.yes and input(f"Install into this env ({env})? [y/N] ").strip().lower() != 'y':
        print("Nothing installed.")
        return 0

    if subprocess.run(cmd).returncode != 0:
        print("pip failed; nothing verified.")
        return 1
    print()
    return 0 if verify(sys.executable) else 1


if __name__ == '__main__':
    sys.exit(main())
