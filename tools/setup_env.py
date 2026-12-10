"""Create or update the FalknerEphys conda env, with the torch build that fits this machine.

One command on any lab machine (Windows, Linux or macOS), run with any Python 3 that can find conda:

    python tools/setup_env.py              # create the env, or update it if it exists
    python tools/setup_env.py --dry-run    # show what it would do
    python tools/setup_env.py --name Test  # a differently named env (e.g. to try a change)

It runs ``conda env create`` (or ``conda env update``) on environment.yml, exactly as by hand,
but first picks the torch build with tools/install_ks4_torch.py's rules: the CUDA build
(cu126, or cu130 for RTX 50xx) on a machine with a usable NVIDIA GPU, else the CPU build.
That choice reaches pip through PIP_CONSTRAINT and PIP_EXTRA_INDEX_URL while conda runs, so
torch is downloaded once, in the right build. Every machine gets the same torch version.
Afterwards it checks which device Kilosort4 would sort on.

Standard library only.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import install_ks4_torch as ks4torch  # noqa: E402  (same folder; shares the build rules)

DEVICE_CHECK = ("import warnings; warnings.simplefilter('always'); "
                "from falknerephys.kilosort4 import select_device; select_device()")


def find_conda():
    """conda from the shell, else the conda install this Python belongs to (base or an env)."""
    candidates = [os.environ.get('CONDA_EXE'), shutil.which('conda')]
    for root in (sys.base_prefix, os.path.dirname(os.path.dirname(sys.prefix))):  # base; <root>/envs/<env>
        candidates += [os.path.join(root, 'Scripts', 'conda.exe'), os.path.join(root, 'bin', 'conda')]
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return None


def env_name_from_yml(path):
    with open(path, encoding='utf-8') as f:
        m = re.search(r'^name:\s*(\S+)', f.read(), re.MULTILINE)
    return m.group(1) if m else None


def env_prefix(conda, name):
    """Path of the conda env called ``name``, or None."""
    out = subprocess.run([conda, 'env', 'list', '--json'], capture_output=True, text=True, check=True).stdout
    for prefix in json.loads(out)['envs']:
        if os.path.basename(prefix.rstrip('/\\')).lower() == name.lower():
            return prefix
    return None


def env_python(prefix):
    return os.path.join(prefix, 'python.exe') if os.name == 'nt' else os.path.join(prefix, 'bin', 'python')


def pip_environment(tag, constraint_path):
    """os.environ plus the pip settings that make ``-e .`` install torch in the build for ``tag``."""
    req, index = ks4torch.torch_requirement(tag)
    with open(constraint_path, 'w', encoding='utf-8') as f:
        f.write(req + '\n')
    env = dict(os.environ, PIP_CONSTRAINT=constraint_path, CONDA_ALWAYS_YES='true')
    if index:
        env['PIP_EXTRA_INDEX_URL'] = ' '.join(filter(None, [os.environ.get('PIP_EXTRA_INDEX_URL'), index]))
    return env, req, index


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--file', default=os.path.join(REPO, 'environment.yml'), help='environment file')
    ap.add_argument('--name', help="env name (default: the yml's name)")
    ap.add_argument('--dry-run', action='store_true', help='show the plan, change nothing')
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):  # keep our lines in order with conda's output
        sys.stdout.reconfigure(line_buffering=True)

    conda = find_conda()
    if conda is None:
        print('conda not found. Run this from a terminal where conda works (e.g. the Anaconda/Miniconda prompt).')
        return 1
    name = args.name or env_name_from_yml(args.file)
    if not name:
        print(f'No env name: pass --name or add `name:` to {args.file}.')
        return 1

    tag, notes = ks4torch.plan_build()
    print('\n'.join(notes))

    prefix = env_prefix(conda, name)
    action = 'update' if prefix else 'create'
    cmd = [conda, 'env', action, '-n', name, '-f', args.file]

    with tempfile.TemporaryDirectory() as tmp:
        env, req, index = pip_environment(tag, os.path.join(tmp, 'torch-constraint.txt'))
        print(f"\nPlan: {action} env '{name}' from {args.file}, with {req}"
              + (f' (from {index})' if index else ''))
        print('  ' + ' '.join(cmd))
        if args.dry_run:
            return 0
        print()
        if subprocess.run(cmd, env=env, cwd=REPO).returncode != 0:
            print(f'\nconda env {action} failed (see above).')
            return 1

    prefix = env_prefix(conda, name)
    python = env_python(prefix)
    print(f'\nEnv ready: {prefix}')
    ok = True
    if tag in ('cu126', 'cu130'):
        ok = subprocess.run([python, os.path.join(HERE, 'install_ks4_torch.py'), '--verify']).returncode == 0
    print('\nKilosort4 device check:')
    res = subprocess.run([python, '-c', DEVICE_CHECK], capture_output=True, text=True)
    lines = (res.stdout + res.stderr).splitlines()
    print('\n'.join(l for l in lines if 'Kilosort4' in l or 'Error' in l) or '\n'.join(lines[-5:]))
    ok &= res.returncode == 0
    print(f"\nDone. Activate with: conda activate {name}" if ok else '\nThe env was built, but the checks above failed.')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
