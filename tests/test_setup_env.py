"""tools/setup_env.py and the build plan it shares with tools/install_ks4_torch.py.
nvidia-smi and conda are simulated; nothing is installed."""
import importlib.util
import json
import os
import sys
from types import SimpleNamespace

import pytest

TOOLS = os.path.join(os.path.dirname(__file__), '..', 'tools')
sys.path.insert(0, TOOLS)  # setup_env imports install_ks4_torch from its own folder


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, f'{name}.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


inst = load('install_ks4_torch')
setup = load('setup_env')


def gpu(name, cap, mem=24):
    return {'index': 0, 'name': name, 'cap': cap, 'mem_gb': mem, 'driver': '580.1'}


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(inst.sys, 'platform', 'linux')


def test_plan_no_driver_is_cpu(monkeypatch, linux):
    monkeypatch.setattr(inst, 'find_nvidia_smi', lambda: None)
    assert inst.plan_build()[0] == 'cpu'


def test_plan_gpu(monkeypatch, linux):
    monkeypatch.setattr(inst, 'find_nvidia_smi', lambda: 'nvidia-smi')
    monkeypatch.setattr(inst, 'query_gpus', lambda smi: ([gpu('RTX 4090', (8, 9))], (12, 9)))
    tag, notes = inst.plan_build()
    assert tag == 'cu126' and any('RTX 4090' in n for n in notes)


def test_plan_gpu_without_fitting_build_falls_back_to_cpu(monkeypatch, linux):
    monkeypatch.setattr(inst, 'find_nvidia_smi', lambda: 'nvidia-smi')
    monkeypatch.setattr(inst, 'query_gpus', lambda smi: ([gpu('RTX 4090', (8, 9))], (12, 4)))
    tag, notes = inst.plan_build()
    assert tag == 'cpu' and any('Update the NVIDIA driver' in n for n in notes)


def test_plan_mac(monkeypatch):
    monkeypatch.setattr(inst.sys, 'platform', 'darwin')
    assert inst.plan_build()[0] == 'mac'
    assert inst.torch_requirement('mac') == (f'torch=={inst.TORCH_VERSION}', None)


@pytest.mark.parametrize('tag', ['cu126', 'cu130', 'cpu'])
def test_torch_requirement_pins_one_version(tag):
    req, index = inst.torch_requirement(tag)
    assert req == f'torch=={inst.TORCH_VERSION}+{tag}'
    assert index == f'https://download.pytorch.org/whl/{tag}'


def test_installer_gpu_without_fitting_build_fails(monkeypatch, linux, capsys):
    monkeypatch.setattr(inst, 'find_nvidia_smi', lambda: 'nvidia-smi')
    monkeypatch.setattr(inst, 'query_gpus', lambda smi: ([gpu('RTX 4090', (8, 9))], (12, 4)))
    monkeypatch.setattr(inst.subprocess, 'run', lambda *a, **k: pytest.fail('must not run pip'))
    assert inst.main(['--yes']) == 1


def test_pip_environment(tmp_path, monkeypatch):
    monkeypatch.setenv('PIP_EXTRA_INDEX_URL', 'https://example.org/simple')
    env, req, index = setup.pip_environment('cu130', str(tmp_path / 'c.txt'))
    assert (tmp_path / 'c.txt').read_text().strip() == req == f'torch=={inst.TORCH_VERSION}+cu130'
    assert env['PIP_CONSTRAINT'] == str(tmp_path / 'c.txt')
    # the user's own extra index is kept, ours is added
    assert env['PIP_EXTRA_INDEX_URL'] == 'https://example.org/simple https://download.pytorch.org/whl/cu130'


def test_env_name_from_repo_yml():
    assert setup.env_name_from_yml(os.path.join(TOOLS, '..', 'environment.yml')) == 'FalknerEphys'


def test_env_prefix_matches_by_folder_name(monkeypatch):
    envs = {'envs': ['C:\\mc', 'C:\\mc\\envs\\FalknerEphys', 'C:\\mc\\envs\\other']}
    monkeypatch.setattr(setup.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=json.dumps(envs)))
    assert setup.env_prefix('conda', 'falknerephys') == 'C:\\mc\\envs\\FalknerEphys'
    assert setup.env_prefix('conda', 'missing') is None


def test_find_conda_from_env_python(monkeypatch, tmp_path):
    root = tmp_path / 'miniconda3'
    exe = root / ('Scripts/conda.exe' if os.name == 'nt' else 'bin/conda')
    exe.parent.mkdir(parents=True)
    exe.write_text('')
    monkeypatch.delenv('CONDA_EXE', raising=False)
    monkeypatch.setattr(setup.shutil, 'which', lambda c: None)
    monkeypatch.setattr(setup.sys, 'base_prefix', str(tmp_path / 'elsewhere'))
    monkeypatch.setattr(setup.sys, 'prefix', str(root / 'envs' / 'FalknerEphys'))
    assert setup.find_conda() == str(exe)


def test_dry_run_changes_nothing(monkeypatch, capsys):
    monkeypatch.setattr(setup, 'find_conda', lambda: 'conda')
    monkeypatch.setattr(setup, 'env_prefix', lambda conda, name: None)
    monkeypatch.setattr(setup.ks4torch, 'plan_build', lambda: ('cu126', ['GPU found']))
    monkeypatch.setattr(setup.subprocess, 'run', lambda *a, **k: pytest.fail('must not run conda'))
    assert setup.main(['--dry-run']) == 0
    out = capsys.readouterr().out
    assert "create env 'FalknerEphys'" in out and f'torch=={inst.TORCH_VERSION}+cu126' in out
