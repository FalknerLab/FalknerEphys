"""Device selection for Kilosort4 (falknerephys.kilosort4) and the CUDA torch installer
(tools/install_ks4_torch.py). GPUs are simulated, so these run on any machine."""
import importlib.util
import os
import subprocess
from types import SimpleNamespace

import pytest
import torch

import falknerephys.kilosort4 as ks
from sglx_fixtures import write_imec

TOOL = os.path.join(os.path.dirname(__file__), '..', 'tools', 'install_ks4_torch.py')
spec = importlib.util.spec_from_file_location('install_ks4_torch', TOOL)
inst = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inst)


# ---- select_device ---------------------------------------------------------------------

def no_cuda(monkeypatch, torch_cuda=None, driver=None):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.version, 'cuda', torch_cuda)
    monkeypatch.setattr(ks, '_nvidia_smi', lambda: driver)


def fake_gpus(monkeypatch, gpus, archs=('sm_75', 'sm_80', 'sm_86', 'sm_89', 'sm_90', 'compute_90')):
    """gpus: list of (name, (major, minor), free_gb, total_gb)."""
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: len(gpus))
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda i: gpus[i][1])
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: gpus[i][0])
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda i: (gpus[i][2] * 2**30, gpus[i][3] * 2**30))
    monkeypatch.setattr(torch.cuda, 'get_arch_list', lambda: list(archs))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)


def test_no_gpu_falls_back_to_cpu_with_warning(monkeypatch):
    no_cuda(monkeypatch)
    with pytest.warns(UserWarning, match='no NVIDIA driver'):
        assert ks.select_device() == torch.device('cpu')


def test_require_gpu_raises_without_gpu(monkeypatch):
    no_cuda(monkeypatch)
    with pytest.raises(RuntimeError, match='No usable CUDA GPU'):
        ks.select_device(require_gpu=True)


def test_explicit_cpu(monkeypatch, capsys):
    no_cuda(monkeypatch)
    assert ks.select_device('cpu') == torch.device('cpu')
    assert 'requested explicitly' in capsys.readouterr().out


def test_gpu_with_cpu_torch_warns_with_installer(monkeypatch):
    # The original bug: an NVIDIA machine whose env has CPU-only torch. Still sorts, but says why and how to fix.
    no_cuda(monkeypatch, torch_cuda=None, driver='nvidia-smi')
    with pytest.warns(UserWarning, match='install_ks4_torch'):
        assert ks.select_device() == torch.device('cpu')


def test_cuda_torch_but_driver_too_old(monkeypatch):
    no_cuda(monkeypatch, torch_cuda='13.0', driver='nvidia-smi')
    with pytest.warns(UserWarning, match='driver may be older'):
        ks.select_device()


def test_explicit_cuda_without_cuda_fails(monkeypatch):
    no_cuda(monkeypatch)
    with pytest.raises(RuntimeError, match="'cuda'"):
        ks.select_device('cuda')


def test_auto_picks_gpu_with_most_free_memory(monkeypatch, capsys):
    fake_gpus(monkeypatch, [('RTX 3090', (8, 6), 4, 24), ('RTX 4090', (8, 9), 20, 24)])
    assert ks.select_device() == torch.device('cuda:1')
    assert 'RTX 4090' in capsys.readouterr().out


def test_auto_skips_gpu_without_kernels(monkeypatch):
    # cu130-style arch list has no sm_61, so the GTX 1080 must not be chosen even with more free memory
    fake_gpus(monkeypatch, [('GTX 1080', (6, 1), 7, 8), ('RTX 4090', (8, 9), 3, 24)])
    assert ks.select_device() == torch.device('cuda:1')


def test_auto_no_supported_gpu_falls_back_with_installer_hint(monkeypatch):
    fake_gpus(monkeypatch, [('GTX 1080', (6, 1), 7, 8)])
    with pytest.warns(UserWarning, match='install_ks4_torch'):
        assert ks.select_device() == torch.device('cpu')
    with pytest.raises(RuntimeError, match='install_ks4_torch'):
        ks.select_device(require_gpu=True)


def test_ptx_runs_forward_on_newer_gpu(monkeypatch):
    fake_gpus(monkeypatch, [('Future GPU', (9, 5), 10, 16)], archs=('sm_90', 'compute_90'))
    assert ks.select_device() == torch.device('cuda:0')


def test_small_gpu_warns(monkeypatch):
    fake_gpus(monkeypatch, [('GTX 1660', (7, 5), 5, 6)])
    with pytest.warns(UserWarning, match='8 GB'):
        ks.select_device()


def test_run_ks4_passes_device_to_kilosort(monkeypatch, tmp_path):
    fake_gpus(monkeypatch, [('RTX 4090', (8, 9), 20, 24)])
    seen = {}

    def fake_run_kilosort(settings, **kw):
        seen.update(kw)
        return [None] * 9

    monkeypatch.setattr(ks, 'run_kilosort', fake_run_kilosort)
    monkeypatch.setattr(ks, 'save_to_phy', lambda *a, **k: 'phy')
    monkeypatch.setattr(ks, 'load_probe', lambda p: {'probe': p})
    out = ks.run_ks4(str(write_imec(tmp_path, stem='rec_g0_t0.imec0', n_samples=10)), npx_probe='NP2')
    assert out == ['phy']
    assert seen['device'] == torch.device('cuda:0')


def run_ks4_capturing_device(monkeypatch, tmp_path, **kw):
    seen = {}
    monkeypatch.setattr(ks, 'run_kilosort', lambda settings, **k: seen.update(k) or [None] * 9)
    monkeypatch.setattr(ks, 'save_to_phy', lambda *a, **k: 'phy')
    monkeypatch.setattr(ks, 'load_probe', lambda p: {'probe': p})
    ks.run_ks4(str(write_imec(tmp_path, stem='x', n_samples=10)), npx_probe='NP2', **kw)
    return seen['device']


def test_run_ks4_sorts_on_cpu_only_machine(monkeypatch, tmp_path):
    no_cuda(monkeypatch)
    with pytest.warns(UserWarning):
        assert run_ks4_capturing_device(monkeypatch, tmp_path) == torch.device('cpu')


def test_run_ks4_require_gpu_fails_before_sorting(monkeypatch, tmp_path):
    no_cuda(monkeypatch)
    monkeypatch.setattr(ks, 'run_kilosort', lambda *a, **k: pytest.fail('should not sort'))
    with pytest.raises(RuntimeError):
        ks.run_ks4(str(tmp_path / 'x.ap.bin'), npx_probe='NP2', require_gpu=True)


def test_spikesort_alias_still_resolves():
    import falknerephys.spikesort as ss
    with pytest.warns(DeprecationWarning):
        assert ss.run_ks4 is ks.run_ks4


# ---- installer: build choice -------------------------------------------------------------

def gpu(name, cap, mem=24):
    return {'index': 0, 'name': name, 'cap': cap, 'mem_gb': mem, 'driver': 'x'}


@pytest.mark.parametrize('name, cap, driver, expected', [
    ('GTX 1080', (6, 1), (12, 8), 'cu126'),    # Pascal: cu126 only (CUDA 13 dropped it)
    ('GTX 1080', (6, 1), (13, 0), 'cu126'),
    ('RTX 2080', (7, 5), (12, 6), 'cu126'),
    ('RTX 4090', (8, 9), (13, 2), 'cu126'),    # prefer cu126 when it fits
    ('H100', (9, 0), (12, 6), 'cu126'),
    ('RTX 5090', (12, 0), (13, 0), 'cu130'),   # Blackwell needs CUDA 12.8+, so cu130
    ('RTX 5090', (12, 0), (12, 8), None),      # driver too old for cu130: update driver
    ('RTX 4090', (8, 9), (12, 4), None),       # driver too old for anything
    ('GTX 980', (5, 2), (12, 6), 'cu126'),
])
def test_choose_build(name, cap, driver, expected):
    build, _ = inst.choose_build([gpu(name, cap)], driver)
    assert (build[0] if build else None) == expected


def test_mixed_gpus_pick_a_build_for_all():
    build, warning = inst.choose_build([gpu('GTX 1080', (6, 1), 8), gpu('RTX 4090', (8, 9))], (13, 0))
    assert build[0] == 'cu126' and warning is None


def test_mixed_gpus_no_common_build_favors_largest():
    build, warning = inst.choose_build([gpu('GTX 1080', (6, 1), 8), gpu('RTX 5090', (12, 0), 32)], (13, 0))
    assert build[0] == 'cu130' and 'GTX 1080' in warning


def test_driver_too_old_message():
    msg = inst.no_build_message([gpu('RTX 4090', (8, 9))], (12, 4))
    assert 'Update the NVIDIA driver' in msg


def test_query_gpus_parses_nvidia_smi(monkeypatch):
    outputs = {
        True: '0, NVIDIA GeForce RTX 4090, 8.9, 24564, 576.02\n1, NVIDIA RTX A4000, 8.6, 16376, 576.02\n',
        False: '| NVIDIA-SMI 576.02    Driver Version: 576.02    CUDA Version: 12.9     |\n',
    }
    monkeypatch.setattr(inst.subprocess, 'run',
                        lambda cmd, **k: SimpleNamespace(stdout=outputs[len(cmd) > 1]))
    gpus, driver_cuda = inst.query_gpus('nvidia-smi')
    assert driver_cuda == (12, 9)
    assert [g['cap'] for g in gpus] == [(8, 9), (8, 6)]
    assert gpus[0]['mem_gb'] == pytest.approx(24, abs=0.1)


def test_installer_no_driver_installs_nothing(monkeypatch, capsys):
    monkeypatch.setattr(inst, 'find_nvidia_smi', lambda: None)
    monkeypatch.setattr(inst.subprocess, 'run', lambda *a, **k: pytest.fail('must not run pip'))
    assert inst.main([]) == 0
    assert 'Nothing installed' in capsys.readouterr().out


def test_installer_dry_run_prints_pip_command(monkeypatch, capsys):
    monkeypatch.setattr(inst, 'find_nvidia_smi', lambda: 'nvidia-smi')
    monkeypatch.setattr(inst, 'query_gpus', lambda smi: ([gpu('RTX 5090', (12, 0), 32)], (13, 0)))
    monkeypatch.setattr(inst.subprocess, 'run', lambda *a, **k: pytest.fail('must not run pip'))
    assert inst.main(['--dry-run']) == 0
    out = capsys.readouterr().out
    assert f'torch=={inst.TORCH_VERSION}+cu130' in out and 'whl/cu130' in out
