"""Interface to Kilosort4: run the sorter and find recordings that still need sorting.

Results are written as a Phy folder, ``<bin_stem>_kilosort4/`` (``ks4_out_dir``), next to each ``.ap.bin``, together
with the probe's sync pulse times (``io.sync.SYNC_FILE``) so the spikes can be aligned later.
Downstream stages (``io.spikes.load_phy``, ``bombcell.run_bombcell``, UnitMatch) read that folder
from disk. See ``docs/reviews/2026-12-08-kilosort4-pinning.md`` before changing this module
or bumping the Kilosort pin.
"""
import glob
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import torch
from kilosort import run_kilosort
from kilosort.io import load_probe, save_to_phy

from falknerephys.io.probe import ks4_probe
from falknerephys.io.recording import is_sorting, probe_files_for_sorting
from falknerephys.io.spikeglx import Stream
from falknerephys.io.sync import save_sync_edges

PROBE_MAP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'io', 'probe_chan_maps')

# How to get a CUDA build of torch that matches this machine's GPU and driver.
INSTALL_HINT = 'python tools/install_ks4_torch.py'
# Kilosort's docs/hardware.rst: 8 GB of GPU memory minimum, 12 GB or more recommended.
MIN_GPU_GB = 8


def select_device(device='auto', require_gpu=False):
    """
    Choose the torch device Kilosort4 sorts on.

    With ``device='auto'`` this uses a CUDA GPU whenever torch can, picking the one with the
    most free memory on multi-GPU machines. Without a usable GPU it sorts on the CPU, so
    CPU-only machines work as they are, but never silently (as Kilosort would on its own):
    it warns with the reason, which also catches a GPU machine whose torch is a CPU-only
    build, and how to fix it. Pass ``require_gpu=True`` to raise instead.

    Parameters
    ----------
    device : 'auto', str or torch.device
        'auto' (default) or an explicit device such as 'cuda:1' or 'cpu'. An explicit CUDA
        device that can't be used always raises.
    require_gpu : bool
        With 'auto', raise instead of falling back to the CPU.

    Returns
    -------
    torch.device
    """
    if device not in (None, 'auto'):
        dev = torch.device(device)
        if dev.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError(f"device={device!r} was requested, but CUDA is unavailable: {_why_no_cuda()}")
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            if not _arch_supported(idx):
                raise RuntimeError(_arch_message(idx))
            _report_gpu(dev, idx)
        elif dev.type == 'cpu':
            print('Kilosort4 device: cpu (requested explicitly; expect sorting to be slow)')
        return dev

    if torch.cuda.is_available():
        usable = [i for i in range(torch.cuda.device_count()) if _arch_supported(i)]
        if usable:
            idx = max(usable, key=lambda i: torch.cuda.mem_get_info(i)[0])
            dev = torch.device(f'cuda:{idx}')
            _report_gpu(dev, idx)
            return dev
        reason = _arch_message(0)
    else:
        reason = _why_no_cuda()

    if require_gpu:
        raise RuntimeError(f"No usable CUDA GPU: {reason}")
    warnings.warn(f"Kilosort4 is sorting on the CPU, which is much slower than a GPU: {reason}", stacklevel=2)
    return torch.device('cpu')


def _report_gpu(dev, idx):
    free, total = torch.cuda.mem_get_info(idx)
    print(f"Kilosort4 device: {dev} ({torch.cuda.get_device_name(idx)}, "
          f"{free / 2**30:.1f} of {total / 2**30:.1f} GB free; torch {torch.__version__})")
    if total / 2**30 < MIN_GPU_GB:
        warnings.warn(f"{torch.cuda.get_device_name(idx)} has {total / 2**30:.1f} GB; Kilosort needs "
                      f"{MIN_GPU_GB} GB or more and may run out of memory.", stacklevel=3)


def _arch_supported(idx):
    """Whether this torch build has kernels for GPU ``idx`` (native, or PTX it can JIT forward)."""
    major, minor = torch.cuda.get_device_capability(idx)
    cap = major * 10 + minor
    archs = torch.cuda.get_arch_list()
    if f'sm_{cap}' in archs:
        return True
    return any(a.startswith('compute_') and a[8:].isdigit() and int(a[8:]) <= cap for a in archs)


def _arch_message(idx):
    major, minor = torch.cuda.get_device_capability(idx)
    return (f"torch {torch.__version__} has no kernels for {torch.cuda.get_device_name(idx)} "
            f"(compute capability {major}.{minor}; this build supports {', '.join(torch.cuda.get_arch_list())}). "
            f"Install a matching build with `{INSTALL_HINT}`.")


def _nvidia_smi():
    """Path to nvidia-smi if an NVIDIA driver is installed, else None."""
    found = shutil.which('nvidia-smi')
    if found:
        return found
    for p in (r'C:\Windows\System32\nvidia-smi.exe', r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe'):
        if os.path.isfile(p):
            return p
    return None


def _why_no_cuda():
    has_driver = _nvidia_smi() is not None
    if torch.version.cuda is None:
        if has_driver:
            return (f"this machine has an NVIDIA GPU, but torch {torch.__version__} is a CPU-only build. "
                    f"Install a CUDA build into this env with `{INSTALL_HINT}`.")
        return f"no NVIDIA driver found (no nvidia-smi), and torch {torch.__version__} is a CPU-only build."
    if not has_driver:
        return f"torch {torch.__version__} is a CUDA {torch.version.cuda} build, but no NVIDIA driver was found (no nvidia-smi)."
    return (f"torch {torch.__version__} is a CUDA {torch.version.cuda} build and an NVIDIA driver is installed, "
            f"but torch can't use the GPU. The driver may be older than CUDA {torch.version.cuda}: run "
            f"`{INSTALL_HINT}` to pick a build the driver supports, or update the driver.")


def run_ks4(imec_data_paths=None, npx_probe=None, probe_name=None, bad_channels=None, n_chans=None,
           batch_size=60000, num_blocks=5, device='auto', require_gpu=False):
    """
    Sort each ``.ap.bin`` with Kilosort4 into ``<bin_stem>_kilosort4/`` next to it (:func:`ks4_out_dir`).

    Each binary's ``.meta`` is required and read before any sorting starts: Kilosort's ``fs``
    is the calibrated ``imSampRate`` and ``n_chan_bin`` is ``nSavedChans`` (``n_chans``, if
    given, must agree). The channel map comes from the ``.meta`` too (``io.probe.ks4_probe``)
    unless ``npx_probe`` names a bundled map ('3A', '3B1', '3B2', 'NP2') or a probe file.

    ``device`` and ``require_gpu`` go to :func:`select_device`: by default this uses the GPU
    when there is one and the CPU, with a warning, otherwise. The device is chosen before
    anything else, so its message (and any ``require_gpu`` failure) comes before the dialogs.
    """
    dev = select_device(device, require_gpu=require_gpu)

    if type(imec_data_paths) is str:
        file_type = imec_data_paths.split('.')[-1]
        if file_type == 'txt':
            imec_data_paths = np.loadtxt(imec_data_paths, delimiter='\n')
        else:
            imec_data_paths = [imec_data_paths]

    if imec_data_paths is None:
        from tkfilebrowser import askopendirnames  # dialog only on the interactive path
        fold_paths = askopendirnames(title='Select folders to process')
        imec_data_paths = find_bins_no_ks(fold_paths)

    # Check every binary's .meta before sorting any: rate, channel count and probe come from it.
    streams = [Stream.open(f) for f in imec_data_paths]
    for f, s in zip(imec_data_paths, streams):
        if s.kind != 'imec' or s.band != 'ap':
            raise ValueError(f"{f} is not an imec AP stream ({s.name})")
        if n_chans is not None and n_chans != s.n_chans:
            raise ValueError(f"n_chans={n_chans}, but {s.meta_path.name} says nSavedChans={s.n_chans}")

    fixed_probe = None if npx_probe is None else _named_probe(npx_probe)

    phy_results = []
    for f, stream in zip(imec_data_paths, streams):
        probe = fixed_probe if fixed_probe is not None else ks4_probe(stream.meta_path)
        settings = {'n_chan_bin': stream.n_chans,
                    'fs': stream.fs,
                    'batch_size': batch_size,
                    'nblocks': num_blocks}
        out_dir = ks4_out_dir(f)
        print(f"Run ks on {f} ({stream.n_chans} channels at {stream.fs} Hz) --> save to {out_dir}")
        ks_out = run_kilosort(settings, probe=probe, probe_name=probe_name, filename=f, results_dir=out_dir,
                              do_CAR=True, save_extra_vars=True, save_preprocessed_copy=False, bad_channels=bad_channels,
                              verbose_console=True, clear_cache=True, device=dev)
        ops, st, clu, tF, Wall, similat_templates, is_ref, est_contam_rate, kept_spikes = ks_out[:]
        phy_res = save_to_phy(st, clu, tF, Wall, probe, ops, 0, results_dir=out_dir)
        try:  # keeps the probe's sync pulses with the sorting (docs/features/recording-format.md)
            save_sync_edges(f, out_dir)
        except (OSError, ValueError, KeyError) as e:  # the sort is saved; don't stop a batch over this
            warnings.warn(f"Sorted {f}, but could not save its sync edges ({type(e).__name__}: {e}). Fix the "
                          f"cause, then run falknerephys.io.sync.save_sync_edges({f!r}, {out_dir!r}).",
                          stacklevel=2)
        phy_results.append(phy_res)
    return phy_results


def _named_probe(npx_probe):
    """A bundled channel map by name ('3A', '3B1', '3B2', 'NP2') or a probe file path."""
    named = {'3A': 'neuropixPhase3A_kilosortChanMap.mat', '3B1': 'neuropixPhase3B1_kilosortChanMap.mat',
             '3B2': 'neuropixPhase3B2_kilosortChanMap.mat', 'NP2': 'NP2_kilosortChanMap.mat'}
    if npx_probe in named:
        return load_probe(os.path.join(PROBE_MAP_DIR, named[npx_probe]))
    return load_probe(npx_probe)


def ks4_out_dir(bin_path):
    """
    Phy folder ``run_ks4`` writes for a binary: its full name minus ``.ap.bin``, plus
    ``_kilosort4``, next to it (``run_g0_t0.imec0.ap.bin`` -> ``run_g0_t0.imec0_kilosort4/``).

    Keeping ``.imec<N>`` makes the name unique per probe, so probes saved in one folder don't
    overwrite each other's sorting (before 2026-12-09 it was ``run_g0_t0_kilosort4/``).
    """
    folder, name = os.path.split(str(bin_path))
    for suffix in ('.ap.bin', '.bin'):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return os.path.join(folder, name + '_kilosort4')


def is_sorted(bin_path):
    """
    Whether a Phy folder next to ``bin_path`` was sorted from it, judged like
    ``io.recording.probe_files_for_sorting``: by ``params.py`` or the folder name, so sortings
    under the old shared name count too. A folder without ``spike_times.npy`` (a sort that
    crashed) does not. A sorting whose probe can't be told warns and doesn't count, so the
    binary is sorted again rather than silently skipped.
    """
    bin_path = Path(bin_path).resolve()
    for d in sorted(bin_path.parent.iterdir()):
        if not is_sorting(d):
            continue
        try:
            ap_bin, _ = probe_files_for_sorting(d)
        except ValueError as e:
            warnings.warn(f"Can't tell which probe {d} belongs to, so it isn't counted as a sorting of "
                          f"{bin_path.name}: {e}", stacklevel=2)
            continue
        if ap_bin is not None and ap_bin.resolve() == bin_path:
            return True
    return False


def find_bins_no_ks(root_dirs):
    """Every ``.ap.bin`` under ``root_dirs`` (recursively) that has no sorting yet (:func:`is_sorted`)."""
    bins_to_run = []
    for f in root_dirs:
        bin_paths = sorted(glob.glob(os.path.join(f, '**/*.ap.bin'), recursive=True))
        bins_to_run += [b for b in bin_paths if not is_sorted(b)]
    return bins_to_run
