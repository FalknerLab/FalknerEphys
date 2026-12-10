# FalknerEphys
Analysis code for chronic silicon probe recordings performed in Falkner Lab

# Quick install
From a terminal where conda works (e.g. the Miniconda prompt):

```
git clone https://github.com/FalknerLab/FalknerEphys.git
cd FalknerEphys
python tools/setup_env.py
conda activate FalknerEphys
```

`setup_env.py` creates the `FalknerEphys` env (or updates it) with the right torch for the machine: CUDA if there's an NVIDIA GPU, otherwise CPU. Re-run it after pulling changes to `environment.yml` or `requirements.txt`.

The lab env includes the browser GUI (`falknerephys -gui`).

**Into another env (Python 3.12):** `pip install "falknerephys[gui] @ git+https://github.com/FalknerLab/FalknerEphys.git"`, then `python tools/install_ks4_torch.py` from a clone of this repo to get GPU torch.

**Headless (no GUI):** leave out `[gui]`: `pip install git+https://github.com/FalknerLab/FalknerEphys.git` (or `pip install -e .` in a clone). You get the whole library and command line, without the GUI's web server packages. Add the GUI later with `pip install -e ".[gui]"`.

# Browser GUI

`falknerephys -gui "your_recording_folder"` opens the GUI in your browser (served on this machine only). The GUI is a front end over the same Python functions the scripts and command line use; it needs the `[gui]` extra.

# Running command line functions

### _Bombcell_

`falknerephys -bombcell "your_path_to_imec_ap.bin" "your_path_to_imec_ap.META" "your_path_to_kilosort_folder"`

This will run BC curration on the given folder and save output there

### _Kilosort_

Uses an NVIDIA GPU if there is one, else the CPU (much slower, with a warning). Add `-gpu` to fail instead of falling back to the CPU.

Run kilosort4 on a given .bin and channel map using default settings

`falknerephys -kilosort "your_path_to_imec_ap.bin" "your_path_to_channel_map.json"`

-or-

`falknerephys -kilosort`

Will trigger a dialog window to select one or many ap.bin files to batch process. Second dialog to specify channelmap.json file

### _Brainreg_

`falknerephys -brainreg "your_path_to_histology.tiff" "your_path_to_channel_map.json"`

Will register a given tiff stack (from PNI light sheet, CM-DiI channel) to Allen CCFv3 and apply the given channel map to automatically reconstruct shank trajectories and map NPX channel #s to 3D coordinates in Allen space.

The clustering right now is not terribly robust, so you probably will want to just see the data before importing it into Napari. To do that, run:

`falknerephys -brainreg "your_path_to_histology.tiff" -notrace True -minsig 350 `

where -notrace True skips the shank clustering and -minsig is the minimum fluorescence value to render as voxels

# Running Demos (WIP)
[Demo scripts](falknerephys/demos/) show processing steps for the different Falkner Lab data streams

Examples include:<br>

-White Matter wireless recordings in home cage
`from falknerephys.demos import wm_import_demo`<br>
`wm_import_demo()`

-Nothing else for now. In the future will add NPX data viz demos

