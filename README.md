# FalknerEphys
Analysis code for chronic silicon probe recordings performed in Falkner Lab

# Installing as Developer
1. Open your IDE of choice and Git clone via version control or with terminal (below)

`git clone https://github.com/FalknerLab/FalknerEphys.git`

2. In a terminal where conda works (e.g. the Anaconda/Miniconda prompt), from the repo folder, build the environment

`python tools/setup_env.py`

This creates the FalknerEphys env from environment.yml (or updates it if it exists). On a machine with an NVIDIA GPU it installs the CUDA build of torch that fits the GPU and driver, so Kilosort sorts on the GPU; otherwise the CPU build. Use `--dry-run` to see the plan first.

3. In IDE, set project interpreter to FalknerEphys

# Installing as a Package
1. In Anaconda/Miniconda terminal activate and/or create an evironment where you want to install the package

`conda env create --name MyEphysAnalysis pip -y`<br>
`conda activate MyEphysAnalysis`

2. Install FalknerEphys package via pip

`pip install git+https://github.com/FalknerLab/FalknerEphys.git`<br>

5. Try importing in an IDE

`import falknerephys as fe`

# Running command line functions

### _Bombcell_

`falknerephys -bombcell "your_path_to_imec_ap.bin" "your_path_to_imec_ap.META" "your_path_to_kilosort_folder"`

This will run BC curration on the given folder and save output there

### _Kilosort_

Kilosort uses an NVIDIA GPU when there is one and the CPU (much slower, with a warning) otherwise. An env built with `tools/setup_env.py` already has the right torch. For any other env, run `python tools/install_ks4_torch.py` inside it; `--verify` checks the current install. Add `-gpu` to fail instead of sorting on the CPU.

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

