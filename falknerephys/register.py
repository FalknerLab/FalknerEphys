"""
Histology registration to the Allen CCF (brainreg) and anatomical views (brainrender, napari).

Heavy packages (brainrender/vtk, napari, sklearn, opencv, networkx, matplotlib) are imported
inside the functions that use them, so the GUI server can read registration results without them.

Registration of a recording's histology stack, as the GUI runs it:
``run_registration`` (optionally downsampling the stack in-plane first, ``downsample_stack``)
-> brainreg writes its folder (``registration_dir``) -> ``registration_info`` / ``registration_slice``
read it for 2D checks -> ``export_scene_html`` (3D in a browser) or ``view_registration``
(brainrender or napari window on this machine).
"""
import json
import os
import subprocess
import re
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile as tiff
# from allensdk.core.mouse_connectivity_cache import MouseConnectivityCache


def make_tiff_stack(root_fold, out_fold=None, tiff_prefix='braintiff', chans=None, scope='lv'):
    if out_fold is None:
        out_fold = root_fold
    match scope:
        case 'lv':
            make_tiff_lv(tiff_prefix, out_fold, root_fold, chans)
        case 'ss':
            make_tiff_ss(root_fold)


def make_tiff_ss(tiff_prefix, root_fold, out_fold, scale_fac=0.5):
    import cv2
    w, h = 0, 0
    im_files = os.listdir(root_fold)
    num_ims = len(im_files)
    out_tiff = None
    this_im = None
    for i, f in enumerate(im_files):
        print(i)
        this_im = tiff.imread(os.path.join(root_fold, f), is_ome=False)
        if i == 0:
            w, h = this_im.shape
            if scale_fac != 1:
                w, h = int(w * scale_fac), int(h * scale_fac)
            out_tiff = np.zeros((num_ims, 1, int(w * scale_fac), int(h * scale_fac)), dtype=this_im.dtype)
        if scale_fac != 1:
            rs_im = this_im.copy()
            rs_im = cv2.resize(rs_im, (int(h * scale_fac), int(w * scale_fac)))
            this_im = rs_im
        out_tiff[i, :, :, :] = this_im[None, None, :, :]
    out_name = os.path.join(out_fold, tiff_prefix + ".tiff")
    tiff.imwrite(out_name, out_tiff, dtype=this_im.dtype, imagej=True)


def make_tiff_lv(tiff_prefix, data_folder, out_fold, chans=None):
    if chans is None:
        chans = [0]
    all_ims = os.listdir(data_folder)
    all_ims = sorted(all_ims)
    for c in chans:
        chan_ims = []
        for im in all_ims:
            chan_num = re.findall(r"Filter\d\d\d\d", im)
            chan_name = re.findall("C00", im)
            if len(chan_num) == 1 and len(chan_name) == 1:
                chan_num = chan_num[0]
                chan_num = int(chan_num.replace("Filter", ""))
                if chan_num == c:
                    chan_ims.append(im)

        im0 = tiff.imread(os.path.join(data_folder, chan_ims[0]), is_ome=False)
        out_tiff = np.zeros((len(chan_ims), 1, im0.shape[0], im0.shape[1]), dtype=im0.dtype)
        for i, cim in enumerate(chan_ims):
            print(f'Chan {c}, Image {cim}')
            base_name = os.path.join(data_folder, cim)
            ch0 = tiff.imread(base_name, is_ome=False)
            out_tiff[i, :, :, :] = ch0[None, None, :, :]
        out_name = os.path.join(out_fold, tiff_prefix + f"_chan{c}.tiff")
        tiff.imwrite(out_name, out_tiff, dtype=im0.dtype, imagej=True)


def register_brain(tiff_stack, out_dir, vox_dims=None, orientation='sal', atlas='auto', bg_stack=None):
    if vox_dims is None:
        vox_dims = [10, 5.91, 5.91]
    if atlas == 'auto':
        atlas = 'allen_mouse_25um'
    reg_tiff = os.path.join(out_dir, 'downsampled_standard.tiff')
    # an argument list (paths with spaces), run with this interpreter (no need for brainreg on PATH)
    br_command = [sys.executable, '-m', 'brainreg.core.cli', str(tiff_stack), str(out_dir),
                  '-v', *[str(v) for v in vox_dims], '--orientation', orientation, '--atlas', atlas]
    if os.path.isfile(reg_tiff):
        print('Registered data found. Skipping Brainreg...')
    else:
        if bg_stack is not None:
            br_command += ['--pre-processing', 'skip', '--freeform-n-steps', '2', '--freeform-use-n-steps', '1']
        subprocess.run(br_command, check=True)  # a failed brainreg is an error, not a missing file later
    return reg_tiff


def auto_segment_tracks(atlas_reg_tiff, samp_pt_scale=10, shanks_thresh=350, poly_deg=1, shank_ord='PostAnt', vox_sz=25,
                    save_path=None, npx_chan_file=None, shank_box=25):
    from scipy.ndimage import binary_dilation
    from sklearn.cluster import AgglomerativeClustering

    tiff_vol = tiff.imread(atlas_reg_tiff)
    thresh_tiff = tiff_vol > shanks_thresh
    topdown = np.sum(thresh_tiff, axis=1)
    my = np.arange(topdown.shape[0]) @ np.mean(topdown, axis=1) / np.sum(np.mean(topdown, axis=1))
    mx = np.arange(topdown.shape[1]) @ np.mean(topdown, axis=0) / np.sum(np.mean(topdown, axis=0))
    thresh_tiff[int(my + shank_box):, :, :] = 0
    thresh_tiff[:int(my - shank_box), :, :] = 0
    thresh_tiff[:, :, int(mx + shank_box):] = 0
    thresh_tiff[:, :, :int(mx - shank_box)] = 0
    kx, ky, kz = np.where(thresh_tiff)
    filt_vol = np.zeros_like(tiff_vol)
    filt_vol[kx, ky, kz] = tiff_vol[kx, ky, kz]
    norm_vol = filt_vol / np.max(filt_vol)
    xyz_pts = []
    for x, y, z in zip(kx, ky, kz):
        n_pts = int(np.round(norm_vol[x, y, z] * samp_pt_scale))
        gen_pts = np.tile(np.array([x, y, z]), (n_pts, 1))
        xyz_pts.append(gen_pts)
    xyz_pts = np.vstack(xyz_pts)

    clus = AgglomerativeClustering(distance_threshold=2, n_clusters=None, linkage='single').fit_predict(xyz_pts)
    c_id, counts = np.unique(clus, return_counts=True)
    shank_clus = c_id[np.argsort(counts)[-4:]]

    shank_tips = []
    shank_coefs = []
    tip_xs = []
    side_view = np.sum(filt_vol, axis=2) > 0
    side_view = binary_dilation(side_view, iterations=2)
    for ci, c in enumerate(shank_clus):
        x, y, z = xyz_pts[clus == c, 0], xyz_pts[clus == c, 1], xyz_pts[clus == c, 2]
        t = np.linspace(np.max(y)+20, np.min(y), 100) #fit line across DV
        x_poly = np.polyfit(y, x, poly_deg)
        z_poly = np.polyfit(y, z, poly_deg)
        fitx = np.polyval(x_poly, t)
        in_shank = side_view[fitx.astype(int), t.astype(int)]
        find_tip = np.where(in_shank)[0][0]
        shank_tips.append(t[find_tip])
        shank_coefs.append(np.vstack((x_poly, z_poly)))
        tip_xs.append(fitx[find_tip])

    shank_tips = np.array(shank_tips)
    shank_coefs = np.array(shank_coefs)
    shank_o = np.argsort(tip_xs).astype(int)
    if shank_ord == 'PostAnt':
        shank_o = shank_o[::-1]

    shank_tips = shank_tips[shank_o]
    shank_coefs = shank_coefs[shank_o]

    chan_xyz = np.array([])
    if npx_chan_file is not None:
        chan_data = json.load(open(npx_chan_file))
        chan_num = np.array(chan_data['chanMap'])
        shank_ids = np.array(chan_data['kcoords']).astype(int)
        depths = np.array(chan_data['yc'])
        chan_xyz = []
        for s in range(4):
            chan_depths = vox_sz * shank_tips[s] - depths[shank_ids == s]
            chan_xs = vox_sz * np.polyval(shank_coefs[s, 0, :], chan_depths / vox_sz)
            chan_zs = vox_sz * np.polyval(shank_coefs[s, 1, :], chan_depths / vox_sz)
            chan_xyz.append(np.vstack((chan_num[shank_ids == s], chan_xs, chan_depths, chan_zs)).T)
        chan_xyz = np.vstack(chan_xyz)

    if save_path is not None:
        save_path = os.path.join(save_path, 'shank_locations.npz')
        np.savez(save_path, tip_dvs=shank_tips, shank_coefs=shank_coefs, sig_thresh=shanks_thresh,
                 tiff_path=atlas_reg_tiff, vox_size=vox_sz, chan_ccf=chan_xyz)

    return save_path


def manual_segment_tracks(atlas_reg_tiff, num_shanks=4, shank_ord='PostAnt', save_path=None, npx_chan_file=None, shanks_thresh=350, vox_sz=25):
    import matplotlib.pyplot as plt

    tiff_vol = tiff.imread(atlas_reg_tiff) > shanks_thresh
    topdown = np.sum(tiff_vol, axis=1)
    sideview = np.sum(tiff_vol, axis=2)
    plt.figure()
    plt.imshow(topdown)
    ap_ml = plt.ginput(2*num_shanks, timeout=0)
    plt.figure()
    plt.imshow(sideview)
    tip_ap_dv = plt.ginput(2*num_shanks, timeout=0)

    tops_ap = np.array(ap_ml)[:4, 1]
    ml_top = np.array(ap_ml)[:4, 0]
    ml_tip = np.array(ap_ml)[4:, 0]
    tips_ap = np.array(tip_ap_dv)[4:, 1]
    tips_dv = np.array(tip_ap_dv)[4:, 0]
    tops_dv = np.array(tip_ap_dv)[:4, 0]

    shank_tips = tips_dv
    slope_ap = (tips_ap - tops_ap)/(tips_dv - tops_dv)
    slope_ml = (ml_tip - ml_top)/(tips_dv - tops_dv)
    y_ints_ap = tips_ap - tips_dv*slope_ap
    y_ints_ml = ml_tip - tips_dv * slope_ml

    chan_xyz = np.array([])
    if npx_chan_file is not None:
        chan_data = json.load(open(npx_chan_file))
        chan_num = np.array(chan_data['chanMap'])
        shank_ids = np.array(chan_data['kcoords']).astype(int)
        depths = np.array(chan_data['yc'])
        chan_xyz = []
        for s in range(4):
            chan_depths = vox_sz * shank_tips[s] - depths[shank_ids == s]
            # chan_zs = np.repeat(vox_sz * ml[s], len(chan_depths))
            chan_xs = vox_sz*(slope_ap[s]* chan_depths/vox_sz + y_ints_ap[s])
            chan_zs = vox_sz * (slope_ml[s] * chan_depths / vox_sz + y_ints_ml[s])
            chan_xyz.append(np.vstack((chan_num[shank_ids == s], chan_xs, chan_depths, chan_zs)).T)
        chan_xyz = np.vstack(chan_xyz)

    if save_path is not None:
        save_path = os.path.join(save_path, 'shank_locations.npz')
        np.savez(save_path, tip_dvs=shank_tips, shank_coefs=slope_ap, sig_thresh=shanks_thresh,
                 tiff_path=atlas_reg_tiff, vox_size=vox_sz, chan_ccf=chan_xyz, method='manual')

    return save_path


def show_shank_tracks(shank_data_file, return_brain=False, brain=None, tiff_path=None, show_sig=True, show_lines=False,
                      show_label=True, chan_col='k', show_bounds=False):
    from brainrender import Scene
    from brainrender.actors import Line, Points, Volume, Point
    if brain is None:
        brain = Scene(atlas_name="allen_mouse_25um", title="Reconstructed Implant Locations")

    file_dict = np.load(shank_data_file)
    vox_sz = file_dict['vox_size']

    if show_bounds:
        brain.add(Points(vox_sz*file_dict['shank_volume'], colors='k'))

    cols = ['#44AA99', '#88CCEE', '#D0C590', '#CC6677']

    if show_lines:
        for dv, poly_cs, col in zip(file_dict['tip_dvs'], file_dict['shank_coefs'], cols):
            t = np.linspace(dv, 0, 100)
            fitx = np.polyval(poly_cs[0, :], t)
            fitz = np.polyval(poly_cs[1, :], t)
            tip = Point(vox_sz * np.array([fitx[0], t[0], fitz[0]]), color=col)
            brain.add(tip)
            brain.add(Line(vox_sz * np.vstack((fitx, t, fitz)).T, color=col))

    if show_sig:
        if tiff_path is None:
            tiff_path = str(file_dict['tiff_path'])
        tiff_vol = tiff.imread(tiff_path)
        raw_vol = Volume(tiff_vol, 25, min_value=file_dict['sig_thresh'], cmap='gray')
        raw_vol.mesh.alpha(0.1)
        brain.add(raw_vol)

    if len(file_dict['chan_ccf']) > 0:
        chan_pts = Points(file_dict['chan_ccf'][:, 1:], colors=chan_col)
        brain.add(chan_pts)
        if show_label:
            brain.add_label(chan_pts, 'Channel Locations', radius=0, size=128, xoffset=-500, yoffset=500)

    if return_brain:
        return brain
    else:
        brain.render()


def show_signal(registered_tiff, return_brain=False, brain=None, vox_sz=25, min_sig=350):
    from brainrender import Scene
    from brainrender.actors import Volume
    if brain is None:
        brain = Scene(atlas_name="allen_mouse_25um", title="Reconstructed Implant Locations")

    tiff_vol = tiff.imread(registered_tiff)
    raw_vol = Volume(tiff_vol, vox_sz, min_value=min_sig, cmap='gray')
    raw_vol.mesh.alpha(0.1)
    brain.add(raw_vol)

    if return_brain:
        return brain
    else:
        brain.render()


def register_probes(tiff_path, probe_json=None, out_path=None, notrace=False, min_sig=350, auto=False):
    if out_path is None:
        out_path = os.path.join(os.path.split(tiff_path)[0], 'brainreg')

    registered_tiff = register_brain(tiff_path, out_path)
    if notrace:
        show_signal(registered_tiff, min_sig=min_sig)
    else:
        if auto:
            shank_data_file = auto_segment_tracks(registered_tiff, save_path=out_path, npx_chan_file=probe_json, shanks_thresh=min_sig)
        else:
            shank_data_file = manual_segment_tracks(registered_tiff, save_path=out_path, npx_chan_file=probe_json, shanks_thresh=min_sig)
        show_shank_tracks(shank_data_file)


def add_regions(region_list, brain=None, colors=None, alpha=0.25):
    import matplotlib
    from brainrender import Scene
    if brain is None:
        brain = Scene()

    if colors is None:
        cols_hex = ['w' for i in range(len(region_list))]
        alpha = 0.1
    elif type(colors) == str:
        cols_hex = [colors for i in range(len(region_list))]
    elif len(colors) == len(region_list):
        cols_hex = colors
    else:
        cmap = matplotlib.colormaps['Accent']
        colors = cmap(np.linspace(0, 1, len(region_list)))
        cols_hex = [matplotlib.colors.to_hex(c) for c in colors]
    for region, col in zip(region_list, cols_hex):
        brain.add_brain_region(region, alpha=alpha, color=col)

    return brain


# def add_allen_data(allen_exp_id, brain=None, vox_sz=25, min_density=0.25):
#     if brain is None:
#         brain = Scene()
#
#     # tell the cache class what resolution (in microns) of data you want to download
#     mcc = MouseConnectivityCache(resolution=vox_sz)
#
#     # download the projection density volume for one of the experiments
#     pd = mcc.get_projection_density(allen_exp_id)
#
#     brain.add(Volume(pd[0], voxel_size=vox_sz, min_value=min_density, cmap='viridis'))
#     return brain


def project_svg(brain=None, use_silhouette=False, slice_pos=5000, slice_axis='sag', save_file=None, ax=None,
                show_brain=True, alph=0.5):
    import matplotlib.pyplot as plt
    from brainrender import Scene
    from joblib import Parallel, delayed
    if brain is None:
        brain = Scene()
    if ax is None:
        f, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax_ind = 0
    match slice_axis:
        case 'sag':
            ax_ind = 2
        case 'cor':
            ax_ind = 0
        case 'hor':
            ax_ind = 1
    norm = [0, 0, 0]
    org = [0, 0, 0]
    norm[ax_ind] = 1
    org[ax_ind] = slice_pos
    sil_ax = ['x', 'y', 'z']
    pt_inds = [(1, 2), (0, 2), (0, 1)]
    pt_inds_circ = [(1, 0), (2, 0), (2, 1)]

    def plot_actor(a):
        plot_type = None
        pts = np.zeros((1, 2))
        pt_cols = None
        if a.name != 'root' or show_brain:
            if use_silhouette:
                splane = a.mesh.clone().project_on_plane(sil_ax[ax_ind])
            else:
                if a.br_class == 'Circle':
                    slice_ind = list({0, 1, 2} - set(pt_inds_circ[ax_ind]))[0]
                    if a.center[slice_ind] != slice_pos:
                        return plot_type, pts, pt_cols, a.br_class
                    splane = a.mesh.clone()
                else:
                    try:
                        splane = a.mesh.clone().slice(origin=org, normal=norm)
                    except:
                        splane = None
            if splane is not None:
                if a.br_class == 'Volume':
                    pts = splane.vertices[:, [pt_inds[ax_ind][0], pt_inds[ax_ind][1]]]
                    pt_cols = splane.pointcolors / 255
                    plot_type = 'scatter'
                else:
                    pt_cols = a.color()
                    plot_type = 'fill'
                    if a.br_class == 'Point':
                        pts = splane.coordinates[:, [pt_inds[ax_ind][0], pt_inds[ax_ind][1]]]
                    elif a.br_class == 'Circle':
                        pts = splane.coordinates[:, [pt_inds_circ[ax_ind][0], pt_inds_circ[ax_ind][1]]]
                    else:
                        # splane = splane.boundaries()
                        pts = splane.coordinates[:, [pt_inds[ax_ind][0], pt_inds[ax_ind][1]]]
                        plot_type = 'plot'
        return plot_type, pts, pt_cols, a.name

    things = []
    for a in brain.actors:
        things.append(plot_actor(a))

    def clean_pts(plt_type, pts, name):
        clean_out = pts
        if plt_type != 'scatter' and plt_type is not None:
            try:
                clean_out = make_shapes(pts)
            except:
                clean_out = pts
        return clean_out

    results = Parallel(n_jobs=-1)(delayed(clean_pts)(t[0], t[1], t[3]) for t in things)

    for p, r in zip(things, results):
        match p[0]:
            case 'scatter':
                ax.scatter(r[:, 0], r[:, 1], c=p[2])
            case 'fill':
                ax.fill(r[:, 0], r[:, 1], c=p[2], alpha=alph, linewidth=0)
            case 'plot':
                ax.plot(r[:, 0], r[:, 1], 'k')

    if save_file is not None:
        plt.savefig(save_file)
    return ax


def make_shapes(points, max_dist=250):
    import networkx as nx
    from networkx.algorithms.approximation.traveling_salesman import traveling_salesman_problem
    from scipy.spatial import distance_matrix
    dist_mat = distance_matrix(points, points)
    G = nx.Graph(dist_mat)
    sort_ord = traveling_salesman_problem(G)
    sort_pts = points[sort_ord, :]
    dists = np.linalg.norm(sort_pts[1:] - sort_pts[:-1], axis=1)
    shapes = np.where(dists > max_dist)[0]
    sort_pts[shapes, :] = [np.nan, np.nan]
    return sort_pts


def allen_ccfv3_to_region(allen_coords, short_form=True):
    from brainglobe_atlasapi import BrainGlobeAtlas
    atlas = BrainGlobeAtlas("allen_mouse_25um")  # also allen_mouse_10um / 50um; downloads on first use
    region_id = atlas.structure_from_coords(allen_coords, microns=True, as_acronym=short_form)
    return region_id



# ----------------------------------------------------------------------------- registration as the GUI runs it

DOWNSAMPLE_FACTORS = (1.0, 0.5, 0.25)  # in-plane (y, x) scale applied before brainreg; z is kept
DEFAULT_VOX_DIMS = (10, 5.91, 5.91)    # z, y, x in µm: the lab's light-sheet stacks (register_brain's default)
DEFAULT_ATLAS = 'allen_mouse_25um'
PROVENANCE_FILE = 'falknerephys_register.json'
SCENE_FILE = 'scene.html'
SPACE_FILES = {'atlas': 'downsampled_standard.tiff',  # the sample warped into the atlas
               'sample': 'downsampled.tiff'}          # the sample at atlas resolution and orientation, not warped
BOUNDARIES_FILE = 'boundaries.tiff'                   # atlas region outlines in sample space (brainreg's)
METADATA_FILE = 'brainreg.json'
PLANE_NAMES = {'a': 'coronal', 'p': 'coronal', 's': 'horizontal', 'i': 'horizontal', 'l': 'sagittal', 'r': 'sagittal'}


def _factor(downsample):
    f = float(downsample)
    if f not in DOWNSAMPLE_FACTORS:
        raise ValueError(f"Downsample factor must be one of {DOWNSAMPLE_FACTORS}, not {downsample}")
    return f


def registration_dir(tiff_path, downsample=1.0):
    """
    brainreg's output folder for a histology stack: ``<stack folder>/brainreg`` at full resolution
    (``register_probes``' default), ``brainreg_ds50`` / ``brainreg_ds25`` after in-plane downsampling
    by 0.5 / 0.25, so registrations at different resolutions never overwrite each other.
    """
    f = _factor(downsample)
    return Path(tiff_path).parent / ('brainreg' if f == 1 else f'brainreg_ds{round(f * 100)}')


def _open_stack(path):
    """A 3D tiff without reading it all: a memmap when the file allows it, else a lazy zarr array."""
    try:
        return tiff.memmap(path, mode='r')
    except (ValueError, TypeError):
        import zarr
        return zarr.open(tiff.imread(path, aszarr=True), mode='r')


def stack_info(tiff_path):
    """Shape, dtype and size of a tiff stack, from its header."""
    with tiff.TiffFile(tiff_path) as f:
        s = f.series[0]
        return {'path': str(tiff_path), 'shape': [int(n) for n in s.shape], 'dtype': str(s.dtype),
                'size_bytes': os.path.getsize(tiff_path)}


def downsample_stack(tiff_path, out_path, factor, progress_every=50):
    """
    Shrink every plane of a (z, y, x) stack by ``factor`` in y and x (area averaging, so no
    aliasing; z unchanged), one plane at a time. Writes an ImageJ tiff and returns its true
    (y, x) scale, ``(ny_out / ny, nx_out / nx)``, which differs slightly from ``factor`` for odd sizes.
    """
    import cv2
    src = _open_stack(tiff_path)
    if len(src.shape) != 3:
        raise ValueError(f"{tiff_path}: expected a (z, y, x) stack, got shape {src.shape}")
    nz, ny, nx = src.shape
    oy, ox = max(1, round(ny * factor)), max(1, round(nx * factor))
    out = np.empty((nz, oy, ox), dtype=src.dtype)
    for z in range(nz):
        out[z] = cv2.resize(np.asarray(src[z]), (ox, oy), interpolation=cv2.INTER_AREA)
        if (z + 1) % progress_every == 0 or z + 1 == nz:
            print(f'Downsampling x{factor}: plane {z + 1}/{nz}', flush=True)
    out_path = Path(out_path)
    partial = out_path.with_name(out_path.stem + '.partial.tiff')  # a cancelled run leaves no half file under the real name
    tiff.imwrite(partial, out, imagej=True)
    os.replace(partial, out_path)
    return oy / ny, ox / nx


def run_registration(tiff_path, vox_dims=DEFAULT_VOX_DIMS, orientation='sal', atlas=DEFAULT_ATLAS, downsample=1.0,
                     out_dir=None):
    """
    Register a histology stack to an atlas with brainreg, optionally downsampling it in-plane first.

    ``vox_dims`` are the stack's own (z, y, x) voxel sizes in µm; after downsampling, brainreg is
    given the downsampled stack's sizes. The downsampled stack is kept in the output folder
    (``input_ds50.tiff``) and reused. Skips brainreg if its output is already there
    (``register_brain``). Writes ``falknerephys_register.json`` (what was run) and returns the
    output folder.
    """
    from importlib.metadata import version
    tiff_path = Path(tiff_path)
    if not tiff_path.is_file():
        raise FileNotFoundError(f"No histology stack at {tiff_path}")
    f = _factor(downsample)
    vox = [float(v) for v in vox_dims]
    if len(vox) != 3 or min(vox) <= 0:
        raise ValueError(f"vox_dims must be three positive sizes (z, y, x) in µm, not {vox_dims}")
    out_dir = Path(out_dir) if out_dir else registration_dir(tiff_path, f)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = stack_info(tiff_path)
    if f == 1:
        stack, used = tiff_path, vox
    else:
        stack = out_dir / f'input_ds{round(f * 100)}.tiff'
        if stack.exists():
            print(f'Using the downsampled stack already made: {stack}', flush=True)
        else:
            print(f'Downsampling {tiff_path.name} {src["shape"]} by {f} in y and x...', flush=True)
            downsample_stack(tiff_path, stack, f)
        ny, nx = stack_info(stack)['shape'][1:]
        used = [vox[0], vox[1] * src['shape'][1] / ny, vox[2] * src['shape'][2] / nx]
    print(f'brainreg: {stack} -> {out_dir}, voxels (z, y, x) {[round(v, 3) for v in used]} µm, '
          f'orientation {orientation}, atlas {atlas}', flush=True)
    register_brain(str(stack), str(out_dir), vox_dims=used, orientation=orientation, atlas=atlas)
    prov = {'source_tiff': str(tiff_path), 'source_shape': src['shape'], 'source_voxel_um': vox, 'downsample': f,
            'brainreg_input': str(stack), 'brainreg_voxel_um': used, 'orientation': orientation, 'atlas': atlas,
            'brainreg_version': version('brainreg'), 'finished': datetime.now().isoformat(timespec='seconds')}
    with open(out_dir / PROVENANCE_FILE, 'w') as fp:
        json.dump(prov, fp, indent=2)
    return out_dir


def _read_json(path):
    try:
        with open(path) as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return None


def _atlas_name(out_dir):
    for meta in (_read_json(Path(out_dir) / METADATA_FILE), _read_json(Path(out_dir) / PROVENANCE_FILE)):
        if meta and isinstance(meta.get('atlas'), str):
            return meta['atlas']
    return DEFAULT_ATLAS


@lru_cache(maxsize=2)
def _atlas(name):
    from brainglobe_atlasapi import BrainGlobeAtlas
    return BrainGlobeAtlas(name, check_latest=False)


def registration_info(out_dir):
    """
    What a brainreg output folder holds: whether registration finished, brainreg's settings and
    ours, the shape of each space's volume, the plane each axis cuts (from the atlas's orientation)
    and whether a 3D scene was exported. Finished means ``boundaries.tiff`` is there too: brainreg
    writes it last, minutes after ``downsampled_standard.tiff`` (the file ``register_brain`` checks).
    """
    out_dir = Path(out_dir)
    done = (out_dir / SPACE_FILES['atlas']).is_file() and (out_dir / BOUNDARIES_FILE).is_file()
    out = {'out_dir': str(out_dir), 'exists': out_dir.is_dir(), 'done': done,
           'brainreg': _read_json(out_dir / METADATA_FILE), 'provenance': _read_json(out_dir / PROVENANCE_FILE),
           'shapes': {}, 'planes': None, 'atlas': _atlas_name(out_dir), 'scene': (out_dir / SCENE_FILE).is_file(),
           'has_boundaries': (out_dir / BOUNDARIES_FILE).is_file()}
    for space, name in SPACE_FILES.items():
        if (out_dir / name).is_file():
            out['shapes'][space] = stack_info(out_dir / name)['shape']
    if out['done']:
        out['planes'] = [PLANE_NAMES[c] for c in _atlas(out['atlas']).orientation]
    return out


def intensity_range(out_dir, space='atlas', lo=0.5, hi=99.8, stride=4):
    """Display limits of a space's volume: its ``lo`` and ``hi`` percentiles (every ``stride``-th voxel)."""
    vol = _open_stack(Path(out_dir) / SPACE_FILES[space])
    sub = np.asarray(vol[::stride, ::stride, ::stride])
    return float(np.percentile(sub, lo)), float(np.percentile(sub, hi))


def _edges(labels):
    """True where a pixel's region label differs from its lower or right neighbor."""
    e = np.zeros(labels.shape, bool)
    e[:-1, :] |= labels[:-1, :] != labels[1:, :]
    e[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return e


def registration_slice(out_dir, space='atlas', axis=0, index=None):
    """
    One plane of a registration for checking it by eye: the sample's intensities and the atlas's
    region outlines on the same grid.

    ``space='atlas'``: the sample warped into the atlas, outlines from the atlas's annotation.
    ``space='sample'``: the sample unwarped (at atlas resolution and orientation), outlines from
    brainreg's ``boundaries.tiff`` (the atlas warped onto the sample). ``index`` defaults to the
    middle plane. Returns ``{'image', 'boundaries', 'axis', 'index', 'n'}``.
    """
    out_dir = Path(out_dir)
    if space not in SPACE_FILES:
        raise ValueError(f"space must be one of {list(SPACE_FILES)}, not {space!r}")
    path = out_dir / SPACE_FILES[space]
    if not path.is_file():
        raise FileNotFoundError(f"No {SPACE_FILES[space]} in {out_dir}: has brainreg finished?")
    axis = int(axis)
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, not {axis}")
    vol = _open_stack(path)
    n = vol.shape[axis]
    index = n // 2 if index is None else int(index)
    if not 0 <= index < n:
        raise IndexError(f"Plane {index} is outside 0..{n - 1} along axis {axis}")
    sl = tuple(index if a == axis else slice(None) for a in range(3))
    image = np.asarray(vol[sl])
    if space == 'sample':
        bpath = out_dir / BOUNDARIES_FILE
        boundaries = np.asarray(_open_stack(bpath)[sl]) > 0 if bpath.is_file() else np.zeros(image.shape, bool)
    else:
        ann = _atlas(_atlas_name(out_dir)).annotation
        if tuple(ann.shape) != tuple(vol.shape):
            raise ValueError(f"{path.name} has shape {vol.shape}, but the atlas annotation has {ann.shape}")
        boundaries = _edges(np.asarray(ann[sl]))
    return {'image': image, 'boundaries': boundaries, 'axis': axis, 'index': index, 'n': int(n)}


def _registered_scene(out_dir, step=1, min_sig=350, alpha=0.1, offscreen=False):
    """A brainrender Scene with the atlas and the registered signal (as ``show_signal`` draws it)."""
    from brainrender import Scene, settings
    reg = Path(out_dir) / SPACE_FILES['atlas']
    if not reg.is_file():
        raise FileNotFoundError(f"No {reg.name} in {out_dir}: has brainreg finished?")
    if offscreen:
        settings.OFFSCREEN = True
    atlas = _atlas_name(out_dir)
    brain = Scene(atlas_name=atlas, title='Registered histology')
    vol = tiff.imread(reg)[::step, ::step, ::step]
    from brainrender.actors import Volume
    raw_vol = Volume(vol, _atlas(atlas).resolution[0] * step, min_value=min_sig, cmap='gray')
    raw_vol.mesh.alpha(alpha)
    brain.add(raw_vol)
    return brain


def export_scene_html(out_dir, html_path=None, min_sig=350, step=2, alpha=0.3):
    """
    Save the registered signal in the atlas as a self-contained 3D page (brainrender's k3d
    export: no network needed to view it). ``step`` keeps every ``step``-th voxel, to keep the
    file small. Returns the page's path (default ``<out_dir>/scene.html``).
    """
    html_path = Path(html_path) if html_path else Path(out_dir) / SCENE_FILE
    brain = _registered_scene(out_dir, step=int(step), min_sig=float(min_sig), alpha=float(alpha), offscreen=True)
    print(f'Exporting the scene to {html_path}...', flush=True)
    return brain.export(str(html_path))


def view_registration(out_dir, viewer='brainrender', min_sig=350):
    """
    Open a registration in a desktop viewer on this machine; returns when its window closes.
    ``brainrender``: the registered signal in the atlas, as ``show_signal``. ``napari``: brainreg's
    output folder through brainglobe-napari-io (the sample, the atlas and its outlines as layers).
    """
    out_dir = Path(out_dir)
    if viewer == 'brainrender':
        _registered_scene(out_dir, min_sig=float(min_sig)).render()
    elif viewer == 'napari':
        # napari needs Qt 6; environment.yml sets this on activation, but a job may run without it
        os.environ.setdefault('QT_API', 'pyqt6')
        import napari
        if not (out_dir / METADATA_FILE).is_file():
            raise FileNotFoundError(f"No {METADATA_FILE} in {out_dir}: not a finished brainreg folder")
        v = napari.Viewer(title=f'brainreg: {out_dir}')
        v.open(str(out_dir), plugin='brainglobe-napari-io')
        napari.run()
    else:
        raise ValueError(f"viewer must be 'brainrender' or 'napari', not {viewer!r}")
