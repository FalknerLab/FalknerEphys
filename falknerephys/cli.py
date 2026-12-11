import os
import argparse


def main():
    """
    Main function to parse arguments and execute the appropriate action.

    Returns
    -------
    None
    """
    flags = ['-brainreg', '-kilosort', '-bombcell', '-notrace', '-minsig', '-unitmatch']
    defaults = [None, None, None, None, 350, None]
    mv_list = [('tiffpath', 'ap_meta'), ('binarypath', 'probepath'), ('binarypath', 'metapath', 'kilosortpath'), ('bool',), ('minsignal',), ('umpath0', 'umpath1')]
    star_args = ['-kilosort', '-brainreg', '-unitmatch']
    desc_list = ['Register a histology stack with brainreg, find the probes\' shank tracks and write channel tables '
                 '(probes: each .ap.meta given, default all in the stack\'s folder)',
                 'Run Kilosort on raw data with default settings',
                 'Run Bombcell on Kilosort output data, with default settings',
                 'Flag to visualize brainreg without shank segmentation',
                 'Minimum signal for probe tracks and the 3D view (default 350)',
                 'Run unitmatch on kilosort output folders']
    parser = argparse.ArgumentParser(prog='FalknerEphys',
                                     description='Falkner Lab codebase to process ephys data',
                                     epilog='See documentation at github.com/FalknerLab/FalknerEphys')

    for f, d, mv, msg in zip(flags, defaults, mv_list, desc_list):
        if f in star_args:
            n_args = '*'
        else:
            n_args = len(mv)
        parser.add_argument(f, nargs=n_args, default=d, metavar=mv, help=msg)
    parser.add_argument('-gpu', action='store_true',
                        help='With -kilosort: fail if there is no usable GPU, instead of sorting on the CPU')
    parser.add_argument('-gui', nargs='?', const='', default=None, metavar='recording_folder',
                        help='Open the browser GUI, optionally with a recording folder loaded')
    parser.add_argument('-port', type=int, default=8765, help='With -gui: port to serve on (default 8765)')

    args = vars(parser.parse_args())
    require_gpu = args.pop('gpu')
    gui_path, port = args.pop('gui'), args.pop('port')
    if gui_path is not None:
        from falknerephys.gui import INSTALL_HINT, missing_dependencies, serve
        missing = missing_dependencies()
        if missing:  # headless install: say how to add the GUI, without a traceback
            raise SystemExit(f"The browser GUI isn't installed (missing {', '.join(missing)}). "
                             f"Add the gui extra: {INSTALL_HINT}")
        serve(gui_path or None, port=port)
        return
    num_args = 0
    for k, d in zip(args.keys(), defaults):
        if args[k] != d:
            num_args += 1

    if num_args == 0:
        print_info()

    if args['brainreg'] is not None:
        from falknerephys.register import register_probes
        if not args['brainreg']:
            raise SystemExit('-brainreg needs a histology stack: -brainreg stack.tiff [probe.ap.meta ...]')
        min_sig = float(args['minsig'][0] if isinstance(args['minsig'], list) else args['minsig'])
        notrace = args['notrace'] is not None and str(args['notrace'][0]).lower() not in ('false', '0', 'no')
        register_probes(args['brainreg'][0], args['brainreg'][1:], notrace=notrace, min_sig=min_sig)

    if args['kilosort'] is not None:
        from falknerephys.kilosort4 import run_ks4
        if len(args['kilosort']) == 2:
            run_ks4(args['kilosort'][0], args['kilosort'][1], require_gpu=require_gpu)
        elif len(args['kilosort']) == 0:
            run_ks4(require_gpu=require_gpu)
        else:
            print('Wrong number of arguments for -kilosort. Requires 0 or 2')

    if args['bombcell'] is not None:
        from falknerephys.bombcell import run_bombcell
        run_bombcell(args['bombcell'][0], args['bombcell'][1], args['bombcell'][2])

    if args['unitmatch'] is not None:
        from falknerephys.unitmatch import run_unitmatch, prep_raw_unitmatch
        prep_raw_unitmatch(args['unitmatch'])
        if len(args['unitmatch']) == 2:
            run_unitmatch(args['unitmatch'][0], args['unitmatch'][1])


def print_info():
    """
    Prints the version information from the version file.

    Returns
    -------
    None
    """
    this_path = os.path.dirname(os.path.abspath(__file__))
    v_file = open(os.path.join(this_path, 'resources', 'version.txt'), 'r')
    print(v_file.read())


if __name__ == '__main__':
    main()
