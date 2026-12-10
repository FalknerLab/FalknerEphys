"""
Entry point of a GUI job's process: ``python -m falknerephys.gui.tasks <task> '<json kwargs>'``.

Each task calls one public library function with keyword arguments from JSON, nothing more.
Only the tasks listed in ``TASKS`` can run. To expose a new pipeline step to the GUI, add the
library function first, then a line here.
"""
import json
import sys


def kilosort(bin_path, batch_size=60000, num_blocks=5, device="auto"):
    from falknerephys.kilosort4 import run_ks4
    run_ks4([bin_path], batch_size=int(batch_size), num_blocks=int(num_blocks), device=device)


def bombcell(phy_path):
    from falknerephys.bombcell import run_on_sorting
    run_on_sorting(phy_path, do_plots=False)


def _echo(text="", fail=False, sleep=0):  # for tests
    import time
    print(text, flush=True)
    time.sleep(sleep)
    if fail:
        raise RuntimeError("asked to fail")


TASKS = {"kilosort": kilosort, "bombcell": bombcell, "echo": _echo}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] not in TASKS:
        print(f"usage: python -m falknerephys.gui.tasks <{'|'.join(TASKS)}> '<json kwargs>'", file=sys.stderr)
        return 2
    TASKS[argv[0]](**json.loads(argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
