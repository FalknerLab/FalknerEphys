"""The clean split between the browser GUI and the Python library (docs/features/web-gui.md).

Layers, each talking only to the next:  static/ (HTML+JS)  --HTTP JSON-->  gui/ (server, jobs)
--public Python calls-->  library.  These tests hold the boundaries, by reading source (no heavy
imports), and check that a headless install (no fastapi/uvicorn) still imports and runs the CLI.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "falknerephys"
GUI = PKG / "gui"
SERVER_ONLY = {"fastapi", "uvicorn", "starlette", "pydantic"}


def _imports(path):
    """(module, names) for every import in a file, top level or inside functions."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name, []
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module, [a.name for a in node.names]


def _library_files():
    for p in PKG.rglob("*.py"):
        if GUI in p.parents or "vendor" in p.parts:
            continue
        yield p


def test_library_never_imports_the_gui_or_its_server_stack():
    bad = []
    for p in _library_files():
        for mod, names in _imports(p):
            top = mod.split(".")[0]
            gui_mod = mod.startswith("falknerephys.gui") or (mod == "falknerephys" and "gui" in names)
            if top in SERVER_ONLY or gui_mod:
                bad.append(f"{p.relative_to(PKG)}: {mod}")
    # cli.py is the one exception: it starts the GUI, lazily, inside main().
    bad = [b for b in bad if not b.startswith("cli.py: falknerephys.gui")]
    assert not bad, "library modules must not import the GUI:\n" + "\n".join(bad)


def test_cli_imports_the_gui_only_inside_a_function():
    tree = ast.parse((PKG / "cli.py").read_text(encoding="utf-8"))
    for node in tree.body:  # module level only
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            assert not any(m.startswith("falknerephys.gui") for m in mods)


def test_gui_uses_only_public_library_names():
    bad = []
    for p in GUI.glob("*.py"):
        for mod, names in _imports(p):
            if mod.startswith("falknerephys") and not mod.startswith("falknerephys.gui"):
                if any(part.startswith("_") for part in mod.split(".")):
                    bad.append(f"{p.name}: {mod}")
                bad += [f"{p.name}: {mod}.{n}" for n in names if n.startswith("_")]
        # attribute access on library modules, e.g. kilosort4._private
        src = p.read_text(encoding="utf-8")
        bad += [f"{p.name}: {m}" for m in re.findall(r"\b(?:kilosort4|rawview|spikeglx|recording|probe|sync)\._\w+", src)]
    assert not bad, "the GUI may call only public library functions:\n" + "\n".join(bad)


def test_front_end_has_no_python_and_talks_only_to_the_api():
    static = GUI / "static"
    assert not list(static.rglob("*.py"))
    js = "\n".join(p.read_text(encoding="utf-8") for p in static.rglob("*.js"))
    # Every request goes to our own /api; nothing is loaded from elsewhere (works offline).
    assert not re.search(r"https?://", js), "front end must not call outside hosts"
    assert js.count("fetch(") == 1, "all requests go through the one api() helper"
    calls = re.findall(r"\bapi\(\s*([`'\"])(.*?)\1", js)
    assert calls
    for call in calls:
        assert call[1].startswith("/api/"), call[1]


def _headless(code):
    """Run code in a fresh interpreter where fastapi and uvicorn can't be imported."""
    block = "import sys\nfor m in %r: sys.modules[m] = None\n" % sorted(SERVER_ONLY)
    return subprocess.run([sys.executable, "-c", block + code], capture_output=True, text=True)


def test_headless_install_imports_the_core_and_explains_gui():
    r = _headless(
        "import falknerephys.timeseries, falknerephys.io.spikes, falknerephys.io.spikeglx, "
        "falknerephys.io.sync, falknerephys.io.probe, falknerephys.rawview, falknerephys.cli\n"
        "import falknerephys.gui as g\n"
        "assert set(g.missing_dependencies()) == {'fastapi', 'uvicorn'}, g.missing_dependencies()\n"
        "sys.argv = ['falknerephys', '-gui']\n"
        "from falknerephys.cli import main\n"
        "try:\n    main()\nexcept SystemExit as e:\n    print('EXIT', e)\n")
    assert r.returncode == 0, r.stderr
    assert "EXIT The browser GUI isn't installed" in r.stdout and "[gui]" in r.stdout
