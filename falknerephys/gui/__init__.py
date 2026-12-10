"""
Browser GUI for FalknerEphys: a FastAPI server (``server.py``) over the library, a static
HTML + JS page (``static/``), and background jobs (``jobs.py``, ``tasks.py``).

Start it with ``falknerephys -gui [recording_folder]`` or ``falknerephys.gui.serve()``.
See ``docs/features/web-gui.md``.

The GUI is optional. Its server needs the ``gui`` extra (``pip install falknerephys[gui]``);
without it the package is headless and everything else works. The split is one-way: this
package imports the library, and no library module imports this package (tested in
``tests/test_gui_split.py``).
"""

GUI_DEPENDENCIES = ("fastapi", "uvicorn")
INSTALL_HINT = 'pip install -e ".[gui]"  (from a clone)  or  pip install "falknerephys[gui]"'


def missing_dependencies():
    """Names of the GUI server's packages that aren't installed (empty when the GUI can run)."""
    from importlib.util import find_spec
    return [name for name in GUI_DEPENDENCIES if find_spec(name) is None]


def serve(path=None, host="127.0.0.1", port=8765, open_browser=True):
    """Start the GUI (blocking). See :func:`falknerephys.gui.server.serve`."""
    missing = missing_dependencies()
    if missing:
        raise ImportError(f"The browser GUI needs {', '.join(missing)}, which this install doesn't have "
                          f"(a headless install). Add the gui extra: {INSTALL_HINT}")
    from falknerephys.gui.server import serve as _serve
    _serve(path, host=host, port=port, open_browser=open_browser)
