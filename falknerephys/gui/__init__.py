"""
Browser GUI for FalknerEphys: a FastAPI server (``server.py``) over the library, a static
HTML + JS page (``static/``), and background jobs (``jobs.py``, ``tasks.py``).

Start it with ``falknerephys -gui [recording_folder]`` or ``falknerephys.gui.serve()``.
See ``docs/features/web-gui.md``.
"""


def serve(path=None, host="127.0.0.1", port=8765, open_browser=True):
    """Start the GUI (blocking). See :func:`falknerephys.gui.server.serve`."""
    from falknerephys.gui.server import serve as _serve
    _serve(path, host=host, port=port, open_browser=open_browser)
