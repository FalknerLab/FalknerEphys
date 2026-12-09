from . import bayes_functions
from . import extract_raw_data
from . import metric_functions
from . import overlord
from . import param_functions
from . import save_utils
from . import utils
from . import assign_unique_id
from . import default_params

# lab patch 006: the Tkinter GUI is imported only when accessed
def __getattr__(name):
    if name == "GUI":
        from importlib import import_module
        return import_module(f"{__name__}.GUI")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
