"""Every test runs under a memory limit (arhtmodelviewer/memguard.py): it ends itself before it can fill this computer's memory."""
import importlib.util
import pathlib
import sys

# (by its file: importing the package would choose a backend, which some tests do themselves)
_name = "arhtmodelviewer_memguard"
if _name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_name, pathlib.Path(__file__).resolve().parents[1] / "arhtmodelviewer" / "memguard.py")
    sys.modules[_name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_name])
    sys.modules[_name].start()
