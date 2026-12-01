"""Let an opt-in MiniMax diagnostic compose with the normal Python startup hook."""

import importlib.machinery
import importlib.util
from pathlib import Path
import sys


def run_base_sitecustomize(probe_file):
    """Execute the same sitecustomize Python would find without this probe."""
    probe = Path(probe_file).resolve()
    # Remove the probe from the real search path while the base hook runs.
    # A base hook can search for its own next delegate, which otherwise could
    # rediscover this probe and recurse. The directory contains only startup code.
    sys.path[:] = [entry for entry in sys.path
                   if not isinstance(entry, str) or Path(entry or ".").resolve() != probe.parent]
    name = "sitecustomize"
    spec = importlib.machinery.PathFinder.find_spec(name, sys.path)
    if spec is None:
        return None
    if spec.loader is None or spec.origin is None or Path(spec.origin).resolve() == probe:
        raise ImportError("invalid base sitecustomize delegate")
    wrapper = sys.modules.get(name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if wrapper is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = wrapper
        raise
    return spec.origin
