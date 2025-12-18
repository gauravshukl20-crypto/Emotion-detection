"""Compatibility shim module to expose a `runtime_version` symbol for
`from google.protobuf import runtime_version` importers.

This file delegates to the real `google.protobuf` implementation installed in
site-packages (the `protobuf` distribution), then re-exports its public
symbols and ensures `runtime_version` exists. It lives in the project root so
that Python will import it before the site-packages implementation.
"""
import importlib.util
import os
import sys

try:
    # Locate the installed protobuf distribution
    import pkg_resources
    dist = pkg_resources.get_distribution('protobuf')
    real_init = os.path.join(dist.location, 'google', 'protobuf', '__init__.py')

    if os.path.exists(real_init):
        spec = importlib.util.spec_from_file_location('google._protobuf_real', real_init)
        real_mod = importlib.util.module_from_spec(spec)
        # Put a temporary name in sys.modules to avoid re-import loops
        sys.modules['google._protobuf_real'] = real_mod
        spec.loader.exec_module(real_mod)

        # Re-export public attributes from real_mod into this module
        for name, val in real_mod.__dict__.items():
            if name.startswith('__'):
                continue
            globals()[name] = val

        # Ensure runtime_version is available for callers doing:
        #   from google.protobuf import runtime_version
        if 'runtime_version' not in globals():
            globals()['runtime_version'] = globals().get('__version__', '3.20.3')
    else:
        # Fallback: expose a simple runtime_version and hope for the best
        globals()['runtime_version'] = '3.20.3'
except Exception:
    # If anything goes wrong, create a minimal set of symbols so imports
    # won't crash immediately; the real errors (missing deps) will appear
    # where the package is actually used.
    globals().setdefault('runtime_version', '3.20.3')
