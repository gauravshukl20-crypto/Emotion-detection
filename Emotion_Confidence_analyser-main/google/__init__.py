# Namespace package shim for `google` so workspace can extend site-packages.
# This file keeps the package as a namespace package and allows us to
# provide a small compatibility shim for `google.protobuf` when needed.

from pkgutil import extend_path
__path__ = extend_path(__path__, __name__)
