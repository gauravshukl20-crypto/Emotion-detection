"""Package init for src.

Compatibility shim: ensure `google.protobuf.runtime_version` exists for packages
that attempt `from google.protobuf import runtime_version`. Some libraries
expect this symbol; older protobuf builds may not expose it via module-level
exports even when `protobuf` package version is compatible. Setting this
attribute early (when `src` is imported) prevents import-time failures.

This is a low-risk shim and only runs when the `src` package is loaded.
"""
try:
	import google.protobuf as _gp
	# If `runtime_version` is missing, set it to the installed protobuf version
	if not hasattr(_gp, "runtime_version"):
		try:
			_gp.runtime_version = getattr(_gp, "__version__", None) or "3.20.3"
		except Exception:
			# Best-effort fallback
			_gp.runtime_version = "3.20.3"
except Exception:
	# If google.protobuf cannot be imported at all, skip the shim silently.
	# The real import error will surface later where the module is needed.
	pass
