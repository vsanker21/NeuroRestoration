"""
ScanPy ≥1.11 removed `check_use_raw`; older pertpy still imports it from `scanpy._utils`.

Call `apply_scanpy_pertpy_compat()` before `import pertpy` anywhere in this project.
"""
from __future__ import annotations


def apply_scanpy_pertpy_compat() -> None:
    import scanpy._utils as u

    if hasattr(u, "check_use_raw"):
        return

    def check_use_raw(adata, use_raw=None):  # noqa: ANN001, ANN201
        if use_raw is None:
            return False
        return bool(use_raw)

    u.check_use_raw = check_use_raw  # type: ignore[attr-defined]
