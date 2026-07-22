"""Optional full SAMap (BLAST-based); falls back to SAMap-lite if package unavailable."""
from __future__ import annotations

import json
from pathlib import Path

from anndata import AnnData


def try_run_full_samap(
    mouse: AnnData,
    rat: AnnData,
    out_dir: Path,
) -> dict:
    """
    Full SAMap requires the `samap` package, BLAST maps, and typically Linux.

    If `import samap` fails, return instructions and use `samap_align.run_samap_lite` instead.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import samap as sm  # noqa: F401

        msg = (
            "SAMap is importable — run the official mapping workflow with sm.SAMap(...) "
            "using species-specific BLAST ortholog tables (see SAMap vignette). "
            "This stub does not auto-run BLAST for reproducibility and runtime reasons."
        )
        out = {"status": "samap_importable", "message": msg}
    except ImportError as e:
        out = {
            "status": "samap_not_installed",
            "error": str(e),
            "conda": "Use environment/conda_full_linux_osx.yml (conda-forge samap + petsc4py).",
        }
    (out_dir / "samap_full_status.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
