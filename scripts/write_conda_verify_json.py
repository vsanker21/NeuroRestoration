#!/usr/bin/env python3
"""Write results/advanced/conda_wsl_verify.json after conda envs exist (run from WSL or Linux)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "advanced" / "conda_wsl_verify.json"


def _conda_run(env: str, code: str) -> dict:
    r = subprocess.run(
        ["conda", "run", "-n", env, "python", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode != 0:
        return {"error": r.stderr[-2000:] or r.stdout}
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"raw": r.stdout}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    full_code = """
import json, importlib
def v(m):
    try:
        x = importlib.import_module(m)
        return getattr(x, "__version__", "imported")
    except Exception as e:
        return "error:" + str(e)
print(json.dumps({"neurorestoration_full": {
    "petsc4py": v("petsc4py"),
    "samap": v("samap"),
    "pertpy": v("pertpy"),
    "pydeseq2": v("pydeseq2"),
    "cellrank": v("cellrank"),
}}, indent=2))
"""
    co_code = """
import json
import celloracle as co
print(json.dumps({"neurorestoration_celloracle": {"celloracle": co.__version__}}, indent=2))
"""
    data = {
        **_conda_run("neurorestoration_full", full_code),
        **_conda_run("neurorestoration_celloracle", co_code),
    }
    OUT.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
