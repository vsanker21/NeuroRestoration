#!/usr/bin/env bash
set -euo pipefail
cd /mnt/e/NeuroRestoration

source ~/miniconda3/etc/profile.d/conda.sh

echo "=== SAMap import (neurorestoration_full) ==="
conda activate neurorestoration_full
python - <<'PY'
import json
from pathlib import Path

out_dir = Path("results/advanced/samap_full")
out_dir.mkdir(parents=True, exist_ok=True)
try:
    import samap as sm

    out = {
        "status": "samap_importable",
        "version": getattr(sm, "__version__", "unknown"),
        "message": "SAMap import OK; full BLAST workflow not auto-run (see SAMap vignette).",
    }
except ImportError as e:
    out = {"status": "samap_not_installed", "error": str(e)}
(out_dir / "samap_full_status.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
PY

echo "=== CellOracle import (neurorestoration_celloracle) ==="
conda activate neurorestoration_celloracle
python - <<'PY'
import json
from pathlib import Path

out_dir = Path("results/advanced/tf_perturbation")
out_dir.mkdir(parents=True, exist_ok=True)
status = {"celloracle_import_ok": False, "error": None}
try:
    import celloracle as co

    status["celloracle_import_ok"] = True
    status["version"] = getattr(co, "__version__", "unknown")
    status["env"] = "neurorestoration_celloracle"
except Exception as e:
    status["error"] = str(e)
(out_dir / "celloracle_import_status.json").write_text(json.dumps(status, indent=2))
print(json.dumps(status, indent=2))
PY

conda activate neurorestoration_full
python scripts/write_conda_verify_json.py 2>/dev/null || true
echo "=== WSL probes done ==="
