#!/usr/bin/env bash
# Create conda envs on Linux or WSL2 from repo root (two envs: see environment/README.md).
# Usage:  cd /mnt/e/NeuroRestoration && bash scripts/setup_wsl_conda_full.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif [[ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
  echo "conda.sh not found under miniconda3, miniforge3, or anaconda3" >&2
  exit 1
fi

FULL="neurorestoration_full"
CO="neurorestoration_celloracle"

create_or_update() {
  local name="$1"
  local yml="$2"
  if conda env list | awk '{print $1}' | grep -qx "$name"; then
    echo "Updating env: $name"
    conda env update -n "$name" -f "$yml" --prune
  else
    echo "Creating env: $name"
    conda env create -n "$name" -f "$yml"
  fi
}

create_or_update "$FULL" "$ROOT/environment/conda_full_linux_osx.yml"
create_or_update "$CO" "$ROOT/environment/conda_celloracle_linux.yml"

echo "=== neurorestoration_full (numpy 2 + SAMap + Milo + petsc4py) ==="
conda activate "$FULL"
python <<'PY'
import sys

def ok(name, fn):
    try:
        fn()
        print("OK", name)
        return True
    except Exception as e:
        print("FAIL", name, ":", e)
        return False

errs = []
if not ok("petsc4py", lambda: __import__("petsc4py")):
    errs.append("petsc4py")
if not ok("samap (sc-samap)", lambda: __import__("samap")):
    errs.append("samap")
if not ok("pertpy", lambda: __import__("pertpy")):
    errs.append("pertpy")
if not ok("pydeseq2", lambda: __import__("pydeseq2")):
    errs.append("pydeseq2")
if not ok("cellrank", lambda: __import__("cellrank")):
    errs.append("cellrank")
if errs:
    sys.exit("neurorestoration_full failed: " + ", ".join(errs))
PY

echo "=== neurorestoration_celloracle ==="
conda activate "$CO"
python <<'PY'
import sys
try:
    import celloracle as co
    print("OK celloracle", getattr(co, "__version__", ""))
except Exception as e:
    print("FAIL celloracle:", e)
    sys.exit(1)
try:
    co.check_python_requirements()
    print("OK celloracle.check_python_requirements()")
except Exception as e:
    print("WARN check_python_requirements:", e)
PY

VERIFY="$ROOT/results/advanced/conda_wsl_verify.json"
mkdir -p "$(dirname "$VERIFY")"
python3 "$ROOT/scripts/write_conda_verify_json.py"

echo "Wrote $VERIFY"
echo "Done."
echo "  conda activate $FULL    # SAMap, Milo (pertpy), petsc4py, CellRank, …"
echo "  conda activate $CO      # CellOracle (numpy 1.26 stack; separate from full env)"
