#!/usr/bin/env python3
"""Verify OSF lock before enrolling animals (run after OSF deposit)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurorestoration.prospective_validation import assert_preregistered_lock

LOCK = ROOT / "preregistration" / "LOCK_RECORD.json"


def main() -> None:
    try:
        out = assert_preregistered_lock(strict=True)
        print("OK: preregistration lock valid.")
        print(json.dumps(out, indent=2))
        if out.get("pending_admin_review"):
            print(
                "\nOSF submitted (pending admin review). Submission is recorded."
                "\nYou may begin enrollment; update status to public when OSF approves:"
                '\n  python scripts/set_osf_registration_url.py "YOUR_URL"'
            )
        else:
            print("\nOSF public. You may begin animal enrollment and behavior collection.")
    except RuntimeError as e:
        print("NOT READY:", e)
        print("\nSteps:")
        print("  1. python scripts/export_osf_preregistration_bundle.py")
        print("  2. Upload results/osf_preregistration_bundle/ to OSF")
        print("  3. Edit preregistration/LOCK_RECORD.json:")
        print('       "osf_registered": true')
        print('       "osf_url": "https://osf.io/<your_id>"')
        sys.exit(1)


if __name__ == "__main__":
    main()
