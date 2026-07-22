"""Parse GEO SOFT family files for sample-level metadata."""
from __future__ import annotations

import gzip
import re
from pathlib import Path


def parse_soft_sample_titles(soft_gz: Path) -> dict[str, dict[str, str]]:
    """Map GSM accession -> parsed fields from !Sample_title and characteristics."""
    gsm_data: dict[str, dict[str, str]] = {}
    current_gsm: str | None = None
    with gzip.open(soft_gz, "rt", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("!Sample_geo_accession"):
                current_gsm = line.split("=", 1)[1].strip().strip('"')
                gsm_data.setdefault(current_gsm, {})
            elif current_gsm and line.startswith("!Sample_title"):
                gsm_data[current_gsm]["title"] = line.split("=", 1)[1].strip().strip('"')
            elif current_gsm and line.startswith("!Sample_characteristics_ch1"):
                val = line.split("=", 1)[1].strip().strip('"')
                if ":" in val:
                    k, v = val.split(":", 1)
                    gsm_data[current_gsm][k.strip().lower()] = v.strip()
    return gsm_data


def enrich_from_soft_title(meta: dict[str, str]) -> dict[str, str]:
    title = meta.get("title", "")
    out: dict[str, str] = {}
    tl = title.lower()
    if "young" in tl or "8-10 week" in meta.get("age", "").lower():
        out["age_group"] = "young"
    elif "aged" in tl or "aged" in meta.get("age", "").lower():
        out["age_group"] = "aged"
    if "sham" in tl or meta.get("treatment", "").lower() == "sham":
        out["condition"] = "sham"
    elif "stroke" in tl or meta.get("treatment", "").lower() == "stroke":
        out["condition"] = "stroke"
    m = re.search(r"day\s*(\d+)", tl) or re.search(r"day\s*(\d+)", meta.get("time point", "").lower())
    if m:
        out["time_days"] = int(m.group(1))
    if "brain" in tl:
        out["tissue"] = "brain"
    elif "blood" in tl:
        out["tissue"] = "blood"
    return out
