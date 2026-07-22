"""Full SAMap workflow: BLAST homology tables + SAMAP.run() for mouse–rat glial/EC."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from .samap_align import _load_mouse_glial, _ortholog_expression
from ..rat_module import load_rat_samples
from ..qc import preprocess_sample
from ..annotate import annotate_sample
from ..orthologs import harmonize_symbols


def _genes_for_samap(adata: AnnData, n_top: int = 2500) -> list[str]:
    ad = adata.copy()
    if "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    n_top = min(n_top, max(ad.n_vars - 1, 100))
    try:
        sc.pp.highly_variable_genes(ad, n_top_genes=n_top, flavor="cell_ranger")
        hv = ad.var_names[ad.var["highly_variable"]].astype(str).tolist()
    except ValueError:
        X = ad.X.toarray() if hasattr(ad.X, "toarray") else np.asarray(ad.X)
        X = np.nan_to_num(X, nan=0.0)
        var = np.var(X, axis=0)
        top_idx = np.argsort(var)[-n_top:]
        hv = ad.var_names[top_idx].astype(str).tolist()
    return [g.upper() for g in hv if g]


def _write_blast_table(pairs: list[tuple[str, str]], path: Path) -> None:
    """SAMap expects BLAST outfmt6-like TSV (cols 10=evalue, 11=bitscore)."""
    rows = []
    index = []
    for q, s in pairs:
        index.append(str(q))
        rows.append([str(s), 100.0, 100, 0, 0, 1, 100, 1, 100, 1e-50, 200.0])
    df = pd.DataFrame(rows, index=index)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", header=False)


def _symbol_homology_pairs(mouse_genes: list[str], rat_genes: list[str]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    m_set = {g.upper() for g in mouse_genes}
    r_set = {g.upper() for g in rat_genes}
    shared = sorted(m_set & r_set)
    m_to_r = [(g, g) for g in shared]
    r_to_m = [(g, g) for g in shared]
    return m_to_r, r_to_m


def _blast_bin_dir() -> str | None:
    """Prefer isolated bioconda env (neurorestoration_samap_blast) over neurorestoration_full."""
    for name in ("neurorestoration_samap_blast", "neurorestoration_full"):
        base = Path.home() / "miniconda3" / "envs" / name / "bin"
        if (base / "blastp").exists():
            return str(base)
    found = shutil.which("blastp")
    return str(Path(found).parent) if found else None


def _blast_env() -> dict[str, str]:
    env = os.environ.copy()
    bdir = _blast_bin_dir()
    if bdir:
        env["PATH"] = bdir + os.pathsep + env.get("PATH", "")
    return env


def _run_blastp_pairs(
    query_fasta: Path,
    subject_fasta: Path,
    out_txt: Path,
    eval_thr: float = 1e-6,
) -> int:
    """BLASTP best hit per query; SAMap table index=query symbol, col0=subject symbol."""
    env = _blast_env()
    db = out_txt.with_suffix(".db")
    subprocess.run(
        ["makeblastdb", "-in", str(subject_fasta), "-dbtype", "prot", "-out", str(db)],
        check=True,
        capture_output=True,
        env=env,
    )
    raw = out_txt.with_suffix(".raw")
    subprocess.run(
        [
            "blastp",
            "-query",
            str(query_fasta),
            "-db",
            str(db),
            "-out",
            str(raw),
            "-outfmt",
            "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore",
            "-evalue",
            str(eval_thr),
            "-max_target_seqs",
            "1",
        ],
        check=True,
        capture_output=True,
        env=env,
    )
    if not raw.exists() or raw.stat().st_size == 0:
        return 0
    df = pd.read_csv(raw, sep="\t", header=None)
    if df.shape[1] < 12:
        return 0
    # SAMap: row index = query symbol; 11 columns with col0 = subject symbol
    subject = df[1].astype(str)
    stats = df.iloc[:, 2:12].to_numpy(dtype=float)
    out = pd.DataFrame(stats, columns=list(range(1, 11)))
    out.insert(0, "subject", subject.values)
    out = out.rename(columns={"subject": 0})
    out.index = df[0].astype(str).values
    out.index.name = None
    out.to_csv(out_txt, sep="\t", header=False)
    return len(out)


def _fetch_uniprot_proteome_fasta(taxid: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return True
    import urllib.request

    url = f"https://rest.uniprot.org/uniprotkb/stream?format=fasta&query=organism_id:{taxid}+AND+reviewed:true"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(url, dest)  # noqa: S310
        return dest.exists()
    except Exception:
        return False


def _fasta_subset_for_genes(proteome_fasta: Path, genes: set[str], out_fasta: Path) -> int:
    """Extract UniProt entries whose gene name matches symbols in `genes`."""
    from Bio import SeqIO

    n = 0
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    with open(out_fasta, "w", encoding="utf-8") as fout:
        for rec in SeqIO.parse(proteome_fasta, "fasta"):
            gn = None
            for part in rec.description.split():
                if part.startswith("GN="):
                    gn = part.replace("GN=", "").split()[0].upper()
                    break
            if gn and gn in genes:
                rec.id = gn
                rec.description = ""
                SeqIO.write(rec, fout, "fasta")
                n += 1
    return n


def build_blast_maps(
    root: Path,
    out_dir: Path,
    ids: tuple[str, str] = ("mouse", "rat"),
    use_real_blast: bool = True,
) -> dict:
    """
    Build SAMap homology tables under out_dir/maps/{mouse}{rat}/.

    Uses symbol-identity pairs for shared genes; optional BLASTP on UniProt proteomes.
    """
    prep = out_dir / "prep"
    prep.mkdir(parents=True, exist_ok=True)
    mouse = _load_mouse_glial(root)
    if "counts" in mouse.layers:
        mouse.X = mouse.layers["counts"].copy()
    sc.pp.filter_genes(mouse, min_cells=10)
    sc.pp.subsample(mouse, n_obs=min(2500, mouse.n_obs), random_state=1)
    rat_list = load_rat_samples(root)
    rat = sc.concat(
        [preprocess_sample(annotate_sample(r)) for r in rat_list],
        label="r",
        index_unique="-",
    )
    rat = harmonize_symbols(rat)
    rat = rat[rat.obs["cell_type_major"].isin(["astrocyte", "opc", "oligodendrocyte", "microglia", "endothelial"])].copy()
    sc.pp.subsample(rat, n_obs=min(2500, rat.n_obs), random_state=2)

    m_genes = _genes_for_samap(mouse)
    r_genes = _genes_for_samap(rat)
    m_to_r, r_to_m = _symbol_homology_pairs(m_genes, r_genes)

    id1, id2 = ids
    map_dir = out_dir / "maps" / f"{id1}{id2}"
    map_dir.mkdir(parents=True, exist_ok=True)
    f_a = map_dir / f"{id1}_to_{id2}.txt"
    f_b = map_dir / f"{id2}_to_{id1}.txt"

    blast_ran = False
    blast_note = ""
    if use_real_blast:
        env = _blast_env()
        try:
            subprocess.run(["blastp", "-version"], capture_output=True, check=True, env=env)
            prot_dir = out_dir / "proteomes"
            mm_fa = prot_dir / "uniprot_mouse.fasta"
            rn_fa = prot_dir / "uniprot_rat.fasta"
            if _fetch_uniprot_proteome_fasta("10090", mm_fa) and _fetch_uniprot_proteome_fasta("10116", rn_fa):
                m_set = {g.upper() for g in m_genes}
                r_set = {g.upper() for g in r_genes}
                q_m = prot_dir / "mouse_query.fasta"
                s_r = prot_dir / "rat_subject.fasta"
                q_r = prot_dir / "rat_query.fasta"
                s_m = prot_dir / "mouse_subject.fasta"
                n_qm = _fasta_subset_for_genes(mm_fa, m_set, q_m)
                n_sr = _fasta_subset_for_genes(rn_fa, r_set, s_r)
                n_qr = _fasta_subset_for_genes(rn_fa, r_set, q_r)
                n_sm = _fasta_subset_for_genes(mm_fa, m_set, s_m)
                if min(n_qm, n_sr, n_qr, n_sm) > 50:
                    n_ab = _run_blastp_pairs(q_m, s_r, f_a)
                    n_ba = _run_blastp_pairs(q_r, s_m, f_b)
                    blast_ran = n_ab > 0 and n_ba > 0
                    blast_note = f"blastp_rows mouse_to_rat={n_ab} rat_to_mouse={n_ba}"
                else:
                    blast_note = f"too_few_proteome_entries qm={n_qm} sr={n_sr} qr={n_qr} sm={n_sm}"
            else:
                blast_note = "uniprot_fetch_failed"
        except (FileNotFoundError, subprocess.CalledProcessError, ImportError) as exc:
            blast_ran = False
            blast_note = str(exc)

    if not blast_ran:
        _write_blast_table(m_to_r, f_a)
        _write_blast_table(r_to_m, f_b)

    m = _ortholog_expression(mouse, "mouse")
    r = _ortholog_expression(rat, "rat")
    shared = sorted(set(m.var_names) & set(r.var_names))
    if len(shared) < 300:
        raise ValueError(f"Too few shared orthologs for SAMap ({len(shared)})")
    m = m[:, shared].copy()
    r = r[:, shared].copy()
    m_h5 = prep / "mouse_samap.h5ad"
    r_h5 = prep / "rat_samap.h5ad"
    m.write_h5ad(m_h5)
    r.write_h5ad(r_h5)

    return {
        "n_mouse_genes": len(m_genes),
        "n_rat_genes": len(r_genes),
        "n_symbol_pairs": len(m_to_r),
        "blastp_used": blast_ran,
        "blast_note": blast_note,
        "maps_dir": str(map_dir),
        "mouse_h5ad": str(m_h5),
        "rat_h5ad": str(r_h5),
    }


def run_samap_full(
    root: Path,
    out_dir: Path,
    max_cells_each: int = 2000,
    use_real_blast: bool = True,
) -> dict:
    """Build BLAST maps and run SAMAP."""
    out_dir.mkdir(parents=True, exist_ok=True)
    prep_info = build_blast_maps(root, out_dir, use_real_blast=use_real_blast)
    from samap import SAMAP
    from samap.sam.core import SAM

    f_maps = str(out_dir / "maps") + "/"

    def _prep_sam(path: str) -> SAM:
        s = SAM()
        s.load_data(path)
        s.preprocess_data(
            sum_norm="cell_median",
            norm="log",
            thresh_low=0,
            thresh_high=99,
            min_expression=0,
        )
        s.run(
            preprocessing="StandardScaler",
            npcs=30,
            weight_PCs=False,
            k=20,
            n_genes=min(2000, s.adata.n_vars - 1),
            weight_mode="rms",
        )
        s.leiden_clustering(res=1.0)
        return s

    sm = SAMAP(
        sams={
            "mouse": _prep_sam(prep_info["mouse_h5ad"]),
            "rat": _prep_sam(prep_info["rat_h5ad"]),
        },
        f_maps=f_maps,
        save_processed=True,
    )
    sm.run(n_iterations=2, cross_species_k=15)
    if hasattr(sm, "run_umap"):
        sm.run_umap()

    combined = sm.samap.adata if hasattr(sm, "samap") else sm.sams["mouse"].adata
    combined.write_h5ad(out_dir / "samap_full_combined.h5ad")
    plot_cols = [c for c in ["species", "cell_type_major", "NPI", "condition"] if c in combined.obs.columns]
    sc.pl.umap(combined, color=plot_cols, wspace=0.35, show=False)
    import matplotlib.pyplot as plt

    plt.savefig(out_dir / "samap_full_umap.png", dpi=150, bbox_inches="tight")
    plt.close()

    report = {**prep_info, "status": "samap_full_complete", "n_combined_cells": int(combined.n_obs)}
    (out_dir / "samap_full_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
