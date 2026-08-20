from pathlib import Path

import numpy as np
import pandas as pd


SUMSTAT_COLUMNS = [
    "rsID",
    "CHROM",
    "POS_b37",
    "REF",
    "ALT",
    "N",
    "N_studies",
    "POOLED_ALT_AF",
    "EFFECT_SIZE",
    "SE",
    "p_nlog10",
    "pvalue",
    "p_nlog10_GC",
    "pvalue_GC",
]

NUMERIC_COLUMNS = [
    "CHROM",
    "POS_b37",
    "N",
    "N_studies",
    "POOLED_ALT_AF",
    "EFFECT_SIZE",
    "SE",
    "p_nlog10",
    "pvalue",
    "p_nlog10_GC",
    "pvalue_GC",
]


def load_sumstats(path: str | Path) -> pd.DataFrame:
    """Load and validate one headerless FADS LDL summary-statistics file.

    Rows with non-DNA alleles, missing required numeric values, non-positive
    standard errors, or non-finite z-scores are removed. ``row_id`` is a
    stable, unique identifier used to reconnect rows after UCSC liftOver.
    """
    df = pd.read_csv(path, sep="\t", header=None, names=SUMSTAT_COLUMNS)

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["REF"] = df["REF"].astype("string").str.strip().str.upper()
    df["ALT"] = df["ALT"].astype("string").str.strip().str.upper()

    valid_rows = (
        df["REF"].str.fullmatch(r"[ACGT]+", na=False)
        & df["ALT"].str.fullmatch(r"[ACGT]+", na=False)
        & df["CHROM"].notna()
        & df["POS_b37"].notna()
        & df["EFFECT_SIZE"].notna()
        & df["SE"].gt(0)
    )
    df = df.loc[valid_rows].copy()
    df["z"] = df["EFFECT_SIZE"] / df["SE"]
    df = df.loc[np.isfinite(df["z"])].reset_index(drop=True)

    if not df["CHROM"].eq(11).all():
        unexpected = sorted(df.loc[df["CHROM"].ne(11), "CHROM"].unique())
        raise ValueError(f"Expected only chromosome 11, found: {unexpected}")

    df["CHROM"] = df["CHROM"].astype(np.int64)
    df["POS_b37"] = df["POS_b37"].astype(np.int64)
    df["row_id"] = np.arange(len(df), dtype=np.int64)

    return df


def write_liftover_bed(
    sumstats: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """Write a headerless BED4 file for GRCh37-to-GRCh38 liftOver.

    A 1-based GWAS position ``p`` is represented by the zero-based,
    half-open BED interval ``[p - 1, p)``. The BED name field stores
    ``row_id`` so lifted rows can be joined back without relying on rsIDs.
    """
    required = {"CHROM", "POS_b37", "row_id"}
    missing = required.difference(sumstats.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not sumstats["row_id"].is_unique:
        raise ValueError("row_id must be unique before liftover")
    if sumstats["POS_b37"].le(0).any():
        raise ValueError("POS_b37 must contain positive 1-based positions")

    bed = pd.DataFrame(
        {
            "chrom": "chr" + sumstats["CHROM"].astype(str),
            "chromStart": sumstats["POS_b37"] - 1,
            "chromEnd": sumstats["POS_b37"],
            "name": sumstats["row_id"],
        }
    )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    bed.to_csv(destination, sep="\t", header=False, index=False)


def load_lifted_positions(
    sumstats: pd.DataFrame,
    lifted_bed_path: str | Path,
) -> pd.DataFrame:
    """Attach lifted GRCh38 positions to the original summary statistics.

    Only successfully lifted rows are returned. The output retains
    ``POS_b37``, adds ``CHROM_b38`` and one-based ``POS_b38``, and is sorted
    by ``row_id``. Duplicate mappings and unknown row identifiers fail
    loudly because either condition would make downstream LD alignment
    ambiguous.
    """
    lifted = pd.read_csv(
        lifted_bed_path,
        sep="\t",
        header=None,
        names=["CHROM_b38", "chromStart_b38", "chromEnd_b38", "row_id"],
    )

    for column in ["chromStart_b38", "chromEnd_b38", "row_id"]:
        lifted[column] = pd.to_numeric(lifted[column], errors="raise").astype(np.int64)

    if not lifted["row_id"].is_unique:
        raise ValueError("liftOver returned duplicate row_id values")
    if not (lifted["chromEnd_b38"] - lifted["chromStart_b38"]).eq(1).all():
        raise ValueError("Expected every lifted variant to span exactly one base")
    if not lifted["CHROM_b38"].eq("chr11").all():
        unexpected = sorted(lifted.loc[lifted["CHROM_b38"].ne("chr11"), "CHROM_b38"].unique())
        raise ValueError(f"Expected all lifted variants on chr11, found: {unexpected}")

    unknown_ids = set(lifted["row_id"]).difference(sumstats["row_id"])
    if unknown_ids:
        raise ValueError(f"Lifted file contains unknown row_id values: {sorted(unknown_ids)[:5]}")

    lifted["POS_b38"] = lifted["chromStart_b38"] + 1
    lifted = lifted[["row_id", "CHROM_b38", "POS_b38"]]

    return (
        sumstats.merge(lifted, on="row_id", how="inner", validate="one_to_one")
        .sort_values("row_id")
        .reset_index(drop=True)
    )

def reverse_complement(allele: str) -> str:
    complement = {
        "A": "T",
        "T": "A",
        "C": "G",
        "G": "C",
    }

    if allele == "":
        raise ValueError("Cannot have empty input")
    if set(allele) - set(complement):
        raise ValueError("Cannot have unknown bases")

    rule = str.maketrans(complement)
    return allele.translate(rule)[::-1]


def is_palindromic_snv(ref: str, alt: str) -> bool:
    if len(ref) != 1 or len(alt) != 1:
        return False

    allele_pair = {ref, alt}
    return allele_pair == {"A", "T"} or allele_pair == {"C", "G"}


def classify_allele_orientation(
    gwas_ref: str,
    gwas_alt: str,
    panel_ref: str,
    panel_alt: str,
) -> str:
    """Classifying the strand as exact, swapped, strand_exact, 
    strand_swapped, palindromic, mismatch"""

    gwas_pair = {gwas_ref, gwas_alt}
    panel_pair = {panel_ref, panel_alt}
    if (
        is_palindromic_snv(gwas_ref, gwas_alt)
        and is_palindromic_snv(panel_ref, panel_alt)
        and gwas_pair == panel_pair
    ):
        return "palindromic"
    if gwas_ref == panel_ref and gwas_alt == panel_alt:
        return "exact"
    if gwas_ref == panel_alt and gwas_alt == panel_ref:
        return "swapped"

    gwas_ref_rc = reverse_complement(gwas_ref)
    gwas_alt_rc = reverse_complement(gwas_alt)
    if gwas_ref_rc == panel_ref and gwas_alt_rc == panel_alt:
        return "strand_exact"
    if gwas_ref_rc == panel_alt and gwas_alt_rc == panel_ref:
        return "strand_swapped"

    return "mismatch"
