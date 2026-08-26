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
    """Classify a GWAS allele pair relative to a reference-panel pair."""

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


def build_shared_panel_table(
    shared_ids: np.ndarray,
    idx_eas: np.ndarray,
    idx_eur: np.ndarray,
    eas_ref: np.ndarray,
    eas_alt: np.ndarray,
    eas_af: np.ndarray,
    eur_ref: np.ndarray,
    eur_alt: np.ndarray,
    eur_af: np.ndarray,
) -> pd.DataFrame:
    """Construct an ordered, allele-concordant shared-panel table.

    ``ld_idx`` records each variant's row and column in the existing shared
    LD matrices. Sites whose EAS and EUR panel REF/ALT alleles disagree are
    removed, while the original LD indices are preserved for later
    subsetting.
    """
    shared_ids = np.asarray(shared_ids)
    idx_eas = np.asarray(idx_eas)
    idx_eur = np.asarray(idx_eur)

    if shared_ids.ndim != 1 or idx_eas.ndim != 1 or idx_eur.ndim != 1:
        raise ValueError("shared_ids, idx_eas, and idx_eur must be one-dimensional")
    if not (len(shared_ids) == len(idx_eas) == len(idx_eur)):
        raise ValueError("shared_ids, idx_eas, and idx_eur must have equal lengths")
    if len(np.unique(shared_ids)) != len(shared_ids):
        raise ValueError("shared panel positions must be unique")
    if len(np.unique(idx_eas)) != len(idx_eas) or len(np.unique(idx_eur)) != len(idx_eur):
        raise ValueError("shared-panel source indices must be unique")

    eas_ref = np.asarray(eas_ref)
    eas_alt = np.asarray(eas_alt)
    eas_af = np.asarray(eas_af)
    eur_ref = np.asarray(eur_ref)
    eur_alt = np.asarray(eur_alt)
    eur_af = np.asarray(eur_af)

    if np.any(idx_eas < 0) or np.any(idx_eas >= len(eas_ref)):
        raise ValueError("idx_eas contains an out-of-bounds panel index")
    if np.any(idx_eur < 0) or np.any(idx_eur >= len(eur_ref)):
        raise ValueError("idx_eur contains an out-of-bounds panel index")
    if not (len(eas_ref) == len(eas_alt) == len(eas_af)):
        raise ValueError("EAS panel arrays must have equal lengths")
    if not (len(eur_ref) == len(eur_alt) == len(eur_af)):
        raise ValueError("EUR panel arrays must have equal lengths")

    panel = pd.DataFrame(
        {
            "ld_idx": np.arange(len(shared_ids), dtype=np.int64),
            "POS_b38": shared_ids.astype(np.int64),
            "idx_eas": idx_eas.astype(np.int64),
            "idx_eur": idx_eur.astype(np.int64),
            "panel_ref": np.char.upper(eas_ref[idx_eas].astype(str)),
            "panel_alt": np.char.upper(eas_alt[idx_eas].astype(str)),
            "panel_af_eas": eas_af[idx_eas].astype(float),
            "panel_af_eur": eur_af[idx_eur].astype(float),
            "eur_ref": np.char.upper(eur_ref[idx_eur].astype(str)),
            "eur_alt": np.char.upper(eur_alt[idx_eur].astype(str)),
        }
    )

    allele_concordant = panel["panel_ref"].eq(panel["eur_ref"]) & panel[
        "panel_alt"
    ].eq(panel["eur_alt"])
    return (
        panel.loc[allele_concordant]
        .drop(columns=["eur_ref", "eur_alt"])
        .reset_index(drop=True)
    )


def align_sumstats_to_panel(
    panel: pd.DataFrame,
    lifted_sumstats: pd.DataFrame,
) -> pd.DataFrame:
    """Align one ancestry's lifted GWAS effects to the panel ALT allele.

    Rows are matched by GRCh38 position. Only exact and swapped orientations
    are retained. Swapped effects are sign-flipped and their ALT frequencies
    are converted to the panel ALT frequency. At most one usable GWAS record
    may remain for each panel position.
    """
    panel_required = {
        "ld_idx",
        "POS_b38",
        "idx_eas",
        "idx_eur",
        "panel_ref",
        "panel_alt",
        "panel_af_eas",
        "panel_af_eur",
    }
    sumstat_required = {
        "row_id",
        "POS_b38",
        "REF",
        "ALT",
        "N",
        "POOLED_ALT_AF",
        "EFFECT_SIZE",
        "SE",
        "z",
    }
    missing_panel = panel_required.difference(panel.columns)
    missing_sumstats = sumstat_required.difference(lifted_sumstats.columns)
    if missing_panel:
        raise ValueError(f"Panel is missing required columns: {sorted(missing_panel)}")
    if missing_sumstats:
        raise ValueError(
            f"Summary statistics are missing required columns: {sorted(missing_sumstats)}"
        )
    if not panel["POS_b38"].is_unique:
        raise ValueError("Panel POS_b38 values must be unique")

    matches = panel.merge(
        lifted_sumstats,
        on="POS_b38",
        how="inner",
        validate="one_to_many",
    )
    matches["orientation"] = [
        classify_allele_orientation(gwas_ref, gwas_alt, panel_ref, panel_alt)
        for gwas_ref, gwas_alt, panel_ref, panel_alt in zip(
            matches["REF"],
            matches["ALT"],
            matches["panel_ref"],
            matches["panel_alt"],
        )
    ]

    aligned = matches.loc[matches["orientation"].isin(["exact", "swapped"])].copy()
    aligned["beta_aligned"] = aligned["EFFECT_SIZE"].astype(float)
    aligned["z_aligned"] = aligned["z"].astype(float)
    aligned["af_aligned"] = aligned["POOLED_ALT_AF"].astype(float)

    swapped = aligned["orientation"].eq("swapped")
    aligned.loc[swapped, "beta_aligned"] *= -1
    aligned.loc[swapped, "z_aligned"] *= -1
    aligned.loc[swapped, "af_aligned"] = 1 - aligned.loc[swapped, "af_aligned"]

    duplicated = aligned["POS_b38"].duplicated(keep=False)
    if duplicated.any():
        positions = sorted(aligned.loc[duplicated, "POS_b38"].unique())
        raise ValueError(
            "Multiple usable GWAS rows remain for panel positions: "
            f"{positions[:5]}"
        )
    if not np.isfinite(aligned["z_aligned"]).all():
        raise ValueError("Aligned z-scores must be finite")
    if not aligned["af_aligned"].between(0, 1, inclusive="both").all():
        raise ValueError("Aligned allele frequencies must lie between zero and one")
    if not aligned["N"].gt(0).all():
        raise ValueError("GWAS sample sizes must be positive")

    return aligned.sort_values("ld_idx").reset_index(drop=True)


def intersect_harmonized_ancestries(
    eas: pd.DataFrame,
    eur: pd.DataFrame,
) -> pd.DataFrame:
    """Create one ordered cross-ancestry harmonized input table.

    Only panel positions with a usable result in both ancestries are kept.
    Shared panel metadata remains unsuffixed and ancestry-specific GWAS
    values receive ``_eas`` and ``_eur`` suffixes.
    """
    shared_columns = [
        "ld_idx",
        "POS_b38",
        "idx_eas",
        "idx_eur",
        "panel_ref",
        "panel_alt",
        "panel_af_eas",
        "panel_af_eur",
    ]
    ancestry_columns = [
        "row_id",
        "orientation",
        "beta_aligned",
        "z_aligned",
        "af_aligned",
        "SE",
        "N",
    ]
    required = set(shared_columns + ancestry_columns)
    for name, frame in (("EAS", eas), ("EUR", eur)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} alignment is missing columns: {sorted(missing)}")
        if not frame["POS_b38"].is_unique:
            raise ValueError(f"{name} aligned positions must be unique")

    def ancestry_view(frame: pd.DataFrame, suffix: str) -> pd.DataFrame:
        rename = {
            "row_id": f"row_id_{suffix}",
            "orientation": f"orientation_{suffix}",
            "beta_aligned": f"beta_{suffix}",
            "z_aligned": f"z_{suffix}",
            "af_aligned": f"gwas_af_{suffix}",
            "SE": f"se_{suffix}",
            "N": f"n_{suffix}",
        }
        return frame[shared_columns + ancestry_columns].rename(columns=rename)

    result = ancestry_view(eas, "eas").merge(
        ancestry_view(eur, "eur"),
        on=shared_columns,
        how="inner",
        validate="one_to_one",
    )
    result = result.sort_values("ld_idx").reset_index(drop=True)

    if not result["ld_idx"].is_unique or not result["POS_b38"].is_unique:
        raise ValueError("Harmonized panel indices and positions must be unique")
    numeric = ["z_eas", "z_eur", "beta_eas", "beta_eur", "se_eas", "se_eur"]
    if not np.isfinite(result[numeric].to_numpy()).all():
        raise ValueError("Harmonized effects and standard errors must be finite")
    frequencies = result[["gwas_af_eas", "gwas_af_eur"]]
    if not frequencies.ge(0).all().all() or not frequencies.le(1).all().all():
        raise ValueError("Harmonized allele frequencies must lie between zero and one")

    return result


def subset_ld_matrix(
    ld_matrix: np.ndarray,
    ld_idx: np.ndarray,
    *,
    atol: float = 1e-5,
) -> np.ndarray:
    """Subset and validate a signed LD matrix in canonical variant order.

    ``ld_idx`` gives the desired row and column order in the original LD
    matrix. The returned matrix must be finite, symmetric, approximately
    unit-diagonal, and bounded by the valid correlation range within
    floating-point tolerance.
    """
    ld_matrix = np.asarray(ld_matrix)
    ld_idx = np.asarray(ld_idx)

    if ld_matrix.ndim != 2 or ld_matrix.shape[0] != ld_matrix.shape[1]:
        raise ValueError("LD matrix must be square")
    if ld_idx.ndim != 1:
        raise ValueError("ld_idx must be one-dimensional")
    if ld_idx.dtype.kind not in "iu":
        raise ValueError("ld_idx must contain integer indices")
    if len(np.unique(ld_idx)) != len(ld_idx):
        raise ValueError("ld_idx values must be unique")
    if np.any(ld_idx < 0) or np.any(ld_idx >= ld_matrix.shape[0]):
        raise ValueError("ld_idx contains an out-of-bounds matrix index")

    subset = ld_matrix[np.ix_(ld_idx, ld_idx)].copy()
    if not np.isfinite(subset).all():
        raise ValueError("LD matrix must contain only finite values")
    if not np.allclose(subset, subset.T, rtol=0, atol=atol):
        raise ValueError("LD matrix must be symmetric")
    if not np.allclose(np.diag(subset), 1, rtol=0, atol=atol):
        raise ValueError("LD matrix diagonal must be approximately one")
    if np.any(np.abs(subset) > 1 + atol):
        raise ValueError("LD correlations must lie between -1 and 1")

    return subset
