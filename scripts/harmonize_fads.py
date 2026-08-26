from pathlib import Path

import numpy as np

from src.align_sumstats import (
    align_sumstats_to_panel,
    build_shared_panel_table,
    intersect_harmonized_ancestries,
    load_lifted_positions,
    load_sumstats,
    subset_ld_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
GWAS_DIR = ROOT / "data" / "gwas"
PROCESSED_DIR = ROOT / "data" / "processed"


def main() -> None:
    """Build and save the canonical EAS/EUR FADS harmonized inputs."""
    shared = np.load(PROCESSED_DIR / "fads_shared_alignment.npz")

    panel = build_shared_panel_table(
        shared_ids=shared["ids"],
        idx_eas=shared["idx_eas"],
        idx_eur=shared["idx_eur"],
        eas_ref=np.load(PROCESSED_DIR / "fads_EAS_ref.npy"),
        eas_alt=np.load(PROCESSED_DIR / "fads_EAS_alt.npy"),
        eas_af=np.load(PROCESSED_DIR / "fads_EAS_alt_freq.npy"),
        eur_ref=np.load(PROCESSED_DIR / "fads_EUR_ref.npy"),
        eur_alt=np.load(PROCESSED_DIR / "fads_EUR_alt.npy"),
        eur_af=np.load(PROCESSED_DIR / "fads_EUR_alt_freq.npy"),
    )

    eas_sumstats = load_sumstats(GWAS_DIR / "fads_LDL_EAS_b37.tsv")
    eas_lifted = load_lifted_positions(
        eas_sumstats,
        GWAS_DIR / "fads_LDL_EAS_b38.bed",
    )
    eas = align_sumstats_to_panel(panel, eas_lifted)

    eur_sumstats = load_sumstats(GWAS_DIR / "fads_LDL_EUR_b37.tsv")
    eur_lifted = load_lifted_positions(
        eur_sumstats,
        GWAS_DIR / "fads_LDL_EUR_b38.bed",
    )
    eur = align_sumstats_to_panel(panel, eur_lifted)

    harmonized = intersect_harmonized_ancestries(eas, eur)

    if len(shared["ids"]) != 552:
        raise ValueError(f"Expected 552 shared panel variants, found {len(shared['ids'])}")
    if len(panel) != 550:
        raise ValueError(f"Expected 550 allele-concordant variants, found {len(panel)}")
    if len(harmonized) != 440:
        raise ValueError(f"Expected 440 harmonized variants, found {len(harmonized)}")

    original_ld = np.load(PROCESSED_DIR / "fads_EAS_EUR_LD.npz")
    ld_idx = harmonized["ld_idx"].to_numpy(dtype=np.int64)
    ld_eas = subset_ld_matrix(original_ld["EAS_LD"], ld_idx)
    ld_eur = subset_ld_matrix(original_ld["EUR_LD"], ld_idx)

    expected_shape = (len(harmonized), len(harmonized))
    if ld_eas.shape != expected_shape or ld_eur.shape != expected_shape:
        raise ValueError(
            f"Expected ancestry LD matrices with shape {expected_shape}, "
            f"found {ld_eas.shape} and {ld_eur.shape}"
        )

    output_path = PROCESSED_DIR / "fads_harmonized_inputs.npz"
    np.savez(
        output_path,
        positions=harmonized["POS_b38"].to_numpy(dtype=np.int64),
        ld_idx=ld_idx,
        idx_eas=harmonized["idx_eas"].to_numpy(dtype=np.int64),
        idx_eur=harmonized["idx_eur"].to_numpy(dtype=np.int64),
        panel_ref=harmonized["panel_ref"].to_numpy(dtype=str),
        panel_alt=harmonized["panel_alt"].to_numpy(dtype=str),
        panel_af_eas=harmonized["panel_af_eas"].to_numpy(dtype=float),
        panel_af_eur=harmonized["panel_af_eur"].to_numpy(dtype=float),
        z_eas=harmonized["z_eas"].to_numpy(dtype=float),
        z_eur=harmonized["z_eur"].to_numpy(dtype=float),
        beta_eas=harmonized["beta_eas"].to_numpy(dtype=float),
        beta_eur=harmonized["beta_eur"].to_numpy(dtype=float),
        se_eas=harmonized["se_eas"].to_numpy(dtype=float),
        se_eur=harmonized["se_eur"].to_numpy(dtype=float),
        n_eas=harmonized["n_eas"].to_numpy(dtype=float),
        n_eur=harmonized["n_eur"].to_numpy(dtype=float),
        gwas_af_eas=harmonized["gwas_af_eas"].to_numpy(dtype=float),
        gwas_af_eur=harmonized["gwas_af_eur"].to_numpy(dtype=float),
        orientation_eas=harmonized["orientation_eas"].to_numpy(dtype=str),
        orientation_eur=harmonized["orientation_eur"].to_numpy(dtype=str),
        row_id_eas=harmonized["row_id_eas"].to_numpy(dtype=np.int64),
        row_id_eur=harmonized["row_id_eur"].to_numpy(dtype=np.int64),
        ld_eas=ld_eas,
        ld_eur=ld_eur,
    )

    print(f"Shared panel variants:            {len(shared['ids'])}")
    print(f"Allele-concordant variants:       {len(panel)}")
    print(f"Usable EAS variants:              {len(eas)}")
    print(f"Usable EUR variants:              {len(eur)}")
    print(f"Final EAS/EUR intersection:       {len(harmonized)}")
    print(f"EAS orientations:                 {eas['orientation'].value_counts().to_dict()}")
    print(f"EUR orientations:                 {eur['orientation'].value_counts().to_dict()}")
    print(f"Aligned LD shapes:                {ld_eas.shape} / {ld_eur.shape}")
    print(f"Saved:                            {output_path}")


if __name__ == "__main__":
    main()
