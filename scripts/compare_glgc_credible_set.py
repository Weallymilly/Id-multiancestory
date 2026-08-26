import argparse
from io import BytesIO
from pathlib import Path
import tarfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.align_sumstats import load_lifted_positions, load_sumstats
from src.fine_mapping import credible_set_overlap


ROOT = Path(__file__).resolve().parents[1]
GLGC_ARCHIVE_URL = (
    "https://csg.sph.umich.edu/willer/public/glgc-lipids2021/results/"
    "credible_sets/LDL_95prct_cred_set.tar.gz"
)
GLGC_FADS_MEMBER = "LDL/locus_11_61588305_A_G_95_cred_set.txt"
RESULTS_DIR = ROOT / "results" / "susie_pilots"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare local SuSiE pilots with the published GLGC FADS set."
    )
    parser.add_argument(
        "--archive-path",
        type=Path,
        help="Optional local GLGC LDL credible-set archive; otherwise download it.",
    )
    parser.add_argument(
        "--effects",
        type=int,
        choices=[1, 10],
        default=10,
        help="Local SuSiE model size to compare (L=1 matches the GLGC assumption).",
    )
    return parser.parse_args()


def load_published_fads_set(archive_path: Path | None) -> pd.DataFrame:
    """Load the official five-variant LDL-C FADS credible set."""
    if archive_path is None:
        with urlopen(GLGC_ARCHIVE_URL) as response:
            archive_bytes = response.read()
    else:
        archive_bytes = archive_path.read_bytes()

    with tarfile.open(fileobj=BytesIO(archive_bytes), mode="r:gz") as archive:
        member = archive.extractfile(GLGC_FADS_MEMBER)
        if member is None:
            raise ValueError(f"Archive is missing {GLGC_FADS_MEMBER}")
        published = pd.read_csv(member, sep="\t")

    required = {
        "Chromosome",
        "Position",
        "NEA",
        "EA",
        "EAF",
        "Nsample",
        "lnBF",
        "pvalue",
    }
    missing = required.difference(published.columns)
    if missing:
        raise ValueError(f"Published credible set is missing: {sorted(missing)}")
    if not published["Chromosome"].eq(11).all():
        raise ValueError("Expected only chromosome 11 in the FADS credible set")
    if not published["Position"].is_unique:
        raise ValueError("Published credible-set positions must be unique")
    return published


def build37_to_build38_map() -> dict[int, int]:
    """Build a verified coordinate map from the local lifted GWAS records."""
    mappings = []
    for population in ("EAS", "EUR"):
        sumstats = load_sumstats(
            ROOT / "data" / "gwas" / f"fads_LDL_{population}_b37.tsv"
        )
        lifted = load_lifted_positions(
            sumstats,
            ROOT / "data" / "gwas" / f"fads_LDL_{population}_b38.bed",
        )
        mappings.append(lifted[["POS_b37", "POS_b38"]])

    combined = pd.concat(mappings, ignore_index=True).drop_duplicates()
    ambiguous = combined.groupby("POS_b37")["POS_b38"].nunique().gt(1)
    if ambiguous.any():
        positions = ambiguous.index[ambiguous].tolist()
        raise ValueError(f"Ambiguous lifted positions: {positions[:5]}")
    return combined.drop_duplicates("POS_b37").set_index("POS_b37")["POS_b38"].to_dict()


def credible_set_numbers(fit: np.lib.npyio.NpzFile, position: int) -> str:
    """Return comma-separated one-based local credible-set numbers."""
    match = np.flatnonzero(fit["positions"] == position)
    if len(match) == 0:
        return ""
    sets = np.flatnonzero(fit["credible_set_membership"][:, match[0]]) + 1
    return ",".join(map(str, sets))


def main() -> None:
    """Create a variant-level external robustness comparison."""
    args = parse_args()
    published = load_published_fads_set(args.archive_path)
    position_map = build37_to_build38_map()
    published["POS_b38"] = published["Position"].map(position_map)
    if published["POS_b38"].isna().any():
        missing = published.loc[published["POS_b38"].isna(), "Position"].tolist()
        raise ValueError(f"Published positions did not lift locally: {missing}")
    published["POS_b38"] = published["POS_b38"].astype(np.int64)

    fits = {
        population: np.load(
            RESULTS_DIR
            / (
                f"susie_{population}_median_qc439.npz"
                if args.effects == 10
                else f"susie_{population}_median_qc439_L{args.effects}.npz"
            )
        )
        for population in ("eas", "eur")
    }

    comparison = published.rename(
        columns={"Position": "POS_b37", "NEA": "published_nea", "EA": "published_ea"}
    ).copy()
    for population, fit in fits.items():
        position_to_index = {
            int(position): index for index, position in enumerate(fit["positions"])
        }
        comparison[f"{population}_available"] = comparison["POS_b38"].isin(
            position_to_index
        )
        comparison[f"{population}_pip"] = [
            float(fit["pip"][position_to_index[position]])
            if position in position_to_index
            else np.nan
            for position in comparison["POS_b38"]
        ]
        comparison[f"{population}_credible_sets"] = [
            credible_set_numbers(fit, position)
            for position in comparison["POS_b38"]
        ]

    output_path = RESULTS_DIR / f"glgc_ldl_fads_robustness_L{args.effects}.csv"
    comparison.to_csv(output_path, index=False)

    print(f"Published GLGC FADS variants: {len(comparison)}")
    for population, fit in fits.items():
        summary = credible_set_overlap(
            comparison["POS_b38"].to_numpy(),
            fit["positions"],
            fit["credible_set_membership"],
        )
        print(
            f"{population.upper()}: {summary['published_available']}/"
            f"{summary['published_total']} published variants available; "
            f"{summary['published_in_local_cs']}/"
            f"{summary['published_available']} available variants in local CSs; "
            f"local CS union={len(summary['local_cs_positions'])} variants"
        )
    print(f"Unavailable published positions: {comparison.loc[~comparison['eas_available'], 'POS_b38'].tolist()}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
