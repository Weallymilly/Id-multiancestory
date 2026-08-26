import argparse
from pathlib import Path

import numpy as np

from src.fine_mapping import (
    find_inconsistent_perfect_ld_variants,
    run_susie_rss,
    sample_size_scenarios,
)


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "fads_harmonized_inputs.npz"
OUTPUT_DIR = ROOT / "results" / "susie_pilots"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ancestry-specific SuSiE-RSS pilots at selected sample sizes."
    )
    parser.add_argument(
        "--population",
        choices=["eas", "eur", "both"],
        default="both",
    )
    parser.add_argument(
        "--scenario",
        choices=["q1", "median", "q3", "all"],
        default="median",
    )
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument(
        "--effects",
        type=int,
        default=10,
        help="Maximum number of SuSiE single effects (L).",
    )
    parser.add_argument(
        "--unfiltered",
        action="store_true",
        help="Disable perfect-proxy QC to reproduce the original 440-variant pilots.",
    )
    return parser.parse_args()


def main() -> None:
    """Run requested SuSiE pilots, save diagnostics, and fail on nonconvergence."""
    args = parse_args()
    archive = np.load(INPUT_PATH)
    populations = ["eas", "eur"] if args.population == "both" else [args.population]
    requested_scenarios = (
        ["q1", "median", "q3"] if args.scenario == "all" else [args.scenario]
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.unfiltered:
        excluded_indices = np.array([], dtype=np.int64)
    else:
        exclusions = []
        for population in ("eas", "eur"):
            exclusions.append(
                find_inconsistent_perfect_ld_variants(
                    archive[f"z_{population}"],
                    archive[f"ld_{population}"],
                    archive[f"n_{population}"],
                    archive[f"gwas_af_{population}"],
                    archive[f"panel_af_{population}"],
                )
            )
        excluded_indices = np.unique(np.concatenate(exclusions))

    keep = np.ones(len(archive["positions"]), dtype=bool)
    keep[excluded_indices] = False
    input_indices = np.flatnonzero(keep)
    analysis_label = "unfiltered440" if args.unfiltered else f"qc{keep.sum()}"
    if args.effects != 10:
        analysis_label += f"_L{args.effects}"

    print(
        f"Analysis set: {int(keep.sum())} variants; "
        f"excluded positions: {archive['positions'][excluded_indices].tolist()}"
    )

    failures = []
    for population in populations:
        scenarios = sample_size_scenarios(archive[f"n_{population}"][keep])
        for scenario in requested_scenarios:
            n = scenarios[scenario]
            result = run_susie_rss(
                archive[f"z_{population}"][keep],
                archive[f"ld_{population}"][np.ix_(input_indices, input_indices)],
                n,
                L=args.effects,
                max_iter=args.max_iter,
            )
            result["population"] = np.array(population)
            result["scenario"] = np.array(scenario)
            result["positions"] = archive["positions"][keep]
            result["panel_ref"] = archive["panel_ref"][keep]
            result["panel_alt"] = archive["panel_alt"][keep]
            result["input_indices"] = input_indices
            result["excluded_input_indices"] = excluded_indices
            result["excluded_positions"] = archive["positions"][excluded_indices]
            result["perfect_proxy_qc_applied"] = np.array(not args.unfiltered)

            output_path = (
                OUTPUT_DIR
                / f"susie_{population}_{scenario}_{analysis_label}.npz"
            )
            np.savez_compressed(output_path, **result)

            converged = bool(result["converged"])
            cs_sizes = result["credible_set_membership"].sum(axis=1).tolist()
            print(
                f"{population.upper()} {scenario}: n={n}, "
                f"L={args.effects}, "
                f"converged={converged}, iterations={int(result['niter'])}, "
                f"consistency_s={float(result['consistency_s']):.3f}, "
                f"credible_set_sizes={cs_sizes}"
            )
            print(f"Saved: {output_path}")
            if not converged:
                failures.append(f"{population.upper()} {scenario}")

    if failures:
        failed = ", ".join(failures)
        raise SystemExit(
            f"Nonconverged SuSiE pilots: {failed}. Inspect RSS diagnostics before "
            "interpreting or comparing these fits."
        )


if __name__ == "__main__":
    main()
