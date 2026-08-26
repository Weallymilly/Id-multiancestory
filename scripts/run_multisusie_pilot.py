import argparse
from pathlib import Path

import numpy as np

from src.fine_mapping import prepare_multisusie_inputs, run_multisusie_rss


ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data" / "processed" / "fads_harmonized_inputs.npz"
OUTPUT_DIR = ROOT / "results" / "multisusie_pilot"
MULTISUSIE_COMMIT = "10351ebbbc0ed4c891c455000eb6ec7800d0b717"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the combined EAS/EUR MultiSuSiE pilot."
    )
    parser.add_argument(
        "--scenario", choices=["q1", "median", "q3"], default="median"
    )
    parser.add_argument("--effects", type=int, default=1)
    parser.add_argument("--rho", type=float, default=0.75)
    parser.add_argument("--var-y-eas", type=float, default=1.0)
    parser.add_argument("--var-y-eur", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    """Run and save one reproducible combined-ancestry pilot fit."""
    args = parse_args()
    with np.load(INPUT_PATH) as archive:
        inputs = prepare_multisusie_inputs(
            archive,
            sample_size_scenario=args.scenario,
            var_y=(args.var_y_eas, args.var_y_eur),
        )

    result = run_multisusie_rss(
        R_list=inputs["R_list"],
        population_sizes=inputs["population_sizes"],
        b_list=inputs["b_list"],
        s_list=inputs["s_list"],
        varY_list=inputs["varY_list"],
        L=args.effects,
        rho=args.rho,
        max_iter=args.max_iter,
    )
    result.update(
        {
            "positions": inputs["positions"],
            "panel_ref": inputs["panel_ref"],
            "panel_alt": inputs["panel_alt"],
            "input_indices": inputs["input_indices"],
            "excluded_input_indices": inputs["excluded_indices"],
            "excluded_positions": inputs["excluded_positions"],
            "sample_size_scenario": np.array(inputs["sample_size_scenario"]),
            "population_order": np.array(["eas", "eur"]),
            "multisusie_commit": np.array(MULTISUSIE_COMMIT),
            "var_y_assumption": np.array(
                "LDL_INV treated as standardized; provisional varY=1 per population"
            ),
            "perfect_proxy_qc_applied": np.array(True),
            "low_memory_mode": np.array(False),
        }
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis_label = f"qc{len(inputs['positions'])}_L{args.effects}"
    if (args.rho, args.var_y_eas, args.var_y_eur) != (0.75, 1.0, 1.0):
        analysis_label += (
            f"_rho{args.rho:g}_varY{args.var_y_eas:g}-{args.var_y_eur:g}"
        )
    output_path = OUTPUT_DIR / (
        f"multisusie_eas_eur_{args.scenario}_{analysis_label}.npz"
    )
    np.savez_compressed(output_path, **result)

    order = np.argsort(result["pip"])[::-1][:10]
    print(
        f"Combined EAS/EUR: n={result['population_sizes'].tolist()}, "
        f"L={args.effects}, converged={bool(result['converged'])}, "
        f"iterations={int(result['niter'])}"
    )
    print(
        f"Analysis set: {len(inputs['positions'])} variants; "
        f"excluded positions: {inputs['excluded_positions'].tolist()}"
    )
    print(
        "Credible-set sizes: "
        f"{result['credible_set_membership'].sum(axis=1).tolist()}"
    )
    print("Top PIPs:")
    for index in order:
        print(
            f"  {int(result['positions'][index])} "
            f"{result['panel_ref'][index]}>{result['panel_alt'][index]} "
            f"PIP={result['pip'][index]:.6f}"
        )
    print(f"Saved: {output_path}")

    if not bool(result["converged"]):
        raise SystemExit("MultiSuSiE did not converge; do not interpret this fit yet.")


if __name__ == "__main__":
    main()
