import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np


def sample_size_scenarios(sample_sizes: np.ndarray) -> dict[str, int]:
    """Return rounded Q1, median, and Q3 GWAS sample-size scenarios."""
    sample_sizes = np.asarray(sample_sizes, dtype=float)
    if sample_sizes.ndim != 1 or sample_sizes.size == 0:
        raise ValueError("sample_sizes must be a non-empty one-dimensional array")
    if not np.isfinite(sample_sizes).all() or np.any(sample_sizes <= 0):
        raise ValueError("sample_sizes must contain finite positive values")

    quantiles = np.quantile(sample_sizes, [0.25, 0.5, 0.75])
    rounded = [int(math.floor(value + 0.5)) for value in quantiles]
    return dict(zip(("q1", "median", "q3"), rounded))


def validate_susie_inputs(
    z: np.ndarray,
    ld: np.ndarray,
    n: int,
    *,
    correlation_atol: float = 1e-5,
    eigenvalue_atol: float = 5e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return float64 inputs for one SuSiE-RSS run."""
    z = np.asarray(z, dtype=float)
    ld = np.asarray(ld, dtype=float)

    if z.ndim != 1 or z.size == 0:
        raise ValueError("z must be a non-empty one-dimensional array")
    if ld.ndim != 2 or ld.shape != (len(z), len(z)):
        raise ValueError("LD shape must match the z-score vector")
    if not isinstance(n, (int, np.integer)) or n <= 1:
        raise ValueError("n must be an integer greater than one")
    if not np.isfinite(z).all() or not np.isfinite(ld).all():
        raise ValueError("SuSiE inputs must contain only finite values")
    if not np.allclose(ld, ld.T, rtol=0, atol=correlation_atol):
        raise ValueError("LD matrix must be symmetric")
    if not np.allclose(np.diag(ld), 1, rtol=0, atol=correlation_atol):
        raise ValueError("LD matrix diagonal must be approximately one")
    if np.any(np.abs(ld) > 1 + correlation_atol):
        raise ValueError("LD correlations must lie between -1 and 1")

    minimum_eigenvalue = float(np.linalg.eigvalsh(ld)[0])
    if minimum_eigenvalue < -eigenvalue_atol:
        raise ValueError(
            "LD matrix is not positive semidefinite within numerical tolerance: "
            f"minimum eigenvalue {minimum_eigenvalue:.3g}"
        )

    return z, ld


def find_inconsistent_perfect_ld_variants(
    z: np.ndarray,
    ld: np.ndarray,
    sample_sizes: np.ndarray,
    gwas_af: np.ndarray,
    panel_af: np.ndarray,
    *,
    ld_threshold: float = 0.9999,
    z_discrepancy_threshold: float = 5.0,
    af_error_margin: float = 0.05,
) -> np.ndarray:
    """Identify lower-quality variants in inconsistent perfect-proxy pairs.

    For every pair with near-perfect absolute LD, compare z-scores after
    accounting for their variant-specific sample sizes. If the discrepancy is
    extreme, exclude the member whose GWAS allele frequency is clearly less
    consistent with the ancestry-matched reference panel. Ambiguous pairs fail
    loudly instead of choosing a variant arbitrarily.
    """
    z = np.asarray(z, dtype=float)
    ld = np.asarray(ld, dtype=float)
    sample_sizes = np.asarray(sample_sizes, dtype=float)
    gwas_af = np.asarray(gwas_af, dtype=float)
    panel_af = np.asarray(panel_af, dtype=float)

    length = len(z)
    vectors = {
        "sample_sizes": sample_sizes,
        "gwas_af": gwas_af,
        "panel_af": panel_af,
    }
    if z.ndim != 1 or length == 0:
        raise ValueError("z must be a non-empty one-dimensional array")
    if ld.shape != (length, length):
        raise ValueError("LD shape must match the z-score vector")
    for name, values in vectors.items():
        if values.ndim != 1 or len(values) != length:
            raise ValueError(f"{name} must match the z-score vector")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} must contain only finite values")
    if not np.isfinite(z).all() or not np.isfinite(ld).all():
        raise ValueError("z and LD must contain only finite values")
    if np.any(sample_sizes <= 0):
        raise ValueError("sample_sizes must be positive")
    if np.any((gwas_af < 0) | (gwas_af > 1)) or np.any(
        (panel_af < 0) | (panel_af > 1)
    ):
        raise ValueError("Allele frequencies must lie between zero and one")
    if not 0 < ld_threshold <= 1:
        raise ValueError("ld_threshold must lie between zero and one")
    if z_discrepancy_threshold <= 0 or af_error_margin < 0:
        raise ValueError("QC thresholds must be non-negative")

    row, column = np.triu_indices(length, k=1)
    near_perfect = np.abs(ld[row, column]) >= ld_threshold
    row = row[near_perfect]
    column = column[near_perfect]

    excluded = set()
    for first, second in zip(row, column):
        scale = math.sqrt(min(sample_sizes[first], sample_sizes[second]))
        discrepancy = scale * abs(
            z[first] / math.sqrt(sample_sizes[first])
            - np.sign(ld[first, second])
            * z[second]
            / math.sqrt(sample_sizes[second])
        )
        if discrepancy <= z_discrepancy_threshold:
            continue

        first_af_error = abs(gwas_af[first] - panel_af[first])
        second_af_error = abs(gwas_af[second] - panel_af[second])
        if abs(first_af_error - second_af_error) < af_error_margin:
            raise ValueError(
                "Inconsistent perfect-proxy pair has no clear frequency-based "
                f"exclusion: indices {first} and {second}"
            )
        excluded.add(first if first_af_error > second_af_error else second)

    return np.array(sorted(excluded), dtype=np.int64)


def prepare_multisusie_inputs(
    harmonized: Mapping[str, np.ndarray],
    *,
    sample_size_scenario: str = "median",
    var_y: Sequence[float] = (1.0, 1.0),
) -> dict[str, object]:
    """Build aligned EAS/EUR inputs for a MultiSuSiE summary-statistic fit.

    The same deterministic perfect-proxy QC used for the ancestry-specific
    pilots is applied to both populations, and the union of exclusions is
    removed from every vector and LD matrix.
    """
    required = {
        "positions",
        "panel_ref",
        "panel_alt",
        "beta_eas",
        "beta_eur",
        "se_eas",
        "se_eur",
        "z_eas",
        "z_eur",
        "n_eas",
        "n_eur",
        "gwas_af_eas",
        "gwas_af_eur",
        "panel_af_eas",
        "panel_af_eur",
        "ld_eas",
        "ld_eur",
    }
    missing = sorted(required.difference(harmonized.keys()))
    if missing:
        raise ValueError(f"Harmonized archive is missing fields: {missing}")
    if sample_size_scenario not in {"q1", "median", "q3"}:
        raise ValueError("sample_size_scenario must be q1, median, or q3")

    var_y_array = np.asarray(var_y, dtype=float)
    if var_y_array.shape != (2,) or not np.isfinite(var_y_array).all():
        raise ValueError("var_y must contain two finite values in EAS, EUR order")
    if np.any(var_y_array <= 0):
        raise ValueError("var_y values must be positive")

    positions = np.asarray(harmonized["positions"])
    if positions.ndim != 1 or positions.size == 0:
        raise ValueError("positions must be a non-empty one-dimensional array")
    variant_count = len(positions)

    exclusions = []
    for population in ("eas", "eur"):
        beta = np.asarray(harmonized[f"beta_{population}"], dtype=float)
        se = np.asarray(harmonized[f"se_{population}"], dtype=float)
        z = np.asarray(harmonized[f"z_{population}"], dtype=float)
        sample_sizes = np.asarray(harmonized[f"n_{population}"], dtype=float)
        ld = np.asarray(harmonized[f"ld_{population}"], dtype=float)

        for name, values in {
            "beta": beta,
            "se": se,
            "z": z,
            "sample sizes": sample_sizes,
        }.items():
            if values.shape != (variant_count,):
                raise ValueError(
                    f"{population.upper()} {name} must align with positions"
                )
            if not np.isfinite(values).all():
                raise ValueError(
                    f"{population.upper()} {name} must contain finite values"
                )
        if np.any(se <= 0):
            raise ValueError(f"{population.upper()} standard errors must be positive")
        if not np.allclose(beta / se, z, rtol=1e-6, atol=1e-8):
            raise ValueError(
                f"{population.upper()} beta / standard error does not match z-score"
            )

        validate_susie_inputs(z, ld, int(np.median(sample_sizes)))
        exclusions.append(
            find_inconsistent_perfect_ld_variants(
                z,
                ld,
                sample_sizes,
                harmonized[f"gwas_af_{population}"],
                harmonized[f"panel_af_{population}"],
            )
        )

    excluded_indices = np.unique(np.concatenate(exclusions))
    keep = np.ones(variant_count, dtype=bool)
    keep[excluded_indices] = False
    input_indices = np.flatnonzero(keep)
    if input_indices.size == 0:
        raise ValueError("Perfect-proxy QC excluded every variant")

    b_list = []
    s_list = []
    R_list = []
    population_sizes = []
    for population in ("eas", "eur"):
        b_list.append(
            np.asarray(harmonized[f"beta_{population}"], dtype=float)[keep].copy()
        )
        s_list.append(
            np.asarray(harmonized[f"se_{population}"], dtype=float)[keep].copy()
        )
        ld = np.asarray(harmonized[f"ld_{population}"], dtype=float)
        R_list.append(ld[np.ix_(input_indices, input_indices)].copy())
        scenarios = sample_size_scenarios(
            np.asarray(harmonized[f"n_{population}"], dtype=float)[keep]
        )
        population_sizes.append(scenarios[sample_size_scenario])

    return {
        "b_list": b_list,
        "s_list": s_list,
        "R_list": R_list,
        "varY_list": var_y_array.tolist(),
        "population_sizes": population_sizes,
        "positions": positions[keep].copy(),
        "panel_ref": np.asarray(harmonized["panel_ref"])[keep].copy(),
        "panel_alt": np.asarray(harmonized["panel_alt"])[keep].copy(),
        "input_indices": input_indices,
        "excluded_indices": excluded_indices,
        "excluded_positions": positions[excluded_indices].copy(),
        "sample_size_scenario": sample_size_scenario,
    }


def run_multisusie_rss(
    *,
    R_list: Sequence[np.ndarray],
    population_sizes: Sequence[int],
    b_list: Sequence[np.ndarray],
    s_list: Sequence[np.ndarray],
    varY_list: Sequence[float],
    L: int = 1,
    rho: float = 0.75,
    coverage: float = 0.95,
    min_abs_corr: float = 0.0,
    max_iter: int = 100,
) -> dict[str, np.ndarray]:
    """Run MultiSuSiE without allowing the package to mutate caller inputs."""
    if len(R_list) != 2 or len(b_list) != 2 or len(s_list) != 2:
        raise ValueError("MultiSuSiE inputs must contain EAS and EUR populations")
    if len(population_sizes) != 2 or len(varY_list) != 2:
        raise ValueError("Population sizes and varY must be in EAS, EUR order")
    if not isinstance(L, int) or L <= 0:
        raise ValueError("L must be a positive integer")
    if not 0 <= rho <= 1:
        raise ValueError("rho must lie between zero and one")
    if not 0 < coverage < 1:
        raise ValueError("coverage must lie between zero and one")
    if not 0 <= min_abs_corr <= 1:
        raise ValueError("min_abs_corr must lie between zero and one")
    if not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")

    copied_R = []
    copied_b = []
    copied_s = []
    variant_count = None
    for R, b, s, n in zip(R_list, b_list, s_list, population_sizes):
        if not isinstance(n, (int, np.integer)) or n <= 1:
            raise ValueError("Population sizes must be integers greater than one")
        b = np.asarray(b, dtype=float)
        s = np.asarray(s, dtype=float)
        R = np.asarray(R, dtype=float)
        if variant_count is None:
            variant_count = len(b)
        if b.shape != (variant_count,) or s.shape != (variant_count,):
            raise ValueError("Effect and standard-error vectors must align")
        if np.any(s <= 0) or not np.isfinite(b).all() or not np.isfinite(s).all():
            raise ValueError("Effects must be finite and standard errors positive")
        validate_susie_inputs(b / s, R, int(n))
        copied_b.append(b.copy())
        copied_s.append(s.copy())
        copied_R.append(R.copy())

    var_y = np.asarray(varY_list, dtype=float)
    if var_y.shape != (2,) or not np.isfinite(var_y).all() or np.any(var_y <= 0):
        raise ValueError("varY_list must contain two finite positive values")

    cache_dir = Path(tempfile.gettempdir()) / "multisusie-numba-cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_dir))
    import numba

    if not numba.config.CACHE_DIR:
        numba.config.CACHE_DIR = str(cache_dir)
    from MultiSuSiE import multisusie_rss

    fit = multisusie_rss(
        R_list=copied_R,
        population_sizes=list(population_sizes),
        b_list=copied_b,
        s_list=copied_s,
        varY_list=var_y.tolist(),
        rho=rho,
        L=L,
        coverage=coverage,
        min_abs_corr=min_abs_corr,
        max_iter=max_iter,
        estimate_residual_variance=True,
        estimate_prior_variance=True,
        float_type=np.float64,
        low_memory_mode=False,
        single_population_mac_thresh=20,
        verbose=False,
    )

    pip = np.asarray(fit.pip, dtype=float)
    alpha = np.asarray(fit.alpha, dtype=float)
    if pip.shape != (variant_count,) or not np.isfinite(pip).all():
        raise ValueError("MultiSuSiE returned invalid PIPs")
    if np.any(pip < -1e-7) or np.any(pip > 1 + 1e-7):
        raise ValueError("MultiSuSiE returned PIPs outside zero and one")
    if alpha.shape != (L, variant_count) or not np.isfinite(alpha).all():
        raise ValueError("MultiSuSiE returned an invalid alpha matrix")

    all_sets, purity, claimed_coverage, include_mask = fit.sets
    include_mask = np.asarray(include_mask, dtype=bool)
    if include_mask.shape != (L,) or len(all_sets) != L:
        raise ValueError("MultiSuSiE returned invalid credible-set metadata")
    included_components = np.flatnonzero(include_mask)
    cs_membership = np.zeros((len(included_components), variant_count), dtype=bool)
    for row, component in enumerate(included_components):
        members = np.asarray(all_sets[component], dtype=np.int64)
        if np.any(members < 0) or np.any(members >= variant_count):
            raise ValueError("MultiSuSiE returned an out-of-range credible-set index")
        cs_membership[row, members] = True

    if purity is None:
        included_purity = np.empty(0, dtype=float)
        included_coverage = np.empty(0, dtype=float)
    else:
        included_purity = np.asarray(purity, dtype=float)[include_mask]
        included_coverage = np.asarray(claimed_coverage, dtype=float)[include_mask]
        if not np.isfinite(included_purity).all() or not np.isfinite(
            included_coverage
        ).all():
            raise ValueError("MultiSuSiE returned non-finite credible-set metadata")

    return {
        "population_sizes": np.asarray(population_sizes, dtype=np.int64),
        "varY_list": var_y,
        "rho": np.array(rho, dtype=float),
        "L": np.array(L, dtype=np.int64),
        "coverage": np.array(coverage, dtype=float),
        "min_abs_corr": np.array(min_abs_corr, dtype=float),
        "max_iter": np.array(max_iter, dtype=np.int64),
        "estimate_residual_variance": np.array(True),
        "estimate_prior_variance": np.array(True),
        "float_type": np.array("float64"),
        "single_population_mac_thresh": np.array(20.0),
        "converged": np.array(bool(fit.converged)),
        "niter": np.array(int(fit.niter), dtype=np.int64),
        "pip": pip,
        "alpha": alpha,
        "coef": np.asarray(fit.coef, dtype=float),
        "coef_sd": np.asarray(fit.coef_sd, dtype=float),
        "prior_variance": np.asarray(fit.V, dtype=float),
        "residual_variance": np.asarray(fit.sigma2, dtype=float),
        "elbo": np.asarray(fit.elbo, dtype=float),
        "credible_set_membership": cs_membership,
        "credible_set_component": included_components,
        "credible_set_purity": included_purity,
        "credible_set_coverage": included_coverage,
    }


def credible_set_overlap(
    published_positions: np.ndarray,
    fit_positions: np.ndarray,
    credible_set_membership: np.ndarray,
) -> dict[str, np.ndarray | int]:
    """Summarize overlap between published and locally fitted credible sets."""
    published_positions = np.asarray(published_positions, dtype=np.int64)
    fit_positions = np.asarray(fit_positions, dtype=np.int64)
    credible_set_membership = np.asarray(credible_set_membership, dtype=bool)

    if published_positions.ndim != 1 or fit_positions.ndim != 1:
        raise ValueError("Published and fitted positions must be one-dimensional")
    if credible_set_membership.ndim != 2 or credible_set_membership.shape[1] != len(
        fit_positions
    ):
        raise ValueError("Credible-set membership must align with fitted positions")
    if len(np.unique(published_positions)) != len(published_positions):
        raise ValueError("Published positions must be unique")
    if len(np.unique(fit_positions)) != len(fit_positions):
        raise ValueError("Fitted positions must be unique")

    available = np.isin(published_positions, fit_positions)
    local_cs_positions = fit_positions[credible_set_membership.any(axis=0)]
    overlap = np.intersect1d(published_positions, local_cs_positions)

    return {
        "published_total": len(published_positions),
        "published_available": int(available.sum()),
        "published_in_local_cs": len(overlap),
        "available_positions": published_positions[available],
        "unavailable_positions": published_positions[~available],
        "overlap_positions": overlap,
        "local_cs_positions": local_cs_positions,
    }


def run_susie_rss(
    z: np.ndarray,
    ld: np.ndarray,
    n: int,
    *,
    L: int = 10,
    coverage: float = 0.95,
    min_abs_corr: float = 0.5,
    max_iter: int = 1000,
    r_tol: float = 5e-5,
) -> dict[str, np.ndarray]:
    """Run SuSiE-RSS and return machine-readable fit and diagnostic arrays.

    Residual variance is fixed because the LD matrix comes from an external
    reference panel. Credible-set indices returned by R are converted from
    one-based indices into a zero-based boolean membership matrix.
    """
    if not isinstance(L, int) or L <= 0:
        raise ValueError("L must be a positive integer")
    if not 0 < coverage < 1:
        raise ValueError("coverage must lie between zero and one")
    if not 0 <= min_abs_corr <= 1:
        raise ValueError("min_abs_corr must lie between zero and one")
    if not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    if r_tol <= 0:
        raise ValueError("r_tol must be positive")

    z, ld = validate_susie_inputs(z, ld, n)

    from rpy2.robjects import conversion, default_converter, numpy2ri
    from rpy2.robjects.conversion import localconverter
    from rpy2.robjects.packages import importr

    susie_r = importr("susieR")
    with localconverter(default_converter + numpy2ri.converter):
        r_z = conversion.py2rpy(z)
        r_ld = conversion.py2rpy(ld)

    consistency_s = float(
        susie_r.estimate_s_rss(r_z, r_ld, n=n, r_tol=r_tol)[0]
    )
    diagnostic = susie_r.kriging_rss(
        r_z,
        r_ld,
        n=n,
        r_tol=r_tol,
        s=consistency_s,
    )
    diagnostic_table = diagnostic.rx2("conditional_dist")

    fit = susie_r.susie_rss(
        z=r_z,
        R=r_ld,
        n=n,
        L=L,
        estimate_residual_variance=False,
        coverage=coverage,
        min_abs_corr=min_abs_corr,
        max_iter=max_iter,
        r_tol=r_tol,
    )

    pip = np.asarray(fit.rx2("pip"), dtype=float)
    alpha = np.asarray(fit.rx2("alpha"), dtype=float)
    if pip.shape != z.shape or not np.isfinite(pip).all():
        raise ValueError("SuSiE returned invalid PIPs")
    if np.any(pip < -1e-12) or np.any(pip > 1 + 1e-12):
        raise ValueError("SuSiE returned PIPs outside zero and one")
    if alpha.shape != (L, len(z)) or not np.isfinite(alpha).all():
        raise ValueError("SuSiE returned an invalid alpha matrix")

    sets = fit.rx2("sets")
    credible_sets = sets.rx2("cs")
    cs_membership = np.zeros((len(credible_sets), len(z)), dtype=bool)
    for row, members in enumerate(credible_sets):
        zero_based = np.asarray(members, dtype=np.int64) - 1
        if np.any(zero_based < 0) or np.any(zero_based >= len(z)):
            raise ValueError("SuSiE returned an out-of-range credible-set index")
        cs_membership[row, zero_based] = True

    purity = np.asarray(sets.rx2("purity"), dtype=float)
    if len(credible_sets) == 0:
        purity = np.empty((0, 3), dtype=float)
    else:
        purity = np.atleast_2d(purity).reshape(3, len(credible_sets)).T

    return {
        "n": np.array(n, dtype=np.int64),
        "L": np.array(L, dtype=np.int64),
        "coverage": np.array(coverage, dtype=float),
        "min_abs_corr": np.array(min_abs_corr, dtype=float),
        "r_tol": np.array(r_tol, dtype=float),
        "consistency_s": np.array(consistency_s, dtype=float),
        "converged": np.array(bool(fit.rx2("converged")[0])),
        "niter": np.array(int(fit.rx2("niter")[0]), dtype=np.int64),
        "pip": pip,
        "alpha": alpha,
        "elbo": np.asarray(fit.rx2("elbo"), dtype=float),
        "credible_set_membership": cs_membership,
        "credible_set_purity": purity,
        "credible_set_coverage": np.asarray(sets.rx2("coverage"), dtype=float),
        "diagnostic_z": np.asarray(diagnostic_table.rx2("z"), dtype=float),
        "diagnostic_condmean": np.asarray(
            diagnostic_table.rx2("condmean"), dtype=float
        ),
        "diagnostic_condvar": np.asarray(
            diagnostic_table.rx2("condvar"), dtype=float
        ),
        "diagnostic_z_std_diff": np.asarray(
            diagnostic_table.rx2("z_std_diff"), dtype=float
        ),
        "diagnostic_loglr": np.asarray(
            diagnostic_table.rx2("logLR"), dtype=float
        ),
    }
