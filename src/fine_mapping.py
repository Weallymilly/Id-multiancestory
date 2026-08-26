import math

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
