"""Checks shared by tests."""

import csv

import numpy as np


def assert_mean_matches(draws, true_mean, standard_errors: float = 5.0):
    """The sample mean is within `standard_errors` Monte Carlo standard errors of the true mean, each estimated from the sample.

    For independent draws. With 5 standard errors a correct implementation fails about once in 1.7 million checks.
    """
    draws = np.asarray(draws)
    standard_error = draws.std(axis=0, ddof=1) / np.sqrt(draws.shape[0])
    np.testing.assert_array_less(np.abs(draws.mean(axis=0) - np.asarray(true_mean)), standard_errors * standard_error)


def assert_covariance_matches(draws, true_mean, true_cov, standard_errors: float = 5.0):
    """The covariance is the mean of products of deviations from the true mean, so it is checked the same way."""
    centred = np.asarray(draws) - np.asarray(true_mean)
    products = (centred[:, :, None] * centred[:, None, :]).reshape(len(centred), -1)
    assert_mean_matches(products, np.asarray(true_cov).ravel(), standard_errors)


def compare_posteriors(ours: dict, ours_effective_draws: float, reference_file, standard_errors: float = 5.0) -> list[str]:
    """Posterior means and standard deviations from our chains, `ours[parameter] = (mean, sd)`, beside a reference file's
    (columns parameter, mean, sd, effective_draws), which also come from Markov chains. Prints every row and returns the
    parameters whose mean or standard deviation is `standard_errors` or more standard errors of the difference away.

    A mean's standard error is sd / sqrt(effective draws) and a standard deviation's sd / sqrt(2 x effective draws) (the normal
    case); each side's from its own effective sample size, ours the smallest over its unknowns.
    """
    outside = []
    with open(reference_file, newline="") as handle:
        for row in csv.DictReader(handle):
            mean, sd = ours[row["parameter"]]
            their_mean, their_sd, their_draws = float(row["mean"]), float(row["sd"]), float(row["effective_draws"])
            se_mean = np.hypot(sd / np.sqrt(ours_effective_draws), their_sd / np.sqrt(their_draws))
            se_sd = np.hypot(sd / np.sqrt(2 * ours_effective_draws), their_sd / np.sqrt(2 * their_draws))
            z_mean, z_sd = (mean - their_mean) / se_mean, (sd - their_sd) / se_sd
            print(f"   {row['parameter']:32s} mean {mean:9.4f} against {their_mean:9.4f} ({z_mean:+6.2f} se); sd {sd:8.4f} against {their_sd:8.4f} ({z_sd:+6.2f} se)")
            if abs(z_mean) >= standard_errors or abs(z_sd) >= standard_errors:
                outside.append(f"{row['parameter']} (mean {z_mean:+.1f} se, sd {z_sd:+.1f} se)")
    return outside


def assert_posterior_matches(ours: dict, ours_effective_draws: float, reference_file, standard_errors: float = 5.0) -> None:
    """`compare_posteriors`, failing with the name of every parameter outside."""
    outside = compare_posteriors(ours, ours_effective_draws, reference_file, standard_errors)
    assert not outside, f"outside {standard_errors:g} standard errors: " + "; ".join(outside)
