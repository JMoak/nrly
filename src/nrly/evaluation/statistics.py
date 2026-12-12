"""Paired inference for controlled studies.

Cases are the independent unit. Repeated seeds are nested inside a case and are
averaged before any test, so seed repeats never inflate the sample size. Version 2
uses simultaneous finite-sample bounds. Version 1 retains the pinned NumPy bootstrap
for historical replay, including its limitations on constant observations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

import numpy as np

from nrly.contracts import NrlyError
from nrly.study_contracts import EffectEstimate, InferenceRule, PairedInference

_CHUNK_ELEMENTS = 4_000_000
Verdict = Literal["observed_improvement", "no_change", "regressed", "inconclusive"]


def case_means(blocks: Sequence[Sequence[float]]) -> list[float]:
    """Mean paired difference per case across aligned seed blocks.

    ``blocks[seed][case]`` is candidate score minus reference score for one execution.
    Every block must list the same cases in the same order.
    """
    if not blocks or not blocks[0]:
        raise NrlyError("invalid_statistics", "paired inference requires at least one case")
    width = len(blocks[0])
    if any(len(block) != width for block in blocks):
        raise NrlyError("invalid_statistics", "seed blocks must cover the same ordered cases")
    if any(not math.isfinite(x) or abs(x) > 1 for block in blocks for x in block):
        raise NrlyError("invalid_statistics", "paired differences must lie between -1 and 1")
    values = [math.fsum(block[index] for block in blocks) / len(blocks) for index in range(width)]
    if any(not math.isfinite(value) or abs(value) > 1 for value in values):
        raise NrlyError("invalid_statistics", "paired differences must lie between -1 and 1")
    return values


def sign_test(differences: Sequence[float]) -> float:
    """Exact two-sided binomial p-value on the signs of the nonzero differences."""
    positive = sum(value > 0 for value in differences)
    negative = sum(value < 0 for value in differences)
    trials = positive + negative
    if trials == 0:
        return 1.0
    tail = sum(math.comb(trials, index) for index in range(min(positive, negative) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**trials)))


def bootstrap_interval(
    values: Sequence[float], *, alpha: float, resamples: int, seed: int
) -> tuple[float, float]:
    """Percentile interval for the mean, resampling whole cases with replacement."""
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or data.size == 0 or not np.isfinite(data).all():
        raise NrlyError("invalid_statistics", "bootstrap requires finite case-level values")
    if not 0 < alpha < 1 or resamples < 1:
        raise NrlyError("invalid_statistics", "invalid bootstrap level or resample count")
    generator = np.random.Generator(np.random.PCG64(seed))
    means = np.empty(resamples, dtype=np.float64)
    step = max(1, _CHUNK_ELEMENTS // data.size)
    for start in range(0, resamples, step):
        count = min(step, resamples - start)
        indices = generator.integers(0, data.size, size=(count, data.size))
        means[start : start + count] = data[indices].mean(axis=1)
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return max(-1.0, float(low)), min(1.0, float(high))


def empirical_bernstein_interval(
    values: Sequence[float],
    *,
    alpha: float,
) -> tuple[float, float]:
    """Two-sided finite-sample bound for an iid mean in [-1, 1].

    Maurer & Pontil (2009), Theorem 4: apply to (X+1)/2 and its complement,
    giving each tail alpha/2. The unbiased sample variance then gives radius
    sqrt(2*s^2*log(4/alpha)/n) + 14*log(4/alpha)/(3*(n-1)).
    The positive second term is essential even when every observed value is equal.
    https://arxiv.org/abs/0907.3740
    """
    if not 0 < alpha < 1 or len(values) < 2:
        raise NrlyError(
            "invalid_statistics", "a finite-sample bound needs n >= 2 and 0 < alpha < 1"
        )
    if any(not math.isfinite(x) or not -1 <= x <= 1 for x in values):
        raise NrlyError("invalid_statistics", "case differences must be finite and in [-1, 1]")
    n = len(values)
    mean = math.fsum(values) / n
    variance = math.fsum((x - mean) ** 2 for x in values) / (n - 1)
    return bounded_mean_interval(mean, variance, n, alpha=alpha)


def bounded_mean_interval(
    mean: float,
    variance: float,
    n: int,
    *,
    alpha: float,
) -> tuple[float, float]:
    """Reconstruct the v2 interval from its recorded sufficient statistics."""
    if (
        isinstance(n, bool)
        or not isinstance(n, int)
        or n < 2
        or not 0 < alpha < 1
        or not math.isfinite(mean)
        or not -1 <= mean <= 1
        or not math.isfinite(variance)
        or not 0 <= variance <= 2
    ):
        raise NrlyError("invalid_statistics", "invalid bounded-mean sufficient statistics")
    log = math.log(4 / alpha)
    radius = math.sqrt(2 * variance * log / n) + 14 * log / (3 * (n - 1))
    return max(-1.0, mean - radius), min(1.0, mean + radius)


def paired_effect(
    blocks: Sequence[Sequence[float]],
    rule: InferenceRule,
    *,
    comparisons: int = 1,
) -> EffectEstimate:
    """Estimate candidate-minus-reference on one role's cases under a registered rule."""
    values = case_means(blocks)
    if (
        isinstance(comparisons, bool)
        or not isinstance(comparisons, int)
        or not 1 <= comparisons <= 18
    ):
        raise NrlyError("invalid_statistics", "comparison count must be in 1..18")
    current = rule.schema_version == "nrly-inference/2"
    # Two roles per reference. The union bound does not assume independence between arms.
    alpha = rule.alpha / (2 * comparisons) if current else rule.alpha
    low, high = (
        empirical_bernstein_interval(values, alpha=alpha)
        if current
        else bootstrap_interval(
            values, alpha=alpha, resamples=rule.resamples, seed=rule.bootstrap_seed
        )
    )
    mean = math.fsum(values) / len(values)
    return EffectEstimate(
        cases=len(values),
        seeds=len(blocks),
        mean_difference=max(-1.0, min(1.0, mean)),
        ci_low=low,
        ci_high=high,
        confidence=1 - alpha,
        improved_cases=sum(value > 0 for value in values),
        regressed_cases=sum(value < 0 for value in values),
        tied_cases=sum(value == 0 for value in values),
        sign_test_p=sign_test(values),
        method="case_empirical_bernstein/1"
        if current
        else "case_percentile_bootstrap+exact_sign_test",
        case_variance=math.fsum((x - mean) ** 2 for x in values) / (len(values) - 1)
        if current
        else None,
    )


def paired_inference(
    reference: str,
    target_blocks: Sequence[Sequence[float]],
    regression_blocks: Sequence[Sequence[float]],
    rule: InferenceRule,
    *,
    comparisons: int = 1,
) -> PairedInference:
    """Compare the candidate with one reference arm on target and regression cases.

    Version 2 uses the mean's simultaneous confidence bounds. Version 1 additionally
    requires a significant sign test for target changes. Non-inferiority uses the
    lower confidence bound against the predeclared regression tolerance.
    """
    target = paired_effect(target_blocks, rule, comparisons=comparisons)
    regression = paired_effect(regression_blocks, rule, comparisons=comparisons)
    # v2 tests the mean directly. The sign test targets another estimand when seed
    # means have unequal magnitudes, so it remains descriptive only in v2.
    significant = rule.schema_version == "nrly-inference/2" or target.sign_test_p < rule.alpha
    return PairedInference(
        reference=reference,
        target=target,
        regression=regression,
        target_superior=target.ci_low > 0 and significant,
        target_harmed=target.ci_high < 0 and significant,
        regression_non_inferior=regression.ci_low >= -rule.regression_margin,
        regression_inferior=regression.ci_high < -rule.regression_margin,
    )


def inferential_verdict(pairs: Sequence[PairedInference]) -> tuple[Verdict, str | None]:
    """Registered verdict rule; ``pairs[0]`` must be the unedited original.

    Version 2 bounds cover both roles across all registered references simultaneously.
    ``no_change`` means no supported target effect with regressions preserved; it is
    not an equivalence claim. Scientific standing is separately versioned.
    """
    if not pairs:
        raise NrlyError("invalid_statistics", "a verdict requires the original reference arm")
    base = pairs[0]
    if base.target_harmed or base.regression_inferior:
        return "regressed", None
    if not base.regression_non_inferior:
        return (
            "inconclusive",
            "regression non-inferiority against the original was not established",
        )
    if not base.target_superior:
        return "no_change", None
    if all(pair.target_superior for pair in pairs):
        return "observed_improvement", None
    return "inconclusive", "candidate did not improve targets beyond every registered control"
