"""Lab 8. A Galton–Watson process in an environment of period two.

Observed every two generations, the population follows a Galton–Watson process
with offspring mean mu_even * mu_odd = a * b * alpha**2. The process is
supercritical when the geometric mean of the two offspring means exceeds 1.
With alpha = 1 and the assignment's values of a and b, the arithmetic mean
is 13/12 and the process is critical.
"""

import argparse
import math

import numpy as np


DEFAULT_ALPHAS = (0.85, 0.95, 1.0, 1.05, 1.15)
HORIZON_TOLERANCE = 0.0005


def simulate_extinction(mu_even, mu_odd, generations, replicates, rng):
    """Estimate the probability of extinction by the given generation."""
    populations = np.ones(replicates, dtype=np.int64)  # One founder per replicate.
    for n in range(generations):
        mu = mu_even if n % 2 == 0 else mu_odd
        # The total offspring count for z independent parents is Poisson(z * mu).
        offspring = rng.poisson(populations * mu)
        populations = offspring[offspring > 0]  # Zero is an absorbing state.
        if populations.size == 0:
            break
    return (replicates - populations.size) / replicates


def theoretical_reference(mu_even, mu_odd):
    """Return an even horizon N, q_N = P(Z_N = 0), and its limit q."""

    def survival_over_period(p):
        # If each child's lineage survives with probability p, the number of
        # surviving lineages is Poisson(mu * p). Work backward over two generations.
        odd_survival = -math.expm1(-mu_odd * p)
        return -math.expm1(-mu_even * odd_survival)

    limiting_survival = 0.0
    if mu_even * mu_odd > 1:
        # In the supercritical case, survival is the positive fixed point.
        lower, upper = 0.0, 1.0
        for _ in range(60):
            midpoint = (lower + upper) / 2
            if survival_over_period(midpoint) > midpoint:
                lower = midpoint
            else:
                upper = midpoint
        limiting_survival = (lower + upper) / 2

    # Survival at generation zero is certain. Each iteration adds one period.
    horizon = 2
    survival_at_horizon = survival_over_period(1.0)
    while survival_at_horizon - limiting_survival > HORIZON_TOLERANCE:
        survival_at_horizon = survival_over_period(survival_at_horizon)
        horizon += 2
    return horizon, 1 - survival_at_horizon, 1 - limiting_survival


def main():
    parser = argparse.ArgumentParser(description="Lab 8. Simulate a Galton–Watson process.")
    parser.add_argument(
        "--alpha", type=float, nargs="+", default=DEFAULT_ALPHAS,
        help="alpha values to simulate (defaults to the five assignment values)",
    )
    parser.add_argument("--a", type=float, default=3 / 2, help="multiplier for alpha in even generations")
    parser.add_argument("--b", type=float, default=2 / 3, help="multiplier for alpha in odd generations")
    parser.add_argument(
        "--replicates", type=int, default=100_000,
        help="number of independent simulations per alpha value",
    )
    parser.add_argument("--seed", type=int, default=8, help="random number generator seed")
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.a, args.b, *args.alpha)):
        parser.error("a, b, and alpha must be positive and finite")
    if args.replicates < 1 or args.seed < 0:
        parser.error("use at least one replicate and a nonnegative seed")

    rng = np.random.default_rng(args.seed)
    print(f"{args.replicates} replicates per alpha value, seed {args.seed}.")
    print(f"Each horizon N satisfies q - q_N <= {HORIZON_TOLERANCE}.")
    print("The process is supercritical when the geometric mean exceeds 1.")
    print(
        f"{'alpha':>7} {'geometric mean':>14} {'arithmetic mean':>15} {'N':>6}"
        f" {'simulated q_N':>13} {'exact q_N':>12} {'limiting q':>11}"
    )
    for alpha in args.alpha:
        mu_even, mu_odd = args.a * alpha, args.b * alpha
        horizon, q_n, q = theoretical_reference(mu_even, mu_odd)
        estimate = simulate_extinction(mu_even, mu_odd, horizon, args.replicates, rng)
        geometric_mean = math.sqrt(mu_even * mu_odd)
        arithmetic_mean = (mu_even + mu_odd) / 2
        print(
            f"{alpha:7g} {geometric_mean:14.5f} {arithmetic_mean:15.5f} {horizon:6d}"
            f" {estimate:13.5f} {q_n:12.5f} {q:11.5f}"
        )


if __name__ == "__main__":
    main()
