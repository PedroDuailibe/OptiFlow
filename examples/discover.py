"""Find false stops without supplying a list of known failures."""

from collections import Counter
from fractions import Fraction

import numpy as np

from optiflow import GradientDescent, Nonnegative, Outcome, Quadratic, Square, sweep


def main():
    # Scan a uniform mesh of h in (0, 1/2] and eight starts between 1.5 and 5.
    subdivisions = 240
    trials = sweep(
        Quadratic([1]),
        constraint=Nonnegative(),
        parametrizations={"square": Square()},
        methods={"gd": GradientDescent()},
        initial_points=np.arange(1.5, 5.5, 0.5)[:, None],
        step_sizes=np.arange(1, subdivisions // 2 + 1) / subdivisions,
        max_steps=10,
        tol=1e-8,
    )
    counts = Counter()
    for trial in trials:
        result = trial.result
        counts[result.outcome] += 1
        if result.outcome == Outcome.FALSE_CONVERGENCE:
            h = Fraction(result.step_size).limit_denominator(subdivisions)
            p = result.final
            print(
                f"y0={trial.y0[0]:g}  h={h}  k={result.steps}  "
                f"x={p.x[0]:.3g}  |g'|={p.grad_norm:.3g}  residual={p.residual:.3g}"
            )

    print(f"\n{counts.total()} trials")
    for outcome, count in counts.items():
        print(f"{outcome}  {count}")


if __name__ == "__main__":
    main()
