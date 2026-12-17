"""Recreate the README figure with 'python examples/square_plot.py'."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, LogFormatterMathtext

from optiflow import (
    FlowStep,
    GradientDescent,
    Nonnegative,
    Problem,
    Quadratic,
    Square,
    gradient_flow,
    rk4,
    sample_flow,
    solve,
    sweep,
)

INK = "#142F46"
RED = "#BB402A"
GREEN = "#007665"
MUTED = "#4C6474"


def plot_comparison(ax, problem):
    h = 1 / 6
    t = np.linspace(0, 1, 401)
    y = sample_flow(gradient_flow(problem), [2], t)
    x = problem.parametrization.forward(y[:, 0])
    exact = 1 / (1 - 0.75 * np.exp(-4 * t))
    np.testing.assert_allclose(x, exact, rtol=1e-9)

    ax.set_title("Where does the first step land?", loc="left", pad=16)
    ax.set(xlabel="Time", ylabel="Original variable  x", xlim=(0, 1), ylim=(-0.25, 4.25))
    ax.set_xticks([0, h, 0.5, 0.75, 1], ["0", "1/6", "0.5", "0.75", "1"])
    ax.set_yticks(range(5))
    ax.axvline(h, color=MUTED, ls=":", lw=1)
    ax.axhline(1, color=GREEN, ls="--", lw=1)
    ax.plot(t, x, color=INK, lw=2.4)
    ax.annotate(
        "Continuous flow",
        xy=(0.09, 1 / (1 - 0.75 * np.exp(-4 * 0.09))),
        xytext=(0.28, 3.1),
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK},
    )
    for method, name, color, marker in (
        (GradientDescent(), "Gradient descent", RED, "X"),
        (FlowStep(rk4), "RK4", GREEN, "o"),
    ):
        run = solve(problem, method, [2], step_size=h, max_steps=1)
        end = run.final.x[0]
        ax.scatter(h, end, marker=marker, s=82, c=color, zorder=3)
        ax.annotate(
            f"{name}   x = {end:g}",
            (h, end),
            (12, -15 if end else 7),
            textcoords="offset points",
            color=color,
        )


def plot_stopping_test(ax, problem):
    tol = 1e-8
    delta = np.logspace(-13, -4, 300)
    trials = sweep(
        problem.objective,
        constraint=problem.constraint,
        parametrizations={"square": problem.parametrization},
        methods={"gd": GradientDescent()},
        initial_points=[[2]],
        step_sizes=1 / 6 + delta,
        max_steps=1,
        tol=tol,
    )
    points = [trial.result.final for trial in trials]
    ax.set_title("When does the stopping test fail?", loc="left", pad=16)
    ax.set(xlabel=r"Step size offset  $h - 1/6$", ylabel="Norm after one GD step")
    ax.loglog(delta, [p.residual for p in points], lw=2.4, color=INK)
    ax.loglog(delta, [p.grad_norm for p in points], lw=2.4, color=RED)
    ax.set(xlim=(delta[0], delta[-1]), ylim=(1e-13, 100))
    ax.xaxis.set_major_locator(FixedLocator(10.0 ** np.arange(-13, -3, 3)))
    ax.yaxis.set_major_locator(FixedLocator(10.0 ** np.arange(-12, 1, 4)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.axhline(tol, color=MUTED, ls="--", lw=1.2)
    ax.axvspan(delta[0], tol / 24, color=RED, alpha=0.08, lw=0)
    ax.text(2.4e-13, 3, "Original residual", color=INK)
    ax.text(2.4e-13, 1e-5, "False stop", weight="bold", color=RED)
    ax.text(2.4e-13, 5e-10, "Tolerance", color=MUTED)
    ax.annotate(
        "Transformed gradient",
        xy=(1e-6, 2.4e-5),
        xytext=(4e-5, 1e-10),
        arrowprops={"arrowstyle": "-", "color": RED},
        ha="right",
        color=RED,
    )


def main():
    problem = Problem(Quadratic([1]), Square(), Nonnegative())
    with plt.rc_context(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#B2C2CA",
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.labelpad": 8,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 11,
        }
    ):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11.6, 4.3), layout="constrained")
        fig.get_layout_engine().set(wspace=0.10, h_pad=0.2, w_pad=0.2)
        plot_comparison(left, problem)
        plot_stopping_test(right, problem)
        fig.savefig(Path(__file__).resolve().parents[1] / "docs" / "square.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
