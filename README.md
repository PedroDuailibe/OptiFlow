# OptiFlow

OptiFlow is a Python research library for studying how a change of variables and
a time discretization affect optimization. Run the same objective through
different methods, inspect both coordinate systems, and search for misleading
stopping conditions.

**Can gradient descent stop after one step at the wrong point?** Minimize
$f(x) = (x-1)^2/2$ over $x \ge 0$. Write $x=y^2$ to enforce feasibility. At
$y_0=2$ the transformed gradient is 12. A step of $1/6$ sends $y$ to zero,
where the transformed gradient vanishes. In the original problem $x=0$ still
has a feasible descent direction. OptiFlow records both measurements and
labels the run `false_convergence`.

![The continuous flow stays above the minimizer as GD hits zero and RK4 hits one. Small positive step offsets can still fool the gradient test.](docs/square.png)

## Run the first experiment

Use Python 3.11 or later. From the repository root, install the locked
dependencies with [uv](https://docs.astral.sh/uv/) and run the examples.

```bash
uv sync --locked --all-extras
uv run --locked --all-extras optiflow run examples/square.toml -o results/square.json
uv run --locked --all-extras python examples/discover.py
```

Alternatively, use pip in a virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,plot]"
optiflow run examples/square.toml --only false_convergence
```

The first experiment runs gradient descent and fourth-order Runge–Kutta
(RK4) at four step sizes. Here are the gradient descent results with a
stopping tolerance of $10^{-8}$.

| Step size | Updates | Final $x$ (rounded) | Original residual | Outcome |
|---|---:|---:|---:|---|
| $0.1$ | 38 | 1 | $4.30 \times 10^{-9}$ | `stationary` |
| $1/6$ | 1 | 0 | 1 | `false_convergence` |
| $1/6 + 10^{-10}$ | 1 | $1.44 \times 10^{-18}$ | 1 | `false_convergence` |
| $1/6 + 10^{-6}$ | 59 | 1 | $1.85 \times 10^{-9}$ | `stationary` |

The `--only` flag filters the terminal. The optional JSON report includes
**all** trials, their inputs, environment versions and complete finite histories.
The [walkthrough](docs/square.md) derives the example and explains how the
grid search finds five such stops.

## Use the library

```python
from optiflow import GradientDescent, Nonnegative, Problem, Quadratic, Square, solve

problem = Problem(Quadratic([1.0]), Square(), Nonnegative())
result = solve(problem, GradientDescent(), y0=[2.0], step_size=1 / 6)

print(result.stop, result.outcome)  # tolerance false_convergence
for p in result.history:
    print(p.y, p.x, p.value, p.grad_norm, p.residual)
```

`Problem` composes the original objective, the map $x=\varphi(y)$ and the
original feasible set. `solve` asks a method for one update at a time and
records the initial point and each finite iterate. At termination, `classify`
checks the evidence against the original problem. A `stationary` label is a
first-order test. A saddle or local maximum can pass it.

## Explore the repository

| Start here | What to try |
|---|---|
| [Square experiment](examples/square.toml) | Change `tol` and see which step sizes still produce false stops. |
| [Stability experiment](examples/stability.toml) | Compare gradient descent, Euler and RK4 on $f(x)=x^2$. At $h=1$ Euler cycles between $1$ and $-1$. |
| [Discovery script](examples/discover.py) | Search a grid of starting points and step sizes, then inspect the flagged runs. |
| [Figure script](examples/square_plot.py) | Rebuild the chart and check SciPy's adaptive solution against the exact flow. |
| [Architecture and experiment guide](docs/architecture.md) | Follow one update through the code, edit a configuration or add a new method. |
| [Tests](tests/) | See independent checks for derivatives, integration order, constraints, classification and replay. |

## Development

```bash
uv run --locked --all-extras pytest
uv run --locked --all-extras ruff check .
uv run --locked --all-extras ruff format --check .
uv build
```

This first version focuses on deterministic, dense, real-valued problems
with analytic gradients. Sweeps run serially. Natural next experiments include
adaptive searches near the boundaries of failure regions, implicit
discretizations and curvature diagnostics.

Licensed under [Apache 2.0](LICENSE).
