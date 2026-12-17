# How OptiFlow works

One experiment asks how a method behaves on an objective in specified
coordinates. Start with [the square example](square.md) for the math or
[the configuration](../examples/square.toml) for a runnable input.

## Follow a single run

```mermaid
flowchart LR
    C[TOML configuration] --> S[sweep]
    P[Python API] --> S
    P --> R[solve]
    S --> R
    R --> E[Problem.evaluate]
    E --> H[Point history]
    H --> M[Method.step]
    M -->|next y| R
    H -->|stop| D[classify]
    D --> T[Result]
    T --> O[Terminal and JSON]
```

1. [`Problem`](../src/optiflow/problem.py) binds an objective $f$, a map
   $\varphi$ and an optional constraint $C$. Supply `y0` in **parameter
   coordinates**. The original initial point is $\varphi(y_0)$.
2. `evaluate` computes $x=\varphi(y)$, $f(x)$ and the gradient of
   $g=f\circ\varphi$. It applies the chain rule as a vector-Jacobian
   product $\nabla g(y)=D\varphi(y)^\top\nabla f(x)$. A map can even
   change dimension. The recorded `Point` holds read-only snapshots of
   both vectors, the objective value, the transformed gradient, its norm
   and the original stationarity residual.
3. [`solve`](../src/optiflow/solver.py) records $k=0$ before making any
   updates. At every finite point it checks the magnitude guard, method
   tolerance, then step budget in that order. An initial stationary point
   takes zero steps. The last allowed update can still satisfy the test.
4. [`Method.step`](../src/optiflow/methods.py) receives the problem, history
   and step size. It returns the next parameter vector. Momentum methods
   read the previous point from the run's history, taking $y_{-1}=y_0$.
   The same method instance can be reused across trials.
5. [`classify`](../src/optiflow/diagnostics.py) assigns an outcome using
   the stopping reason and the finite history. Inspect `result.stop`,
   `result.outcome` and `result.final` together.

### What a constraint changes

The original residual is $\|\nabla f(x)\|_2$ for an unconstrained problem
and $\|x-\Pi_C(x-\nabla f(x))\|_2$ for a closed convex feasible set.
For the nonnegative orthant the vector inside the norm simplifies to
$\min(x,\nabla f(x))$ componentwise. This avoids subtracting two nearly
equal numbers when $x$ is large.

A constraint supplies the diagnostic and, for projected gradient, the
projection operator. The other methods follow the composite objective
directly. Choose a map whose image is feasible when eliminating constraints.
For instance, `Square` covers the closed orthant. `Softplus` and
`Exponential` only attain its interior in exact arithmetic. To compare
maps at the same initial $x$, set `y0` separately for each map.

### Discrete versus continuous time

[`gradient_flow`](../src/optiflow/dynamics.py) builds the field
$\dot y=-\nabla g(y)$. [`euler` and `rk4`](../src/optiflow/integrators.py)
advance a general field `field(t, y)` by a fixed step. `FlowStep` adapts
one of these schemes to `Method` with $t_k=kh$. The independent
`GradientDescent` implementation provides a check on Euler equivalence.

```python
import numpy as np
from optiflow import FlowStep, Problem, Quadratic, gradient_flow, rk4, sample_flow, solve

problem = Problem(Quadratic([0.0]))
run = solve(problem, FlowStep(rk4), [1.0], step_size=0.1, max_steps=10)
times = np.arange(len(run.history)) * run.step_size
reference = sample_flow(gradient_flow(problem), [1.0], times)
numerical = np.stack([p.y for p in run.history])
print(np.max(np.abs(numerical - reference)))
```

`sample_flow` integrates adaptively from the first requested time with
SciPy's DOP853 solver. Its tolerances control numerical error estimates.
Use an exact solution or a refinement study when validating a new method.
Step counts alone can be misleading because RK4 uses four stage evaluations.

## Interpret a run

| Outcome | Evidence at termination |
|---|---|
| `stationary` | The method stopped on tolerance and the original residual passed its own threshold. This does not certify a minimum. |
| `false_convergence` | The method stopped on tolerance while the original residual exceeded `residual_tol`. Check scaling and both thresholds. |
| `two_cycle` | The budget ended with two distinct parameter vectors alternating exactly over the last six recorded points. |
| `unresolved` | The budget ended without a tolerance stop or the repeated pattern above. |
| `divergence_limit` | A component of $x$ or $y$ reached the configured magnitude limit. The long-term behavior can still be unknown. |
| `numerical_failure` | A numerical error interrupted the run. Inspect `result.error`. The last finite point is preserved, or `None` if the initial evaluation failed. |

Shape errors and invalid solver settings raise exceptions. They require
correcting the experiment. A numerical failure in one trial leaves the
remaining sweep entries available.

## Configure a sweep

[`sweep`](../src/optiflow/experiments.py) yields `Trial` objects in
Cartesian product order over maps, methods, starts and step sizes. Each
trial has its own `Result`. This makes it possible to process one trajectory
at a time, as in [the discovery script](../examples/discover.py).

[`config.py`](../src/optiflow/config.py) maps TOML names to built-ins.
This example solves a nonnegative least-squares problem directly.

```toml
constraint = "nonnegative"

[objective]
name = "least_squares"
design = [[1.0, 0.0], [0.0, 1.0]]
target = [-1.0, 3.0]

[grid]
parametrizations = ["identity"]
methods = ["projected"]
initial_points = [[4.0, 4.0]]
step_sizes = [0.5, 1.0]

[solver]
max_steps = 100
tol = 1e-8
```

With $h=1$ the first projection gives $(0,3)$, the constrained minimizer.
Its gradient has norm one and its projected residual is zero.

| Setting | Accepted values |
|---|---|
| `constraint` | `unconstrained` (default) or `nonnegative` |
| `objective.name` | `quadratic` with `center` and optional symmetric `hessian`, `least_squares` with `design` and `target`, or `rosenbrock` in two dimensions |
| `grid.parametrizations` | `identity`, `square`, `exp`, `softplus` |
| `grid.methods` | `gd`, `heavy_ball`, `nesterov`, `projected`, `euler`, `rk4` |
| `grid.momentum` | Optional constant in $[0,1)$ for heavy ball and look-ahead Nesterov, default 0.9 |
| `grid.initial_points` | A list of nonempty vectors in parameter coordinates |
| `grid.step_sizes` | A list of positive finite step sizes |
| `solver` | Optional `max_steps` (1000), `tol` (1e-8), `residual_tol` (defaults to `tol`), `divergence_limit` (1e8) |

Projected gradient requires the identity map and a constraint. It stops on
the projected residual. The other methods test $\|\nabla g(y)\|_2$.
The same `residual_tol` test applies to every tolerance stop.

### Replay a saved experiment

Run `optiflow run examples/square.toml -o results/square.json` first.
The [CLI](../src/optiflow/cli.py) writes a versioned JSON document with
the input configuration, Python and numerical package versions, and all
trials. The terminal rounds values and abbreviates long vectors. JSON
retains the complete data and requires memory for the whole report.

```python
import json
from pathlib import Path
from optiflow.config import run_config

report = json.loads(Path("results/square.json").read_text())
for trial, saved in zip(run_config(**report["config"]), report["trials"], strict=True):
    assert trial.result.outcome == saved["outcome"]
    assert trial.result.steps == saved["steps"]
```

Keep the source revision and `uv.lock` with a published experiment.
Floating-point results can vary across platforms, especially near a
stability boundary.

## Extend the library

New objectives need `value(x)` and `gradient(x)`. New parametrizations need
`forward(y)` and `pullback(y, v)`. Neither needs to inherit from a base
class. For a custom closed convex set, subclass `Constraint` and implement
`project(x)`. Vectors are one-dimensional NumPy arrays of real doubles.

A new optimizer subclasses `Method`. For example, the following update
uses a decreasing step size.

```python
from optiflow import Method, Problem, Quadratic, solve


class DecayingGD(Method):
    def step(self, problem, history, h):
        p = history[-1]
        return p.y - (h / len(history)) * p.gradient


problem = Problem(Quadratic([0.0]))
run = solve(problem, DecayingGD(), [2.0], step_size=0.5, max_steps=2)
assert run.final.y[0] == 0.75
```

Keep per-run state in the history. Test a hand-computed update and the
relevant mathematical property before adding an optional name in
`config.py`. The Python API accepts custom implementations directly.
