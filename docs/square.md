# The square parametrization

This experiment isolates three questions. Does the discrete method reach a
stationary point of the transformed function? Does that point solve the
original problem? Does the step track the continuous flow?

## One step can erase the gradient

Consider a strictly convex problem with unique minimizer $x^\star=1$.

$$
\min_{x\geq 0} f(x)=\frac12(x-1)^2.
$$

The map $x=y^2$ covers the feasible set. In parameter coordinates,

$$
g(y)=f(y^2)=\frac12(y^2-1)^2,\qquad g'(y)=2y(y^2-1).
$$

At $y=0$ the derivative of the map vanishes. This introduces a stationary
point with $g''(0)=-2$, a local maximum of $g$. The original derivative is
$f'(0)=-1$, so increasing $x$ from zero decreases $f$.

For $y_0=2$, a gradient step gives $y_1=2-12h$. At $h=1/6$ this is exactly
zero. Both the transformed gradient and any subsequent gradient descent step
vanish. OptiFlow checks the original first-order condition independently
using Euclidean projection onto the feasible set $C$.

$$
r(x)=\left\|x-\Pi_C(x-\nabla f(x))\right\|_2.
$$

Here $x-f'(x)=1$, so $r(x)=|x-1|$ and $r(0)=1$. This also explains why
a plain gradient norm would be a poor general test at a boundary. For
$f(x)=(x+1)^2/2$ on the same set, $x=0$ is a genuine minimum with derivative
$+1$ and projected residual zero.

## How sensitive is the failure?

Write $h=1/6+\delta$. Then $y_1=-12\delta$ and

$$
x_1=144\delta^2,\qquad |g'(y_1)|=24|\delta|\,|1-144\delta^2|.
$$

For small offsets the first gradient test passes approximately when
$|\delta|\leq \mathrm{tol}/24$. At tolerance $10^{-8}$ the half-width is
about $4.17 \times 10^{-10}$. The original residual stays near one. For
$\delta=10^{-6}$ the solver continues and eventually approaches $y=-1$,
which maps to the correct $x=1$.

![First-step endpoints and the small interval where a gradient test produces a false stop](square.png)

## What the continuous flow does

Euclidean gradient flow of the composite gives $\dot y=-2y(y^2-1)$.
Since $\dot x=2y\dot y$, we get

$$
\dot x=4x(1-x),\qquad x(0)=4,\qquad
x(t)=\frac{1}{1-\frac34 e^{-4t}}.
$$

The solution stays above one at every finite positive time. At $t=1/6$ it
is approximately $1.626$. Euler in **parameter coordinates** is gradient
descent, so its first step lands at $x=0$. For classical RK4 the four
slopes in $y$ are $-12,0,-12,0$. The weighted update lands at $y=1$,
hence $x=1$. RK4 happens to find the optimizer immediately even though the
exact trajectory is still some distance away.

Applying Euler directly to the equation for $x$ would yield
$x_1=4-48h=-4$ at the same step size. Discretizing before or after the
change of variables matters.

The [plot script](../examples/square_plot.py) computes the continuous curve
by integrating the parameter equation with SciPy's DOP853 method, mapping
back to $x$, then checking the result against the closed form. The second
panel samples 300 positive offsets and plots both diagnostics after one step.

## Discover a family of examples

From the repository root in the activated environment, run

```bash
python examples/discover.py
```

The script scans eight starts and 120 step sizes with a budget of ten
updates per trial. It selects runs by their measured `false_convergence`
outcome. The five hits have a simple explanation. Factoring the first
update yields

$$
y_1=y_0\left[1-2h(y_0^2-1)\right].
$$

For $|y_0|>1$ the positive step $h=1/(2(y_0^2-1))$ sends the iterate
to zero. The mesh $h=k/240$ intersects this curve at the following pairs.

| $y_0$ | $3/2$ | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| $h$ | $2/5$ | $1/6$ | $1/16$ | $1/30$ | $1/48$ |

A finite grid can miss isolated failures. For example, $y_0=5/2$ needs
$h=2/21$, which is outside this mesh. Increase the subdivisions to 1680
to include this pair. A run marked `unresolved` merely exhausted its budget.
