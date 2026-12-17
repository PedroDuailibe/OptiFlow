"""Run a reproducible experiment from a terminal."""

import json
import platform
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer

from .config import run_config
from .diagnostics import Outcome
from .experiments import Trial

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)


@app.callback()
def main() -> None:
    """Compare optimization methods, coordinate maps and flow discretizations."""


def _record(trial: Trial) -> dict:
    result = trial.result
    return {
        "parametrization": trial.parametrization,
        "method": trial.method,
        "y0": trial.y0,
        "step_size": result.step_size,
        "steps": result.steps,
        "stop": result.stop,
        "outcome": result.outcome,
        "error": result.error,
        "history": [
            {
                "k": k,
                "y": p.y.tolist(),
                "x": p.x.tolist(),
                "value": p.value,
                "gradient": p.gradient.tolist(),
                "grad_norm": p.grad_norm,
                "residual": p.residual,
            }
            for k, p in enumerate(result.history)
        ],
    }


def _report(config: dict, trials: list[dict]) -> dict:
    return {
        "schema_version": 1,
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("optiflow", "numpy", "scipy")},
        },
        "config": config,
        "trials": trials,
    }


def _coordinates(values) -> str:
    head = ", ".join(f"{v:.6g}" for v in values[:3])
    return f"[{head}{', …' if len(values) > 3 else ''}]"


def _print_row(trial: Trial) -> None:
    r = trial.result
    p = r.final
    final = _coordinates(p.x) if p else "-"
    norms = f"{p.grad_norm:10.3g}  {p.residual:10.3g}" if p else f"{'-':>10}  {'-':>10}"
    typer.echo(
        f"{trial.parametrization:<10} {trial.method:<10} {_coordinates(trial.y0):<9} "
        f"{str(r.step_size):<20} {r.steps:>5}  {final:<14} {norms}  {r.outcome}"
    )
    if r.error:
        typer.echo(f"  {r.error}", err=True)


@app.command()
def run(
    config: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Full JSON report.")] = None,
    only: Annotated[Outcome | None, typer.Option(help="Filter console rows only.")] = None,
) -> None:
    """Run every combination in a TOML configuration and print the results."""
    try:
        with config.open("rb") as file:
            spec = tomllib.load(file)
        if output is not None and output.resolve() == config.resolve():
            raise ValueError("output must differ from the input configuration")
        records = []
        typer.echo(
            f"{'map':<10} {'method':<10} {'y0':<9} {'h':<20} {'steps':>5}  {'final x':<14} "
            f"{'grad_norm':>10}  {'residual':>10}  outcome"
        )
        for trial in run_config(**spec):
            if output is not None:
                records.append(_record(trial))
            if only is None or trial.result.outcome == only:
                _print_row(trial)
        if output is not None:
            report = json.dumps(_report(spec, records), allow_nan=False, indent=2)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(report + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, FloatingPointError) as exc:
        raise typer.BadParameter(str(exc)) from exc
