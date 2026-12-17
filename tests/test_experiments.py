import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from optiflow import Exponential, HeavyBall, Identity, Outcome, Quadratic, sweep
from optiflow.cli import app
from optiflow.config import run_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_sweep_order_and_independent_state():
    trials = list(
        sweep(
            Quadratic([0]),
            parametrizations={"exp": Exponential(), "identity": Identity()},
            methods={"hb": HeavyBall(0.5)},
            initial_points=[[1000], [2]],
            step_sizes=np.array([0.5, 1.0]),
            max_steps=2,
        )
    )
    assert len(trials) == 8
    assert trials[0].result.outcome == Outcome.NUMERICAL_FAILURE
    assert trials[-2].parametrization == "identity"
    assert trials[-2].y0 == (2,)
    assert trials[-2].result.step_size == 0.5
    assert trials[-2].result.final.x[0] == 0
    assert trials[-1].result.steps == 1


def test_cli_output_is_replayable_even_when_console_is_filtered(tmp_path):
    output = tmp_path / "nested" / "results.json"
    args = ["run", str(EXAMPLES / "square.toml"), "--only", "false_convergence", "-o", str(output)]
    response = CliRunner().invoke(app, args)
    assert response.exit_code == 0, response.output
    assert response.output.count("false_convergence") == 2
    assert "stationary" not in response.output

    report = json.loads(output.read_text())
    assert report["schema_version"] == 1
    assert report["environment"].keys() == {"python", "optiflow", "numpy", "scipy"}
    assert len(report["trials"]) == 8
    failed = report["trials"][1]
    assert failed["outcome"] == "false_convergence"
    assert failed["history"][1]["residual"] == 1
    assert failed["history"][1]["x"] == [0.0]

    for trial, record in zip(run_config(**report["config"]), report["trials"], strict=True):
        assert record["steps"] == trial.result.steps
        assert record["outcome"] == trial.result.outcome


def test_stability_example():
    with (EXAMPLES / "stability.toml").open("rb") as file:
        trials = list(run_config(**tomllib.load(file)))
    assert len(trials) == 12
    assert [t.method for t in trials if t.result.outcome == Outcome.TWO_CYCLE] == ["gd", "euler"]


def test_invalid_config_and_output_do_not_destroy_input(tmp_path):
    path = tmp_path / "input.toml"
    contents = (EXAMPLES / "square.toml").read_text()
    path.write_text(contents)
    runner = CliRunner()
    response = runner.invoke(app, ["run", str(path), "-o", str(path)])
    assert response.exit_code == 2
    assert path.read_text() == contents

    path.write_text(contents.replace('"gd"', '"unknown"'))
    response = runner.invoke(app, ["run", str(path)])
    assert response.exit_code == 2
    assert "unknown" in response.output


@pytest.mark.parametrize("option", ["initial_points", "step_sizes", "methods", "parametrizations"])
def test_empty_grids_fail_clearly(option):
    spec = tomllib.loads((EXAMPLES / "square.toml").read_text())
    spec["grid"][option] = []
    with pytest.raises(ValueError, match="at least one"):
        list(run_config(**spec))
