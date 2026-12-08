"""Typer CLI — `bnpl-risk <command>`.

Models are trained and approved in notebooks 05-06; the CLI only scores with
the approved artifact. The command resolves config, configures Loguru, and
maps outcomes to process exit codes (0 success, 1 data validation failure,
2 technical/config error) so it composes cleanly with cron / CI / Airflow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console

from bnpl_credit_risk.exceptions import BNPLError, DataValidationError
from bnpl_credit_risk.logging import configure_logging
from bnpl_credit_risk.pipelines.batch_inference_pipeline import run_batch_inference_pipeline
from bnpl_credit_risk.settings import ProjectConfig, Settings, get_settings, load_config

app = typer.Typer(add_completion=False, help="BNPL credit risk scoring pipelines")
console = Console()


@app.callback()
def main() -> None:
    """Keep `bnpl-risk <command>` even with a single command (Typer would drop the name)."""


def _bootstrap(config_dir: Path | None) -> tuple[Settings, ProjectConfig]:
    settings = get_settings()
    config = load_config(config_dir)
    configure_logging(settings, config.logging)
    return settings, config


@app.command(name="predict-batch")
def predict_batch(
    input: Annotated[Path, typer.Option(help="CSV of applications to score")],
    output: Annotated[Path, typer.Option(help="Where to write predictions")],
    model_version: Annotated[
        str, typer.Option(help="Model version to use, or 'latest'")
    ] = "latest",
    config_dir: Annotated[Path | None, typer.Option(help="Override configs/ directory")] = None,
) -> None:
    """Score a CSV of new applications in batch and write predictions atomically."""
    try:
        settings, config = _bootstrap(config_dir)
        result = run_batch_inference_pipeline(
            config, settings, input_path=input, output_path=output, model_version=model_version
        )
    except DataValidationError as exc:
        console.print(f"[red]Batch inference aborted — data contract violation:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    except BNPLError as exc:
        logger.bind(pipeline="cli").exception("predict-batch failed")
        console.print(f"[red]Batch inference error:[/red] {exc}")
        raise typer.Exit(code=2) from exc

    console.print(
        f"[green]Scored {result.n_scored} row(s)[/green] rejected={result.n_rejected} "
        f"output={result.output_path} risk_bands={result.risk_band_distribution}"
    )
    raise typer.Exit(code=0)


if __name__ == "__main__":
    app()
