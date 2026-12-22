"""Opt-in community benchmark submissions (``oaeval benchmark``).

These commands never run as part of ``oaeval run``. ``preview`` works fully
offline. ``submit`` shows the payload and its public destination, asks for
confirmation, and then opens a pre-filled issue in the browser. Opening the
form sends the payload to GitHub; filing the issue makes it public.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

from openagent_eval.benchmarks import (
    BENCHMARK_REPOSITORY,
    TASK_LABELS,
    BenchmarkPayload,
    build_payload,
    payload_json,
    submit,
)
from openagent_eval.cli.context import get_context
from openagent_eval.cli.utils.constants import DEFAULT_OUTPUT_DIR
from openagent_eval.cli.utils.helpers import resolve_report_id
from openagent_eval.exceptions.benchmark import (
    BenchmarkPayloadError,
    BenchmarkSubmissionError,
)
from openagent_eval.exceptions.cli import CommandError
from openagent_eval.reports.manager import ReportManager

benchmark_app = typer.Typer(
    name="benchmark",
    help="Preview or submit an aggregate-only summary of a saved report.",
    no_args_is_help=True,
)

ReportIdArg = Annotated[
    str, typer.Argument(help="Report ID, 'latest', or a path to a saved report.")
]
TaskOpt = Annotated[
    str,
    typer.Option("--task", "-t", help=f"Task label, one of: {', '.join(TASK_LABELS)}."),
]
OutputDirOpt = Annotated[
    Path,
    typer.Option("--output-dir", "-d", file_okay=False, help="Reports directory."),
]

PUBLIC_NOTICE = (
    "Opening this form sends the displayed payload to GitHub and reveals your "
    "IP address to GitHub. Filing the issue makes the payload and your GitHub "
    "username public."
)


def _console() -> Console:
    # Soft wrap keeps notices and URLs on one line, so they copy cleanly.
    return Console(
        no_color=get_context().no_color or None, highlight=False, soft_wrap=True
    )


def _load_payload(report_id: str, task: str, output_dir: Path) -> BenchmarkPayload:
    """Resolve the report and build its payload, exiting with the reason."""
    console = _console()
    try:
        data = resolve_report_id(report_id, output_dir, ReportManager())
        return build_payload(data, task)
    except CommandError as exc:
        console.print(f"[red]Error:[/red] {escape(exc.message)}")
        raise typer.Exit(code=exc.exit_code) from None
    except BenchmarkPayloadError as exc:
        console.print(f"[red]Cannot submit this report:[/red] {escape(str(exc))}")
        raise typer.Exit(code=1) from None


@benchmark_app.command(name="preview")
def preview_command(
    report_id: ReportIdArg,
    task: TaskOpt,
    output_dir: OutputDirOpt = DEFAULT_OUTPUT_DIR,
) -> None:
    """Print the exact payload a submission would contain. Works offline."""
    payload = _load_payload(report_id, task, output_dir)
    typer.echo(payload_json(payload))


@benchmark_app.command(name="submit")
def submit_command(
    report_id: ReportIdArg,
    task: TaskOpt,
    output_dir: OutputDirOpt = DEFAULT_OUTPUT_DIR,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            help="Skip the confirmation prompt, for automation. Applies to this "
            "submission only and is never saved.",
        ),
    ] = False,
) -> None:
    """Show the payload and destination, confirm, then open the issue form."""
    payload = _load_payload(report_id, task, output_dir)
    console = _console()
    console.print(f"Destination: https://github.com/{BENCHMARK_REPOSITORY}")
    console.print("Payload:")
    console.print(payload_json(payload), markup=False)
    console.print(f"\n[yellow]{PUBLIC_NOTICE}[/yellow]")
    if not yes and not typer.confirm("Open the form?", default=False):
        console.print("Nothing was submitted.")
        raise typer.Exit(code=0)
    try:
        submit(payload)
    except BenchmarkSubmissionError as exc:
        console.print(f"[red]Submission not started:[/red] {escape(exc.message)}")
        console.print(
            "Your local evaluation and report are unaffected. Open this URL "
            "yourself, or run the command again to retry:"
        )
        console.print(str(exc.details.get("url", "")), markup=False, soft_wrap=True)
        raise typer.Exit(code=1) from None
    console.print(
        "Opened the issue form in your browser, so GitHub has received the "
        "payload. It becomes public only when you select 'Submit new issue'."
    )
