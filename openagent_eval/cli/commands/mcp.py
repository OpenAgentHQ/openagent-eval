"""Start the local MCP server."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

err_console = Console(stderr=True)


def mcp_command(
    project_dir: Annotated[
        Path,
        typer.Option(
            exists=True,
            file_okay=False,
            help="Project to evaluate. Configs outside it are refused.",
        ),
    ] = Path("."),
    reports_dir: Annotated[
        Path | None,
        typer.Option(
            file_okay=False,
            help="Reports directory. Defaults to the config's report.output_dir.",
        ),
    ] = None,
    max_items: Annotated[
        int,
        typer.Option(
            min=1, help="Most items per run, except with the mock and ollama providers."
        ),
    ] = 50,
    allow_agent_code: Annotated[
        bool,
        typer.Option(
            "--allow-agent-code",
            help="Allow agent evaluations, which run Python code named in the config.",
        ),
    ] = False,
    read_only: Annotated[
        bool,
        typer.Option("--read-only", help="Only read reports; never run evaluations."),
    ] = False,
) -> None:
    """Start a local MCP server so AI assistants can run and explain evaluations."""
    try:
        from openagent_eval.mcp.server import default_reports_dir, serve
    except ModuleNotFoundError as e:
        if e.name not in ("fastmcp", "mcp"):
            raise
        err_console.print(
            "The MCP server needs an extra: pip install 'openagent-eval[mcp]'",
            markup=False,
            highlight=False,
        )
        raise typer.Exit(code=2) from e
    from openagent_eval.mcp.models import ServerSettings

    project = project_dir.resolve()
    reports = project / reports_dir if reports_dir else default_reports_dir(project)
    serve(
        ServerSettings(
            project_dir=project,
            reports_dir=reports.resolve(),
            max_items=max_items,
            allow_agent_code=allow_agent_code,
            read_only=read_only,
        )
    )
