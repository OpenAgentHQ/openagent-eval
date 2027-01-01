"""Config file auto-discovery for OpenAgent Eval."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from openagent_eval.config.discovery import broken_env_config, find_config_file

__all__ = ["find_config_file", "get_config_path"]


def get_config_path(explicit_path: str | None = None) -> Path:
    """Get config path, using explicit path or auto-discovery.

    Args:
        explicit_path: Explicit config path from CLI argument.

    Returns:
        Path to config file.

    Raises:
        SystemExit: If no config file found.
    """
    console = Console(stderr=True)

    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            console.print(
                f"[red]Error:[/red] Configuration file not found: {explicit_path}"
            )
            console.print(
                "[dim]Tip: Run 'oaeval init' to create a configuration file[/dim]"
            )
            raise typer.Exit(code=2)
        return path

    # Auto-discover
    found = find_config_file()
    if found is None:
        if env_config := broken_env_config():
            console.print(
                "[red]Error:[/red] OAEVAL_CONFIG is set to "
                f"{escape(env_config)}, which isn't a file"
            )
            console.print("[dim]Tip: Correct the variable or unset it[/dim]")
            raise typer.Exit(code=2)
        console.print("[red]Error:[/red] No configuration file found")
        console.print(
            "[dim]Searched for: config.yaml, config.yml, oaeval.yaml, oaeval.yml[/dim]"
        )
        console.print(
            "[dim]Tip: Run 'oaeval init' to create a configuration file[/dim]"
        )
        console.print("[dim]Or set OAEVAL_CONFIG environment variable[/dim]")
        raise typer.Exit(code=2)

    return found
