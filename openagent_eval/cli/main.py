"""Main CLI entry point for OpenAgent Eval."""

from __future__ import annotations

import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any, NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.text import Text
from typer.core import TyperCommand, TyperGroup

from openagent_eval.cli.banner import create_mini_banner
from openagent_eval.cli.commands.audit import audit_command
from openagent_eval.cli.commands.benchmark import benchmark_app
from openagent_eval.cli.commands.compare import compare_command
from openagent_eval.cli.commands.delete import delete_command
from openagent_eval.cli.commands.diagnose import diagnose_command
from openagent_eval.cli.commands.doctor import doctor_command
from openagent_eval.cli.commands.history import history_command
from openagent_eval.cli.commands.init import init_command
from openagent_eval.cli.commands.list_evaluations import list_command
from openagent_eval.cli.commands.mcp import mcp_command
from openagent_eval.cli.commands.report import report_command
from openagent_eval.cli.commands.run import run_command
from openagent_eval.cli.commands.synth import synth_command
from openagent_eval.cli.commands.test import test_command
from openagent_eval.cli.commands.validate import validate_command
from openagent_eval.cli.context import CLIContext, set_context
from openagent_eval.cli.utils.exit_codes import exit_code_for
from openagent_eval.cli.utils.logs import configure_logging
from openagent_eval.exceptions import OpenAgentEvalError


def version_callback(value: bool) -> None:
    if value:
        try:
            v = version("openagent-eval")
        except PackageNotFoundError:
            v = "unknown"
        typer.echo(f"openagent-eval {v}")
        raise typer.Exit()


class VersionAwareGroup(TyperGroup):
    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        if args:
            version_flags = {"--version", "-V"}
            for flag in version_flags:
                if flag in args:
                    # Reconstruct args with the version flag at the beginning
                    args = [flag] + [arg for arg in args if arg != flag]
                    break
        return super().parse_args(ctx, args)

    def invoke(self, ctx: Any) -> Any:
        """Turn an error that no command handled into a message and its exit code."""
        try:
            return super().invoke(ctx)
        except OpenAgentEvalError as error:
            _handle_error(error)


class VerboseCommand(TyperCommand):
    """Applies command-level verbosity only after CLI arguments have been parsed."""

    def invoke(self, ctx: Any) -> Any:
        if ctx.params.get("verbose"):
            ctx.call_on_close(configure_logging(verbose=True))
        return super().invoke(ctx)


app = typer.Typer(
    cls=VersionAwareGroup,
    name="oaeval",
    help="Open-source CLI framework for evaluating RAG systems and AI Agents.",
    no_args_is_help=True,
    add_completion=True,
    rich_markup_mode="rich",
)


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(
        None,
        "--version",
        "-V",
        help="Show the application's version and exit.",
        callback=version_callback,
        is_eager=True,
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress non-essential output.",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Output machine-readable JSON.",
    ),
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="Disable color output.",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Enable verbose output.",
    ),
) -> None:
    """OpenAgent Eval - Evaluate RAG systems and AI Agents."""
    # Set global CLI context
    cli_ctx = CLIContext(
        quiet=quiet,
        json_output=json_output,
        no_color=no_color,
        verbose=verbose,
    )
    set_context(cli_ctx)
    ctx.call_on_close(configure_logging(verbose=verbose))

    # Show banner when invoked without a subcommand (help display)
    try:
        import click

        click_ctx = click.get_current_context(silent=True)
        if click_ctx is not None and click_ctx.invoked_subcommand is None and not quiet:
            create_mini_banner()
    except Exception:
        pass


def _handle_error(error: OpenAgentEvalError) -> NoReturn:
    """Handle OpenAgentEvalError and display friendly message.

    Args:
        error: The exception to handle.
    """
    console = Console(stderr=True)

    # Build error display
    console.print(f"\n[red]Error:[/red] {escape(error.message)}")

    if error.details:
        for key, value in error.details.items():
            console.print(f"  [dim]{escape(key)}:[/dim] {escape(str(value))}")

    raise typer.Exit(code=exit_code_for(error)) from error


# Register commands with explicit names
app.command(name="init")(init_command)
app.command(name="run", cls=VerboseCommand)(run_command)
app.command(name="report")(report_command)
app.command(name="compare")(compare_command)
app.command(name="history")(history_command)
app.command(name="list")(list_command)
app.command(name="doctor", cls=VerboseCommand)(doctor_command)
app.command(name="validate")(validate_command)
app.command(name="delete")(delete_command)
app.command(name="diagnose", cls=VerboseCommand)(diagnose_command)
app.command(name="audit", cls=VerboseCommand)(audit_command)
app.command(name="synth", cls=VerboseCommand)(synth_command)
app.command(name="test", cls=VerboseCommand)(test_command)
app.command(name="mcp")(mcp_command)
app.add_typer(benchmark_app, name="benchmark")


# Shell completion command
@app.command(name="completion")
def completion_command(
    shell: str = typer.Argument(
        help="Shell to generate completion for (bash, zsh, fish).",
    ),
) -> None:
    """Generate shell completion script for oaeval.

    Args:
        shell (str): Shell type to generate completion for. Supported values
            are 'bash', 'zsh', or 'fish'.

    Returns:
        None. Prints the generated shell completion script to standard output.
        Raises typer.Exit(code=1) if the specified shell is not supported.

    Example:
        $ oaeval completion bash >> ~/.bashrc
    """
    console = Console()
    if shell not in ("bash", "zsh", "fish"):
        console.print(f"[red]Error:[/red] Unsupported shell: {shell}")
        console.print("[dim]Supported shells: bash, zsh, fish[/dim]")
        raise typer.Exit(code=1)

    # Generate completion script
    if shell == "bash":
        script = _generate_bash_completion()
    elif shell == "zsh":
        script = _generate_zsh_completion()
    else:
        script = _generate_fish_completion()

    console.print(script)


def _generate_bash_completion() -> str:
    """Generate bash completion script.

    Returns:
        Bash completion script string.
    """
    return """\
# oaeval completion for bash
_oaeval_completion() {
    local cur prev commands
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    commands="init run report compare list doctor validate delete diagnose audit synth test mcp completion"

    if [[ ${cur} == -* ]]; then
        COMPREPLY=( $(compgen -W "--help --version --quiet --json --no-color --verbose" -- ${cur}) )
        return 0
    fi

    if [[ ${COMP_CWORD} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "${commands}" -- ${cur}) )
        return 0
    fi

    case ${prev} in
        run)
            COMPREPLY=( $(compgen -W "--output --verbose --dry-run --metrics --help" -- ${cur}) )
            ;;
        report)
            COMPREPLY=( $(compgen -W "--output --output-dir --help" -- ${cur}) )
            ;;
        compare)
            COMPREPLY=( $(compgen -W "--metrics --output-dir --help" -- ${cur}) )
            ;;
        list)
            COMPREPLY=( $(compgen -W "--limit --output --output-dir --sort --reverse --search --help" -- ${cur}) )
            ;;
        doctor)
            COMPREPLY=( $(compgen -W "--verbose --check-api --help" -- ${cur}) )
            ;;
        validate)
            COMPREPLY=( $(compgen -W "--help" -- ${cur}) )
            ;;
        delete)
            COMPREPLY=( $(compgen -W "--output-dir --force --help" -- ${cur}) )
            ;;
        audit)
            COMPREPLY=( $(compgen -W "--checks --staleness-days --similarity-threshold --max-documents --output --verbose --help" -- ${cur}) )
            ;;
        completion)
            COMPREPLY=( $(compgen -W "bash zsh fish" -- ${cur}) )
            ;;
    esac
    return 0
}
complete -F _oaeval_completion oaeval
"""


def _generate_zsh_completion() -> str:
    """Generate zsh completion script.

    Returns:
        zsh completion script string.
    """
    return """\
#compdef oaeval

_oaeval() {
    local commands
    commands=(
        'init:Create a new evaluation configuration'
        'run:Run evaluation pipeline'
        'report:View evaluation reports'
        'compare:Compare two experiments'
        'list:List previous evaluations'
        'doctor:Check environment and dependencies'
        'validate:Validate configuration'
        'delete:Delete evaluation reports'
        'diagnose:Diagnose evaluation failures and attribute blame'
        'audit:Audit corpus health'
        'test:Run evaluation as CI/CD test with threshold gating'
        'mcp:Start the local MCP server'
        'completion:Generate shell completion script'
    )

    _arguments -C \\
        '1:command:->command' \\
        '*::arg:->args' \\
        '--help[Show help]' \\
        '--version[Show version]' \\
        '--quiet[Suppress non-essential output]' \\
        '--json[Output machine-readable JSON]' \\
        '--no-color[Disable color output]' \\
        '--verbose[Enable verbose output]'

    case $state in
        command)
            _describe 'command' commands
            ;;
        args)
            case $words[1] in
                run)
                    _arguments \\
                        '--output[Output format]:format:(terminal markdown html json)' \\
                        '--verbose[Enable verbose output]' \\
                        '--dry-run[Validate without running]' \\
                        '--metrics[Metrics to run]:metrics:' \\
                        '--help[Show help]'
                    ;;
                report)
                    _arguments \\
                        '--output[Output format]:format:(terminal markdown html json)' \\
                        '--output-dir[Output directory]:dir:' \\
                        '--help[Show help]'
                    ;;
                compare)
                    _arguments \\
                        '--metrics[Metrics to compare]:metrics:' \\
                        '--output-dir[Output directory]:dir:' \\
                        '--help[Show help]'
                    ;;
                list)
                    _arguments \\
                        '--limit[Number of results]:limit:' \\
                        '--output[Filter by format]:format:' \\
                        '--output-dir[Output directory]:dir:' \\
                        '--sort[Sort by]:sort:(date score cost)' \\
                        '--reverse[Reverse sort order]' \\
                        '--search[Search term]:search:' \\
                        '--help[Show help]'
                    ;;
                doctor)
                    _arguments \\
                        '--verbose[Enable verbose output]' \\
                        '--check-api[Test API connectivity]' \\
                        '--help[Show help]'
                    ;;
                validate)
                    _arguments \\
                        '--help[Show help]'
                    ;;
                delete)
                    _arguments \\
                        '--output-dir[Output directory]:dir:' \\
                        '--force[Skip confirmation]' \\
                        '--help[Show help]'
                    ;;
                diagnose)
                    _arguments \\
                        '--output[Output format]:format:(terminal json)' \\
                        '--threshold[Confidence threshold]:threshold:' \\
                        '--max-recs[Max recommendations]:max:' \\
                        '--verbose[Enable verbose output]' \\
                        '--help[Show help]'
                    ;;
                audit)
                    _arguments \\
                        '--checks[Checks to perform]:checks:' \\
                        '--staleness-days[Staleness threshold]:days:' \\
                        '--similarity-threshold[Similarity threshold]:threshold:' \\
                        '--max-documents[Max documents]:max:' \\
                        '--output[Output format]:format:(json)' \\
                        '--verbose[Enable verbose output]' \\
                        '--help[Show help]'
                    ;;
                test)
                    _arguments \\
                        '--threshold[Threshold gate]:threshold:' \\
                        '--fail-on-error[Fail on error]' \\
                        '--no-fail-on-error[Do not fail on error]' \\
                        '--timeout[Timeout in seconds]:timeout:' \\
                        '--verbose[Enable verbose output]' \\
                        '--json[Output JSON]' \\
                        '--help[Show help]'
                    ;;
                completion)
                    _arguments \\
                        '1:shell:(bash zsh fish)'
                    ;;
            esac
            ;;
    esac
}

_oaeval "$@"
"""


def _generate_fish_completion() -> str:
    """Generate fish completion script.

    Returns:
        fish completion script string.
    """
    return """\
# oaeval completion for fish

# Helper function
function __oaeval_no_subcommand
    set -l cmd (commandline -opc)
    test (count $cmd) -eq 1
end

function __oaeval_using_command
    set -l cmd (commandline -opc)
    test (count $cmd) -gt 1; and test "$cmd[2]" = "$argv[1]"
end

# Global flags
complete -c oaeval -l help -s h -d 'Show help'
complete -c oaeval -l version -s V -d 'Show version'
complete -c oaeval -l quiet -s q -d 'Suppress non-essential output'
complete -c oaeval -l json -d 'Output machine-readable JSON'
complete -c oaeval -l no-color -d 'Disable color output'
complete -c oaeval -l verbose -s v -d 'Enable verbose output'

# Subcommands
complete -c oaeval -n __oaeval_no_subcommand -a init -d 'Create a new evaluation configuration'
complete -c oaeval -n __oaeval_no_subcommand -a run -d 'Run evaluation pipeline'
complete -c oaeval -n __oaeval_no_subcommand -a report -d 'View evaluation reports'
complete -c oaeval -n __oaeval_no_subcommand -a compare -d 'Compare two experiments'
complete -c oaeval -n __oaeval_no_subcommand -a list -d 'List previous evaluations'
complete -c oaeval -n __oaeval_no_subcommand -a doctor -d 'Check environment and dependencies'
complete -c oaeval -n __oaeval_no_subcommand -a validate -d 'Validate configuration'
complete -c oaeval -n __oaeval_no_subcommand -a delete -d 'Delete evaluation reports'
complete -c oaeval -n __oaeval_no_subcommand -a diagnose -d 'Diagnose evaluation failures and attribute blame'
complete -c oaeval -n __oaeval_no_subcommand -a audit -d 'Audit corpus health'
complete -c oaeval -n __oaeval_no_subcommand -a test -d 'Run evaluation as CI/CD test with threshold gating'
complete -c oaeval -n __oaeval_no_subcommand -a mcp -d 'Start the local MCP server'
complete -c oaeval -n __oaeval_no_subcommand -a completion -d 'Generate shell completion script'

# run command options
complete -c oaeval -n __oaeval_using_command -a run -l output -s o -d 'Output format' -r
complete -c oaeval -n __oaeval_using_command -a run -l verbose -s v -d 'Enable verbose output'
complete -c oaeval -n __oaeval_using_command -a run -l dry-run -d 'Validate without running'
complete -c oaeval -n __oaeval_using_command -a run -l metrics -s m -d 'Metrics to run' -r

# report command options
complete -c oaeval -n __oaeval_using_command -a report -l output -s o -d 'Output format' -r
complete -c oaeval -n __oaeval_using_command -a report -l output-dir -s d -d 'Output directory' -r

# compare command options
complete -c oaeval -n __oaeval_using_command -a compare -l metrics -s m -d 'Metrics to compare' -r
complete -c oaeval -n __oaeval_using_command -a compare -l output-dir -s d -d 'Output directory' -r

# list command options
complete -c oaeval -n __oaeval_using_command -a list -l limit -s l -d 'Number of results' -r
complete -c oaeval -n __oaeval_using_command -a list -l output -s o -d 'Filter by format' -r
complete -c oaeval -n __oaeval_using_command -a list -l output-dir -s d -d 'Output directory' -r
complete -c oaeval -n __oaeval_using_command -a list -l sort -s s -d 'Sort by' -r
complete -c oaeval -n __oaeval_using_command -a list -l reverse -s r -d 'Reverse sort order'
complete -c oaeval -n __oaeval_using_command -a list -l search -d 'Search term' -r

# doctor command options
complete -c oaeval -n __oaeval_using_command -a doctor -l verbose -s v -d 'Enable verbose output'
complete -c oaeval -n __oaeval_using_command -a doctor -l check-api -d 'Test API connectivity'

# delete command options
complete -c oaeval -n __oaeval_using_command -a delete -l output-dir -s d -d 'Output directory' -r
complete -c oaeval -n __oaeval_using_command -a delete -l force -s f -d 'Skip confirmation'

# diagnose command options
complete -c oaeval -n __oaeval_using_command -a diagnose -l output -s o -d 'Output format' -r
complete -c oaeval -n __oaeval_using_command -a diagnose -l threshold -s t -d 'Confidence threshold' -r
complete -c oaeval -n __oaeval_using_command -a diagnose -l max-recs -d 'Max recommendations' -r
complete -c oaeval -n __oaeval_using_command -a diagnose -l verbose -s v -d 'Enable verbose output'

# audit command options
complete -c oaeval -n __oaeval_using_command -a audit -l checks -s c -d 'Checks to perform' -r
complete -c oaeval -n __oaeval_using_command -a audit -l staleness-days -d 'Staleness threshold' -r
complete -c oaeval -n __oaeval_using_command -a audit -l similarity-threshold -d 'Similarity threshold' -r
complete -c oaeval -n __oaeval_using_command -a audit -l max-documents -d 'Max documents' -r
complete -c oaeval -n __oaeval_using_command -a audit -l output -s o -d 'Output format' -r
complete -c oaeval -n __oaeval_using_command -a audit -l verbose -s v -d 'Enable verbose output'

# test command options
complete -c oaeval -n __oaeval_using_command -a test -l threshold -s t -d 'Threshold gate' -r
complete -c oaeval -n __oaeval_using_command -a test -l fail-on-error -d 'Fail on error'
complete -c oaeval -n __oaeval_using_command -a test -l no-fail-on-error -d 'Do not fail on error'
complete -c oaeval -n __oaeval_using_command -a test -l timeout -d 'Timeout in seconds' -r
complete -c oaeval -n __oaeval_using_command -a test -l verbose -s v -d 'Enable verbose output'
complete -c oaeval -n __oaeval_using_command -a test -l json -d 'Output JSON'

# completion command options
complete -c oaeval -n __oaeval_using_command -a completion -a 'bash zsh fish' -d 'Shell'
"""


# Override the default exception handler
def _cli_exception_handler(
    exc_type: type, exc_value: BaseException, exc_tb: object
) -> None:
    """Custom exception handler for CLI.

    Args:
        exc_type: Exception type.
        exc_value: Exception instance.
        exc_tb: Traceback object.
    """
    if isinstance(exc_value, OpenAgentEvalError):
        _handle_error(exc_value)
    else:
        # For unexpected errors, show a user-friendly message
        console = Console(stderr=True)
        console.print(Text.assemble(("\nUnexpected error:", "red"), f" {exc_value}"))
        console.print("[dim]This is a bug. Please report it at:[/dim]")
        console.print(
            "  [dim]https://github.com/OpenAgentHQ/openagent-eval/issues[/dim]"
        )
        raise typer.Exit(code=1) from None


# Install custom exception handler
sys.excepthook = _cli_exception_handler
