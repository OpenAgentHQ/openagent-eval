"""Importing the reports package must not warn about the optional EvalPort SDK."""

import subprocess
import sys


def test_reports_import_does_not_warn_about_evalport_sdk() -> None:
    code = (
        "import sys\n"
        "sys.modules['openeval'] = None\n"
        "import openagent_eval.reports\n"
        "from openagent_eval.cli.main import app\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert "evalport-sdk is not installed" not in result.stderr
