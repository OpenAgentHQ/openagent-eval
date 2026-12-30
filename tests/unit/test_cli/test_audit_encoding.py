"""Exercise the audit entry point with real encoded and redirected streams."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("encoding", "force_color"),
    [("cp1252", False), ("ascii", True), ("utf-8", False)],
)
@pytest.mark.parametrize("scenario", ["unsupported", "empty", "missing", "stale"])
def test_audit_redirected_output(tmp_path, encoding, force_color, scenario):
    """Preserve diagnostics and real reports when the stream is not Unicode."""
    name = "caf\u00e9-\u6587[red]"
    path = tmp_path / f"{name}.md"
    if scenario == "unsupported":
        path = path.with_suffix(".PDF")
        path.write_bytes(b"%PDF-1.7\n")
    elif scenario == "empty":
        path.mkdir()
    elif scenario == "stale":
        path.write_text("Last updated: 2000-01-01\n", encoding="utf-8")

    env = os.environ.copy()
    for key in ("FORCE_COLOR", "NO_COLOR", "PYTHONUTF8", "PYTHONIOENCODING"):
        env.pop(key, None)
    env["PYTHONIOENCODING"] = encoding
    if force_color:
        env["FORCE_COLOR"] = "1"

    with (
        (tmp_path / "out.txt").open("wb") as out,
        (tmp_path / "err.txt").open("wb") as err,
    ):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "from openagent_eval.cli.main import app; app()",
                "audit",
                path.name,
                "--checks",
                "staleness",
            ],
            env=env,
            cwd=tmp_path,
            stdout=out,
            stderr=err,
            check=False,
            timeout=60,
        )
    stdout = strip_ansi((tmp_path / "out.txt").read_text(encoding=encoding))
    stderr = strip_ansi((tmp_path / "err.txt").read_text(encoding=encoding))
    assert "Traceback" not in stderr
    assert "UnicodeEncodeError" not in stderr
    assert "Loading corpus" not in stdout
    assert name.encode(encoding, errors="backslashreplace").decode(encoding) in stdout

    if scenario == "stale":
        assert result.returncode == 0
        assert "Corpus Health Score" in stdout
        assert "Issues Found" in stdout
        assert "STALENESS" in stdout.upper()
        assert not stderr
    else:
        assert result.returncode == 2
        expected = {
            "unsupported": "Unsupported file type",
            "empty": "No readable documents found",
            "missing": "Path does not exist",
        }
        assert expected[scenario] in stderr
        assert "Corpus Health Score" not in stdout


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.mark.parametrize("encoding", ["ascii", "utf-8"])
def test_audit_redirected_json_preserves_unicode(tmp_path, encoding):
    path = tmp_path / "\u6587.md"
    path.write_text("Last updated: 2000-01-01\n", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": encoding}
    command = [
        sys.executable,
        "-c",
        "from openagent_eval.cli.main import app; app()",
        "audit",
        str(path),
        "--checks",
        "staleness",
        "--output",
        "json",
    ]
    result = subprocess.run(
        command, env=env, capture_output=True, check=False, timeout=60
    )

    assert result.returncode == 0
    assert not result.stderr
    report = json.loads(result.stdout)
    assert report["issues_count"] == 1
    assert report["issues"][0]["document_ids"] == [str(path)]


@pytest.mark.parametrize("width", [64, 100])
def test_audit_report_keeps_long_document_id_on_narrow_output(tmp_path, width):
    name = "long-document-name-for-a-stale-corpus-file.md"
    (tmp_path / name).write_text("Last updated: 2000-01-01\n", encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "ascii", "COLUMNS": str(width)}
    env.pop("FORCE_COLOR", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from openagent_eval.cli.main import app; app()",
            "audit",
            name,
            "--checks",
            "staleness",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        check=False,
        timeout=60,
    )
    assert result.returncode == 0
    assert not result.stderr
    report = result.stdout.decode("ascii").split("Issues Found", 1)[1]
    rows = [line for line in report.splitlines() if line.count("|") == 5]
    assert len(rows) > 1
    assert all(len(row) <= width and row.endswith("|") for row in rows)
    assert name == "".join(row.split("|")[-2].strip() for row in rows[1:])
