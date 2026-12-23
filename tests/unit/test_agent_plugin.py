"""The coding-agent plugin must match the CLI and config it describes."""

import json
import re
from pathlib import Path

import pytest
import typer.main
import yaml

from openagent_eval.cicd.models import ThresholdConfig, ThresholdOperator
from openagent_eval.cli.main import app
from openagent_eval.config.models import Config
from openagent_eval.metrics import METRIC_REGISTRY

ROOT = Path(__file__).parents[2]
PLUGIN = ROOT / "plugins" / "openagent-eval"
SKILLS = sorted((PLUGIN / "skills").glob("*/SKILL.md"))
LLMS_TXT = ROOT / "docs" / "llms.txt"
DOCS = [
    *sorted(PLUGIN.rglob("*.md")),
    ROOT / "docs" / "coding-agents.md",
    LLMS_TXT,
]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _json(path: Path) -> dict:
    return json.loads(_read(path))


def _blocks(text: str, language: str) -> list[str]:
    return re.findall(rf"```{language}[^\n]*\n(.*?)```", text, re.DOTALL)


def _commands(text: str) -> list[list[str]]:
    """Every ``oaeval ...`` command in code blocks and inline code."""
    code = [
        *_blocks(text, "bash"),
        *(run for block in _blocks(text, "yaml") for run in _workflow_runs(block)),
        *re.findall(r"`(oaeval [^`\n]+)`", text),
    ]
    lines = "\n".join(code).replace("\\\n", " ").splitlines()
    found = [re.match(r"\s*(?:[A-Z_]+=\S+ )*(oaeval .*)", line) for line in lines]
    return [match[1].split("#")[0].split() for match in found if match]


def _workflow_runs(block: str) -> list[str]:
    jobs = (yaml.safe_load(block) or {}).get("jobs", {})
    return [s["run"] for j in jobs.values() for s in j["steps"] if "run" in s]


def _configs() -> list:
    found = []
    for path in DOCS:
        for index, block in enumerate(_blocks(_read(path), "yaml")):
            data = yaml.safe_load(block)
            if "jobs" not in data:
                found.append(pytest.param(data, id=f"{path.parent.name}-{index}"))
    return found


class TestManifests:
    def test_marketplace_lists_the_plugin(self):
        market = _json(ROOT / ".claude-plugin" / "marketplace.json")
        manifest = _json(PLUGIN / ".claude-plugin" / "plugin.json")

        (entry,) = market["plugins"]
        assert entry["name"] == manifest["name"] == "openagent-eval"
        assert (ROOT / entry["source"]).resolve() == PLUGIN.resolve()

    def test_manifest_has_what_directories_ask_for(self):
        manifest = _json(PLUGIN / ".claude-plugin" / "plugin.json")

        assert re.fullmatch(r"\d+\.\d+\.\d+", manifest["version"])
        assert manifest["license"] == "Apache-2.0"
        assert manifest["description"] and manifest["author"]["name"]
        assert _read(PLUGIN / "LICENSE") == _read(ROOT / "LICENSE")

    def test_readme_names_every_skill(self):
        readme = _read(PLUGIN / "README.md")

        assert all(path.parent.name in readme for path in SKILLS)


class TestSkills:
    def test_all_four_ship(self):
        assert [path.parent.name for path in SKILLS] == [
            "oaeval-ci",
            "oaeval-diagnose",
            "oaeval-run",
            "oaeval-setup",
        ]

    @pytest.mark.parametrize("path", SKILLS, ids=lambda p: p.parent.name)
    def test_front_matter(self, path):
        meta = yaml.safe_load(_read(path).split("---")[1])

        assert set(meta) == {"name", "description"}
        assert meta["name"] == path.parent.name
        assert 40 < len(meta["description"]) <= 1024

    @pytest.mark.parametrize("path", SKILLS, ids=lambda p: p.parent.name)
    def test_works_for_any_agent(self, path):
        assert not re.search(r"claude|codex|cursor", _read(path), re.IGNORECASE)


class TestLlmsTxt:
    def test_follows_the_format(self):
        lines = _read(LLMS_TXT).splitlines()

        assert lines[0] == "# OpenAgent Eval"
        assert lines[2].startswith("> ")
        assert sum(line.startswith("# ") for line in lines) == 1

    def test_every_repository_link_exists(self):
        raw = "https://raw.githubusercontent.com/OpenAgentHQ/openagent-eval/main/"
        paths = re.findall(rf"\]\({re.escape(raw)}([^)]+)\)", _read(LLMS_TXT))

        assert len(paths) > 10
        assert [path for path in paths if not (ROOT / path).is_file()] == []


class TestMatchesThePackage:
    @pytest.mark.parametrize("path", DOCS, ids=lambda p: f"{p.parent.name}/{p.name}")
    def test_commands_and_options_exist(self, path):
        root = typer.main.get_command(app)
        for words in _commands(_read(path)):
            command, rest = root, words[1:]
            while rest and hasattr(command, "commands") and rest[0][0] != "-":
                name = rest.pop(0)
                assert name in command.commands, f"no command: {' '.join(words)}"
                command = command.commands[name]
            known = {o for p in command.params for o in p.opts + p.secondary_opts}
            for word in rest:
                if word.startswith("-"):
                    assert word.split("=")[0] in known, f"{word}: {' '.join(words)}"

    def test_skills_do_contain_commands(self):
        assert all(_commands(_read(path)) for path in SKILLS)

    @pytest.mark.parametrize("data", _configs())
    def test_configs_load(self, data):
        config = Config(**data)

        named = {m for group in config.metrics.model_dump().values() for m in group}
        assert named <= set(METRIC_REGISTRY)

    @pytest.mark.parametrize("path", DOCS, ids=lambda p: f"{p.parent.name}/{p.name}")
    def test_thresholds_are_real(self, path):
        for metric, operator, value in re.findall(
            r"\b([a-z_]+):(gte?|lte?|n?eq):([\d.]+)", _read(path)
        ):
            assert metric in METRIC_REGISTRY
            ThresholdConfig(
                metric=metric, operator=ThresholdOperator(operator), value=float(value)
            )
