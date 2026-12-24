"""The release workflow publishes a versioned Docker image, only for releases."""

from pathlib import Path

import yaml

WORKFLOW_PATH = Path(__file__).parents[3] / ".github" / "workflows" / "release.yml"


def _workflow() -> dict:
    """Load the workflow without YAML 1.1 coercing GitHub's ``on`` key."""
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    return yaml.load(text, Loader=yaml.BaseLoader)


def test_release_runs_only_for_releases_and_version_tags() -> None:
    """Pull requests, including those from forks, must never publish."""
    assert _workflow()["on"] == {
        "release": {"types": ["published"]},
        "push": {"tags": ["v*"]},
    }


def test_docker_image_is_published_after_pypi_with_the_version_tag() -> None:
    job = _workflow()["jobs"]["docker"]
    assert job["needs"] == "publish"
    assert job["permissions"] == {"contents": "read", "packages": "write"}

    pushes = [s for s in job["steps"] if s.get("with", {}).get("push") == "true"]
    assert [step["with"]["tags"] for step in pushes] == [
        "${{ steps.image.outputs.name }}:${{ steps.image.outputs.version }}"
    ]


def test_docker_image_version_is_checked_before_it_is_pushed() -> None:
    names = [step["name"] for step in _workflow()["jobs"]["docker"]["steps"]]
    check = names.index("Check that the image reports this version")
    assert check < names.index("Build and push")
