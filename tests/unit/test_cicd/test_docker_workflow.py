"""Regression tests for the Docker workflow's fork-safe write policy."""

from pathlib import Path

import yaml

WORKFLOW_PATH = Path(__file__).parents[3] / ".github" / "workflows" / "docker.yml"
MAIN_PUSH_GUARD = "github.event_name == 'push' && github.ref == 'refs/heads/main'"
MAIN_PUSH_EXPRESSION = f"${{{{ {MAIN_PUSH_GUARD} }}}}"
CHECKOUT_ACTION = "actions/checkout@v4"
BUILDX_ACTION = "docker/setup-buildx-action@v3"
BUILD_PUSH_ACTION = "docker/build-push-action@v5"
LOGIN_ACTION = "docker/login-action@v3"
EXPECTED_IMAGE_TAG = "ghcr.io/${{ steps.repo.outputs.name }}/openagent-eval:latest"
CACHE_TO_EXPRESSION = f"${{{{ {MAIN_PUSH_GUARD} && 'type=gha,mode=max' || '' }}}}"
EXPECTED_BUILD_JOB_KEYS = {"runs-on", "permissions", "steps"}
EXPECTED_PERMISSIONS = {"contents": "read", "packages": "write"}
EXPECTED_BUILD_INPUT_KEYS = {"context", "push", "tags"}
EXPECTED_PR_PATHS = {
    "Dockerfile",
    "pyproject.toml",
    "uv.lock",
    "openagent_eval/**",
    ".github/workflows/docker.yml",
}

EXPECTED_STEP_SCHEMA = (
    ("Checkout repository", {"uses": CHECKOUT_ACTION}, {"name", "uses"}),
    ("Set up Docker Buildx", {"uses": BUILDX_ACTION}, {"name", "uses"}),
    (
        "Log in to GHCR",
        {"uses": LOGIN_ACTION},
        {"name", "if", "uses", "with"},
    ),
    (
        "Lowercase repository owner",
        {
            "id": "repo",
            "run": 'echo "name=${GITHUB_REPOSITORY_OWNER@L}" >> "$GITHUB_OUTPUT"',
        },
        {"name", "id", "run"},
    ),
    (
        "Build image for smoke test",
        {
            "uses": BUILD_PUSH_ACTION,
            "with": {
                "context": ".",
                "load": "true",
                "tags": "openagent-eval:smoke-test",
                "cache-from": "type=gha",
                "cache-to": CACHE_TO_EXPRESSION,
            },
        },
        {"name", "uses", "with"},
    ),
    (
        "Check that the image starts",
        {"run": "docker run --rm openagent-eval:smoke-test --version"},
        {"name", "run"},
    ),
    (
        "Build and push",
        {"if": MAIN_PUSH_EXPRESSION, "uses": BUILD_PUSH_ACTION},
        {"name", "if", "uses", "with"},
    ),
)


def _load_workflow() -> dict:
    """Load the workflow without YAML 1.1 coercing GitHub's ``on`` key."""
    with WORKFLOW_PATH.open(encoding="utf-8") as workflow_file:
        return yaml.load(workflow_file, Loader=yaml.BaseLoader)


def _workflow_schema() -> tuple[dict, dict, dict[str, dict]]:
    """Validate the sole build job and return its semantic seven-step schema."""
    workflow = _load_workflow()
    assert isinstance(workflow, dict), "workflow must be a mapping"

    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict), "workflow must define a jobs mapping"
    assert list(jobs) == ["build-and-push"], (
        "workflow must define only the 'build-and-push' Docker job"
    )
    build_job = jobs.get("build-and-push")
    assert isinstance(build_job, dict), (
        "workflow must define the 'build-and-push' Docker job as a mapping"
    )
    assert set(build_job) == EXPECTED_BUILD_JOB_KEYS, (
        "the Docker build job must have only runs-on, permissions, and steps"
    )
    assert build_job.get("if") is None, (
        "the Docker build job must not define a job-level if condition"
    )
    assert build_job.get("runs-on") == "ubuntu-latest", (
        "the Docker build job must run on ubuntu-latest"
    )
    permissions = build_job.get("permissions")
    assert isinstance(permissions, dict), (
        "the Docker build job permissions must be a mapping"
    )
    assert permissions == EXPECTED_PERMISSIONS, (
        "the Docker build job must grant exactly contents: read and packages: write"
    )

    steps = build_job.get("steps")
    assert isinstance(steps, list), "the Docker build job must define steps as a list"
    assert len(steps) == len(EXPECTED_STEP_SCHEMA), (
        "the Docker build job must retain its exact seven-step inventory"
    )

    steps_by_name = {}
    for index, (expected_name, expected_fields, expected_keys) in enumerate(
        EXPECTED_STEP_SCHEMA
    ):
        step = steps[index]
        assert isinstance(step, dict), (
            f"workflow step {index} must be a mapping for {expected_name!r}"
        )
        assert step.get("name") == expected_name, (
            f"workflow step {index} must remain {expected_name!r}"
        )
        assert set(step) == expected_keys, (
            f"workflow step {expected_name!r} must have exactly keys {expected_keys}"
        )
        for field, expected_value in expected_fields.items():
            assert step.get(field) == expected_value, (
                f"workflow step {expected_name!r} must keep {field}={expected_value!r}"
            )
        steps_by_name[expected_name] = step

    return workflow, build_job, steps_by_name


def _build_inputs(build_step: dict) -> dict:
    """Return build inputs, rejecting a malformed action mapping explicitly."""
    inputs = build_step.get("with")
    assert isinstance(inputs, dict), (
        "the Docker build-push step must define with inputs"
    )
    assert set(inputs) == EXPECTED_BUILD_INPUT_KEYS, (
        "the Docker build-push step must define only context, push, and tags"
    )
    return inputs


def test_ghcr_login_is_limited_to_main_push() -> None:
    """Fork pull requests must not log in to the organization GHCR."""
    _, _, steps = _workflow_schema()
    login_step = steps["Log in to GHCR"]

    assert login_step.get("if") == MAIN_PUSH_EXPRESSION, (
        "GHCR login must run only for a push to refs/heads/main"
    )
    assert login_step.get("with") == {
        "registry": "ghcr.io",
        "username": "${{ github.actor }}",
        "password": "${{ secrets.GITHUB_TOKEN }}",
    }, "GHCR login must use the exact GitHub Container Registry credentials"


def test_image_push_is_limited_to_main_push() -> None:
    """Fork pull requests must build without pushing an image."""
    _, _, steps = _workflow_schema()
    push_step = steps["Build and push"]
    inputs = _build_inputs(push_step)

    assert push_step.get("if") == MAIN_PUSH_EXPRESSION, (
        "image publication must run only for a push to refs/heads/main"
    )
    assert inputs.get("push") == "true", "the main-push build must publish the image"
    assert "outputs" not in inputs, (
        "the Docker build action must not define an unguarded registry output"
    )
    assert inputs.get("context") == ".", (
        "the Docker build action must build the checked-out repository context"
    )
    tags = inputs.get("tags")
    assert isinstance(tags, str), "the Docker build action must define image tags"
    assert [line.strip() for line in tags.splitlines() if line.strip()] == [
        EXPECTED_IMAGE_TAG
    ], "the main-push image tag must be the sole expected GHCR tag"


def test_workflow_triggers_include_pull_request_and_main_push() -> None:
    """Docker CI must run for PRs and pushes to the main branch."""
    workflow, _, _ = _workflow_schema()
    triggers = workflow.get("on")

    assert isinstance(triggers, dict), (
        "workflow must define event triggers as a mapping"
    )
    pull_request = triggers.get("pull_request")
    assert isinstance(pull_request, dict), "workflow must run for pull requests"
    assert pull_request.get("branches") == ["main"], (
        "workflow must run for pull requests to main"
    )
    assert set(pull_request) == {"branches", "paths"}, (
        "pull requests must be filtered only by branch and path"
    )
    assert set(pull_request["paths"]) == EXPECTED_PR_PATHS, (
        "pull requests that change an input of the image must build it"
    )
    assert triggers.get("push") == {"branches": ["main"]}, (
        "workflow must retain exactly push branches: [main]"
    )


def test_workflow_has_one_buildx_and_two_docker_build_actions() -> None:
    """Docker CI must have exactly one setup and two build-push actions."""
    _, _, steps = _workflow_schema()

    assert steps["Set up Docker Buildx"]["uses"] == BUILDX_ACTION
    assert steps["Build image for smoke test"]["uses"] == BUILD_PUSH_ACTION
    assert steps["Build and push"]["uses"] == BUILD_PUSH_ACTION


def test_docker_build_step_remains_runnable_for_pull_requests() -> None:
    """The Docker build job and step must not skip pull-request events."""
    _, build_job, steps = _workflow_schema()

    assert build_job.get("if") is None, (
        "the containing Docker build job must remain unconditional so pull requests build"
    )
    for name in ("Build image for smoke test", "Check that the image starts"):
        assert steps[name].get("if") is None, (
            f"{name!r} must remain unconditional so pull requests build"
        )


def test_buildx_setup_remains_runnable_for_pull_requests() -> None:
    """The configured Buildx setup must not skip pull-request events."""
    _, _, steps = _workflow_schema()

    assert steps["Set up Docker Buildx"].get("if") is None, (
        "the Buildx setup step must remain unconditional so pull requests build"
    )


def test_only_main_writes_the_build_cache() -> None:
    """Pull requests read the build cache but must not store their own copy."""
    _, _, steps = _workflow_schema()
    inputs = steps["Build image for smoke test"]["with"]

    assert inputs["cache-from"] == "type=gha"
    assert inputs["cache-to"] == CACHE_TO_EXPRESSION


def test_only_pull_request_runs_are_cancelled() -> None:
    """A merge must not cancel the image build of the merge before it."""
    workflow, _, _ = _workflow_schema()

    assert workflow["concurrency"]["cancel-in-progress"] == (
        "${{ github.event_name == 'pull_request' }}"
    )
