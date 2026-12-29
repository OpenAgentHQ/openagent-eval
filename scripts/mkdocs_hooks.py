"""MkDocs hooks for the documentation site."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any


def on_post_build(config: Any, **_kwargs: Any) -> None:
    """Publish the repository's llms.txt at the site root."""
    source = Path(config["config_file_path"]).parent / "llms.txt"
    shutil.copyfile(source, Path(config["site_dir"]) / "llms.txt")
