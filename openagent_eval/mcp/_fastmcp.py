"""Import FastMCP without the settings it would read from the project.

FastMCP loads ``.env`` from the current directory when it is imported, and fails
if it can't read that file. The file belongs to the user's project, not to us.
"""

import os

_ENV_FILE = "FASTMCP_ENV_FILE"

_chosen_by_user = _ENV_FILE in os.environ
os.environ.setdefault(_ENV_FILE, "")
try:
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError
finally:
    # Evaluations inherit this environment.
    if not _chosen_by_user:
        del os.environ[_ENV_FILE]

__all__ = ["FastMCP", "ToolError"]
