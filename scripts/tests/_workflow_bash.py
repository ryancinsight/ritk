"""Select the workflow's own Bash for nested subprocess fixtures."""

import os
import shutil


def workflow_bash():
    """Use the explicit executable when CI selected one; otherwise search PATH."""
    return os.environ.get("RITK_TEST_BASH") or shutil.which("bash")
