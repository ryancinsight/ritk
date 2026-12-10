"""Regression coverage for selecting an exact Bash executable in CI."""

import unittest
from unittest.mock import patch

from _workflow_bash import workflow_bash


class WorkflowBashTests(unittest.TestCase):
    def test_explicit_executable_wins_over_path(self):
        git_bash = r"C:\Program Files\Git\usr\bin\bash.exe"
        with patch.dict("os.environ", {"RITK_TEST_BASH": git_bash}), patch(
            "_workflow_bash.shutil.which", return_value=r"C:\Windows\System32\bash.exe"
        ) as which:
            self.assertEqual(workflow_bash(), git_bash)
            which.assert_not_called()

    def test_without_an_override_search_path_is_used(self):
        with patch.dict("os.environ", {"RITK_TEST_BASH": ""}), patch(
            "_workflow_bash.shutil.which", return_value="/bin/bash"
        ) as which:
            self.assertEqual(workflow_bash(), "/bin/bash")
            which.assert_called_once_with("bash")
