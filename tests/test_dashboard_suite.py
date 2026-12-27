"""$MYTH_OF_ER_HOME: one directory for a whole installation (dashboard/suite.py), so that the quick start can be rehearsed
on the machine and in the account in use."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, procs, registry, suite  # noqa: E402
import aot_install  # noqa: E402

VARIABLES = ("MYTH_OF_ER_HOME", "ANANKE_HOME", "MOIRAE_PATH", "MOIRAI_PATH")


def environment(**values):
    cleaned = {k: v for k, v in os.environ.items() if k not in VARIABLES}
    cleaned.update(values)
    return mock.patch.dict(os.environ, cleaned, clear=True)


class SuiteHomeTest(unittest.TestCase):
    def test_the_trees_are_under_the_suite_home_when_it_is_set_and_under_the_home_when_not(self):
        with environment():
            self.assertIsNone(suite.home())
            self.assertEqual(registry.home(), Path.home() / ".ananke")
            self.assertEqual(api.default_install(), {"moirae": Path.home() / ".moirae", "moirai": Path.home() / ".moirai"})
        with environment(MYTH_OF_ER_HOME="/tmp/er//"):
            self.assertEqual(suite.home(), Path("/tmp/er"))
            self.assertEqual(registry.home(), Path("/tmp/er/.ananke"))
            self.assertEqual(api.default_install(), {"moirae": Path("/tmp/er/.moirae"), "moirai": Path("/tmp/er/.moirai")})
            self.assertEqual(api.installations()["default"]["moirai"], Path("/tmp/er/.moirai"))
        with environment(MYTH_OF_ER_HOME=""):
            self.assertIsNone(suite.home())

    def test_the_specific_variables_and_arguments_win(self):
        with environment(MYTH_OF_ER_HOME="/tmp/er", ANANKE_HOME="/tmp/elsewhere/ananke"):
            self.assertEqual(registry.home(), Path("/tmp/elsewhere/ananke"))
            self.assertEqual(api.default_install("/tmp/given"), {"moirae": Path("/tmp/given/.moirae"),
                                                                 "moirai": Path("/tmp/given/.moirai")})
            # the default installation follows the suite home only: MOIRAE_PATH names a gateway's tree, not the default
        with environment(MYTH_OF_ER_HOME="/tmp/er", MOIRAE_PATH="/tmp/sandbox/moirae"):
            self.assertEqual(api.default_install()["moirae"], Path("/tmp/er/.moirae"))

    def test_a_relative_suite_home_is_refused_and_not_replaced_by_the_home(self):
        with environment(MYTH_OF_ER_HOME="er"):
            with self.assertRaises(suite.SuiteHomeError):
                suite.home()
            with self.assertRaisesRegex(registry.RegistryError, "MYTH_OF_ER_HOME must be an absolute path"):
                registry.home()
            with self.assertRaisesRegex(registry.RegistryError, "MYTH_OF_ER_HOME must be an absolute path"):
                api.default_install()

    def test_the_installer_puts_the_weights_in_the_same_tree(self):
        with environment():
            self.assertEqual(aot_install.default_prefix(), Path("~/.moirae"))
        with environment(MYTH_OF_ER_HOME="/tmp/er"):
            self.assertEqual(aot_install.default_prefix(), Path("/tmp/er/.moirae"))
        with environment(MYTH_OF_ER_HOME="/tmp/er", MOIRAE_PATH="/tmp/sandbox/moirae"):
            self.assertEqual(aot_install.default_prefix(), Path("/tmp/sandbox/moirae"))

    def test_a_process_started_under_a_suite_home_belongs_to_the_installation_of_that_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            one, two = Path(directory) / "one", Path(directory) / "two"
            for suite_home in (one, two):
                (suite_home / ".moirae" / "session").mkdir(parents=True)
            rows = [(1, 0, 100, "01:00", "/x/moirai --port 1"), (2, 0, 200, "01:00", "/x/moirai --port 2"),
                    (3, 0, 300, "01:00", "/x/moirai --port 3")]
            environments = {1: {"MYTH_OF_ER_HOME": str(one)}, 2: {"MYTH_OF_ER_HOME": str(two) + "/"}, 3: {}}
            installations = {"default": {"moirae": one / ".moirae", "moirai": one / ".moirai"},
                             "other": {"moirae": two / ".moirae", "moirai": two / ".moirai"}}
            with mock.patch.object(procs, "_ps", return_value=rows), \
                    mock.patch.object(procs, "_environment", side_effect=lambda pid: environments[pid]):
                result = procs.snapshot(installations, measure=False)
        self.assertEqual([r["pid"] for r in result["default"]["roots"]], [1, 3], "its own, and one with no tree named")
        self.assertEqual([r["pid"] for r in result["other"]["roots"]], [2])

    def test_the_environment_of_a_process_includes_the_suite_home(self):
        completed = mock.Mock(stdout="/x/moirai --port 1 MYTH_OF_ER_HOME=/tmp/er MOIRAI_PATH=/tmp/er/.moirai HOME=/Users/x")
        with mock.patch.object(procs.subprocess, "run", return_value=completed):
            self.assertEqual(procs._environment(1), {"MYTH_OF_ER_HOME": "/tmp/er", "MOIRAI_PATH": "/tmp/er/.moirai"})


if __name__ == "__main__":
    unittest.main()
