import contextlib
import unittest
from io import StringIO

from rebuild_compare.__main__ import COMMANDS
from rebuild_compare.audit import validate
from rebuild_compare.paths import PACKAGE


class Snapshot(unittest.TestCase):
    def test_results(self):
        with contextlib.redirect_stdout(StringIO()):
            self.assertAlmostEqual(validate(), 1 - 0.8398 / 2.4622, places=6)

    def test_command_paths(self):
        for name, module in COMMANDS.items():
            self.assertTrue((PACKAGE / (module.replace(".", "/") + ".py")).is_file(), name)
