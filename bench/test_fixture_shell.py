import unittest

from bench.fixture_shell import replacement


class TestFixtureShell(unittest.TestCase):
    def test_literal_data(self):
        for start in ["cat > solution.py <<'PY'", 'cat <<"PY" > ./solution.py', r"cat >'solution.py' <<\PY"]:
            source = 'def value():\n    return "$(unexpanded)"\n'
            self.assertEqual(replacement(start + "\n" + source + "PY\n"), source)

    def test_reject_other_commands(self):
        for command in [
            "cat > ../solution.py <<'PY'\nx\nPY",
            "cat > solution.py <<PY\nx\nPY",
            "cat > solution.py <<'PY'\nx\nPY\ny\nPY",
            "cat > solution.py <<'PY'\nx\nPY\necho extra",
            "pwd",
            "",
        ]:
            with self.assertRaises(ValueError):
                replacement(command)
