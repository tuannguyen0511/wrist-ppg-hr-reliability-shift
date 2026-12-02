"""T03B-HF1 static regressions for the dedicated T03 virtual environment."""
import pathlib
import unittest

RUN = pathlib.Path(__file__).resolve().parents[2] / "run_t03b.sh"

class TestHF1Runner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = RUN.read_text(encoding="utf-8")

    def test_venv_selected(self):
        self.assertIn('PY="$HOME/.venvs/nchu_5090_a01_t03/Scripts/python.exe"', self.runner)
        self.assertNotIn('PY="$HOME/AppData/Local/Programs/Python/Python311/python.exe"', self.runner)

    def test_lock_protection_present(self):
        self.assertIn('T03B_FROZEN_T03_RECHECK_PASS', self.runner)
        self.assertIn('T03B_HF1_POST_TORCH_ENV_LOCK_PASS', self.runner)
        self.assertIn('T03B_T03_ENV_LOCK_PASS', self.runner)

    def test_no_scientific_redefinition(self):
        self.assertIn('sha256sum -c "$PKG/configs/T03_FROZEN_SHA256SUMS.txt"', self.runner)
        self.assertIn('"$PY" -u "$ROOT/src/t03b/pipeline.py"', self.runner)

if __name__ == '__main__':
    unittest.main()
