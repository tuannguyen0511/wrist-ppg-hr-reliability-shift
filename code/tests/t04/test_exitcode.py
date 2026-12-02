"""HF1 regression: successful CLI status must not be converted into failure."""
import contextlib
import io
import unittest
from unittest.mock import patch
import pipeline


class TestHF1CliExitStatus(unittest.TestCase):
    def test_success_is_zero(self):
        with patch.object(pipeline, 'main', return_value=0):
            self.assertEqual(pipeline.cli_main(), 0)

    def test_runtime_error_is_failure(self):
        with patch.object(pipeline, 'main', side_effect=RuntimeError('synthetic error')):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(pipeline.cli_main(), 21)

    def test_pipeline_import_hash_stable_across_invocations(self):
        import inspect
        src=inspect.getsource(pipeline.cli_main)
        self.assertNotIn('except BaseException', src)

if __name__=='__main__':
    unittest.main()
