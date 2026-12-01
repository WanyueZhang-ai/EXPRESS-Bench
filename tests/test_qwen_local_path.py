"""The Qwen backend accepts a local checkpoint path override."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class QwenLocalPathTests(unittest.TestCase):
    def test_qwen35_checkpoint_path_uses_environment_override(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, QWEN3_5_MODEL_PATH=directory)
            result = subprocess.run(
                [sys.executable, "-c", "from gpt import QWEN3_5_MODEL_PATH; print(QWEN3_5_MODEL_PATH)"],
                cwd=Path(__file__).resolve().parents[1],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout.strip(), directory)


if __name__ == "__main__":
    unittest.main()
