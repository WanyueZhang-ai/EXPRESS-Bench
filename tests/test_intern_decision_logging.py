import logging
import tempfile
import unittest
from pathlib import Path


class InternDecisionLoggingTests(unittest.TestCase):
    def test_worker_logger_writes_to_intern_decision_log(self):
        from InternDecision_scripts.run_intern_decision import configure_worker_logging

        with tempfile.TemporaryDirectory() as temp:
            configure_worker_logging(Path(temp), append_trace=False)
            logging.info("diagnostic record")
            for handler in logging.getLogger().handlers:
                handler.flush()
            payload = (Path(temp) / "intern_decision.log").read_text(encoding="utf-8")
        self.assertIn("diagnostic record", payload)
