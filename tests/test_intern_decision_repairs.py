import logging
import tempfile
import unittest
from pathlib import Path


class InternDecisionRepairTests(unittest.TestCase):
    def test_path_increment_uses_observed_translation_only_for_stepped_actions(self):
        from InternDecision_scripts.action_executor import path_increment

        self.assertAlmostEqual(path_increment("move_forward", [0, 0, 0], [0.25, 0, 0], stepped=True), 0.25)
        self.assertEqual(path_increment("move_forward", [0, 0, 0], [0, 0, 0], stepped=True), 0.0)
        self.assertEqual(path_increment("move_forward", [0, 0, 0], [0.25, 0, 0], stepped=False), 0.0)

    def test_trace_includes_object_count_without_serializing_objects(self):
        from InternDecision_scripts.decision_router import RouterDecision, decision_to_trace

        decision = RouterDecision(
            action="fbe",
            target_id="fbe_0",
            fallback=False,
            state={"map": {"goe_candidates": [], "fbe_candidates": [{"id": "fbe_0"}]}, "objects": [{"id": "object_3"}]},
        )
        trace = decision_to_trace(decision, question_index=0, step=1, seed=42)
        self.assertEqual(trace["evidence_summary"], {"object_count": 1})
        self.assertNotIn("objects", trace)

    def test_worker_logger_writes_to_intern_decision_log(self):
        from InternDecision_scripts.run_intern_decision import configure_worker_logging

        with tempfile.TemporaryDirectory() as temp:
            configure_worker_logging(Path(temp), append_trace=False)
            logging.info("diagnostic record")
            for handler in logging.getLogger().handlers:
                handler.flush()
            payload = (Path(temp) / "intern_decision.log").read_text(encoding="utf-8")
        self.assertIn("diagnostic record", payload)
