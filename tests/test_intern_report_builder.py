import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / 'tools'))

from build_intern_analysis_html import diagnose_direct_zero_paths, diagnose_invalid_targets, metric_summary


class ReportBuilderTests(unittest.TestCase):
    def test_metric_summary_uses_eac_and_path_efficiency(self):
        rows = [
            {'EAC': '1,5', 'path_len': 10.0, 'geodesic_distance': 5.0, 'goal_dis': 2.0},
            {'EAC': '0.5,4', 'path_len': 4.0, 'geodesic_distance': 8.0, 'goal_dis': float('inf')},
        ]
        result = metric_summary(rows)
        self.assertEqual(result['C'], 70.0)
        self.assertEqual(result['C_star'], 90.0)
        self.assertEqual(result['E_path'], 45.0)
        self.assertEqual(result['d_T'], 2.0)
        self.assertEqual(result['NPL'], 0.75)

    def test_invalid_target_rate_is_grouped_by_candidate_availability(self):
        traces = [
            {'candidate_ids': {'goe': ['goe_0'], 'fbe': ['fbe_0']}, 'fallback_reason': 'invalid_target'},
            {'candidate_ids': {'goe': [], 'fbe': ['fbe_0']}, 'fallback_reason': 'invalid_target'},
            {'candidate_ids': {'goe': ['goe_0'], 'fbe': ['fbe_0']}, 'fallback_reason': None},
        ]
        result = diagnose_invalid_targets(traces)
        self.assertEqual(result['both']['total'], 2)
        self.assertEqual(result['both']['invalid_target'], 1)
        self.assertEqual(result['fbe_only']['invalid_target'], 1)

    def test_zero_path_diagnosis_distinguishes_no_forward_from_collision(self):
        rows = {1: {'path_len': 0.0}, 2: {'path_len': 0.0}}
        traces = {
            1: [{'action': 'turn_left', 'transition': {'stepped': True, 'collided': False}}],
            2: [{'action': 'move_forward', 'transition': {'stepped': True, 'collided': True}}],
        }
        result = diagnose_direct_zero_paths(rows, traces)
        self.assertEqual(result['zero_path'], 2)
        self.assertEqual(result['no_forward'], 1)
        self.assertEqual(result['collision_only'], 1)


if __name__ == '__main__':
    unittest.main()
