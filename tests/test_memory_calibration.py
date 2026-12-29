import unittest

from nexus.memory.calibration import (
    calibrate_archive,
    evaluate_thresholds,
    score_threshold,
)


class CalibrationScoringTests(unittest.TestCase):
    def test_threshold_metrics_are_computed_from_labeled_pairs(self):
        samples = [
            {"distance": 0.20, "relevant": True},
            {"distance": 0.30, "relevant": True},
            {"distance": 0.80, "relevant": False},
            {"distance": 1.20, "relevant": False},
        ]

        result = score_threshold(samples, 0.30)

        self.assertEqual(result["true_positives"], 2)
        self.assertEqual(result["false_positives"], 0)
        self.assertEqual(result["false_negatives"], 0)
        self.assertEqual(result["true_negatives"], 2)
        self.assertEqual(result["precision"], 1.0)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["f1"], 1.0)

    def test_recommends_a_threshold_that_meets_precision_floor(self):
        samples = [
            {"distance": 0.20, "relevant": True},
            {"distance": 0.30, "relevant": True},
            {"distance": 0.80, "relevant": False},
            {"distance": 1.20, "relevant": False},
        ]
        result = evaluate_thresholds(samples, thresholds=[0.1, 0.3, 0.8, 1.2])

        self.assertTrue(result["meets_precision_floor"])
        self.assertEqual(result["recommended"]["threshold"], 0.3)
        self.assertEqual(result["recommended"]["f1"], 1.0)

    def test_recommendation_preserves_full_precision_boundary(self):
        samples = [
            {"distance": 0.30000001192092896, "relevant": True},
            {"distance": 1.0, "relevant": False},
        ]

        result = evaluate_thresholds(samples, thresholds=[0.30000001192092896])

        self.assertEqual(result["recommended"]["threshold"], 0.30000001192092896)
        rescored = score_threshold(samples, result["recommended"]["threshold"])
        self.assertEqual(rescored["true_positives"], 1)
        self.assertEqual(rescored["recall"], 1.0)

    def test_no_recommendation_when_no_threshold_meets_precision_floor(self):
        samples = [
            {"distance": 0.3, "relevant": False},
            {"distance": 0.4, "relevant": True},
        ]
        result = evaluate_thresholds(samples, thresholds=[0.3, 0.4], min_precision=0.95)

        self.assertFalse(result["meets_precision_floor"])
        self.assertIsNone(result["recommended"])


class FakeMemoryStore:
    def __init__(self):
        # Reports 7 and 8 are intentionally unlabeled and must not count as negative.
        self.records = [{"id": f"report-{i}"} for i in range(9)]

    def list_approved_memories(self):
        return self.records

    def query_memories(self, query_text, n_results, max_distance, approved_only):
        self.assert_query_contract(n_results, max_distance, approved_only)
        return [
            {"id": f"report-{i}", "distance": distance, "document": "sample"}
            for i, distance in enumerate([0.1, 0.2, 0.3, 0.7, 0.8, 1.1, 1.2, 1.3, 1.4])
        ]

    @staticmethod
    def assert_query_contract(n_results, max_distance, approved_only):
        assert n_results == 9
        assert max_distance is None
        assert approved_only is True


class ArchiveCalibrationTests(unittest.TestCase):
    def test_unlabeled_reports_are_ignored_during_calibration(self):
        store = FakeMemoryStore()
        cases = [
            {
                "name": "case-a",
                "query": "topic a",
                "relevant_memory_ids": ["report-0", "report-1"],
                "irrelevant_memory_ids": ["report-2", "report-3", "report-4", "report-5", "report-6"],
            },
            {
                "name": "case-b",
                "query": "topic b",
                "relevant_memory_ids": ["report-0", "report-1"],
                "irrelevant_memory_ids": ["report-2", "report-3", "report-4", "report-5", "report-6"],
            },
            {
                "name": "case-c",
                "query": "topic c",
                "relevant_memory_ids": ["report-0", "report-1"],
                "irrelevant_memory_ids": ["report-2", "report-3", "report-4", "report-5", "report-6"],
            },
        ]

        result = calibrate_archive(store, cases=cases, min_precision=0.9)

        self.assertTrue(result["enough_data"])
        self.assertEqual(result["sample_pairs"], 21)
        self.assertEqual(result["positive_pairs"], 6)
        self.assertEqual(result["negative_pairs"], 15)
        self.assertEqual(result["unlabeled_reports_ignored"], 2)
        self.assertEqual(len(result["completed_cases"]), 3)

    def test_missing_relevant_memory_skips_case(self):
        store = FakeMemoryStore()
        cases = [
            {
                "name": "missing",
                "query": "topic",
                "relevant_memory_ids": ["not-in-archive"],
                "irrelevant_memory_ids": ["report-2"],
            }
        ]

        result = calibrate_archive(store, cases=cases)

        self.assertFalse(result["enough_data"])
        self.assertEqual(result["sample_pairs"], 0)
        self.assertEqual(len(result["skipped_cases"]), 1)

    def test_overlapping_labels_skip_case(self):
        store = FakeMemoryStore()
        cases = [
            {
                "name": "overlap",
                "query": "topic",
                "relevant_memory_ids": ["report-0"],
                "irrelevant_memory_ids": ["report-0", "report-2"],
            }
        ]

        result = calibrate_archive(store, cases=cases)

        self.assertEqual(result["sample_pairs"], 0)
        self.assertIn("overlapping_labels", result["skipped_cases"][0])


if __name__ == "__main__":
    unittest.main()
