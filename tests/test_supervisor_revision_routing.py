import unittest

from nexus.agents.supervisor import select_next_route


class SupervisorRevisionRoutingTests(unittest.TestCase):
    def test_initial_workflow_runs_researcher_then_analyst_then_reviewer(self):
        self.assertEqual(select_next_route("pending", []), ("researcher", ""))
        self.assertEqual(
            select_next_route("pending", ["researcher"]),
            ("analyst", ""),
        )
        self.assertEqual(
            select_next_route("pending", ["researcher", "analyst"]),
            ("reviewer", ""),
        )

    def test_rejected_report_starts_a_full_revision_cycle(self):
        # Even if both specialists and Reviewer completed a previous pass,
        # a rejection must start a fresh Researcher -> Analyst -> Reviewer cycle.
        self.assertEqual(
            select_next_route(
                "needs_revision",
                ["researcher", "analyst", "reviewer"],
            ),
            ("researcher", "researcher"),
        )

    def test_analyst_runs_after_revised_researcher_before_reviewer(self):
        self.assertEqual(
            select_next_route(
                "pending",
                ["researcher", "analyst", "reviewer"],
                revision_stage="researcher",
            ),
            ("analyst", "analyst"),
        )
        self.assertEqual(
            select_next_route(
                "pending",
                ["researcher", "analyst", "reviewer"],
                revision_stage="analyst",
            ),
            ("reviewer", ""),
        )

    def test_approved_report_ends_workflow(self):
        self.assertEqual(
            select_next_route(
                "approved",
                ["researcher", "analyst", "reviewer"],
            ),
            ("__end__", ""),
        )


if __name__ == "__main__":
    unittest.main()
