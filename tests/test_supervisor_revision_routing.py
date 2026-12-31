import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from nexus.agents.reviewer import ReviewerDecision
from nexus.agents.supervisor import SupervisorDecision, select_next_route
from nexus.graph.builder import compile_nexus_graph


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

    def test_checkpointed_graph_runs_both_specialists_after_rejection(self):
        """Exercise real graph nodes/checkpoints while replacing only model calls."""
        reviewer_feedback = (
            "Add seasonal-naive, ARIMA and ETS baselines; prevent lag leakage; "
            "use rolling-origin validation; include WAPE and MASE."
        )
        researcher_prompts = []
        analyst_prompts = []
        reviewer_prompts = []
        reviewer_decisions = [
            ReviewerDecision(
                review_status="needs_revision",
                feedback=reviewer_feedback,
                consolidated_report="Initial report requires revision.",
            ),
            ReviewerDecision(
                review_status="approved",
                feedback="The revised report addresses all requested corrections.",
                consolidated_report="Final approved report with baselines, leakage controls, "
                "rolling-origin validation, WAPE and MASE.",
            ),
        ]

        def prompt_text(value):
            return value.to_string()

        def supervisor_response(_value):
            # The production supervisor's routing helper is deterministic; the
            # structured model supplies the plan and rationale only.
            return SupervisorDecision(
                reasoning="Follow the next deterministic workflow step.",
                execution_plan=["Research", "Analyze", "Review"],
                next_agent="reviewer",
            )

        def researcher_response(value):
            rendered = prompt_text(value)
            researcher_prompts.append(rendered)
            if "Add seasonal-naive, ARIMA and ETS baselines" in rendered:
                return AIMessage(
                    content=(
                        "Revised researcher briefing: seasonal-naive, ARIMA and ETS "
                        "baselines; lag features use only information available at "
                        "forecast time; evaluate with rolling-origin validation; "
                        "report WAPE and MASE."
                    )
                )
            return AIMessage(content="Initial researcher briefing.")

        def analyst_response(value):
            rendered = prompt_text(value)
            analyst_prompts.append(rendered)
            if "Add seasonal-naive, ARIMA and ETS baselines" in rendered:
                self.assertIn("Revised researcher briefing", rendered)
                return AIMessage(
                    content=(
                        "Revised analyst findings: compare ML against seasonal-naive, "
                        "ARIMA and ETS; construct lags without future information; "
                        "use chronological rolling-origin splits; include WAPE and MASE."
                    )
                )
            return AIMessage(content="Initial analyst findings.")

        def reviewer_response(value):
            rendered = prompt_text(value)
            reviewer_prompts.append(rendered)
            self.assertTrue(reviewer_decisions, "Reviewer was called more than twice.")
            return reviewer_decisions.pop(0)

        class StubChatModel:
            def __init__(self, response_fn, structured_fn=None):
                self.response_fn = response_fn
                self.structured_fn = structured_fn

            def __call__(self, value):
                return self.response_fn(value)

            def with_structured_output(self, _schema):
                if self.structured_fn is None:
                    raise AssertionError("Structured output was not configured for this stub.")
                return self.structured_fn

        def make_model(response_fn, structured_fn=None):
            return StubChatModel(response_fn, structured_fn)

        supervisor_model = make_model(
            lambda _value: AIMessage(content="unused"),
            supervisor_response,
        )
        researcher_model = make_model(researcher_response)
        analyst_model = make_model(analyst_response)
        reviewer_model = make_model(
            lambda _value: AIMessage(content="unused"),
            reviewer_response,
        )

        with (
            patch("nexus.agents.supervisor.ChatGoogleGenerativeAI", return_value=supervisor_model),
            patch("nexus.agents.researcher.ChatGoogleGenerativeAI", return_value=researcher_model),
            patch("nexus.agents.analyst.ChatGoogleGenerativeAI", return_value=analyst_model),
            patch("nexus.agents.reviewer.ChatGoogleGenerativeAI", return_value=reviewer_model),
        ):
            graph = compile_nexus_graph("stub-model")

        config = {
            "configurable": {"thread_id": "reviewer-revision-regression"},
            "recursion_limit": 30,
        }
        initial_state = {
            "user_request": "Explain machine learning for electricity load forecasting.",
            "messages": [],
            "execution_plan": [],
            "current_agent": "supervisor",
            "agent_outputs": {},
            "completed_agents": [],
            "pending_tasks": [],
            "task_status": {"overall": "RUNNING"},
            "review_status": "pending",
            "human_feedback": "Include statistical baselines and safe time-series validation.",
            "reviewer_feedback": None,
            "revision_stage": "",
            "revision_count": 0,
            "execution_log": [],
            "final_report": None,
            "memory_context": "No prior memory.",
            "retrieved_memories": [],
        }

        # First pass runs Researcher and Analyst, then pauses immediately before Reviewer.
        graph.invoke(initial_state, config=config)
        first_checkpoint = graph.get_state(config)
        self.assertEqual(tuple(first_checkpoint.next), ("reviewer",))
        self.assertEqual(len(reviewer_prompts), 0)

        # Run the first review. It rejects, then the same invocation must run
        # revised Researcher and Analyst before pausing at the second review.
        graph.invoke(None, config=config)
        second_checkpoint = graph.get_state(config)
        self.assertEqual(tuple(second_checkpoint.next), ("reviewer",))
        revised_state = second_checkpoint.values
        self.assertEqual(revised_state["review_status"], "pending")
        self.assertEqual(revised_state["revision_count"], 1)
        self.assertEqual(revised_state["revision_stage"], "")
        self.assertEqual(len(reviewer_prompts), 1)
        self.assertEqual(len(researcher_prompts), 2)
        self.assertEqual(len(analyst_prompts), 2)
        self.assertIn(reviewer_feedback, researcher_prompts[1])
        self.assertIn(reviewer_feedback, analyst_prompts[1])
        self.assertIn("Revised researcher briefing", analyst_prompts[1])

        # The second review sees both revised outputs and the previous feedback,
        # then approves and ends the graph.
        graph.invoke(None, config=config)
        final_checkpoint = graph.get_state(config)
        final_state = final_checkpoint.values
        self.assertEqual(tuple(final_checkpoint.next), ())
        self.assertEqual(final_state["review_status"], "approved")
        self.assertIn("Final approved report", final_state["final_report"])
        self.assertEqual(len(reviewer_prompts), 2)
        self.assertIn(reviewer_feedback, reviewer_prompts[1])
        self.assertIn("Revised researcher briefing", reviewer_prompts[1])
        self.assertIn("Revised analyst findings", reviewer_prompts[1])
        self.assertEqual(
            final_state["human_feedback"],
            initial_state["human_feedback"],
            "Reviewer feedback must not overwrite the original human guidance.",
        )
        agent_order = []
        for entry in final_state["execution_log"]:
            if "Researcher agent completed" in entry:
                agent_order.append("researcher")
            elif "Analyst agent completed" in entry:
                agent_order.append("analyst")
            elif "Reviewer completed quality review." in entry:
                agent_order.append("reviewer")
        self.assertEqual(
            agent_order,
            ["researcher", "analyst", "reviewer", "researcher", "analyst", "reviewer"],
        )
        self.assertTrue(
            any("Reviewer completed quality review. Status: needs_revision." in entry
                for entry in final_state["execution_log"])
        )
        self.assertTrue(
            any("Reviewer completed quality review. Status: approved." in entry
                for entry in final_state["execution_log"])
        )


if __name__ == "__main__":
    unittest.main()
