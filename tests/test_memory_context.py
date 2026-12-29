import unittest

from nexus.memory.context import format_memory_context


class MemoryContextTests(unittest.TestCase):
    def test_formats_memory_id_and_report_content(self):
        context = format_memory_context(
            [
                {
                    "id": "task-123",
                    "document": "Prior electricity forecasting report.",
                    "metadata": {"user_request": "Research electricity forecasting"},
                    "distance": 0.42,
                }
            ]
        )

        self.assertIn("task-123", context)
        self.assertIn("Prior electricity forecasting report.", context)
        self.assertIn("Research electricity forecasting", context)
        self.assertIn("0.4200", context)

    def test_empty_memory_list_returns_explicit_fallback(self):
        self.assertIn("No relevant approved memories", format_memory_context([]))

    def test_memory_context_is_bounded(self):
        context = format_memory_context(
            [
                {
                    "id": "large-memory",
                    "document": "A" * 10000,
                    "metadata": {},
                    "distance": 0.5,
                }
            ],
            max_total_chars=500,
            max_per_memory_chars=400,
        )
        self.assertLessEqual(len(context), 500)
        self.assertIn("truncated", context)


if __name__ == "__main__":
    unittest.main()
