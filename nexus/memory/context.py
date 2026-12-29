from typing import Any, Dict, List


def format_memory_context(
    memories: List[Dict[str, Any]],
    max_total_chars: int = 9000,
    max_per_memory_chars: int = 3500,
) -> str:
    """Format retrieved reports for agent prompts with strict size limits."""
    if not memories:
        return "No relevant approved memories were retrieved for this mission."

    sections = []
    remaining = max(0, int(max_total_chars))
    report_prefix = "\nApproved report content:\n"
    truncation_marker = "\n[Memory content truncated for prompt size.]"

    for index, memory in enumerate(memories, start=1):
        if remaining <= 0:
            break

        document = str(memory.get("document") or "").strip()
        if not document:
            continue

        memory_id = str(memory.get("id") or "unknown")
        metadata = memory.get("metadata") or {}
        original_request = str(metadata.get("user_request") or "").strip()
        distance = memory.get("distance")
        header = f"Memory {index} (ID: {memory_id})"
        if original_request:
            header += f"\nOriginal mission: {original_request[:300]}"
        if distance is not None:
            header += f"\nChroma distance: {distance:.4f} (smaller is closer)"

        document_budget = max(0, remaining - len(header) - len(report_prefix))
        document_limit = min(max(0, int(max_per_memory_chars)), document_budget)
        if document_limit <= 0:
            break

        if len(document) > document_limit:
            if document_limit > len(truncation_marker):
                clipped_document = (
                    document[: document_limit - len(truncation_marker)]
                    + truncation_marker
                )
            else:
                clipped_document = document[:document_limit]
        else:
            clipped_document = document

        section = f"{header}{report_prefix}{clipped_document}"
        sections.append(section)
        remaining -= len(section)

    return "\n\n---\n\n".join(sections) or (
        "No usable approved memory content was available for this mission."
    )
