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

        available_for_document = min(
            int(max_per_memory_chars),
            max(0, remaining - len(header) - 20),
        )
        if available_for_document <= 0:
            break

        clipped_document = document[:available_for_document]
        if len(document) > len(clipped_document):
            clipped_document += "\n[Memory content truncated for prompt size.]"

        section = f"{header}\nApproved report content:\n{clipped_document}"
        if len(section) > remaining:
            section = section[:remaining]
        sections.append(section)
        remaining -= len(section)

    return "\n\n---\n\n".join(sections) or (
        "No usable approved memory content was available for this mission."
    )
