import hmac
import json
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "chroma_db"
_MEMORY_SEED_LOCK = threading.Lock()

st.set_page_config(
    page_title="NEXUS | AI Workbench",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_deployment_secrets() -> None:
    """Load supported Streamlit secrets into the environment without overwriting env vars."""
    secret_names = (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "CHROMA_HOST",
        "CHROMA_PORT",
        "CHROMA_SSL",
        "CHROMA_AUTH_TOKEN",
        "CHROMA_REQUIRE_AUTH",
        "CHROMA_REQUEST_TIMEOUT_SECONDS",
        "CHROMA_TENANT",
        "CHROMA_DATABASE",
        "NEXUS_CHROMA_PATH",
        "NEXUS_MEMORY_MAX_DISTANCE",
        "NEXUS_GEMINI_MODEL",
        "NEXUS_ADMIN_TOKEN",
    )
    for name in secret_names:
        if os.getenv(name):
            continue
        try:
            value = st.secrets.get(name)
        except Exception:
            value = None
        if value is not None and str(value).strip():
            os.environ[name] = str(value)

    if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]


load_deployment_secrets()


def get_session_owner_id() -> str:
    """Create a private, unpredictable owner key for this Streamlit browser session."""
    owner_id = st.session_state.get("nexus_session_owner_id")
    if not isinstance(owner_id, str) or len(owner_id) < 32:
        owner_id = secrets.token_urlsafe(32)
        st.session_state["nexus_session_owner_id"] = owner_id
    return owner_id


def is_admin_authorized(candidate: str) -> bool:
    """Validate the admin secret on the server before exposing archive write actions."""
    expected = os.getenv("NEXUS_ADMIN_TOKEN", "")
    if len(expected) < 24 or not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def clear_calibration_result() -> None:
    st.session_state.pop("nexus_calibration_result", None)


from nexus.graph.builder import compile_nexus_graph
from nexus.memory.calibration import calibrate_archive
from nexus.memory.vector_store import (
    NexusMemoryStore,
    get_approved_memory_max_distance,
)
from nexus.workers.task_manager import NexusTaskManager


st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp { background: #0b1020; }
      [data-testid="stSidebar"] { background: #10182a; }
      [data-testid="stMetric"] {
        background: #121d33; border: 1px solid #263653;
        padding: 12px; border-radius: 12px;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #263653;
        border-radius: 14px;
      }
      .nexus-kicker {
        color: #8da7d8; font-size: .78rem; font-weight: 700;
        letter-spacing: .12em; text-transform: uppercase;
      }
      .nexus-subtitle { color: #b9c7df; font-size: 1.05rem; }
      .nexus-step {
        background: #121d33; border: 1px solid #263653;
        border-radius: 12px; padding: 14px; min-height: 126px;
      }
      .nexus-step-number { color: #90aee8; font-size: .78rem; font-weight: 700; }
      .nexus-step-title { color: #f3f6fc; font-size: 1rem; font-weight: 700; margin: 5px 0; }
      .nexus-step-copy { color: #b9c7df; font-size: .88rem; }
      .nexus-muted { color: #aab8d0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_task_manager() -> NexusTaskManager:
    return NexusTaskManager()


@st.cache_resource(show_spinner=False)
def get_memory_store() -> NexusMemoryStore:
    """Connect to Chroma and add only starter report IDs that are still missing."""
    store = NexusMemoryStore(persist_dir=str(DATA_DIR))
    store.seeded_count = 0
    seed_path = ROOT / "data" / "approved_reports_seed.json"
    if seed_path.exists():
        try:
            payload = json.loads(seed_path.read_text(encoding="utf-8"))
            records = payload.get("records", []) if isinstance(payload, dict) else []
            with _MEMORY_SEED_LOCK:
                store.seeded_count = store.seed_missing_approved_memories(records)
        except Exception as exc:
            store.seed_warning = str(exc)
    return store


@st.cache_resource(show_spinner=False)
def get_graph(model_name: str):
    return compile_nexus_graph(model_name)


def get_active_memory_threshold() -> float:
    override = st.session_state.get("nexus_memory_threshold_override")
    if override is not None:
        try:
            value = float(override)
            if value >= 0:
                return value
        except (TypeError, ValueError):
            pass
    return get_approved_memory_max_distance()


def make_graph_config(task_id: str, recursion_limit: int) -> dict[str, Any]:
    return {"configurable": {"thread_id": task_id}, "recursion_limit": int(recursion_limit)}


def get_snapshot_state(graph: Any, config: dict[str, Any], fallback: Any = None):
    snapshot = graph.get_state(config)
    state = snapshot.values if snapshot and snapshot.values else fallback or {}
    next_nodes = tuple(snapshot.next or ()) if snapshot else ()
    return state, next_nodes


def retrieve_memory_context(prompt: str) -> tuple[list[dict[str, Any]], str]:
    """Retrieve only close matches from reviewer-approved report memories."""
    memories = get_memory_store().query_memories(
        prompt,
        n_results=3,
        max_distance=get_active_memory_threshold(),
        approved_only=True,
    )
    if not memories:
        return [], "No relevant approved memories retrieved."

    context_parts = []
    for index, item in enumerate(memories, start=1):
        metadata = item.get("metadata") or {}
        task_id = metadata.get("task_id") or item.get("id", "unknown")
        context_parts.append(
            f"[Memory {index} | task_id={task_id} | distance={item.get('distance')}]\n"
            f"{str(item.get('document') or '')[:4000]}"
        )
    return memories, "\n\n---\n\n".join(context_parts)


def save_report_memory(task_id: str, report: str, model_name: str) -> None:
    if not report:
        return
    get_memory_store().save_memory(
        doc_id=task_id,
        document=report,
        metadata={
            "task_id": task_id,
            "model": model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "type": "approved_final_report",
        },
    )


def update_after_graph_run(
    manager: NexusTaskManager,
    task_id: str,
    graph: Any,
    config: dict[str, Any],
    fallback_state: Any,
    elapsed_this_run: float,
    owner_id: str,
):
    state, next_nodes = get_snapshot_state(graph, config, fallback_state)
    current = manager.get_task(task_id, owner_id=owner_id) or {}
    previous_result = current.get("result") or {}
    total_elapsed = float(previous_result.get("elapsed_seconds", 0.0)) + elapsed_this_run
    metadata = current.get("metadata") or {}
    model_name = metadata.get("model_name", "unknown")

    if "reviewer" in next_nodes:
        status = "WAITING_FOR_APPROVAL"
    elif state.get("review_status") == "approved" and state.get("final_report"):
        status = "SUCCESS"
    elif state.get("review_status") == "needs_revision":
        status = "NEEDS_REVISION"
    else:
        status = "FAILED"

    result = {
        "state": state,
        "next_nodes": list(next_nodes),
        "elapsed_seconds": round(total_elapsed, 3),
        "model_name": model_name,
        "last_error": None,
        "retrieved_memories": state.get("retrieved_memories", []),
    }
    manager.update_task_status(task_id, status, result=result, owner_id=owner_id)

    if status == "SUCCESS":
        # Approved reports form a shared project reference library. Only a
        # server-authenticated administrator may publish new records to it.
        admin_token = st.session_state.get("nexus_admin_token_input", "")
        if not is_admin_authorized(admin_token):
            result["memory_warning"] = (
                "The report was approved but was not published to shared memory. "
                "An administrator must authenticate before archive writes are enabled."
            )
            manager.update_task_status(task_id, status, result=result, owner_id=owner_id)
        else:
            try:
                save_report_memory(task_id, state.get("final_report", ""), model_name)
                clear_calibration_result()
            except Exception as exc:
                result["memory_warning"] = str(exc)
                manager.update_task_status(task_id, status, result=result, owner_id=owner_id)

    return state, status


def run_task(
    task_id: str, prompt: str, model_name: str, recursion_limit: int, owner_id: str
):
    manager = get_task_manager()
    graph = get_graph(model_name)
    config = make_graph_config(task_id, recursion_limit)

    # Archive outages are non-fatal: a mission can still run without old context.
    try:
        retrieved_memories, memory_context = retrieve_memory_context(prompt)
        count = len(retrieved_memories)
        memory_log = (
            f"Memory found {count} relevant approved report(s)."
            if count
            else "No relevant approved reports were close enough to include."
        )
    except Exception as exc:
        retrieved_memories = []
        memory_context = "Memory service unavailable; proceed without archived context."
        memory_log = f"Memory service warning (mission continues without memory): {exc}"

    initial_state = {
        "user_request": prompt,
        "messages": [],
        "execution_plan": [],
        "current_agent": "supervisor",
        "agent_outputs": {},
        "completed_agents": [],
        "pending_tasks": [],
        "task_status": {"overall": "RUNNING"},
        "review_status": "pending",
        "human_feedback": None,
        "reviewer_feedback": None,
        "revision_stage": "",
        "revision_count": 0,
        "execution_log": [memory_log],
        "final_report": None,
        "memory_context": memory_context,
        "retrieved_memories": retrieved_memories,
    }

    manager.update_task_status(task_id, "RUNNING", owner_id=owner_id)
    started = time.perf_counter()
    output = graph.invoke(initial_state, config=config)
    elapsed = time.perf_counter() - started
    return update_after_graph_run(manager, task_id, graph, config, output, elapsed, owner_id)


def resume_task(task_id: str, feedback: str = "", owner_id: str = ""):
    manager = get_task_manager()
    if not owner_id:
        raise PermissionError("A session owner key is required to resume a mission.")
    task = manager.get_task(task_id, owner_id=owner_id)
    if not task:
        raise PermissionError("This mission does not belong to the current browser session.")

    metadata = task.get("metadata") or {}
    model_name = metadata.get("model_name", "gemini-3.5-flash-lite")
    recursion_limit = int(metadata.get("recursion_limit", 25))
    graph = get_graph(model_name)
    config = make_graph_config(task_id, recursion_limit)

    if feedback.strip():
        graph.update_state(config, {"human_feedback": feedback.strip(), "review_status": "pending"})

    manager.update_task_status(task_id, "RUNNING", owner_id=owner_id)
    started = time.perf_counter()
    output = graph.invoke(None, config=config)
    elapsed = time.perf_counter() - started
    return update_after_graph_run(manager, task_id, graph, config, output, elapsed, owner_id)


def status_summary(status: str) -> tuple[str, float]:
    labels = {
        "PENDING": ("Queued", 0.0),
        "RUNNING": ("Agents are working", 0.55),
        "WAITING_FOR_APPROVAL": ("Draft ready for your review", 0.85),
        "SUCCESS": ("Completed and reviewer-approved", 1.0),
        "NEEDS_REVISION": ("Reviewer requested changes", 0.9),
        "FAILED": ("Could not complete", 1.0),
    }
    return labels.get(status, (status.replace("_", " ").title(), 0.0))


manager = get_task_manager()
session_owner_id = get_session_owner_id()
api_configured = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
default_model = os.getenv("NEXUS_GEMINI_MODEL", "gemini-3.5-flash-lite")

st.title("🌌 NEXUS")
st.markdown(
    '<p class="nexus-subtitle">Turn a question or work request into a structured report — '
    'researched, analyzed, checked, and ready for your review.</p>',
    unsafe_allow_html=True,
)
st.caption("A human-guided multi-agent AI workbench with long-term memory for approved reports.")

with st.sidebar:
    st.markdown("### System status")
    if api_configured:
        st.success("AI model connection configured")
    else:
        st.error("AI model key not configured")
        st.caption("Add GOOGLE_API_KEY in your host's secret settings to run missions.")

    try:
        memory_store = get_memory_store()
        memory_store.heartbeat()
        if memory_store.storage_mode == "remote-server":
            st.success("Remote memory database connected")
            st.caption("Archive durability depends on the remote server's persistent disk and backups.")
        else:
            st.warning("Using local memory storage")
            st.caption("Local files may be reset by hosted-app rebuilds or restarts.")
        approved_count = len(memory_store.list_approved_memories())
        st.metric("Approved reports in memory", approved_count)
        if getattr(memory_store, "seeded_count", 0):
            st.caption(
                f"Added {memory_store.seeded_count} verified starter report(s) that were missing from this archive."
            )
        if getattr(memory_store, "seed_warning", None):
            st.warning(f"Starter archive import needs attention: {memory_store.seed_warning}")
    except Exception as exc:
        st.error("Memory database unavailable")
        st.caption(f"Details: {exc}")

    with st.expander("Advanced settings"):
        model_name = st.text_input("Gemini model ID", value=default_model)
        recursion_limit = st.slider("Workflow step limit", 5, 60, 25)
        st.caption("Missions run synchronously in this app process. A paused review cannot survive an app-process restart yet.")
    if st.button("Refresh system status", use_container_width=True):
        # Refresh only the memory connection; do not discard in-process tasks
        # or LangGraph objects as a side effect of checking service health.
        get_memory_store.clear()
        st.rerun()


tab_start, tab_how, tab_memory, tab_activity = st.tabs(
    ["✍️ Start a mission", "🧭 How NEXUS works", "🧠 Memory library", "📈 Activity"]
)


with tab_start:
    st.subheader("What would you like NEXUS to work on?")
    st.write(
        "Write your request in everyday language. Be clear about the question, the outcome "
        "you need, and any important constraints."
    )

    with st.expander("Need an idea? Try one of these examples"):
        st.markdown(
            """
            - **Research:** Explain how machine learning can forecast electricity demand.
            - **Compare:** Compare two AI approaches and recommend how to evaluate them.
            - **Plan:** Create a practical implementation plan for an AI feature.
            - **Analyze:** Explain a dataset's structure and propose suitable analysis.
            """
        )

    with st.form("nexus_mission_form", clear_on_submit=False):
        user_prompt = st.text_area(
            "Your mission",
            placeholder="Example: Research how machine learning is used to forecast electricity demand. Explain the main approaches, useful input features, evaluation metrics, and practical challenges.",
            height=150,
            key="nexus_user_request",
        )
        submitted = st.form_submit_button(
            "Start mission",
            type="primary",
            use_container_width=True,
            disabled=not api_configured,
        )

    if submitted:
        if not user_prompt.strip():
            st.warning("Describe what you would like NEXUS to do first.")
        else:
            selected_model = model_name.strip() if "model_name" in locals() else default_model
            selected_limit = int(recursion_limit) if "recursion_limit" in locals() else 25
            task_id = manager.create_task(
                user_prompt.strip(),
                metadata={
                    "model_name": selected_model or default_model,
                    "recursion_limit": selected_limit,
                },
                owner_id=session_owner_id,
            )
            st.session_state["active_task_id"] = task_id
            with st.spinner("NEXUS is checking its memory and coordinating the agents..."):
                try:
                    _, status = run_task(
                        task_id,
                        user_prompt.strip(),
                        selected_model or default_model,
                        selected_limit,
                        owner_id=session_owner_id,
                    )
                    if status == "WAITING_FOR_APPROVAL":
                        st.info("The specialist agents have prepared a draft. It is ready for your review.")
                    elif status == "SUCCESS":
                        st.success("Mission completed and approved.")
                    else:
                        st.warning(f"Mission status: {status.replace('_', ' ').lower()}.")
                except Exception as exc:
                    manager.update_task_status(
                        task_id,
                        "FAILED",
                        result={"last_error": str(exc)},
                        error=str(exc),
                        owner_id=session_owner_id,
                    )
                    st.error(f"NEXUS could not complete this mission: {exc}")

    active_task_id = st.session_state.get("active_task_id")
    active_task = (
        manager.get_task(active_task_id, owner_id=session_owner_id)
        if active_task_id
        else None
    )

    if active_task:
        st.divider()
        state = (active_task.get("result") or {}).get("state") or {}
        result = active_task.get("result") or {}
        friendly_status, progress = status_summary(active_task["status"])
        st.markdown("### Your mission")
        st.markdown(f"**{active_task['user_request']}**")
        st.caption(f"Mission ID: {active_task['task_id']} · {friendly_status}")
        st.progress(progress, text=friendly_status)

        retrieved = state.get("retrieved_memories") or result.get("retrieved_memories") or []
        if retrieved:
            st.success(f"NEXUS found {len(retrieved)} earlier approved report(s) that may help with this mission.")
            with st.expander("See which reports informed this mission", expanded=False):
                for item in retrieved:
                    metadata = item.get("metadata") or {}
                    st.markdown(
                        f"**{metadata.get('task_id') or item.get('id', 'Saved report')}** "
                        f"· distance {item.get('distance', 'n/a')}"
                    )
                    st.caption(str(item.get("document") or "")[:450])
        else:
            st.info("No earlier approved report was close enough to include. NEXUS is working from the current mission.")

        if active_task["status"] == "WAITING_FOR_APPROVAL":
            st.markdown("### Review the draft")
            if not is_admin_authorized(st.session_state.get("nexus_admin_token_input", "")):
                st.caption(
                    "You can approve the report without administrator access. To publish it "
                    "to shared NEXUS memory, an administrator must authenticate in the Memory library "
                    "before continuing to the Reviewer."
                )
            st.write(
                "The Researcher and Analyst have finished. Read their outputs, then let the Reviewer "
                "check the report. You can also add guidance before that check."
            )
            feedback = st.text_area(
                "Optional guidance for the Reviewer",
                placeholder="Example: Check that all claims are clearly qualified and that no results are presented as measured unless a dataset was actually analyzed.",
                key=f"feedback_{active_task_id}",
            )
            left, right = st.columns(2)
            with left:
                continue_without_feedback = st.button(
                    "Continue to Reviewer",
                    type="primary",
                    use_container_width=True,
                    key=f"continue_{active_task_id}",
                )
            with right:
                continue_with_feedback = st.button(
                    "Send guidance and continue",
                    use_container_width=True,
                    key=f"guidance_{active_task_id}",
                )
            if continue_without_feedback or continue_with_feedback:
                with st.spinner("Reviewer is checking the report..."):
                    try:
                        _, status = resume_task(
                            active_task_id,
                            feedback if continue_with_feedback else "",
                            owner_id=session_owner_id,
                        )
                        if status == "SUCCESS":
                            st.success("Reviewer approved the report. Your mission is complete.")
                        elif status == "NEEDS_REVISION":
                            st.warning("The Reviewer requested changes. Read the feedback below.")
                        else:
                            st.info(f"Workflow status: {status.replace('_', ' ').lower()}.")
                    except Exception as exc:
                        manager.update_task_status(
                            active_task_id,
                            "FAILED",
                            result={"last_error": str(exc)},
                            error=str(exc),
                            owner_id=session_owner_id,
                        )
                        st.error(f"Could not resume the review: {exc}")
                st.rerun()

        if result.get("last_error"):
            st.error(result["last_error"])
        if result.get("memory_warning"):
            st.warning(
                "The report completed, but NEXUS could not save it to long-term memory: "
                + str(result["memory_warning"])
            )

        if state.get("final_report"):
            st.markdown("### Final report")
            st.markdown(state["final_report"])
            if active_task["status"] == "SUCCESS":
                st.success("This approved report has been added to NEXUS memory, unless a save warning is shown above.")

        if state.get("reviewer_feedback"):
            feedback_label = (
                "Reviewer feedback: "
                if state.get("review_status") == "approved"
                else "Previous Reviewer feedback to address: "
            )
            st.info(feedback_label + str(state["reviewer_feedback"]))
        if state.get("human_feedback"):
            st.info("Your guidance for the Reviewer: " + str(state["human_feedback"]))
        if state.get("review_status") == "needs_revision":
            st.warning("The Reviewer did not approve this version. NEXUS will route the feedback through both specialist agents before the next review.")

        with st.expander("Technical details: agent outputs and execution log"):
            outputs = state.get("agent_outputs") or {}
            if outputs:
                for agent_name, output in outputs.items():
                    st.markdown(f"**{agent_name.title()}**")
                    st.write(output)
            else:
                st.caption("Agent outputs are not available yet.")
            st.markdown("**Execution log**")
            for entry in state.get("execution_log") or []:
                st.write("• " + str(entry))
            st.caption(f"Elapsed execution time: {result.get('elapsed_seconds', 0)} seconds")


with tab_how:
    st.subheader("From request to reviewed report")
    st.write(
        "NEXUS coordinates several specialist AI roles. You stay in control: the report is "
        "not archived as trusted project memory until the Reviewer approves it."
    )
    steps = [
        ("01", "Describe the mission", "You explain the question or task in everyday language."),
        ("02", "Check past work", "NEXUS searches approved reports and includes close matches as context."),
        ("03", "Coordinate the work", "The Supervisor decides which specialist should work next."),
        ("04", "Prepare and analyze", "The Researcher creates a briefing; the Analyst adds structure, comparisons, and quantitative reasoning."),
        ("05", "Your review checkpoint", "You can inspect the draft and send guidance before the Reviewer runs."),
        ("06", "Quality review", "The Reviewer checks relevance, completeness, consistency, and the requested constraints."),
        ("07", "Save approved knowledge", "Only an approved final report is stored in ChromaDB for future missions."),
    ]
    for row_start in range(0, len(steps), 2):
        cols = st.columns(2)
        for col, item in zip(cols, steps[row_start:row_start + 2]):
            number, title, copy = item
            with col:
                st.markdown(
                    f'<div class="nexus-step"><div class="nexus-step-number">STEP {number}</div>'
                    f'<div class="nexus-step-title">{title}</div>'
                    f'<div class="nexus-step-copy">{copy}</div></div>',
                    unsafe_allow_html=True,
                )

    st.markdown("### What NEXUS currently does — and does not do")
    st.markdown(
        """
        **What it does**
        - Coordinates a Supervisor, Researcher, Analyst, and Reviewer through a LangGraph workflow.
        - Retrieves relevant, reviewer-approved reports from ChromaDB and shows which reports were used.
        - Pauses before review so you can inspect the work and send guidance.
        - Lets an authenticated administrator publish reviewer-approved final reports to the shared memory archive.

        **Current boundaries**
        - The Researcher currently produces model-assisted research synthesis; a live web-search tool is not connected.
        - The Analyst currently performs model-assisted reasoning; the dashboard does not yet run uploaded CSVs through deterministic Pandas or Scikit-learn pipelines.
        - Missions run synchronously in the Streamlit app. Task history and paused review checkpoints are in memory and can be lost if the app process restarts.
        - Chroma report storage is durable only when connected to a remote Chroma service backed by a persistent disk and appropriate backups.
        """
    )
    st.info(
        "NEXUS is an actively developed prototype. Reviewer approval is a quality-control step, "
        "not a guarantee that every factual claim has been independently verified."
    )


with tab_memory:
    st.subheader("🧠 Approved report library")
    st.write(
        "This is NEXUS's shared project reference shelf. Reports published here may be retrieved "
        "as context for other users' missions, so do not include personal, private, or confidential "
        "information in a mission. Only reviewer-approved reports are eligible for retrieval."
    )

    try:
        store = get_memory_store()
        store.heartbeat()
        records = store.list_approved_memories()
        c1, c2 = st.columns(2)
        c1.metric("Approved reports saved", len(records))
        c2.metric("Current retrieval cutoff", f"{get_active_memory_threshold():.3f} L2")
    except Exception as exc:
        store = None
        records = []
        st.error(f"The memory service is not available: {exc}")

    if store:
        memory_query = st.text_input(
            "Search the report library",
            placeholder="e.g. mobile tomato leaf disease classification",
            key="memory_search_query",
        )
        if st.button("Search reports", key="search_memory"):
            if not memory_query.strip():
                st.warning("Enter a topic or question to search.")
            else:
                try:
                    matches = store.query_memories(
                        memory_query.strip(),
                        n_results=8,
                        max_distance=None,
                        approved_only=True,
                    )
                    st.session_state["memory_search_results"] = matches
                except Exception as exc:
                    st.error(f"Memory search failed: {exc}")

        for item in st.session_state.get("memory_search_results", []):
            with st.expander(
                f"{item['id']} · L2 distance {item.get('distance', 'n/a')}",
                expanded=False,
            ):
                st.write(item.get("document") or "")
                st.json(item.get("metadata") or {})
        st.caption(
            "Memory Explorer shows ranked results without the automatic retrieval cutoff. "
            "Lower L2 distance means a closer embedding match; it is not a probability."
        )

        st.markdown("### Administrator-only archive backup and restore")
        st.caption(
            "Archive backups contain report contents. Export and restore are restricted "
            "to an administrator; searching approved project memory remains available."
        )
        if len(os.getenv("NEXUS_ADMIN_TOKEN", "")) < 24:
            admin_authorized = False
            st.warning(
                "Backup and restore are disabled. Set a strong NEXUS_ADMIN_TOKEN secret "
                "(at least 24 characters) in the hosting environment."
            )
        else:
            admin_candidate = st.text_input(
                "Administrator token",
                type="password",
                key="nexus_admin_token_input",
                help="Compared on the server. The token is never displayed.",
            )
            admin_authorized = is_admin_authorized(admin_candidate)
            if admin_authorized:
                st.success("Administrator access verified for this request.")
            elif admin_candidate:
                st.error("That administrator token is not valid.")

        if admin_authorized:
            if records:
                backup_payload = {
                    "format": "nexus-approved-memory-backup-v1",
                    "exported_at": datetime.now(timezone.utc).isoformat(),
                    "records": records,
                }
                st.download_button(
                    "Download approved-memory backup",
                    data=json.dumps(backup_payload, indent=2, ensure_ascii=False),
                    file_name="nexus-approved-memory-backup.json",
                    mime="application/json",
                    use_container_width=True,
                )
            uploaded_backup = st.file_uploader(
                "Restore from a NEXUS JSON backup",
                type=["json"],
                help="Only records marked as reviewer-approved final reports are imported.",
            )
            if uploaded_backup and st.button("Import approved reports", key="import_memory_backup"):
                # Re-check authorization immediately before the archive write. Do not
                # rely on a hidden widget or a session-state role flag.
                if not is_admin_authorized(st.session_state.get("nexus_admin_token_input", "")):
                    st.error("Administrator authorization is required before restoring reports.")
                else:
                    try:
                        payload = json.loads(uploaded_backup.getvalue().decode("utf-8"))
                        backup_records = payload.get("records", payload) if isinstance(payload, dict) else payload
                        if not isinstance(backup_records, list):
                            raise ValueError("The backup must contain a list of report records.")
                        imported = store.import_approved_memories(backup_records)
                        clear_calibration_result()
                        st.success(f"Imported or updated {imported} approved report(s).")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not restore the backup: {exc}")

        st.markdown("### Calibrate automatic memory retrieval")
        st.write(
            "This test compares saved reports with a set of labeled example questions. "
            "It measures how well different distance cutoffs include relevant reports and exclude unrelated ones."
        )
        min_precision = st.slider(
            "Minimum precision to prefer",
            min_value=0.50,
            max_value=1.00,
            value=0.90,
            step=0.05,
            key="nexus_min_precision",
            on_change=clear_calibration_result,
            help="A higher precision preference reduces irrelevant memory injection but can miss some useful reports.",
        )
        if st.button("Run relevance calibration", type="primary", key="run_calibration"):
            with st.spinner("Testing benchmark questions against all approved reports..."):
                try:
                    st.session_state["nexus_calibration_result"] = calibrate_archive(
                        store, min_precision=min_precision
                    )
                except Exception as exc:
                    st.error(f"Calibration could not run: {exc}")

        calibration_result = st.session_state.get("nexus_calibration_result")
        if calibration_result:
            stats = st.columns(3)
            stats[0].metric("Labeled query/report pairs", calibration_result["sample_pairs"])
            stats[1].metric("Relevant examples", calibration_result["positive_pairs"])
            stats[2].metric("Unrelated examples", calibration_result["negative_pairs"])
            st.caption(
                "Only explicitly labeled relevant and irrelevant report IDs are scored. "
                "Unlabeled reports are ignored until their relevance is reviewed."
            )

            if calibration_result["enough_data"]:
                st.success(
                    f"Calibration ran across {len(calibration_result['completed_cases'])} "
                    "benchmark questions."
                )
                if calibration_result["recommended"]:
                    recommendation = calibration_result["recommended"]
                    st.markdown("**Suggested cutoff for this archive**")
                    threshold_value = float(recommendation["threshold"])
                    st.metric("Recommended L2 threshold", f"{threshold_value:.3f}")
                    perf = st.columns(3)
                    perf[0].metric("Precision", f"{recommendation['precision']:.1%}")
                    perf[1].metric("Recall", f"{recommendation['recall']:.1%}")
                    perf[2].metric("F1 score", f"{recommendation['f1']:.3f}")
                    st.caption(
                        "These precision, recall and F1 values are measured on the same labeled examples "
                        "used to select this cutoff (in-sample results). They are archive-specific, not a "
                        "universal threshold or probability. Use a separate hold-out set before relying "
                        "on the cutoff in a production setting."
                    )
                    if st.button("Use suggested cutoff for this session", key="apply_calibrated_threshold"):
                        st.session_state["nexus_memory_threshold_override"] = threshold_value
                        st.success("New missions in this browser session will use the suggested cutoff.")
                    st.code(
                        f'NEXUS_MEMORY_MAX_DISTANCE = "{threshold_value:.17g}"',
                        language="toml",
                    )
                    st.caption(
                        "To keep this setting after a deployment, copy the value into your hosting "
                        "environment or Streamlit secrets."
                    )
                else:
                    st.warning(
                        "No candidate cutoff met the selected precision preference. "
                        "Review the benchmark labels or collect more labeled examples before changing the default."
                    )
                st.dataframe(
                    [
                        {
                            "threshold": item["threshold"],
                            "precision": item["precision"],
                            "recall": item["recall"],
                            "f1": item["f1"],
                            "false_positives": item["false_positives"],
                            "false_negatives": item["false_negatives"],
                        }
                        for item in calibration_result["metrics"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning(
                    "There are not enough complete labeled examples to recommend a cutoff yet. "
                    f"Need at least {calibration_result['minimum_pairs']} query/report pairs, "
                    f"{calibration_result['minimum_positive_pairs']} relevant examples, "
                    f"{calibration_result['minimum_negative_pairs']} unrelated examples, "
                    "and three complete benchmark questions."
                )
            if calibration_result["skipped_cases"]:
                with st.expander("Benchmark cases that were skipped"):
                    st.json(calibration_result["skipped_cases"])


with tab_activity:
    st.subheader("Mission activity")
    tasks = manager.list_tasks(limit=500, owner_id=session_owner_id)
    total = len(tasks)
    successful = sum(task["status"] == "SUCCESS" for task in tasks)
    failed = sum(task["status"] == "FAILED" for task in tasks)
    waiting = sum(task["status"] == "WAITING_FOR_APPROVAL" for task in tasks)
    completed_times = [
        float((task.get("result") or {}).get("elapsed_seconds", 0.0))
        for task in tasks
        if task["status"] in ("SUCCESS", "NEEDS_REVISION")
    ]
    average_seconds = sum(completed_times) / len(completed_times) if completed_times else 0.0

    columns = st.columns(4)
    columns[0].metric("Your missions in this browser session", total)
    columns[1].metric("Reviewer-approved", successful)
    columns[2].metric("Awaiting review", waiting)
    columns[3].metric("Failed", failed)
    st.metric("Average time for completed missions", f"{average_seconds:.1f} seconds")
    st.caption(
        "These are process-level operational measurements, not a benchmark of answer quality. "
        "History resets when this app process restarts."
    )

    if tasks:
        st.dataframe(
            [
                {
                    "Mission ID": task["task_id"],
                    "Status": task["status"].replace("_", " ").title(),
                    "Elapsed seconds": (task.get("result") or {}).get("elapsed_seconds"),
                    "Request": task["user_request"][:150],
                }
                for task in tasks
            ],
            use_container_width=True,
            hide_index=True,
        )
        task_ids = [task["task_id"] for task in tasks]
        selected_task = st.selectbox("Open a recent mission", task_ids)
        if st.button("Open selected mission"):
            st.session_state["active_task_id"] = selected_task
            st.toast("Mission selected. Open the Start a mission tab to inspect it.")
            st.rerun()
    else:
        st.info("No missions have been run in this app process yet.")
