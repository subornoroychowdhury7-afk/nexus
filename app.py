import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "chroma_db"
DATA_DIR.mkdir(parents=True, exist_ok=True)

if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

from nexus.graph.builder import compile_nexus_graph
from nexus.memory.vector_store import NexusMemoryStore
from nexus.workers.task_manager import NexusTaskManager

st.set_page_config(page_title="NEXUS Control Deck", page_icon="🌌", layout="wide")

# Streamlit deployments may provide credentials through secrets.toml.
try:
    configured_secret = st.secrets.get("GOOGLE_API_KEY") or st.secrets.get("GEMINI_API_KEY")
except Exception:
    configured_secret = None
if configured_secret and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = str(configured_secret)

st.markdown(
    """
    <style>
      .stApp { background: #0e1117; }
      [data-testid="stSidebar"] { background: #161b22; }
      div[data-testid="stMetric"] {
        background: #161b22; border: 1px solid #30363d;
        padding: 12px; border-radius: 9px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_task_manager() -> NexusTaskManager:
    return NexusTaskManager()


@st.cache_resource(show_spinner=False)
def get_memory_store() -> NexusMemoryStore:
    try:
        max_distance = float(os.getenv("NEXUS_MEMORY_MAX_DISTANCE", "1.5"))
        if max_distance < 0:
            max_distance = 1.5
    except (TypeError, ValueError):
        max_distance = 1.5
    return NexusMemoryStore(
        persist_dir=str(DATA_DIR),
        max_distance=max_distance,
    )


@st.cache_resource(show_spinner=False)
def get_graph(model_name: str):
    # Cached for the life of this Streamlit process so the in-memory
    # checkpointer survives normal Streamlit reruns.
    return compile_nexus_graph(model_name)


def make_graph_config(task_id: str, recursion_limit: int) -> dict[str, Any]:
    return {
        "configurable": {"thread_id": task_id},
        "recursion_limit": int(recursion_limit),
    }


def get_snapshot_state(graph: Any, config: dict[str, Any], fallback: Any = None):
    snapshot = graph.get_state(config)
    state = snapshot.values if snapshot and snapshot.values else fallback or {}
    next_nodes = tuple(snapshot.next or ()) if snapshot else ()
    return state, next_nodes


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
            "status": "approved",
        },
    )


def update_after_graph_run(
    manager: NexusTaskManager,
    task_id: str,
    graph: Any,
    config: dict[str, Any],
    fallback_state: Any,
    elapsed_this_run: float,
):
    state, next_nodes = get_snapshot_state(graph, config, fallback_state)
    current = manager.get_task(task_id) or {}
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
    }
    manager.update_task_status(task_id, status, result=result)

    if status == "SUCCESS":
        try:
            save_report_memory(task_id, state.get("final_report", ""), model_name)
        except Exception as exc:
            result["memory_warning"] = str(exc)
            manager.update_task_status(task_id, status, result=result)

    return state, status


def run_task(task_id: str, prompt: str, model_name: str, recursion_limit: int):
    manager = get_task_manager()
    graph = get_graph(model_name)
    config = make_graph_config(task_id, recursion_limit)

    # Retrieval is fail-open: a memory-store outage must not prevent a new mission.
    retrieved_memories = []
    try:
        retrieved_memories = get_memory_store().query_memories(
            prompt,
            n_results=3,
            approved_only=True,
        )
        if retrieved_memories:
            memory_ids = ", ".join(item["id"] for item in retrieved_memories)
            retrieval_log = (
                f"Memory retrieval found {len(retrieved_memories)} relevant "
                f"approved report(s): {memory_ids}. Context will be supplied "
                "to the Researcher and Analyst."
            )
        else:
            retrieval_log = (
                "Memory retrieval found no relevant approved reports; agents "
                "will proceed without prior memory context."
            )
    except Exception as exc:
        retrieval_log = (
            "Memory retrieval failed; continuing without prior memory context: "
            f"{exc}"
        )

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
        "execution_log": [retrieval_log],
        "final_report": None,
        "retrieved_memories": retrieved_memories,
    }

    manager.update_task_status(task_id, "RUNNING")
    started = time.perf_counter()
    output = graph.invoke(initial_state, config=config)
    elapsed = time.perf_counter() - started
    return update_after_graph_run(manager, task_id, graph, config, output, elapsed)


def resume_task(task_id: str, feedback: str = ""):
    manager = get_task_manager()
    task = manager.get_task(task_id)
    if not task:
        raise KeyError(f"Task {task_id} was not found.")

    metadata = task.get("metadata") or {}
    model_name = metadata.get("model_name", "gemini-3.5-flash-lite")
    recursion_limit = int(metadata.get("recursion_limit", 25))
    graph = get_graph(model_name)
    config = make_graph_config(task_id, recursion_limit)

    if feedback.strip():
        graph.update_state(
            config,
            {"human_feedback": feedback.strip(), "review_status": "pending"},
        )

    manager.update_task_status(task_id, "RUNNING")
    started = time.perf_counter()
    output = graph.invoke(None, config=config)
    elapsed = time.perf_counter() - started
    return update_after_graph_run(manager, task_id, graph, config, output, elapsed)


manager = get_task_manager()

st.title("🌌 NEXUS — Multi-Agent Orchestration Control Deck")
st.write(
    "Run a LangGraph workflow with a Gemini-backed supervisor, specialist agents, "
    "relevant approved-memory retrieval, a reviewer checkpoint and execution history."
)

with st.sidebar:
    st.header("⚙️ Execution Environment")
    default_model = os.getenv("NEXUS_GEMINI_MODEL", "gemini-3.5-flash-lite")
    model_name = st.text_input("Gemini model ID", value=default_model)
    recursion_limit = st.slider("Graph recursion limit", 5, 60, 25)
    st.caption("Execution mode: synchronous LangGraph run in this Streamlit process.")
    st.caption(
        "Memory retrieval distance cutoff: "
        f"{get_memory_store().max_distance:.2f} (smaller Chroma distances are closer)."
    )

    api_configured = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    if api_configured:
        st.success("Gemini API key detected")
    else:
        st.error("Gemini API key missing")
        st.caption("Set GOOGLE_API_KEY or GEMINI_API_KEY before launching a task.")

tab_workspace, tab_memory, tab_evaluation = st.tabs(
    ["📋 Active Workspace", "🧠 Memory Explorer", "📊 Evaluation Logs"]
)

with tab_workspace:
    st.subheader("Submit New Mission")
    user_prompt = st.text_area(
        "User request",
        placeholder=(
            "Example: Research renewable energy forecasting and explain what "
            "analysis would be useful for an electricity-consumption dataset."
        ),
        height=110,
        key="nexus_user_request",
    )

    launch = st.button(
        "Launch Orchestrator Task",
        type="primary",
        disabled=not api_configured or not model_name.strip(),
    )
    if launch:
        if not user_prompt.strip():
            st.warning("Enter a task before launching the orchestrator.")
        else:
            task_id = manager.create_task(
                user_prompt.strip(),
                metadata={
                    "model_name": model_name.strip(),
                    "recursion_limit": int(recursion_limit),
                },
            )
            st.session_state["active_task_id"] = task_id
            with st.spinner("Retrieving relevant memory and executing the LangGraph workflow..."):
                try:
                    _, status = run_task(
                        task_id, user_prompt.strip(), model_name.strip(), int(recursion_limit)
                    )
                    st.success(f"Workflow status: {status} · Task ID: {task_id}")
                except Exception as exc:
                    manager.update_task_status(
                        task_id, "FAILED", result={"last_error": str(exc)}, error=str(exc)
                    )
                    st.error(f"Workflow execution failed: {exc}")

    active_task_id = st.session_state.get("active_task_id")
    active_task = manager.get_task(active_task_id) if active_task_id else None

    if active_task:
        st.divider()
        st.subheader("Current Mission")
        st.write(f"**Task ID:** {active_task['task_id']}")
        st.write(f"**Status:** {active_task['status']}")

        task_result = active_task.get("result") or {}
        state = task_result.get("state") or {}

        if active_task["status"] == "WAITING_FOR_APPROVAL":
            st.warning(
                "The graph is paused before the Reviewer node. Inspect the outputs, "
                "then continue or send guidance to the Reviewer."
            )
            feedback = st.text_area(
                "Human feedback / review guidance",
                placeholder="Optional: tell the reviewer what to check or revise.",
                key=f"feedback_{active_task_id}",
            )
            col_a, col_b = st.columns(2)
            with col_a:
                continue_without_feedback = st.button(
                    "Continue to Reviewer", type="primary", key=f"continue_{active_task_id}"
                )
            with col_b:
                continue_with_feedback = st.button(
                    "Send Guidance & Continue", key=f"guidance_{active_task_id}"
                )

            if continue_without_feedback or continue_with_feedback:
                with st.spinner("Resuming the saved LangGraph thread..."):
                    try:
                        _, status = resume_task(
                            active_task_id, feedback if continue_with_feedback else ""
                        )
                        if status == "SUCCESS":
                            st.success("Reviewer approved the report and the workflow completed.")
                        elif status == "NEEDS_REVISION":
                            st.warning("The reviewer requested revisions. Inspect the feedback.")
                        elif status == "WAITING_FOR_APPROVAL":
                            st.warning("The workflow paused again at a reviewer checkpoint.")
                        else:
                            st.error(f"Workflow ended with status: {status}")
                    except Exception as exc:
                        manager.update_task_status(
                            active_task_id, "FAILED",
                            result={"last_error": str(exc)}, error=str(exc)
                        )
                        st.error(f"Could not resume the workflow: {exc}")
                st.rerun()

        if task_result.get("last_error"):
            st.error(task_result["last_error"])
        if task_result.get("memory_warning"):
            st.warning("Report completed, but memory archive save failed: " + task_result["memory_warning"])

        if state:
            st.caption(f"Elapsed execution time: {task_result.get('elapsed_seconds', 0)} seconds")
            with st.expander("Actual execution log", expanded=True):
                logs = state.get("execution_log") or []
                if logs:
                    for entry in logs:
                        st.write("• " + str(entry))
                else:
                    st.info("No agent log entries were recorded.")

            retrieved_memories = state.get("retrieved_memories") or []
            with st.expander(
                f"🧠 Memory context supplied to agents ({len(retrieved_memories)})"
            ):
                if retrieved_memories:
                    st.caption(
                        "These approved internal reports were supplied to both the "
                        "Researcher and Analyst as background context."
                    )
                    for item in retrieved_memories:
                        distance = item.get("distance")
                        distance_label = (
                            f"Chroma distance: {distance:.4f}"
                            if distance is not None else "Distance unavailable"
                        )
                        st.markdown(f"**Memory: {item.get('id', 'unknown')}**")
                        st.caption(distance_label + " · smaller is closer")
                        st.write(item.get("document", ""))
                        st.json(item.get("metadata") or {})
                else:
                    st.info("No relevant approved memories were injected for this mission.")

            with st.expander("Agent outputs"):
                outputs = state.get("agent_outputs") or {}
                if outputs:
                    for agent_name, output in outputs.items():
                        st.markdown(f"**{agent_name.title()}**")
                        st.write(output)
                else:
                    st.info("No agent outputs available yet.")

            if state.get("human_feedback"):
                st.info("Human/reviewer feedback: " + str(state["human_feedback"]))
            if state.get("final_report"):
                st.subheader("Final Report")
                st.markdown(state["final_report"])
            if state.get("review_status") == "needs_revision":
                st.warning(
                    "The reviewer did not approve this report. Treat its feedback "
                    "as an outstanding revision, not a completed task."
                )

    st.divider()
    st.subheader("Recent Tasks")
    recent_tasks = manager.list_tasks(limit=10)
    if recent_tasks:
        for task in recent_tasks:
            st.write(
                f"**{task['task_id']}** · {task['status']} · "
                f"{task['user_request'][:100]}"
            )
    else:
        st.caption("No tasks have been run in this app process yet.")

with tab_memory:
    st.subheader("🧠 Approved Report Memory")
    st.caption(
        "Semantic archive of reviewer-approved reports. Relevant approved memories "
        "are retrieved at mission start and injected into the Researcher and Analyst. "
        "Search results outside the configured distance cutoff are omitted."
    )
    memory_query = st.text_input(
        "Search saved reports", placeholder="e.g. renewable energy forecasting"
    )
    if st.button("Search Memory"):
        if not memory_query.strip():
            st.warning("Enter a search query.")
        else:
            try:
                memories = get_memory_store().query_memories(
                    memory_query.strip(), n_results=5, approved_only=True
                )
                if memories:
                    for item in memories:
                        distance = item.get("distance")
                        with st.expander(f"Memory: {item['id']}"):
                            if distance is not None:
                                st.caption(
                                    f"Chroma distance: {distance:.4f} · smaller is closer"
                                )
                            st.write(item["document"])
                            st.json(item.get("metadata") or {})
                else:
                    st.info("No relevant approved reports were found within the distance cutoff.")
            except Exception as exc:
                st.error(f"Memory search failed: {exc}")

with tab_evaluation:
    st.subheader("📊 Runtime Metrics")
    tasks = manager.list_tasks(limit=500)
    total = len(tasks)
    successful = sum(task["status"] == "SUCCESS" for task in tasks)
    failed = sum(task["status"] == "FAILED" for task in tasks)
    completed_times = [
        float((task.get("result") or {}).get("elapsed_seconds", 0.0))
        for task in tasks
        if task["status"] in ("SUCCESS", "NEEDS_REVISION")
    ]
    average_seconds = sum(completed_times) / len(completed_times) if completed_times else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tasks in this process", total)
    c2.metric("Reviewer-approved", successful)
    c3.metric("Failed", failed)
    c4.metric("Average runtime", f"{average_seconds:.2f}s")
    st.caption(
        "Calculated from actual task records in the current Streamlit process. "
        "These are runtime measurements, not benchmark or model-quality scores."
    )
    if tasks:
        st.dataframe(
            [
                {
                    "task_id": task["task_id"],
                    "status": task["status"],
                    "seconds": (task.get("result") or {}).get("elapsed_seconds"),
                    "request": task["user_request"][:120],
                }
                for task in tasks
            ],
            use_container_width=True,
        )
    else:
        st.info("Run tasks to populate runtime metrics.")
