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
from nexus.memory.vector_store import NexusMemoryStore, get_approved_memory_max_distance
from nexus.workers.task_manager import NexusTaskManager

st.set_page_config(page_title="NEXUS Control Deck", page_icon="🌌", layout="wide")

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
    return NexusMemoryStore(persist_dir=str(DATA_DIR))


@st.cache_resource(show_spinner=False)
def get_graph(model_name: str):
    return compile_nexus_graph(model_name)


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
        prompt, n_results=3, max_distance=get_approved_memory_max_distance(), approved_only=True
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
        "retrieved_memories": state.get("retrieved_memories", []),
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

    # Memory retrieval is deliberately non-fatal: an archive outage must not
    # prevent a new mission from running.
    try:
        retrieved_memories, memory_context = retrieve_memory_context(prompt)
        memory_log = (
            f"Memory retrieval found {len(retrieved_memories)} relevant approved report(s)."
            if retrieved_memories
            else "Memory retrieval found no relevant approved reports."
        )
    except Exception as exc:
        retrieved_memories = []
        memory_context = "Memory retrieval was unavailable; proceed without archived context."
        memory_log = f"Memory retrieval warning (mission continues without memory): {exc}"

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
        "execution_log": [memory_log],
        "final_report": None,
        "memory_context": memory_context,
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
        graph.update_state(config, {"human_feedback": feedback.strip(), "review_status": "pending"})

    manager.update_task_status(task_id, "RUNNING")
    started = time.perf_counter()
    output = graph.invoke(None, config=config)
    elapsed = time.perf_counter() - started
    return update_after_graph_run(manager, task_id, graph, config, output, elapsed)


manager = get_task_manager()

st.title("🌌 NEXUS — Multi-Agent Orchestration Control Deck")
st.write(
    "Run a Gemini-backed LangGraph workflow with specialist agents, "
    "approved-report memory retrieval, a reviewer checkpoint and execution history."
)

with st.sidebar:
    st.header("⚙️ Execution Environment")
    default_model = os.getenv("NEXUS_GEMINI_MODEL", "gemini-3.5-flash-lite")
    model_name = st.text_input("Gemini model ID", value=default_model)
    recursion_limit = st.slider("Graph recursion limit", 5, 60, 25)
    st.caption("Execution mode: synchronous LangGraph run in this Streamlit process.")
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
        placeholder="Example: Research renewable energy forecasting and explain useful analysis for an electricity dataset.",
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
                metadata={"model_name": model_name.strip(), "recursion_limit": int(recursion_limit)},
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

        retrieved = state.get("retrieved_memories") or task_result.get("retrieved_memories") or []
        with st.expander(f"🧠 Retrieved memories ({len(retrieved)})", expanded=bool(retrieved)):
            if retrieved:
                for item in retrieved:
                    metadata = item.get("metadata") or {}
                    st.markdown(
                        f"**{metadata.get('task_id') or item.get('id', 'unknown')}** "
                        f"· distance: {item.get('distance', 'n/a')}"
                    )
                    st.caption(str(item.get("document") or "")[:500])
            else:
                st.info("No sufficiently close approved report memories were injected into this mission.")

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
                for entry in state.get("execution_log") or []:
                    st.write("• " + str(entry))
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
                st.warning("The reviewer did not approve this report. Treat its feedback as an outstanding revision.")

    st.divider()
    st.subheader("Recent Tasks")
    recent_tasks = manager.list_tasks(limit=10)
    if recent_tasks:
        for task in recent_tasks:
            st.write(f"**{task['task_id']}** · {task['status']} · {task['user_request'][:100]}")
    else:
        st.caption("No tasks have been run in this app process yet.")

with tab_memory:
    st.subheader("🧠 Approved Report Memory")
    st.caption(
        "Approved reports are archived in ChromaDB. New missions retrieve close matches "
        "and pass their content to the Researcher and Analyst agents."
    )
    memory_query = st.text_input("Search saved reports", placeholder="e.g. renewable energy forecasting")
    if st.button("Search Memory"):
        if not memory_query.strip():
            st.warning("Enter a search query.")
        else:
            try:
                memories = get_memory_store().query_memories(
                    memory_query.strip(), n_results=5, max_distance=None, approved_only=True
                )
                if memories:
                    for item in memories:
                        with st.expander(
                            f"Memory: {item['id']} · distance {item.get('distance', 'n/a')}"
                        ):
                            st.write(item["document"])
                            st.json(item.get("metadata") or {})
                    st.caption("Lower L2 distance means a closer embedding match. This is a ranking signal, not a calibrated probability.")
                else:
                    st.info("No approved report memories were found.")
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
        for task in tasks if task["status"] in ("SUCCESS", "NEEDS_REVISION")
    ]
    average_seconds = sum(completed_times) / len(completed_times) if completed_times else 0.0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tasks in this process", total)
    c2.metric("Reviewer-approved", successful)
    c3.metric("Failed", failed)
    c4.metric("Average runtime", f"{average_seconds:.2f}s")
    st.caption("These are actual process-level runtime measurements, not agent-quality benchmark scores.")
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
