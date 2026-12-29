# NEXUS — Multi-Agent Orchestration System

NEXUS is a LangGraph-based multi-agent workflow prototype. A Gemini-backed supervisor delegates work to specialist agents, a reviewer evaluates the assembled output, and a Streamlit control deck exposes task execution, human review and approved-report memory.

> Project status: Active prototype. The Streamlit launch button invokes the actual LangGraph workflow. The reviewer checkpoint is resumable within the running Streamlit process. This is not yet a production deployment.

## Architecture

~~~text
New user mission
    |
    v
ChromaDB semantic retrieval (approved reports only)
    |
    +----> Relevant memory context
    |            |
    v            v
Supervisor -> Researcher -> Analyst -> Human approval -> Reviewer
                                                     |
                                                     v
                                              Approved report
                                                     |
                                                     v
                                                ChromaDB
~~~

## Current implementation

- Orchestration: LangGraph StateGraph with conditional supervisor routing.
- LLM: Gemini through langchain-google-genai.
- Specialists: Researcher, Analyst and Reviewer nodes.
- Human review: The graph pauses before the Reviewer node. Streamlit can resume the same thread and pass optional human guidance.
- Checkpointing: LangGraph in-memory checkpointer. Checkpoints survive Streamlit reruns while the process remains alive, but are lost when the process restarts.
- Report archive: Reviewer-approved final reports are saved to ChromaDB.
- Automatic memory retrieval: Before a new mission starts, NEXUS queries ChromaDB for close matches tagged as approved final reports. The top matches under a configurable L2-distance cutoff are passed into the Researcher and Analyst prompts.
- Memory visibility: The dashboard shows which archived reports were retrieved for the active mission. Memory Explorer shows ranked search results and their raw Chroma distance.
- Task tracking: In-process task registry with real status, runtime and execution logs.

## Memory retrieval behavior

- Only records with metadata `type=approved_final_report` are eligible for automatic context injection. Older or unrelated records without this metadata are excluded.
- Retrieval currently uses ChromaDB's default L2 distance and a conservative default cutoff of 1.0. Lower distances indicate closer matches; this is an initial heuristic based on observed in-project examples, not a calibrated relevance probability.
- Set `NEXUS_MEMORY_MAX_DISTANCE` in the deployment environment to override the cutoff. Invalid, negative, or non-finite values fall back to 1.0.
- Memory Explorer intentionally shows ranked approved reports without applying the automatic-injection cutoff, so it can be used to inspect borderline matches. Calibrate the cutoff with representative related and unrelated queries before treating it as a general relevance classifier.
- Up to three matching report snippets are passed to the Researcher and Analyst. Each report is truncated to 4,000 characters to limit prompt growth.
- If ChromaDB retrieval fails, the mission continues without memory; the failure is written to the execution log.
- Retrieved memories are contextual references, not verified facts. Agents are instructed not to treat old reports as unquestionable evidence.

## Important limitations

- The Researcher currently performs LLM-based research synthesis. A live web-search connector is not yet wired into the Researcher node; do not treat its output as verified live research.
- The Analyst currently performs LLM-based analysis of task context. CSV upload and deterministic Pandas/Scikit-learn execution are not yet connected to the dashboard.
- The task registry is in process, not a distributed task queue.
- The Celery configuration is a starting point only. Redis, a production worker, and a persistent task backend must be configured and tested separately.
- ChromaDB persistence depends on the deployment's filesystem. A local Streamlit filesystem may be ephemeral across redeployments or restarts; use durable external storage for production.
- Runtime metrics are operational measurements, not a statistically meaningful quality benchmark.
- Gemini API and model availability depend on configured credentials and model ID.

## Run locally

1. Clone the repository:

   ~~~bash
   git clone https://github.com/subornoroychowdhury7-afk/nexus.git
   cd nexus
   ~~~

2. Create and activate a virtual environment, then install dependencies:

   ~~~bash
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows PowerShell
   # .venv\\Scripts\\Activate.ps1
   pip install -r requirements.txt
   ~~~

3. Set a Gemini API key using an environment variable or deployment platform secret manager. Do not commit the key.

   ~~~bash
   export GOOGLE_API_KEY="your-key"
   ~~~

4. Start Streamlit:

   ~~~bash
   streamlit run app.py
   ~~~

5. In the sidebar, select a currently available Gemini model ID.

## Human review behavior

The initial graph invocation runs until it reaches `interrupt_before reviewer`. The dashboard displays specialist outputs and offers Continue to Reviewer or Send Guidance & Continue. Only an approved report is marked SUCCESS and archived.

## ChromaDB tokenizer compatibility

The requirements file constrains `tokenizers` to `>=0.13.2,<1` to avoid the `enable_truncation` compatibility error in ChromaDB's bundled ONNX embedding function. CI includes a ChromaDB upsert-and-query integration test.

## Checkpoint persistence

The current InMemorySaver is intended for local demonstration. It is not durable storage. A process restart clears paused tasks and checkpoints. For production, use a database-backed LangGraph checkpointer and shared persistent task store.

## Evaluation

The dashboard reports task counts, reviewer-approved task counts, failures and measured runtime from task records held by the current app process. These are operational measurements, not agent-quality scores. A separate benchmark suite with labeled tasks and reproducible metrics is still required.

## Repository structure

~~~text
nexus/
  agents/       # supervisor, researcher, analyst, reviewer
  graph/        # shared state and LangGraph builder
  memory/       # ChromaDB approved-report archive and retrieval
  tools/        # tools to be integrated into agent nodes
  workers/      # in-process task registry and Celery scaffold
app.py          # Streamlit control deck
requirements.txt
~~~