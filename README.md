# NEXUS — Multi-Agent Orchestration System

NEXUS is a LangGraph-based multi-agent workflow prototype. A Gemini-backed supervisor delegates work to specialist agents, a reviewer evaluates the assembled output, and a Streamlit control deck exposes task execution and a human review checkpoint.

> Project status: Active prototype. The Streamlit launch button invokes the actual LangGraph workflow. The reviewer checkpoint is resumable within the running Streamlit process. This is not yet a production deployment.

## Architecture

~~~text
User mission
    |
    v
Supervisor
    |
    +----> Researcher ----+
    |                     |
    +----> Analyst -------+----> Supervisor
                                  |
                                  v
                         Human review checkpoint
                                  |
                                  v
                               Reviewer
                                  |
                                  v
                          Supervisor / End
                                  |
                                  v
                         Approved final report
                                  |
                                  v
                       ChromaDB report archive
~~~

## Current implementation

- Orchestration: LangGraph StateGraph with conditional supervisor routing.
- LLM: Gemini through langchain-google-genai.
- Specialists: Researcher, Analyst and Reviewer nodes.
- Human review: The graph pauses before the Reviewer node. The Streamlit app can resume the same thread and pass optional human guidance to the Reviewer.
- Checkpointing: LangGraph in-memory checkpointer. Checkpoints survive Streamlit reruns while the process remains alive, but are lost when the process restarts.
- Report archive: Reviewer-approved final reports are saved to ChromaDB and can be searched from the Memory Explorer.
- Task tracking: In-process task registry with real status, runtime and execution logs.

## Important limitations

- The Researcher currently performs LLM-based research synthesis. A live web-search connector is not yet wired into the Researcher node; do not treat its output as verified live research.
- The Analyst currently performs LLM-based analysis of task context. CSV upload and deterministic Pandas/Scikit-learn execution are not yet connected to the dashboard.
- ChromaDB is currently used as an approved-report archive. Retrieved memories are not yet injected automatically into agent prompts.
- The task registry is in process, not a distributed task queue.
- The Celery configuration is a starting point only. Redis, a production worker, and a persistent task backend must be configured and tested separately.
- Runtime metrics in the dashboard are real measurements from the current process, not a statistically meaningful quality benchmark.
- Gemini API and model availability depend on the configured credentials and model ID.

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

3. Set a Gemini API key using an environment variable or your deployment platform's secret manager. Do not commit the key.

   ~~~bash
   # macOS/Linux
   export GOOGLE_API_KEY="your-key"
   # Windows PowerShell
   # $env:GOOGLE_API_KEY="your-key"
   ~~~

   You may alternatively set GEMINI_API_KEY. The app maps it to GOOGLE_API_KEY when needed.

4. Start Streamlit:

   ~~~bash
   streamlit run app.py
   ~~~

5. In the sidebar, enter a currently available Gemini model ID. The default is gemini-3.5-flash-lite; override it if that model is unavailable to your API project.

## Human review behavior

The initial graph invocation runs until it reaches interrupt_before reviewer. The dashboard displays the actual specialist outputs and offers:

- Continue to Reviewer: resume the saved thread without extra guidance.
- Send Guidance & Continue: write guidance into the saved state and resume the same thread.

The reviewer then returns either approved or needs_revision. Only an approved report is marked SUCCESS and archived.

## ChromaDB tokenizer compatibility

The requirements file constrains `tokenizers` to `>=0.13.2,<1`. ChromaDB's bundled default ONNX MiniLM embedding function currently uses tokenizer APIs removed in `tokenizers` 1.0. The constraint avoids the `enable_truncation` AttributeError during report upserts. The CI suite includes a ChromaDB upsert-and-query integration test to catch regressions.

## Checkpoint persistence

The current InMemorySaver is intended for local demonstration. It is not durable storage. A process restart clears paused tasks and their checkpoints. For a production deployment, replace it with a database-backed LangGraph checkpointer and use a shared persistent task store.

## Evaluation

The dashboard reports task counts, reviewer-approved task counts, failures and measured runtime from task records held by the current app process. These are operational measurements, not agent-quality scores. A separate benchmark suite with labeled tasks and reproducible metrics is still required.

## Repository structure

~~~text
nexus/
  agents/       # supervisor, researcher, analyst, reviewer
  graph/        # shared state and LangGraph builder
  memory/       # ChromaDB approved-report archive
  tools/        # tools to be integrated into agent nodes
  workers/      # in-process task registry and Celery scaffold
app.py          # Streamlit control deck
requirements.txt
~~~
