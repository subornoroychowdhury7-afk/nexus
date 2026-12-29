# NEXUS — Multi-Agent AI Workbench

NEXUS turns an everyday question or work request into a structured report through a coordinated team of AI agents. A person describes the mission, NEXUS checks its approved-report memory, specialist agents prepare and analyze the work, a human can inspect the draft, and a Reviewer checks it before an approved report is archived for future use.

> **Project status: active prototype / portfolio project.** NEXUS demonstrates multi-agent orchestration, human-in-the-loop review, semantic memory retrieval and an accessible Streamlit workflow. It is not a production-grade research service. See the limits below.

## What happens from start to finish?

```text
You describe a mission in everyday language
                    |
                    v
      Search approved reports in memory
                    |
             relevant context
                    |
                    v
       Supervisor coordinates the work
                    |
          +---------+---------+
          |                   |
          v                   v
      Researcher            Analyst
   prepares briefing     examines and structures
          |                the findings
          +---------+---------+
                    |
                    v
       You inspect the draft and may
          send guidance to the Reviewer
                    |
                    v
                Reviewer
                    |
          +---------+---------+
          |                   |
          v                   v
   Needs revision          Approved
                              |
                              v
                  Save approved final report
                    in ChromaDB memory
                              |
                              v
                 A later related mission
                   can retrieve the report
```

### The agents, in plain language

- **Supervisor:** Coordinates the workflow and decides which specialist should act next.
- **Researcher:** Produces a structured, model-assisted research briefing.
- **Analyst:** Adds analytical framing, comparisons, data requirements and evaluation methods.
- **Reviewer:** Checks the combined work for relevance, completeness, consistency and the user's requirements.
- **You:** Stay in the loop. Inspect the draft and optionally send guidance before the Reviewer runs.

Reviewer approval is a quality-control step, not a guarantee that every claim has been independently verified.

## What is in the Streamlit app?

The app is organized around four simple areas:

1. **Start a mission** — enter a request in everyday language and follow its progress.
2. **How NEXUS works** — see the end-to-end process and the current capabilities and limitations.
3. **Memory library** — search shared approved reports, run relevance calibration, and (for an authenticated administrator) export or restore a JSON backup.
4. **Activity** — view mission statuses and process-level runtime measurements.

The active mission shows which approved reports were retrieved and supplied to the Researcher and Analyst. Mission details are private to the browser session that created them. The execution log and raw agent outputs remain available under technical details.

## Semantic memory

Only reports with metadata `type=approved_final_report` are eligible for automatic memory injection. The report library is shared across users, but each user's mission prompts, drafts, and activity are session-scoped. An authenticated administrator is required to publish new reports to the shared archive or to export and restore archive backups. Do not submit personal, private, or confidential material to a shared project archive.

- NEXUS uses Chroma's embedding search and L2 distance. A lower distance means a closer vector match; it is **not** a probability or a universal measure of factual relevance.
- The initial fallback cutoff is `1.0`. Set `NEXUS_MEMORY_MAX_DISTANCE` to override it. Invalid, negative or non-finite values fall back to 1.0.
- Up to three qualifying reports are passed to the Researcher and Analyst; each document is truncated to 4,000 characters.
- Memory Explorer displays ranked results without the automatic-retrieval cutoff. It is normal to see Explorer results with distances above 1.0 that are not automatically injected.
- If memory retrieval is unavailable, NEXUS logs the issue and continues without old context.
- Retrieved reports are contextual references, not verified facts.

### Archive-specific relevance calibration

The Memory Library includes a benchmark of human-labeled example queries and relevant report IDs in `nexus/memory/relevance_benchmark.json`.

Calibration:
- queries all approved reports for each benchmark question;
- compares returned IDs with explicitly labeled relevant and irrelevant IDs; newly archived, unlabeled reports are excluded from the metric calculations;
- evaluates candidate L2 cutoffs using precision, recall and F1;
- prefers a cutoff that meets the selected precision floor, with F1 and recall used to compare eligible candidates;
- refuses to recommend a new cutoff when the sample is too small.

The current minimum is 20 query/report pairs, at least five relevant pairs, five unrelated pairs and three complete benchmark queries. These safeguards prevent a tiny example set from being presented as robust calibration.

**Important:** The benchmark is a small, archive-specific starting set, not a universal benchmark. Review and expand the labels whenever the report archive or intended user tasks change. Validate the suggested cutoff on a separate hold-out set before treating it as a dependable production setting. The UI lets you apply a suggestion for the current browser session and displays the environment setting to copy into deployment configuration; it does not silently change the production default.

## Durable Chroma storage

NEXUS supports two modes:

- **Local mode:** `NexusMemoryStore` uses Chroma's `PersistentClient` at `NEXUS_CHROMA_PATH` (or `data/chroma_db`). This is suitable for local development. It survives process restarts on the same machine but does not protect data if a hosted platform discards the app filesystem.
- **Remote mode:** Set `CHROMA_HOST` and `CHROMA_PORT` to connect to a standalone Chroma server. Remote HTTP requests use a bounded timeout (default 15 seconds; configurable from 1 to 120). Full HTTP(S) URLs, including supported reverse-proxy path prefixes, are preserved. The Chroma server must write to a durable mounted volume and have a backup plan. Keep it on a private network; when using a Chroma bearer token, TLS is mandatory. Do not expose an unauthenticated database to the public internet.

### Render deployment (included Blueprint)

The repository includes `render.yaml`, `chroma/Dockerfile`, and `chroma/start.sh` for a two-service Render setup:

- `nexus-app`: public Streamlit web service.
- `nexus-chroma`: private Chroma server with a 1 GB persistent disk mounted at `/data`.
- The Streamlit app connects to Chroma using the private service hostname and port.
- When the Streamlit app first connects, it imports only missing starter report IDs from `data/approved_reports_seed.json`. Existing approved reports are never overwritten; additional archive records remain untouched.

**Deploy it:**

1. Push or merge this repository branch to the GitHub branch you intend to deploy.
2. In Render, create a new Blueprint and select this repository. Review the services and disk in `render.yaml`.
3. Set the `GOOGLE_API_KEY` secret for `nexus-app` in the Render Dashboard. Do not commit a real API key.
4. Set a random `NEXUS_ADMIN_TOKEN` secret of at least 24 characters on `nexus-app`. The public app requires this token before allowing approved-memory backups or restores; authorization is checked on the server.
5. Deploy both services in the same region and wait for the private Chroma service to become healthy before testing the app.
6. Open the public `nexus-app` URL. In the sidebar, use **Refresh system status** and verify that the app reports a remote memory database connection and the expected approved report count.
7. Run a mission, approve its report, then export an approved-memory backup from **Memory library** (administrator access required).
8. Verify persistence by restarting/redeploying the Chroma service and confirming that the report count and a known report remain available.

The included Blueprint uses Render's Starter plan for the Streamlit web app and Standard plan for the private Chroma service (1 CPU / 2 GB RAM), plus a 1 GB persistent disk. Chroma's deployment guidance recommends at least about 2 GB of RAM, so the smaller Starter plan is not used for the database. Check Render's current pricing and disk limits before deploying. Persistent disks preserve files only under their mount path, are attached to a single service instance, and have deployment/availability trade-offs. The Chroma service is private so it is not directly exposed to public traffic. The pinned v1.x image keeps its default server command and runs `chroma run /config.yaml`; the bundled configuration sets `persist_path: "/data"`, where Render mounts the persistent disk. The Python Streamlit app seeds starter records over the private HTTP connection. The published CLI image uses its bundled single-node configuration; this is why the Render disk mount must match `/data`. For a higher-assurance deployment, also schedule backups and test restoration regularly.

### Chroma configuration variables

| Variable | Purpose |
|---|---|
| `CHROMA_HOST` | Remote Chroma hostname. If omitted, use local disk mode. |
| `CHROMA_PORT` | Remote Chroma HTTP port (default 8000 in the included Blueprint). |
| `CHROMA_SSL` | Use TLS for remote Chroma. |
| `CHROMA_AUTH_TOKEN` | Optional Chroma token-auth credential. Keep it secret. |
| `CHROMA_REQUIRE_AUTH` | Fail startup when a token is required but missing. |
| `CHROMA_TENANT`, `CHROMA_DATABASE` | Optional Chroma tenant/database selection. |
| `CHROMA_REQUEST_TIMEOUT_SECONDS` | Bounded deadline for remote Chroma requests (1–120 seconds; default 15). |
| `NEXUS_CHROMA_PATH` | Local persistent directory when remote Chroma is not configured. |
| `NEXUS_MEMORY_MAX_DISTANCE` | Automatic memory retrieval cutoff. |
| `NEXUS_ADMIN_TOKEN` | Server-side secret required for archive backup/restore controls (minimum 24 characters). |

### Existing archive migration and backups

The verified five-report archive visible during implementation is included in `data/approved_reports_seed.json` for a fresh empty Chroma volume. The original mutable `data/chroma_db` binary files have been removed from the working tree so the application database is no longer tracked as source code.

For any additional reports in an existing deployment:
1. Use **Memory library → Download approved-memory backup** after deploying the updated app against the old archive (or export the reports from your existing Chroma environment).
2. Point the new deployment at its persistent Chroma service.
3. Use **Restore from a NEXUS JSON backup → Import approved reports**.
4. Search for a few known report IDs and verify the contents before retiring the old storage.

Imports accept only records whose metadata type is `approved_final_report`. Keep backups in a private, access-controlled location.

## Run locally

1. Clone the repository and enter the folder:

   ```bash
   git clone https://github.com/subornoroychowdhury7-afk/nexus.git
   cd nexus
   ```

2. Create a virtual environment and install the dependencies:

   ```bash
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows PowerShell
   # .venv\\Scripts\\Activate.ps1
   pip install -r requirements.txt
   ```

3. Set your Gemini key through an environment variable or `.streamlit/secrets.toml`. Do not commit the secret:

   ```bash
   export GOOGLE_API_KEY="your-key"
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

Local mode uses `data/chroma_db`. This is a local development convenience; a deployment that needs persistence across infrastructure replacement should connect to a persistent Chroma service.

## Current limitations — read before presenting as production

- **Research sources:** The Researcher currently performs LLM-based synthesis. A live web-search connector is not wired into the Researcher; its output should not be described as verified live research.
- **Data analysis:** The Analyst currently performs model-assisted reasoning. The dashboard does not yet upload and execute CSVs through deterministic Pandas or Scikit-learn pipelines.
- **Task history:** The task registry is in-process. Each browser session can only list, open, resume, or update the status of its own missions; task history disappears when the Streamlit process restarts.
- **Workflow checkpoints:** LangGraph uses an in-memory checkpointer. A paused human-review checkpoint is lost on process restart. A durable database-backed checkpointer is a separate future improvement.
- **Background execution:** Missions currently run synchronously in the Streamlit process. The Celery scaffold is not yet a validated production worker setup.
- **Memory durability:** Remote Chroma storage persists only if its server's volume and backups are configured correctly. The Render Blueprint is a concrete deployment path, not proof that a service has been deployed or tested on your account.
- **Calibration:** The labeled benchmark is small and archive-specific. Its recommendation is a starting point that needs additional reviewed examples and hold-out validation.
- **Model quality:** Reviewer approval is not external fact checking, and no claim about measured model accuracy should be made unless a dataset was actually processed.

## Tests and CI

Run the suite locally:

```bash
python -m compileall -q app.py nexus tests
python -m unittest discover -s tests -v
```

GitHub Actions runs module compilation and unit/Chroma integration tests on pushes to `main` and on pull requests targeting `main`.

## Repository structure

```text
app.py
render.yaml
chroma/
  Dockerfile
  start.sh
data/
  approved_reports_seed.json
nexus/
  agents/
  graph/
  memory/
    vector_store.py
    calibration.py
    relevance_benchmark.json
  tools/
  workers/
tests/
```
