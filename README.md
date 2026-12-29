# 🌌 NEXUS — Multi-Agent Orchestration System

NEXUS is a professional multi-agent orchestration framework designed to handle complex research, deep data analytics, human-in-the-loop quality check-points, and long-term vector memory caching.

Built natively using **LangGraph**, **ChromaDB**, and **Gemini 2.5/3.5 models**, NEXUS coordinates dedicated agent nodes to automatically research topics, evaluate statistics, and generate polished intelligence briefs.

---

## 🚀 How It Works (Simplified)

Think of NEXUS as an automated research agency containing 4 key digital officers:

```
          [User Mission Request]
                     │
                     ▼
          ┌──────────────────────┐
          │   Supervisor Node    │ ◄─── (Orchestrator & Decision Router)
          └──────────┬───────────┘
                     │
         ┌───────────┼───────────┐
         ▼           ▼           ▼
    ┌─────────┐ ┌─────────┐ ┌─────────┐
    │Researcher│ │ Analyst │ │Reviewer │
    │ (Search)│ │(Math/ML)│ │  (QA)   │
    └─────────┘ └─────────┘ └─────────┘
```

1. **The Supervisor (The Brain)**: Receives your target objective, outlines a dynamically generated subtask execution roadmap, and routes work to the specialized agent best suited for the job.
2. **The Researcher (The Collector)**: Performs semantic simulated web searches and organizes external scientific facts.
3. **The Analyst (The Quant)**: Processes structured datasets, checks critical mathematical thresholds, and provides computational insights.
4. **The Reviewer (The Gatekeeper)**: Aggregates all reports, compares outputs to quality metrics, requests human feedback if needed, and approves the final artifact.

---

## 🛠️ Tech Stack & Key Features

* **Stateful Graph Design**: Structured using **LangGraph** with active loop control preventing execution deadlocks.
* **Smart Long-term Memory**: Persisted vector embeddings generated with **ChromaDB** to recall previous workflows and reports.
* **Human-In-The-Loop**: Pause checkpoints before final reports are authorized, allowing manual edits or strategic updates.
* **Modern Dark-themed UI**: Includes a responsive **Streamlit** control panel.

---

## 📦 Quick Local Run

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/subornoroychowdhury7-afk/nexus.git
   cd nexus
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Streamlit Dashboard**:
   ```bash
   streamlit run app.py
   ```
