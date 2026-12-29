"""Seed a new persistent Chroma volume with the verified starter archive.

The import runs only when the collection is empty. Existing user data is never
overwritten on container restarts.
"""
import json
import os
from pathlib import Path

import chromadb

DB_PATH = os.getenv("PERSIST_DIRECTORY", "/chroma/chroma")
SEED_PATH = Path("/app/approved_reports_seed.json")


def main() -> None:
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name="nexus_execution_history")

    if collection.count() > 0:
        print(f"Chroma archive already contains {collection.count()} record(s); seed skipped.")
        return

    payload = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    valid = [
        item for item in records
        if item.get("id")
        and str(item.get("document") or "").strip()
        and (item.get("metadata") or {}).get("type") == "approved_final_report"
    ]
    if not valid:
        print("No valid approved reports found in the starter archive.")
        return

    collection.upsert(
        ids=[str(item["id"]) for item in valid],
        documents=[str(item["document"]) for item in valid],
        metadatas=[
            {str(key): str(value) for key, value in item.get("metadata", {}).items()}
            for item in valid
        ],
    )
    print(f"Seeded {len(valid)} verified approved report(s) into Chroma.")


if __name__ == "__main__":
    main()
