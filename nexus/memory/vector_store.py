import os
import chromadb
from typing import List, Dict, Any

class NexusMemoryStore:
    def __init__(self, persist_dir: str = "NEXUS/data/chroma_db"):
        os.makedirs(persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_dir)
        # Use a default fallback collection
        self.collection = self.client.get_or_create_collection(
            name="nexus_execution_history"
        )

    def save_memory(self, doc_id: str, document: str, metadata: Dict[str, Any]):
        """Saves a structured report document to the long-term vector store."""
        # ChromaDB requires string values in metadatas dict for certain versions
        safe_metadata = {k: str(v) for k, v in metadata.items()}
        self.collection.add(
            documents=[document],
            metadatas=[safe_metadata],
            ids=[doc_id]
        )

    def query_memories(self, query_text: str, n_results: int = 2) -> List[Dict[str, Any]]:
        """Queries the collection for closest matches to assist agents."""
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results
        )
        
        formatted_results = []
        if results and results.get("documents"):
            for i in range(len(results["documents"][0])):
                formatted_results.append({
                    "document": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
                    "id": results["ids"][0][i]
                })
        return formatted_results
