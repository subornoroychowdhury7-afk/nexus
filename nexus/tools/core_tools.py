import json
import math
from typing import Dict, Any, List

def simulated_web_search(query: str) -> str:
    """Simulates a live search engine to fetch top authoritative research facts."""
    query_lower = query.lower()
    
    database = {
        "superconductivity": (
            "[Fact 1] In 2023-2024, controversy remained active regarding LK-99, with global labs "
            "failing to replicate zero resistance, identifying impurities like copper sulfide as the cause of levitation.\n"
            "[Fact 2] Novel research shifted toward high-pressure hydride systems (e.g., sulfur-hydride, "
            "lanthanum-hydride) requiring over 150 GPa to achieve superconductivity near room temperature.\n"
            "[Fact 3] Advanced nickelate-based and cuprate thin-film compounds continue to offer high-temperature "
            "magnetic capabilities at liquid nitrogen thresholds (77 Kelvin)."
        ),
        "quantum computing": (
            "[Fact 1] Logical qubits with high-fidelity physical gate thresholds surpassed 99.9% in late 2024.\n"
            "[Fact 2] Real-time quantum error correction (QEC) was demonstrated experimentally on superconducting grids.\n"
            "[Fact 3] Topological qubit architectures remain a major theoretical pursuit by leading corporate labs."
        )
    }
    
    for key, value in database.items():
        if key in query_lower:
            return f"[Search Results for '{query}']\n{value}"
            
    return f"[Search Results for '{query}']\nNo direct match. Global scientific consensus is focused on emerging material syntheses, high-temperature transition bounds, and high-pressure experimental physics."

def calculate_analytical_metrics(data: List[float]) -> Dict[str, Any]:
    """Calculates comprehensive statistical metrics from structured list data."""
    if not data:
        return {"error": "Empty dataset provided."}
        
    n = len(data)
    mean = sum(data) / n
    variance = sum((x - mean) ** 2 for x in data) / max(1, n - 1)
    std_dev = math.sqrt(variance)
    
    return {
        "count": n,
        "mean": round(mean, 4),
        "variance": round(variance, 4),
        "std_dev": round(std_dev, 4),
        "min": min(data),
        "max": max(data)
    }
