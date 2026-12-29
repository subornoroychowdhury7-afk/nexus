"""Reproducible, archive-specific calibration for semantic memory retrieval."""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

BENCHMARK_PATH = Path(__file__).with_name("relevance_benchmark.json")
MIN_CALIBRATION_PAIRS = 20
MIN_POSITIVE_PAIRS = 5
MIN_NEGATIVE_PAIRS = 5
DEFAULT_MIN_PRECISION = 0.90


def load_relevance_benchmark(path: Path = BENCHMARK_PATH) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    cases = payload.get("cases", [])
    if not isinstance(cases, list):
        raise ValueError("The relevance benchmark must contain a 'cases' list.")
    return cases


def score_threshold(samples: Iterable[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    """Score one L2 threshold against explicitly human-labeled query/report pairs."""
    tp = fp = tn = fn = 0
    for sample in samples:
        predicted = float(sample["distance"]) <= float(threshold)
        relevant = bool(sample["relevant"])
        if predicted and relevant:
            tp += 1
        elif predicted and not relevant:
            fp += 1
        elif not predicted and relevant:
            fn += 1
        else:
            tn += 1

    predicted_positive = tp + fp
    actual_positive = tp + fn
    precision = tp / predicted_positive if predicted_positive else 0.0
    recall = tp / actual_positive if actual_positive else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "threshold": round(float(threshold), 6),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_thresholds(
    samples: List[Dict[str, Any]],
    thresholds: Optional[Iterable[float]] = None,
    min_precision: float = DEFAULT_MIN_PRECISION,
) -> Dict[str, Any]:
    """Find a conservative F1-optimal threshold without calling it a probability.

    A candidate is eligible only if it meets the requested precision floor.
    Ties prefer higher recall, then the smaller (more conservative) threshold.
    """
    if thresholds is None:
        candidates = {0.0}
        for sample in samples:
            candidates.add(float(sample["distance"]))
        thresholds = sorted(candidates)

    scored = [
        score_threshold(samples, value)
        for value in sorted({float(value) for value in thresholds})
    ]
    eligible = [
        item for item in scored
        if item["precision"] >= min_precision
        and item["true_positives"] + item["false_positives"] > 0
    ]
    recommendation = None
    if eligible:
        recommendation = max(
            eligible,
            key=lambda item: (item["f1"], item["recall"], -item["threshold"]),
        )
    return {
        "metrics": scored,
        "recommended": recommendation,
        "min_precision": min_precision,
        "meets_precision_floor": recommendation is not None,
    }


def calibrate_archive(
    memory_store: Any,
    cases: Optional[List[Dict[str, Any]]] = None,
    min_precision: float = DEFAULT_MIN_PRECISION,
) -> Dict[str, Any]:
    """Run labeled benchmark prompts against approved reports in ChromaDB.

    Only explicitly labeled positives and negatives affect precision/recall.
    Newly archived, unlabeled reports are ignored until benchmark labels are
    reviewed. This prevents a growing archive from silently turning unknown
    reports into false-negative relevance labels.
    """
    cases = cases if cases is not None else load_relevance_benchmark()
    archive = memory_store.list_approved_memories()
    archive_ids = {str(item["id"]) for item in archive}

    samples: List[Dict[str, Any]] = []
    completed_cases = []
    skipped_cases = []
    for case in cases:
        relevant_ids = {str(item) for item in case.get("relevant_memory_ids", [])}
        irrelevant_ids = {str(item) for item in case.get("irrelevant_memory_ids", [])}

        overlap = sorted(relevant_ids & irrelevant_ids)
        missing_relevant = sorted(relevant_ids - archive_ids)
        if overlap:
            skipped_cases.append(
                {"name": case.get("name", "unnamed"), "overlapping_labels": overlap}
            )
            continue
        if missing_relevant:
            skipped_cases.append(
                {"name": case.get("name", "unnamed"), "missing_relevant_ids": missing_relevant}
            )
            continue
        if not relevant_ids or not irrelevant_ids:
            skipped_cases.append(
                {
                    "name": case.get("name", "unnamed"),
                    "reason": "Each benchmark case needs at least one labeled relevant and irrelevant report.",
                }
            )
            continue

        query = str(case.get("query") or "").strip()
        if not query:
            skipped_cases.append(
                {"name": case.get("name", "unnamed"), "reason": "Missing benchmark query."}
            )
            continue

        results = memory_store.query_memories(
            query,
            n_results=max(1, len(archive)),
            max_distance=None,
            approved_only=True,
        )
        returned_ids = {str(item["id"]) for item in results}
        if not relevant_ids.issubset(returned_ids):
            skipped_cases.append(
                {
                    "name": case.get("name", "unnamed"),
                    "reason": "The vector query did not return every labeled positive report.",
                }
            )
            continue

        labeled_ids = relevant_ids | irrelevant_ids
        case_samples = 0
        for item in results:
            memory_id = str(item["id"])
            if item.get("distance") is None or memory_id not in labeled_ids:
                continue
            samples.append(
                {
                    "query_name": case.get("name", "unnamed"),
                    "memory_id": memory_id,
                    "distance": float(item["distance"]),
                    "relevant": memory_id in relevant_ids,
                }
            )
            case_samples += 1
        if case_samples:
            completed_cases.append(case.get("name", "unnamed"))
        else:
            skipped_cases.append(
                {"name": case.get("name", "unnamed"), "reason": "No labeled reports returned."}
            )

    positives = sum(bool(item["relevant"]) for item in samples)
    negatives = len(samples) - positives
    enough_data = (
        len(samples) >= MIN_CALIBRATION_PAIRS
        and positives >= MIN_POSITIVE_PAIRS
        and negatives >= MIN_NEGATIVE_PAIRS
        and len(completed_cases) >= 3
    )
    result: Dict[str, Any] = {
        "archive_size": len(archive),
        "sample_pairs": len(samples),
        "positive_pairs": positives,
        "negative_pairs": negatives,
        "unlabeled_reports_ignored": len(archive_ids - {
            str(item)
            for case in cases
            for item in (case.get("relevant_memory_ids", []) + case.get("irrelevant_memory_ids", []))
        }),
        "completed_cases": completed_cases,
        "skipped_cases": skipped_cases,
        "minimum_pairs": MIN_CALIBRATION_PAIRS,
        "minimum_positive_pairs": MIN_POSITIVE_PAIRS,
        "minimum_negative_pairs": MIN_NEGATIVE_PAIRS,
        "enough_data": enough_data,
        "samples": samples,
    }
    if enough_data:
        result.update(evaluate_thresholds(samples, min_precision=min_precision))
    else:
        result.update(
            {
                "metrics": [],
                "recommended": None,
                "min_precision": min_precision,
                "meets_precision_floor": False,
            }
        )
    return result
