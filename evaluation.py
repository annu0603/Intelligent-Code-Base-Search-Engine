"""
evaluation.py — IR evaluation: Precision@K, Recall@K, MRR.

Auto-generates evaluation queries from the ACTUAL indexed chunks so
metrics are always meaningful regardless of which repo is loaded.
"""

import re
from typing import List, Dict, Callable, Optional


# ── Core metric functions ─────────────────────────────────────────────────────

def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if k <= 0 or not retrieved:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in set(relevant)) / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    return sum(1 for r in retrieved[:k] if r in set(relevant)) / len(set(relevant))


def reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    rel_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in rel_set:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(rr_list: List[float]) -> float:
    return sum(rr_list) / len(rr_list) if rr_list else 0.0


# ── Result key ────────────────────────────────────────────────────────────────

def _result_key(result: Dict) -> str:
    return f"{result.get('file', '')}::{result.get('function', '')}"


# ── Auto-generate queries from indexed chunks ─────────────────────────────────

def _function_to_query(func_name: str, content: str) -> str:
    """
    Convert a chunk's function name + first lines of content into
    a natural-language search query.
    """
    # Clean up name: snake_case / camelCase → words
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", func_name)
    name = re.sub(r"[_\-]", " ", name).lower().strip()

    # Remove generic suffixes/prefixes
    name = re.sub(r"\b(block|part|section)\b\s*\d*", "", name).strip()

    # Map common patterns to natural language queries
    query_map = [
        (r"import|librar|depend",                  "import libraries and dependencies"),
        (r"load.?data|read.?data|data.?load",      "load and read dataset"),
        (r"preprocess|clean.?data|wrangl",         "preprocess and clean data"),
        (r"train.?test|split.?data",               "split data into train and test sets"),
        (r"standard|normaliz|scal|feature.?eng",   "scale and normalize features"),
        (r"model.?def|build.?model|defin.?model|sequential|architect",
                                                   "define neural network model architecture"),
        (r"compil|model.?config",                  "compile and configure model"),
        (r"train|fit.?model|model.?train|model.?fit|history",
                                                   "train model and track training history"),
        (r"evaluat|assess|metric|accuracy",        "evaluate model performance metrics"),
        (r"predict|infer|classif",                 "make predictions using trained model"),
        (r"plot|visual|chart|graph|matplot|figure","visualize results and plot graphs"),
        (r"ui|app|streamlit|interface|display|button|widget",
                                                   "create user interface and display results"),
        (r"save|export|checkpoint|dump",           "save and export trained model"),
        (r"connect|database|db|sql|query",         "connect to database"),
        (r"util|helper",                           "utility helper functions"),
        (r"main|entry|run|start",                  "main entry point and execution"),
        (r"class\s+\w+|class_",                    "class definition and methods"),
    ]

    for pattern, query in query_map:
        if re.search(pattern, name, re.IGNORECASE):
            return query

    # Fallback: use cleaned name as query
    if len(name) > 3:
        return name
    # Last resort: peek at first non-blank line of content
    for line in content.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and len(stripped) > 10:
            # Extract meaningful words
            words = re.findall(r"[a-zA-Z]{3,}", stripped)[:6]
            if words:
                return " ".join(words[:5]).lower()
    return func_name.replace("_", " ")


def generate_queries_from_chunks(chunks: List[Dict], max_queries: int = 8) -> List[Dict]:
    """
    Auto-generate evaluation test cases from actual indexed chunks.
    Groups chunks by semantic name, picks representative queries,
    and sets the relevant_keys to all chunks matching that group.
    """
    if not chunks:
        return _fallback_queries()

    # Group chunks by inferred query
    query_to_chunks: Dict[str, List[Dict]] = {}
    for chunk in chunks:
        q = _function_to_query(chunk["function"], chunk["content"])
        if q not in query_to_chunks:
            query_to_chunks[q] = []
        query_to_chunks[q].append(chunk)

    # Sort by group size descending (more relevant keys = more meaningful eval)
    sorted_groups = sorted(query_to_chunks.items(), key=lambda x: len(x[1]), reverse=True)

    # Pick top N diverse queries
    selected = sorted_groups[:max_queries]

    test_cases = []
    for query, group_chunks in selected:
        relevant_keys = [
            f"{c['file']}::{c['function']}"
            for c in group_chunks
        ]
        # Pick best description from chunk content
        desc = _describe_group(group_chunks)
        test_cases.append({
            "query": query,
            "relevant_keys": relevant_keys,
            "description": desc,
            "auto_generated": True,
        })

    return test_cases if test_cases else _fallback_queries()


def _describe_group(chunks: List[Dict]) -> str:
    files = list({c["file"] for c in chunks})
    funcs = [c["function"] for c in chunks[:3]]
    file_str = ", ".join(files[:2])
    func_str = ", ".join(funcs)
    return f"Functions: {func_str} in {file_str}"


def _fallback_queries() -> List[Dict]:
    return [
        {"query": "main function entry point", "relevant_keys": [], "description": "fallback"},
        {"query": "data processing", "relevant_keys": [], "description": "fallback"},
        {"query": "model training", "relevant_keys": [], "description": "fallback"},
        {"query": "predict output", "relevant_keys": [], "description": "fallback"},
        {"query": "initialize configuration", "relevant_keys": [], "description": "fallback"},
    ]


# ── Evaluation harness ────────────────────────────────────────────────────────

def evaluate(
    search_fn: Callable[[str, int], List[Dict]],
    test_cases: List[Dict],
    k: int = 5,
) -> Dict:
    """
    Run evaluation over test_cases.
    test_cases: [{ "query", "relevant_keys", "description" }, ...]
    search_fn: fn(query: str, k: int) -> List[result_dicts]
    """
    per_query = []
    prec_list, rec_list, rr_list = [], [], []

    for tc in test_cases:
        query    = tc.get("query", "")
        relevant = tc.get("relevant_keys", [])

        results        = search_fn(query, k)
        retrieved_keys = [_result_key(r) for r in results]

        p  = precision_at_k(retrieved_keys, relevant, k)
        r  = recall_at_k(retrieved_keys, relevant, k)
        rr = reciprocal_rank(retrieved_keys, relevant)

        prec_list.append(p)
        rec_list.append(r)
        rr_list.append(rr)

        per_query.append({
            "query":           query,
            "description":     tc.get("description", ""),
            "retrieved_keys":  retrieved_keys[:k],
            "relevant_keys":   relevant,
            "precision@k":     round(p, 4),
            "recall@k":        round(r, 4),
            "reciprocal_rank": round(rr, 4),
            "top_results":     results[:k],
        })

    def _mean(lst):
        return round(sum(lst) / len(lst), 4) if lst else 0.0

    return {
        "k":                k,
        "num_queries":      len(test_cases),
        "mean_precision@k": _mean(prec_list),
        "mean_recall@k":    _mean(rec_list),
        "MRR":              round(mean_reciprocal_rank(rr_list), 4),
        "per_query":        per_query,
    }


# ── Legacy constant (kept for backward compat) ────────────────────────────────
DEMO_QUERIES = []  # Now generated dynamically from chunks; see generate_queries_from_chunks()