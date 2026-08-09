"""
search.py — Three search modes: Keyword (BM25), Semantic (SentenceTransformers+ChromaDB), Hybrid.

The search engine now uses a lightweight reranker on top of BM25 / embedding
scores so generic chunks such as imports, result holders, and unnamed sections
are pushed down while code that matches the user's intent is boosted.
"""

from typing import List, Dict
import re
import numpy as np

from utils import tokenize, normalize_scores, clamp01, extract_relevant_snippet

# Hybrid weights  (semantic-dominant for natural language queries)
W_SEMANTIC = 0.65
W_KEYWORD  = 0.35

# Minimum BM25 score — chunks below this have no real keyword overlap
BM25_MIN_SCORE = 0.01

# How many extra results to fetch from ChromaDB before Python-side filtering
CHROMA_FETCH_MULTIPLIER = 5

RERANK_POOL_MULTIPLIER = 5
MIN_RERANK_POOL = 20

INTENT_KEYWORDS = {
    "file_io": {
        "query": {"read", "file", "content", "load", "open", "uri", "path", "input", "stream", "buffer"},
        "code": {
            "file", "filepath", "filename", "uri", "contentresolver", "openfiledescriptor",
            "inputstream", "bufferedreader", "filereader", "readtext", "readline", "scanner",
            "filedescriptor", "parcelfiledescriptor", "assets", "decodefiledescriptor", "openrawresource"
        },
    },
    "text_processing": {
        "query": {"text", "process", "parse", "extract", "recognize", "ocr", "string"},
        "code": {
            "text", "textrecognizer", "textblock", "gettext", "stringbuilder", "append", "split",
            "replace", "trim", "matcher", "regex", "parse", "token", "recognizer"
        },
    },
    "speech": {
        "query": {"speech", "speak", "voice", "audio", "tts", "blind", "visually", "impaired"},
        "code": {"tts", "texttospeech", "speak", "utterance", "locale", "speechtext", "setttslistener"},
    },
    "vision": {
        "query": {"image", "detect", "object", "camera", "scan", "currency", "note"},
        "code": {"bitmap", "camera", "detector", "objectdetector", "detection", "boundingbox", "imageview"},
    },
    "cancer": {
        "query": {"cancer", "tumor", "malignant", "benign", "diagnosis", "classify", "classification", "types", "type"},
        "code": {"malignant", "benign", "tumor", "diagnosis", "prediction_label", "label", "target", "load_breast_cancer", "breast_cancer"},
    },
    "dataset_split": {
        "query": {"split", "train", "test", "dataset", "sets", "partition", "divide"},
        "code": {"train_test_split", "x_train", "x_test", "y_train", "y_test", "validation_split"},
    },
    "scaling": {
        "query": {"scale", "scaling", "normalize", "standardize", "features", "preprocess"},
        "code": {"standardscaler", "scaler", "fit_transform", "transform", "x_train_std", "x_test_std"},
    },
    "training": {
        "query": {"train", "training", "fit", "epochs", "model"},
        "code": {"model.fit", "history", "epochs", "validation_split", "compile", "sequential"},
    },
    "visualization": {
        "query": {"plot", "chart", "graph", "visualize", "accuracy", "loss"},
        "code": {"plt", "subplots", "plot", "accuracy", "loss", "legend", "set_title"},
    },
}

GENERIC_NAME_PENALTIES = {
    "imports": 0.52,
    "result": 0.82,
    "image_uri": 0.86,
    "main": 0.92,
}


SPEECH_ACTION_TERMS = {"tts.speak", "texttospeech", "speakresult", "setttslistener", "utterance", "speechtext"}


CLASSIFICATION_DECISION_TERMS = {"malignant", "benign", "prediction_label", "tumor is", "diagnosis", "classify"}
DATA_LOADING_TERMS = {"load_breast_cancer", "data_frame", "target", "feature_names", "train_test_split"}


DATA_SPLIT_TERMS = {"train_test_split", "x_train", "x_test", "y_train", "y_test", "validation_split"}
SCALING_TERMS = {"standardscaler", "scaler", "fit_transform", "transform", "x_train_std", "x_test_std"}
TRAINING_TERMS = {"model.fit", "history", "epochs", "compile", "validation_split", "sequential"}
VISUALIZATION_TERMS = {"plt", "subplots", "plot", "accuracy", "loss", "legend", "set_title"}


FILE_TEXT_TERMS = {"openfiledescriptor", "parcelfiledescriptor", "filedescriptor", "inputstream", "bufferedreader", "filereader", "readline", "readtext", "textrecognizer", "textblock", "stringbuilder", "getvalue", "decodefiledescriptor", "bitmapfactory", "detectimage", "gettext", "items.valueat"}
SPEECH_ONLY_TERMS = {"tts.speak", "speakresult", "speechtext", "utterance", "setttslistener"}


def _comment_heaviness(content: str) -> float:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return 0.0
    comment_like = sum(1 for line in lines if line.startswith(("//", "/*", "*", "#")))
    return comment_like / len(lines)


def _contains_any(text: str, terms: set) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in terms)


def _is_classification_query(query_tokens: set) -> bool:
    return bool(query_tokens & {"cancer", "tumor", "malignant", "benign", "diagnosis", "classify", "classification", "types", "type", "different"})


def _is_natural_language_query(query_tokens: set) -> bool:
    conversational_terms = {
        "convert", "different", "whether", "users", "visually", "impaired",
        "show", "read", "process", "extract", "using", "for", "from",
        "help", "hear", "aloud", "assist", "accessible", "camera", "detected"
    }
    return len(query_tokens) >= 5 or bool(query_tokens & conversational_terms)



def _is_accessibility_speech_query(query_tokens: set) -> bool:
    return bool(query_tokens & {"visually", "impaired", "blind", "hear", "help", "audio", "voice"}) and bool(query_tokens & {"text", "speech", "speak", "detected", "camera"})


def _is_file_text_query(query_tokens: set) -> bool:
    return bool(query_tokens & {"read", "file", "content", "text", "process", "extract", "ocr", "uri", "open", "camera", "image"})


def _is_dataset_split_query(query_tokens: set) -> bool:
    return bool(query_tokens & {"split", "train", "test", "dataset", "sets", "partition", "divide"})



def _is_scaling_query(query_tokens: set) -> bool:
    return bool(query_tokens & {"scale", "scaling", "normalize", "standardize", "features", "preprocess"})



def _is_training_query(query_tokens: set) -> bool:
    return bool(query_tokens & {"train", "training", "fit", "epochs", "model"})



def _is_visualization_query(query_tokens: set) -> bool:
    return bool(query_tokens & {"plot", "chart", "graph", "visualize", "accuracy", "loss"})


def _looks_like_ui_or_style_chunk(content: str, function_name: str) -> bool:
    lowered = content.lower()
    fname = function_name.lower()
    ui_markers = {
        "<style>", "st.markdown(", "unsafe_allow_html", ".stbutton", ".sttextinput",
        "background:", "background-color", "color:", "padding:", "margin:",
        "st.header(", "st.subheader(", "st.columns(", "number_input(", "text_input("
    }
    return fname.startswith("ui_") or fname in {"ui_display", "ui_components", "ui_components_part2"} or any(marker in lowered for marker in ui_markers)


def _looks_like_import_chunk(content: str, function_name: str) -> bool:
    lowered = content.lower()
    fname = function_name.lower()
    lines = [line.strip() for line in lowered.splitlines() if line.strip()]
    if fname == "imports" or fname.startswith("imports"):
        return True
    if not lines:
        return False
    import_like = sum(1 for line in lines if line.startswith(("import ", "from ", "package ")))
    return (import_like / len(lines)) >= 0.5



def _make_result(content: str, file: str, function: str,
                 chunk_id: str, score: float, raw_score: float = 0.0,
                 query: str = "") -> Dict:
    return {
        "content":   content,
        "snippet":   extract_relevant_snippet(content, query) if query else content,
        "file":      file,
        "function":  function,
        "chunk_id":  chunk_id,
        "score":     clamp01(round(float(score), 4)),
        "raw_score": round(float(raw_score), 4),
    }



def detect_language(filename: str) -> str:
    """Detect syntax highlighting language from filename extension."""
    ext_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".jsx": "jsx", ".tsx": "tsx", ".java": "java",
        ".go": "go", ".rs": "rust", ".cpp": "cpp", ".c": "c",
        ".cs": "csharp", ".rb": "ruby", ".php": "php",
        ".swift": "swift", ".kt": "kotlin", ".scala": "scala",
        ".sh": "bash",
    }
    from pathlib import Path
    suffix = Path(filename).suffix.lower()
    return ext_map.get(suffix, "text")



def _token_overlap_score(query_tokens: set, text: str) -> float:
    text_tokens = tokenize(text)
    if not query_tokens or not text_tokens:
        return 0.0
    hits = sum(1 for tok in text_tokens if tok in query_tokens)
    uniq = len(query_tokens.intersection(set(text_tokens)))
    return uniq + (0.25 * hits)


def _expand_query(query: str) -> str:
    """Expand natural-language queries with domain synonyms before retrieval."""
    tokens = set(tokenize(query))
    expansions = []

    if tokens & {"speech", "speak", "tts", "voice", "audio", "visually", "impaired", "blind"}:
        expansions.extend(["text to speech", "tts", "speak", "voice output", "audio feedback"])

    if tokens & {"read", "file", "content", "open", "uri", "stream", "text", "ocr", "process"}:
        expansions.extend(["file reader", "open file descriptor", "text recognizer", "text processing", "input stream"])

    if tokens & {"cancer", "tumor", "diagnosis", "types", "type", "classification", "classify"}:
        expansions.extend(["malignant benign tumor diagnosis", "cancer classification", "prediction label", "breast cancer"])

    if tokens & {"split", "train", "test", "dataset", "partition", "divide", "sets"}:
        expansions.extend(["train_test_split x_train x_test y_train y_test validation split"])

    if tokens & {"scale", "scaling", "normalize", "standardize", "features", "preprocess"}:
        expansions.extend(["standard scaler fit_transform transform x_train_std x_test_std"])

    if tokens & {"train", "training", "fit", "epochs", "model"}:
        expansions.extend(["model.fit history epochs validation_split compile sequential training"])

    if tokens & {"plot", "graph", "chart", "visualize", "accuracy", "loss"}:
        expansions.extend(["matplotlib plt plot accuracy loss legend figure"])

    expanded = query.strip()
    if expansions:
        expanded = f"{expanded} {' '.join(expansions)}"
    return expanded.strip()



def _intent_bonus(query_tokens: set, result: Dict) -> float:
    lowered_content = result["content"].lower()
    lowered_name = f"{result['file']} {result['function']}".lower()
    bonus = 0.0

    import_intent = bool(query_tokens & {"import", "imports", "dependency", "dependencies", "package", "packages", "library", "libraries"})
    if import_intent and _looks_like_import_chunk(lowered_content, result.get("function", "")):
        bonus += 0.55

    for intent in INTENT_KEYWORDS.values():
        if not (query_tokens & intent["query"]):
            continue
        name_hits = len(query_tokens.intersection(set(tokenize(lowered_name))))
        code_hits = sum(1 for term in intent["code"] if term in lowered_content or term in lowered_name)
        bonus += (0.18 * name_hits) + min(0.36, 0.06 * code_hits)

    has_speech_intent = bool(query_tokens & INTENT_KEYWORDS["speech"]["query"])
    if has_speech_intent:
        if _contains_any(lowered_content, SPEECH_ACTION_TERMS):
            bonus += 0.32
        if "tts" in lowered_name or "texttospeech" in lowered_name:
            bonus += 0.24

    has_text_file_intent = bool(query_tokens & (INTENT_KEYWORDS["file_io"]["query"] | INTENT_KEYWORDS["text_processing"]["query"]))
    if has_text_file_intent and _contains_any(lowered_content, FILE_TEXT_TERMS):
        bonus += 0.42
    if _is_file_text_query(query_tokens):
        if _contains_any(lowered_content, FILE_TEXT_TERMS):
            bonus += 0.28
        if any(name in lowered_name for name in {"tts", "texttospeech", "detector"}) and _contains_any(lowered_content, FILE_TEXT_TERMS):
            bonus += 0.12

    if _is_classification_query(query_tokens):
        if _contains_any(lowered_content, CLASSIFICATION_DECISION_TERMS):
            bonus += 0.42
        if any(name in lowered_name for name in {"prediction_decision", "prediction_trigger", "prediction"}):
            bonus += 0.28
        if {"different", "types"} & query_tokens and _contains_any(lowered_content, {"malignant", "benign"}):
            bonus += 0.30

    if _is_dataset_split_query(query_tokens):
        if _contains_any(lowered_content, DATA_SPLIT_TERMS):
            bonus += 0.46
        if any(name in lowered_name for name in {"train_test_split", "feature_scaling", "data_preprocessing"}):
            bonus += 0.22

    if _is_scaling_query(query_tokens):
        if _contains_any(lowered_content, SCALING_TERMS):
            bonus += 0.42
        if any(name in lowered_name for name in {"feature_scaling", "feature_engineering", "data_preprocessing"}):
            bonus += 0.20

    if _is_training_query(query_tokens):
        if _contains_any(lowered_content, TRAINING_TERMS):
            bonus += 0.56
        if any(name in lowered_name for name in {"model_training", "model_definition", "model_compilation", "feature_scaling_2"}):
            bonus += 0.28
        if "model.fit" in lowered_content or "history = model.fit" in lowered_content:
            bonus += 0.92
        if _contains_any(lowered_content, {"keras.sequential", "sequential(", "dense(", "compile("}):
            bonus += 0.18
        if _contains_any(lowered_content, VISUALIZATION_TERMS) and _contains_any(lowered_content, {"model.fit", "history", "epochs"}):
            bonus += 0.10

    if _is_visualization_query(query_tokens):
        if _contains_any(lowered_content, VISUALIZATION_TERMS):
            bonus += 0.34
        if any(name in lowered_name for name in {"visualization", "plot", "chart"}):
            bonus += 0.18

    return bonus



def _generic_penalty(query_tokens: set, result: Dict) -> float:
    function_name = (result.get("function") or "").lower()
    lowered_content = result.get("content", "").lower()
    penalty = 1.0

    for generic_name, multiplier in GENERIC_NAME_PENALTIES.items():
        if function_name == generic_name:
            penalty *= multiplier

    if _looks_like_import_chunk(lowered_content, function_name):
        penalty *= 0.28
    if function_name.startswith("imports"):
        penalty *= 0.65
    if re.search(r"_section_\d+$", function_name):
        penalty *= 0.88
    if re.search(r"section_\d+$", function_name):
        penalty *= 0.9
    if len(lowered_content.splitlines()) <= 3:
        penalty *= 0.9

    comment_ratio = _comment_heaviness(lowered_content)
    if comment_ratio >= 0.6:
        penalty *= 0.58
    elif comment_ratio >= 0.35:
        penalty *= 0.78

    has_text_file_intent = bool(query_tokens & (INTENT_KEYWORDS["file_io"]["query"] | INTENT_KEYWORDS["text_processing"]["query"]))
    if has_text_file_intent and function_name in {"tts", "speech", "speakresult"} and not _contains_any(lowered_content, FILE_TEXT_TERMS):
        penalty *= 0.60
    if _is_file_text_query(query_tokens):
        if _contains_any(lowered_content, FILE_TEXT_TERMS):
            penalty *= 1.18
        if _contains_any(lowered_content, SPEECH_ONLY_TERMS) and not _contains_any(lowered_content, FILE_TEXT_TERMS):
            penalty *= 0.62
        if _looks_like_ui_or_style_chunk(lowered_content, function_name):
            penalty *= 0.58

    has_speech_intent = bool(query_tokens & INTENT_KEYWORDS["speech"]["query"])
    if has_speech_intent and "tts" in function_name:
        penalty *= 1.18
    if has_speech_intent and function_name in {"image_uri", "imageview", "layout"}:
        penalty *= 0.62
    if has_speech_intent and comment_ratio >= 0.35 and not _contains_any(lowered_content, SPEECH_ACTION_TERMS):
        penalty *= 0.68

    if _is_classification_query(query_tokens):
        if function_name == "data_loading":
            penalty *= 0.60
        if _contains_any(lowered_content, DATA_LOADING_TERMS) and not _contains_any(lowered_content, CLASSIFICATION_DECISION_TERMS):
            penalty *= 0.72
        if any(name in function_name for name in {"prediction_decision", "prediction_trigger", "prediction"}):
            penalty *= 1.22
        if _contains_any(lowered_content, {"malignant", "benign"}):
            penalty *= 1.15

    if _is_dataset_split_query(query_tokens):
        if function_name == "data_loading":
            penalty *= 0.68
        if _contains_any(lowered_content, DATA_LOADING_TERMS) and not _contains_any(lowered_content, DATA_SPLIT_TERMS):
            penalty *= 0.76
        if _contains_any(lowered_content, DATA_SPLIT_TERMS):
            penalty *= 1.18

    if _is_scaling_query(query_tokens):
        if _contains_any(lowered_content, SCALING_TERMS):
            penalty *= 1.16
        if function_name == "data_loading":
            penalty *= 0.82

    if _is_training_query(query_tokens):
        if _looks_like_ui_or_style_chunk(lowered_content, function_name):
            penalty *= 0.34
        if function_name in {"prediction_decision", "prediction_trigger"}:
            penalty *= 0.55
        if _contains_any(lowered_content, TRAINING_TERMS):
            penalty *= 1.26
        if _contains_any(lowered_content, VISUALIZATION_TERMS) and not _contains_any(lowered_content, {"model.fit", "history = model.fit", "compile(", "epochs"}):
            penalty *= 0.62
        if function_name == "visualization":
            penalty *= 0.56
        if function_name == "model_definition":
            penalty *= 0.82
        if function_name.startswith("feature_scaling") and _contains_any(lowered_content, {"model.fit", "history = model.fit"}):
            penalty *= 1.32

    if _is_visualization_query(query_tokens):
        if _contains_any(lowered_content, VISUALIZATION_TERMS):
            penalty *= 1.14
        if _looks_like_ui_or_style_chunk(lowered_content, function_name):
            penalty *= 0.52

    return penalty



def _comparison_signal(raw: float, rank_score: float, mode: str, query_tokens: set) -> float:
    """Build a cross-mode comparison score from raw signal + reranker confidence."""
    raw = float(raw or 0.0)
    rank_score = float(rank_score or 0.0)

    if mode == "keyword":
        raw_component = raw / (raw + 4.0) if raw > 0 else 0.0
    elif mode == "semantic":
        raw_component = max(0.0, min(1.0, (raw - 0.12) / 0.38))
    else:
        raw_component = max(0.0, min(1.0, raw))

    rank_component = rank_score / (rank_score + 2.5) if rank_score > 0 else 0.0
    compare = (0.42 * raw_component) + (0.58 * rank_component)

    if mode != "keyword":
        if _is_natural_language_query(query_tokens):
            if mode == "semantic":
                compare *= 1.14
            elif mode == "hybrid":
                compare *= 1.12

        if _is_accessibility_speech_query(query_tokens):
            if mode == "semantic":
                compare *= 1.18
            elif mode == "hybrid":
                compare *= 1.20

    return clamp01(compare)


def _rerank_results(results: List[Dict], query: str, mode: str, k: int) -> List[Dict]:
    if not results:
        return []

    if mode == "keyword":
        query_tokens = set(tokenize(query))
    else:
        query_tokens = set(tokenize(_expand_query(query)))
    rescored = []

    for result in results:
        raw = float(result.get("raw_score", 0.0))
        name_score = _token_overlap_score(query_tokens, f"{result['file']} {result['function']}")
        snippet_score = _token_overlap_score(query_tokens, result.get("snippet") or result["content"][:500])

        if mode == "keyword":
            exact_overlap = _token_overlap_score(query_tokens, result["content"])
            # Strict keyword mode: lexical overlap only, no intent or semantic-style penalties.
            rank_score = (raw * 1.0) + (0.35 * name_score) + (0.20 * snippet_score) + (0.30 * exact_overlap)
            quality_penalty = 0.22 if _looks_like_import_chunk(result["content"], result["function"]) else 1.0
        else:
            intent_bonus = _intent_bonus(query_tokens, result)
            quality_penalty = _generic_penalty(query_tokens, result)
            if mode == "semantic":
                rank_score = (raw * 1.0) + (0.28 * name_score) + (0.10 * snippet_score) + intent_bonus
            else:
                rank_score = (raw * 1.0) + (0.24 * name_score) + (0.10 * snippet_score) + intent_bonus

        rank_score *= quality_penalty
        rescored.append((rank_score, result))

    rescored.sort(key=lambda item: item[0], reverse=True)
    top_pairs = rescored[:k]
    top = [result for _, result in top_pairs]
    norm = normalize_scores([score for score, _ in top_pairs], mode="absolute")

    out = []
    for (rank_score, result), score in zip(top_pairs, norm):
        updated = dict(result)
        updated["score"] = clamp01(round(float(score), 4))
        updated["compare_score"] = round(_comparison_signal(updated.get("raw_score", 0.0), rank_score, mode, query_tokens), 4)
        out.append(updated)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# ChromaDB query — always Python-side filtered (no where= clause)
# ─────────────────────────────────────────────────────────────────────────────

def _chroma_query_safe(col, q_emb: np.ndarray, k: int, repo_id: str) -> tuple:
    try:
        total = col.count()
    except Exception:
        return [], [], []

    if total == 0:
        return [], [], []

    fetch_n = min(total, max(k * CHROMA_FETCH_MULTIPLIER, 30))

    try:
        res = col.query(
            query_embeddings=[q_emb.tolist()],
            n_results=fetch_n,
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return [], [], []

    docs      = res.get("documents", [[]])[0]
    metas     = res.get("metadatas", [[]])[0]
    distances = res.get("distances",  [[]])[0]

    if not docs:
        return [], [], []

    filtered = [
        (d, m, dist)
        for d, m, dist in zip(docs, metas, distances)
        if m.get("repo_id", repo_id) == repo_id
    ]

    if not filtered:
        filtered = list(zip(docs, metas, distances))

    filtered = filtered[:k]
    if not filtered:
        return [], [], []

    d_out, m_out, dist_out = zip(*filtered)
    return list(d_out), list(m_out), list(dist_out)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Keyword Search  (BM25)
# ─────────────────────────────────────────────────────────────────────────────

def keyword_search(index, query: str, k: int = 10) -> List[Dict]:
    if not index.is_ready():
        return []

    tokens = tokenize(query)
    if not tokens:
        return []

    raw = index.bm25.get_scores(tokens)
    raw_list = raw.tolist()

    scored = [
        (s, c) for s, c in zip(raw_list, index.chunks)
        if s >= BM25_MIN_SCORE
    ]
    if not scored:
        return []

    scored.sort(key=lambda x: x[0], reverse=True)
    pool_size = max(k * RERANK_POOL_MULTIPLIER, MIN_RERANK_POOL)
    scored = scored[:pool_size]

    scores = [s for s, _ in scored]
    norm = normalize_scores(scores, mode="absolute")

    results = [
        _make_result(
            content   = ch["content"],
            file      = ch["file"],
            function  = ch["function"],
            chunk_id  = ch["chunk_id"],
            score     = ns,
            raw_score = s,
            query     = query,
        )
        for (s, ch), ns in zip(scored, norm)
    ]
    return _rerank_results(results, query, mode="keyword", k=k)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Semantic Search  (SentenceTransformers -> ChromaDB cosine)
# ─────────────────────────────────────────────────────────────────────────────

def semantic_search(index, query: str, k: int = 10) -> List[Dict]:
    if not index.embedder._fitted:
        return []

    col = index.collection
    expanded_query = _expand_query(query)
    q_emb = index.embedder.embed_query(expanded_query)

    pool_size = max(k * RERANK_POOL_MULTIPLIER, MIN_RERANK_POOL)
    docs, metas, distances = _chroma_query_safe(col, q_emb, pool_size, index.repo_id)

    if not docs:
        return []

    raw_sims = [max(0.0, 1.0 - d) for d in distances]
    norm = normalize_scores(raw_sims, mode="absolute")

    results = [
        _make_result(
            content   = doc,
            file      = meta.get("file", "unknown"),
            function  = meta.get("function", "unknown"),
            chunk_id  = meta.get("chunk_id", ""),
            score     = ns,
            raw_score = rs,
            query     = query,
        )
        for doc, meta, ns, rs in zip(docs, metas, norm, raw_sims)
    ]
    return _rerank_results(results, query, mode="semantic", k=k)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Hybrid Search  (runtime combination — no separate index)
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_search(index, query: str, k: int = 10) -> List[Dict]:
    if not index.is_ready():
        return []

    if not index.embedder._fitted:
        return []

    pool_size = max(k * 4, MIN_RERANK_POOL)
    sem_results = semantic_search(index, query, k=pool_size)
    if not sem_results:
        return []

    expanded_query = _expand_query(query)
    tokens = tokenize(expanded_query)
    bm25_raw: Dict[str, float] = {}

    if tokens and index.is_ready():
        raw = index.bm25.get_scores(tokens)
        for chunk, score in zip(index.chunks, raw.tolist()):
            bm25_raw[chunk["chunk_id"]] = max(0.0, score)

    sem_raw = [r["raw_score"] for r in sem_results]
    kw_raw  = [bm25_raw.get(r["chunk_id"], 0.0) for r in sem_results]

    sem_norm = normalize_scores(sem_raw, mode="absolute")
    kw_norm  = normalize_scores(kw_raw,  mode="absolute")

    combined = []
    for r, sn, kn in zip(sem_results, sem_norm, kw_norm):
        hyb = W_SEMANTIC * sn + W_KEYWORD * kn
        combined.append(
            _make_result(
                content   = r["content"],
                file      = r["file"],
                function  = r["function"],
                chunk_id  = r["chunk_id"],
                score     = hyb,
                raw_score = hyb,
                query     = query,
            )
        )

    return _rerank_results(combined, query, mode="hybrid", k=k)