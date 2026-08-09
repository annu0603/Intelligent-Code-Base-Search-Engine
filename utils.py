"""
utils.py - Shared helpers: tokenization, score normalization, safe math.
"""

import re
from pathlib import Path
import numpy as np


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "if", "in", "into", "is", "it", "of", "on",
    "or", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "to", "using", "what", "when", "where", "which",
    "who", "why", "with", "users", "user", "system"
}


def tokenize(text: str) -> list:
    """
    Regex tokenizer: lowercase, split on word boundaries.
    Also splits camelCase and snake_case for better BM25 recall.
    """
    text = text.lower()
    # Split camelCase: 'bubbleSort' -> 'bubble sort'
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    # Replace underscores/dots with spaces
    text = re.sub(r'[_.]', ' ', text)
    # Extract word tokens (alphanumeric, length >= 2)
    tokens = re.findall(r'\b[a-z0-9]{2,}\b', text)
    return [tok for tok in tokens if tok not in STOPWORDS]


def normalize_scores(scores: list, mode: str = "minmax") -> list:
    """
    Normalize a list of scores to [0, 1].

    mode="minmax"   — standard min-max. Maps worst result to 0.0 and best
                      to 1.0 regardless of absolute magnitude.
                      Good for: combining two signals of different scales
                      before weighting (e.g. inside hybrid combining step).

    mode="absolute" — divides by the max only, no floor lifting.
                      Preserves proportionality: a chunk that scores half
                      as well as the best stays at 0.5, not lifted to 0.0.
                      Use this for all per-mode display scores so that
                      a weak match never appears as 100%.

    Special cases (both modes):
      - Empty list       → []
      - All zeros        → all 0.0  (no signal → no false positives)
      - All equal nonzero and minmax → all 1.0
    """
    if not scores:
        return []

    arr = np.array(scores, dtype=float)
    mx = arr.max()

    if mx <= 0:
        return [0.0] * len(scores)       # no match signal at all

    if mode == "absolute":
        # Divide by max — preserves proportionality, no floor lifting
        return list(np.clip(arr / mx, 0.0, 1.0))

    # mode == "minmax"
    mn = arr.min()
    if mx == mn:
        return [1.0] * len(scores)       # all equal and nonzero
    return list(np.clip((arr - mn) / (mx - mn), 0.0, 1.0))


def clamp01(v: float) -> float:
    """Clamp a value strictly to [0.0, 1.0]."""
    return max(0.0, min(1.0, float(v)))


def safe_div(a: float, b: float, default: float = 0.0) -> float:
    """Division with zero-denominator guard."""
    return a / b if b != 0 else default

def build_semantic_text(file_path: str, function_name: str, content: str) -> str:
    """
    Build richer text for embedding generation.

    Sentence-transformer models work better when code is paired with simple
    natural-language context such as file path words, function name words,
    and extracted identifiers. We still keep the original code chunk intact
    for display; this text is only used to compute embeddings.
    """
    file_name = Path(file_path).name
    file_words = " ".join(tokenize(file_path))
    function_words = " ".join(tokenize(function_name))

    identifiers = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", content)
    identifier_words = list(dict.fromkeys(tokenize(" ".join(identifiers))))[:80]
    keyword_text = " ".join(identifier_words)

    return (
        f"file: {file_name}\n"
        f"path terms: {file_words}\n"
        f"function: {function_name}\n"
        f"function terms: {function_words}\n"
        f"identifiers: {keyword_text}\n"
        f"code:\n{content}"
    ).strip()


def extract_relevant_snippet(content: str, query: str, max_lines: int = 12) -> str:
    """
    Return the most query-relevant excerpt from a chunk.

    Instead of always showing the whole chunk, score each line window against
    the query and return the best matching window. If no overlap is found,
    fall back to the start of the chunk.
    """
    lines = content.splitlines()
    if len(lines) <= max_lines:
        return content.strip()

    query = query.strip()
    if not query:
        return "\n".join(lines[:max_lines]).strip()

    query_lower = query.lower()
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return "\n".join(lines[:max_lines]).strip()

    line_scores = []
    for line in lines:
        stripped = line.strip()
        line_tokens = tokenize(line)
        overlap = len(query_tokens.intersection(line_tokens))
        repeated = sum(1 for token in line_tokens if token in query_tokens)
        exact = 3.0 if query_lower in stripped.lower() else 0.0
        structural = 0.4 if stripped.startswith(
            ("def ", "async def ", "class ", "function ", "return ", "if ", "for ", "while ")
        ) else 0.0
        line_scores.append((overlap * 2.0) + (repeated * 0.5) + exact + structural)

    window = min(max_lines, len(lines))
    best_start = 0
    best_score = float("-inf")
    current = sum(line_scores[:window])

    for start in range(0, len(lines) - window + 1):
        if start > 0:
            current += line_scores[start + window - 1] - line_scores[start - 1]
        if current > best_score:
            best_score = current
            best_start = start

    if best_score <= 0:
        best_start = 0

    snippet = "\n".join(lines[best_start:best_start + window]).strip()
    return snippet or content.strip()