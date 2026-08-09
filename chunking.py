"""
chunking.py — Smart function-level + section-level code chunking.

For Python files WITH functions : extracts each def/async def as a chunk.
For Python SCRIPTS (no top-level defs): splits by logical sections using
section-header comments AND code-pattern boundaries (if/button/predict blocks).

Key improvements:
  • Splits on `if st.button(...)` so prediction logic is its own chunk
  • Cross-file content dedup: same code in app.py + breast_cancer_prediction.py
    keeps only ONE copy (by content hash), tagged to the first file seen
  • Handles large blocks by sub-splitting at natural boundaries
"""

import ast
import hashlib
import textwrap
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from utils import build_semantic_text


SUPPORTED_PY = {".py"}

# ── Hard split triggers (these lines always start a new chunk) ────────────────
_HARD_SPLIT = re.compile(
    r"^\s*("
    # ── Streamlit UI boundaries ───────────────────────────────────────────
    r"if\s+st\.button\s*\("          # Streamlit predict / submit button
    r"|if\s+st\.form_submit"          # form submit
    r"|st\.title\s*\("               # new page/section title
    r"|st\.header\s*\("              # section header
    r"|st\.sidebar"                  # sidebar block
    # ── Prediction boundaries ─────────────────────────────────────────────
    r"|if\s+prediction"               # any prediction branch
    r"|prediction\s*="               # prediction assignment
    r"|prediction_label\s*="         # label assignment
    r"|if\s+prediction_label"        # decision branch
    r"|model\.predict\s*\("          # model.predict call
    # ── ML pipeline boundaries ────────────────────────────────────────────
    r"|X_train\s*,\s*X_test"         # train/test split assignment
    r"|x_train\s*,\s*x_test"
    r"|train_test_split\s*\("        # sklearn split call
    r"|StandardScaler\s*\("          # scaler instantiation
    r"|scaler\s*=\s*Standard"        # scaler assignment
    r"|X_train_std\s*="              # scaled data assignment
    r"|model\s*=\s*keras"            # Keras model start
    r"|model\s*=\s*Sequential"       # Sequential model
    r"|model\.compile\s*\("          # model compile
    r"|model\.fit\s*\("              # model fit/train
    r"|history\s*=\s*model\.fit"     # training history
    r"|st\.subheader\s*\("           # subheader (new display section)
    r"|st\.markdown\s*\("            # markdown/style block often starts a new UI section
    r"|fig\s*,\s*ax\s*="             # matplotlib figure (visualization)
    r")",
    re.IGNORECASE,
)

# ── Trigger → semantic name mapping ──────────────────────────────────────────
_TRIGGER_NAME_MAP = [
    (r"StandardScaler|scaler\s*=|X_train_std",           "feature_scaling"),
    (r"train_test_split|X_train\s*,\s*X_test",           "train_test_split"),
    (r"model\s*=\s*keras|model\s*=\s*Sequential",         "model_definition"),
    (r"model\.compile",                                   "model_compilation"),
    (r"model\.fit|history\s*=\s*model\.fit",              "model_training"),
    (r"model\.predict",                                   "model_inference"),
    (r"prediction_label|if\s+prediction_label",           "prediction_decision"),
    (r"prediction\s*=|if\s+prediction",                   "model_inference"),
    (r"if\s+st\.button|if\s+st\.form_submit",             "prediction_trigger"),
    (r"st\.title|st\.header|st\.subheader|st\.markdown",  "ui_display"),
    (r"fig\s*,\s*ax\s*=|plt\.",                           "visualization"),
    (r"st\.sidebar",                                      "sidebar_ui"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def chunk_file(file_path: str, source: str) -> List[Dict]:
    suffix = Path(file_path).suffix.lower()
    if suffix in SUPPORTED_PY:
        chunks = _chunk_python(file_path, source)
    else:
        chunks = _chunk_generic(file_path, source)
    return _deduplicate(chunks)


def deduplicate_across_files(all_chunks: List[Dict]) -> List[Dict]:
    """
    Remove chunks whose CONTENT is identical across different files.
    Keeps the first occurrence (by file name alphabetically).
    This prevents app.py and breast_cancer_prediction.py duplicates.
    """
    seen_content: dict = {}   # content_hash → chunk
    result = []
    # Sort so we process files in a deterministic order
    for chunk in sorted(all_chunks, key=lambda c: (c["file"], c["function"])):
        h = hashlib.sha256(chunk["content"].encode()).hexdigest()
        if h not in seen_content:
            seen_content[h] = chunk
            result.append(chunk)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Python chunking
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_python(file_path: str, source: str) -> List[Dict]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _chunk_script(file_path, source)

    lines = source.splitlines()
    chunks = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        start = node.lineno - 1
        end = getattr(node, "end_lineno", start + 1)
        content = textwrap.dedent("\n".join(lines[start:end])).strip()
        if not content:
            continue
        chunks.append(_make_chunk(file_path, node.name, content))

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        start = node.lineno - 1
        end = getattr(node, "end_lineno", start + 1)
        content = textwrap.dedent("\n".join(lines[start:end])).strip()
        if not content or len(content.splitlines()) < 3:
            continue
        chunks.append(_make_chunk(file_path, f"class_{node.name}", content))

    if not chunks:
        return _chunk_script(file_path, source)
    return chunks


def _chunk_script(file_path: str, source: str) -> List[Dict]:
    """
    Smart section-based chunking for script files.
    Two-pass approach:
      Pass 1 — split on section-header comments
      Pass 2 — within each section, further split on hard-split triggers
                (e.g. `if st.button('Predict')`) so prediction logic
                is always isolated into its own chunk.
    """
    if not source.strip():
        return []

    lines = source.splitlines()
    file_stem = Path(file_path).stem

    # Pass 1: find comment-based section boundaries
    split_points: List[Tuple[int, str]] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            name = _infer_name_from_comment(stripped, file_stem, i)
            if name:
                split_points.append((i, name))

    # If too few comment splits, fall back to gap-split
    if len(split_points) < 2:
        raw_chunks = _gap_split(file_path, source, file_stem)
    else:
        raw_chunks = []
        for k, (start, name) in enumerate(split_points):
            end = split_points[k + 1][0] if k + 1 < len(split_points) else len(lines)
            block = lines[start:end]
            content = "\n".join(block).strip()
            if not content or len(content.splitlines()) < 2:
                continue
            if len(block) > 40:
                raw_chunks.extend(_split_large_block(block, file_path, name))
            else:
                raw_chunks.append(_make_chunk(file_path, name, content))

    # Pass 2: for each raw chunk, apply hard-split triggers
    final_chunks = []
    for chunk in raw_chunks:
        sub = _apply_hard_splits(chunk, file_path)
        final_chunks.extend(sub)

    return final_chunks if final_chunks else _gap_split(file_path, source, file_stem)


def _apply_hard_splits(chunk: Dict, file_path: str) -> List[Dict]:
    """
    Within a single chunk, detect hard-split trigger lines and split there.
    Splits on any ML pipeline boundary (scaler, train/test split, model define,
    compile, fit, predict) as well as Streamlit UI boundaries.
    Uses _TRIGGER_NAME_MAP to assign a meaningful semantic name to each sub-chunk.
    """
    lines = chunk["content"].splitlines()
    base_name = chunk["function"]

    # Find trigger line indices — allow up to 4 spaces indent (top-level script lines)
    trigger_indices = []
    for i, line in enumerate(lines):
        if _HARD_SPLIT.match(line) and not line.startswith(" " * 8):
            trigger_indices.append(i)

    # No triggers → return as-is
    if not trigger_indices:
        return [chunk]

    def _trigger_name(line: str) -> str:
        for pat, name in _TRIGGER_NAME_MAP:
            if re.search(pat, line, re.IGNORECASE):
                return name
        return "prediction_logic"

    # Build sub-chunks
    boundaries = [0] + trigger_indices + [len(lines)]
    sub_names  = [base_name] + [_trigger_name(lines[i]) for i in trigger_indices]

    result = []
    suffix_count: Dict[str, int] = {}
    for idx in range(len(boundaries) - 1):
        start, end = boundaries[idx], boundaries[idx + 1]
        block   = lines[start:end]
        content = "\n".join(block).strip()
        if not content or len(content.splitlines()) < 2:
            continue
        name = sub_names[idx]
        # Disambiguate duplicate names within the same file
        if name in suffix_count:
            suffix_count[name] += 1
            name = f"{name}_{suffix_count[name]}"
        else:
            suffix_count[name] = 1
        result.append(_make_chunk(file_path, name, content))

    return result if result else [chunk]


# ─────────────────────────────────────────────────────────────────────────────
# Name inference
# ─────────────────────────────────────────────────────────────────────────────

def _infer_name_from_comment(comment: str, file_stem: str, line_idx: int) -> Optional[str]:
    text = re.sub(r"^#+\s*", "", comment).strip()
    if len(text) < 4 or len(text) > 120:
        return None
    if re.match(r"^[#=\-\*]{3,}$", text):
        return None

    mappings = [
        (r"import|librar|package|depend",                        "imports"),
        (r"load.*(data|dataset|csv|file)|read.*(data|file|csv)", "data_loading"),
        (r"preprocess|clean|wrangl|transform",                   "data_preprocessing"),
        (r"split|train.*test|test.*train",                       "train_test_split"),
        (r"standard|normaliz|scal|encod|feature",                "feature_engineering"),
        (r"defin.*model|build.*model|creat.*model|sequential|architect|create.*train",
                                                                 "model_definition"),
        (r"compil|configur.*model",                              "model_compilation"),
        (r"train|fit.*model|model.*fit",                         "model_training"),
        (r"evaluat|assess|metric|accuracy|score",                "model_evaluation"),
        (r"predict|infer|classif|diagnos",                       "prediction"),
        (r"plot|visuali|chart|graph|figure|matplot",             "visualization"),
        (r"input\s*field|user\s*input|enter\s*value",            "user_input_form"),
        (r"streamlit|app|ui|interface|display|show|st\.",        "ui_components"),
        (r"divide|group|split.*feature|feature.*group",         "feature_grouping"),
        (r"save|export|dump|checkpoint",                         "model_saving"),
        (r"connect|database|db|sql",                             "database"),
        (r"config|setting|param|hyperp",                         "configuration"),
        (r"util|helper|misc",                                    "utilities"),
        (r"main|entry|run|start|execut",                         "main"),
    ]

    lower = text.lower()
    for pattern, name in mappings:
        if re.search(pattern, lower):
            return name

    words = re.findall(r"[a-zA-Z]+", text)[:4]
    if words:
        name = "_".join(w.lower() for w in words if len(w) > 2)
        return name if len(name) > 3 else None
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Gap-based fallback split
# ─────────────────────────────────────────────────────────────────────────────

def _gap_split(file_path: str, source: str, file_stem: str) -> List[Dict]:
    lines = source.splitlines()
    blocks: List[List[str]] = []
    current: List[str] = []

    for line in lines:
        if line.strip() == "" and len(current) > 8:
            blocks.append(current)
            current = []
        else:
            current.append(line)
    if current:
        blocks.append(current)

    merged: List[List[str]] = []
    buf: List[str] = []
    for blk in blocks:
        buf.extend(blk)
        buf.append("")
        if len(buf) >= 15:
            merged.append(buf[:])
            buf = []
    if buf:
        merged.append(buf)

    result = []
    for idx, blk in enumerate(merged):
        content = "\n".join(blk).strip()
        if not content or len(content.splitlines()) < 2:
            continue
        name = _name_from_block_content(blk, file_stem, idx)
        result.append(_make_chunk(file_path, name, content))
    return result


def _name_from_block_content(lines: List[str], file_stem: str, idx: int) -> str:
    for line in lines[:6]:
        stripped = line.strip()
        if stripped.startswith("#"):
            name = _infer_name_from_comment(stripped, file_stem, 0)
            if name:
                return name
        m = re.match(r"^([a-zA-Z_]\w*)\s*=", stripped)
        if m:
            var = m.group(1).lower()
            if var not in {"i", "j", "k", "x", "y", "n", "s", "t", "v"}:
                return var
        if stripped.startswith(("import ", "from ")):
            return "imports"
        m2 = re.match(r"^(def|class|async def)\s+(\w+)", stripped)
        if m2:
            return m2.group(2)
    return f"{file_stem}_section_{idx + 1}"


def _split_large_block(
    lines: List[str], file_path: str, base_name: str, max_lines: int = 30
) -> List[Dict]:
    chunks = []
    for part_idx, start in enumerate(range(0, len(lines), max_lines)):
        block = lines[start: start + max_lines]
        content = "\n".join(block).strip()
        if not content:
            continue
        name = f"{base_name}_part{part_idx + 1}" if part_idx > 0 else base_name
        chunks.append(_make_chunk(file_path, name, content))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Non-Python generic chunking
# ─────────────────────────────────────────────────────────────────────────────

def _chunk_generic(file_path: str, source: str) -> List[Dict]:
    if not source.strip():
        return []
    lines = source.splitlines()
    chunks = _detect_non_python_functions(file_path, lines)
    if chunks:
        return chunks
    return _gap_split(file_path, source, Path(file_path).stem)


def _detect_non_python_functions(file_path: str, lines: List[str]) -> List[Dict]:
    patterns = [
        re.compile(r"^\s*(export\s+)?(async\s+)?function\s+(\w+)\s*\("),
        re.compile(r"^\s*(public|private|protected|static\s+)*(async\s+)?\w+\s+(\w+)\s*\([^)]*\)\s*[\{]"),
        re.compile(r"^\s*func\s+(\w+)\s*\("),
        re.compile(r"^\s*(pub\s+)?fn\s+(\w+)\s*\("),
    ]
    starts = []
    for i, line in enumerate(lines):
        for pat in patterns:
            m = pat.match(line)
            if m:
                starts.append((i, m))
                break
    if not starts:
        return []
    chunks = []
    for k, (start, m) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        content = "\n".join(lines[start:end]).strip()
        if not content:
            continue
        groups = [g for g in m.groups() if g and g.strip() not in
                  {"export", "async", "public", "private", "protected", "static", "pub"}]
        func_name = (groups[-1].strip() if groups else f"func_{k + 1}")
        chunks.append(_make_chunk(file_path, func_name, content))
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _make_chunk(file_path: str, func_name: str, content: str) -> Dict:
    return {
        "chunk_id": _make_id(file_path, func_name, content),
        "content": content,
        "file": file_path,
        "function": func_name,
        "embedding_text": build_semantic_text(file_path, func_name, content),
    }


def _make_id(file_path: str, func_name: str, content: str) -> str:
    raw = f"{file_path}::{func_name}::{content}"
    return hashlib.sha256(raw.encode()).hexdigest()[:20]


def _deduplicate(chunks: List[Dict]) -> List[Dict]:
    """Remove duplicate chunk_ids within a single file."""
    seen: set = set()
    result = []
    for c in chunks:
        if c["chunk_id"] not in seen:
            seen.add(c["chunk_id"])
            result.append(c)
    return result