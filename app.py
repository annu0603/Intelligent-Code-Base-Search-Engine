"""
app.py — Intelligent Codebase Search Engine  (Streamlit UI)

Search modes displayed side-by-side:
  • Keyword  (BM25)         — exact token matching
  • Semantic (SentenceTransformers+ChromaDB) — meaning-based retrieval
  • Hybrid   (0.6 sem + 0.4 kw) — best of both worlds

Evaluation tab now supports TWO modes:
  1. User Query Evaluation — type any query, see results, label relevant ones, get metrics
  2. Auto Evaluation       — auto-generated queries from indexed chunks (original behaviour)
"""

import os
import zipfile
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Optional

import streamlit as st
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CodeScope — Intelligent Codebase Search",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:ital,wght@0,400;0,600;1,400&family=Outfit:wght@300;400;600;700;800&display=swap');

html, body, .stApp { background:#0b0d13 !important; color:#dde2f0 !important; }

h1,h2,h3,h4 { font-family:'Outfit',sans-serif !important; color:#e8ecff !important; }
p, li, label, .stMarkdown { font-family:'Outfit',sans-serif !important; }
code, pre, .stCodeBlock * { font-family:'JetBrains Mono',monospace !important; }

[data-testid="stSidebar"] {
    background:#10121a !important;
    border-right:1px solid #1e2235 !important;
}

/* ── Inputs ── */
.stTextInput input, .stTextArea textarea {
    background:#161927 !important; border:1px solid #252c44 !important;
    color:#dde2f0 !important; border-radius:8px !important;
    font-family:'Outfit',sans-serif !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color:#5b8fff !important;
    box-shadow:0 0 0 3px rgba(91,143,255,.12) !important;
}

/* ── Primary button ── */
.stButton > button {
    background:linear-gradient(135deg,#3d6fff,#8b5cf6) !important;
    color:#fff !important; border:none !important;
    border-radius:9px !important; font-weight:700 !important;
    font-family:'Outfit',sans-serif !important;
    letter-spacing:.02em !important; transition:all .2s !important;
}
.stButton > button:hover { opacity:.85 !important; transform:translateY(-1px) !important; }

/* ── Column headers ── */
.col-hdr {
    padding:.55rem 1rem; border-radius:8px; font-family:'Outfit',sans-serif;
    font-weight:800; font-size:.82rem; letter-spacing:.08em;
    text-transform:uppercase; text-align:center; margin-bottom:1rem;
}
.kw-hdr  { background:rgba(255,160,72,.1);  color:#ffa048; border:1px solid rgba(255,160,72,.25); }
.sem-hdr { background:rgba(91,143,255,.1);  color:#5b8fff; border:1px solid rgba(91,143,255,.25); }
.hyb-hdr { background:rgba(52,211,153,.1);  color:#34d399; border:1px solid rgba(52,211,153,.25); }

/* ── Result card ── */
.rcard {
    background:#13161f; border:1px solid #1e2336;
    border-radius:12px; padding:1rem 1.1rem; margin-bottom:1rem;
    transition:border-color .2s;
}
.rcard:hover { border-color:#2e3657; }
.rcard-top {
    display:flex; justify-content:space-between;
    align-items:flex-start; margin-bottom:.35rem;
}
.fn-tag {
    font-family:'JetBrains Mono',monospace; font-size:.75rem;
    color:#9ca8cc; background:rgba(255,255,255,.04);
    padding:2px 9px; border-radius:100px;
}
.score-badge {
    font-family:'JetBrains Mono',monospace; font-size:.72rem;
    font-weight:700; padding:2px 10px; border-radius:100px;
}
.kw-score  { background:rgba(255,160,72,.15);  color:#ffa048; border:1px solid rgba(255,160,72,.3); }
.sem-score { background:rgba(91,143,255,.15);  color:#5b8fff; border:1px solid rgba(91,143,255,.3); }
.hyb-score { background:rgba(52,211,153,.15);  color:#34d399; border:1px solid rgba(52,211,153,.3); }
.file-meta {
    font-family:'JetBrains Mono',monospace; font-size:.7rem;
    color:#5a6384; white-space:nowrap; overflow:hidden;
    text-overflow:ellipsis; margin-bottom:.5rem;
}

/* ── Relevance label card ── */
.label-card {
    background:#0e1018; border:1px solid #1e2336; border-radius:10px;
    padding:.7rem 1rem; margin-bottom:.6rem;
}
.label-card.relevant {
    border-color:#34d399 !important;
    background:rgba(52,211,153,.04) !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background:#10121a !important; border-radius:10px !important;
    padding:4px !important; gap:4px !important; border:1px solid #1e2235 !important;
}
.stTabs [data-baseweb="tab"] {
    background:transparent !important; color:#5a6384 !important;
    border-radius:7px !important; font-family:'Outfit',sans-serif !important;
    font-weight:600 !important; font-size:.88rem !important;
}
.stTabs [aria-selected="true"] {
    background:#1b1f30 !important; color:#8ba4ff !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background:#13161f !important; border:1px solid #1e2336 !important;
    border-radius:10px !important; padding:.9rem !important;
}
[data-testid="stMetricLabel"] { color:#7e8ba8 !important; font-size:.78rem !important; }
[data-testid="stMetricValue"] { color:#e8ecff !important; font-size:1.5rem !important; }

/* ── Select box ── */
[data-testid="stSelectbox"] > div > div {
    background:#161927 !important; border:1px solid #252c44 !important;
    color:#dde2f0 !important; border-radius:8px !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background:#0e1018 !important; border:1.5px dashed #252c44 !important;
    border-radius:10px !important;
}

hr { border-color:#1e2235 !important; }

.stProgress > div > div {
    background:linear-gradient(90deg,#3d6fff,#8b5cf6) !important;
}

/* ── Empty state ── */
.empty { text-align:center; color:#3d4665; padding:2.5rem 0; }
.empty span { font-size:2.2rem; display:block; margin-bottom:.5rem; }

/* ── Explanation box ── */
.explain-box {
    background:#0e1018; border:1px solid #1e2235; border-radius:10px;
    padding:.75rem 1rem; margin-bottom:1rem; font-size:.8rem;
    color:#6a7699; font-family:'Outfit',sans-serif; line-height:1.5;
}

/* ── Info banner ── */
.info-banner {
    background:rgba(91,143,255,.08); border:1px solid rgba(91,143,255,.2);
    border-radius:10px; padding:.75rem 1.1rem; margin-bottom:1rem;
    font-size:.82rem; color:#8ba4ff; font-family:'Outfit',sans-serif;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:center;gap:14px;margin-bottom:.4rem">
  <span style="font-size:2.4rem">🔭</span>
  <div>
    <h1 style="margin:0;font-size:2rem;font-weight:800;
       background:linear-gradient(90deg,#5b8fff,#a78bfa,#34d399);
       -webkit-background-clip:text;-webkit-text-fill-color:transparent">
      CodeScope
    </h1>
    <p style="margin:0;font-size:.82rem;color:#4a5578">
      Intelligent Codebase Search &nbsp;·&nbsp; Keyword · Semantic · Hybrid
    </p>
  </div>
</div>
<hr>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Lazy-import modules (expensive; only once per session)
# ─────────────────────────────────────────────────────────────────────────────

def _module_cache_key() -> tuple:
    module_files = [
        "app.py", "search.py", "indexing.py", "chunking.py",
        "evaluation.py", "ingestion.py", "utils.py",
    ]
    key = []
    for name in module_files:
        p = Path(__file__).with_name(name)
        try:
            stat = p.stat()
            key.append((name, int(stat.st_mtime_ns), stat.st_size))
        except OSError:
            key.append((name, 0, 0))
    return tuple(key)


@st.cache_resource(show_spinner="Loading search engine…")
def _load_modules(_cache_key):
    from indexing  import IndexManager, list_repos, delete_repo
    from search    import keyword_search, semantic_search, hybrid_search
    from evaluation import evaluate, DEMO_QUERIES, generate_queries_from_chunks
    from ingestion import load_local_folder, load_github, load_uploaded_bytes
    return dict(
        IndexManager=IndexManager,
        list_repos=list_repos,
        delete_repo=delete_repo,
        keyword_search=keyword_search,
        semantic_search=semantic_search,
        hybrid_search=hybrid_search,
        evaluate=evaluate,
        DEMO_QUERIES=DEMO_QUERIES,
        generate_queries_from_chunks=generate_queries_from_chunks,
        load_local_folder=load_local_folder,
        load_github=load_github,
        load_uploaded_bytes=load_uploaded_bytes,
    )


try:
    M = _load_modules(_module_cache_key())
except Exception as _boot_err:
    import traceback as _tb
    st.error("### Startup Error — a required package failed to import")
    st.code(_tb.format_exc())
    st.info("Run:  pip install -r requirements.txt  then restart.")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "index_mgr":            None,
        "active_repo":          None,
        "search_results":       None,
        "last_searched_query":  "",
        "last_searched_k":      5,
        # User-query evaluation state
        "uq_eval_results":      None,   # {query, kw, sem, hyb}
        "uq_eval_labels":       {},     # chunk_key -> bool (relevant/not)
        "uq_eval_metrics":      None,   # computed metrics dict
        "uq_eval_query":        "",
        "uq_eval_k":            5,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


def _get_index(repo_id: str) -> Optional[object]:
    mgr = M["IndexManager"](repo_id)
    if mgr.load():
        return mgr
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — Indexing
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 📦 Index a Codebase")

    st.markdown(
        "<p style='font-size:.78rem;color:#5a6384;margin-bottom:.3rem;"
        "font-weight:600;text-transform:uppercase;letter-spacing:.06em'>"
        "Step 1 — Choose source</p>",
        unsafe_allow_html=True,
    )

    SOURCE_OPTIONS = {
        "🐙  GitHub URL":             "github",
        "📁  Local folder path":      "local",
        "📄  Upload .py / .js files": "files",
        "🗜  Upload ZIP folder":       "zip",
    }

    source_label = st.radio(
        "source_radio",
        list(SOURCE_OPTIONS.keys()),
        label_visibility="collapsed",
        key="src_radio",
    )
    source = SOURCE_OPTIONS[source_label]

    st.markdown("<div style='margin-top:.6rem'></div>", unsafe_allow_html=True)

    st.markdown(
        "<p style='font-size:.78rem;color:#5a6384;margin-bottom:.3rem;"
        "font-weight:600;text-transform:uppercase;letter-spacing:.06em'>"
        "Step 2 — Provide source</p>",
        unsafe_allow_html=True,
    )

    github_url = ""
    local_path = ""
    upfiles    = []
    zip_up     = None

    if source == "github":
        github_url = st.text_input(
            "GitHub repository URL",
            placeholder="https://github.com/user/repo",
            key="gh_url",
        ).strip()
    elif source == "local":
        local_path = st.text_input(
            "Absolute folder path",
            placeholder="/home/user/my-project",
            key="local_path",
        ).strip()
    elif source == "files":
        upfiles = st.file_uploader(
            "Upload source files (any supported language)",
            accept_multiple_files=True,
            type=["py","js","ts","jsx","tsx","java","go","rs","cpp","c","cs","rb","kt","swift","scala","sh"],
            key="file_up",
        ) or []
    elif source == "zip":
        zip_up = st.file_uploader(
            "Upload ZIP of your repository",
            type=["zip"],
            key="zip_up",
        )

    st.markdown("<div style='margin-top:.6rem'></div>", unsafe_allow_html=True)

    st.markdown(
        "<p style='font-size:.78rem;color:#5a6384;margin-bottom:.3rem;"
        "font-weight:600;text-transform:uppercase;letter-spacing:.06em'>"
        "Step 3 — Name your repository</p>",
        unsafe_allow_html=True,
    )

    suggested = ""
    if source == "github" and github_url:
        suggested = github_url.rstrip("/").split("/")[-1].replace(".git", "")
    elif source == "local" and local_path:
        suggested = Path(local_path).name if local_path else ""
    elif source == "files" and upfiles:
        suggested = "uploaded-files"
    elif source == "zip" and zip_up:
        suggested = zip_up.name.replace(".zip", "")

    repo_id = st.text_input(
        "Repository name",
        value=suggested,
        placeholder="e.g. my-project",
        key="repo_id_input",
    ).strip()

    st.markdown("<div style='margin-top:.4rem'></div>", unsafe_allow_html=True)

    if st.button("⚡  Index Repository", use_container_width=True):
        if not repo_id:
            st.error("Enter a repository name (Step 3).")
        else:
            chunks, errors = [], []
            with st.spinner("Scanning and chunking source files…"):
                try:
                    if source == "github":
                        if not github_url:
                            st.error("Paste a GitHub URL in Step 2.")
                        else:
                            chunks, errors = M["load_github"](github_url)
                    elif source == "local":
                        if not local_path:
                            st.error("Enter a folder path in Step 2.")
                        elif not Path(local_path).is_dir():
                            st.error(f"Directory not found: {local_path}")
                        else:
                            chunks, errors = M["load_local_folder"](local_path)
                    elif source == "files":
                        if not upfiles:
                            st.error("Upload at least one file in Step 2.")
                        else:
                            for f in upfiles:
                                fc, fe = M["load_uploaded_bytes"](f.read(), f.name)
                                chunks.extend(fc)
                                errors.extend(fe)
                    elif source == "zip":
                        if not zip_up:
                            st.error("Upload a ZIP file in Step 2.")
                        else:
                            tmp = tempfile.mkdtemp(prefix="cse_zip_")
                            try:
                                with zipfile.ZipFile(zip_up) as z:
                                    z.extractall(tmp)
                                chunks, errors = M["load_local_folder"](tmp)
                            finally:
                                shutil.rmtree(tmp, ignore_errors=True)
                except Exception as exc:
                    st.error(f"Ingestion error: {exc}")

            if chunks:
                with st.spinner(f"Building semantic + keyword indexes for {len(chunks)} chunks…"):
                    try:
                        mgr = M["IndexManager"](repo_id)
                        mgr.build(chunks)
                        st.session_state.index_mgr   = mgr
                        st.session_state.active_repo = repo_id
                        st.session_state.search_results = None
                        # Reset eval state when a new repo is indexed
                        st.session_state.uq_eval_results = None
                        st.session_state.uq_eval_labels  = {}
                        st.session_state.uq_eval_metrics = None
                        st.success(f"✅ Indexed **{len(chunks)}** function chunks into **{repo_id}**")
                        if errors:
                            with st.expander(f"⚠ {len(errors)} file errors"):
                                st.code("\n".join(errors[:30]))
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Indexing failed: {exc}")
            elif not errors:
                st.warning("No code chunks found. Make sure supported source files exist.")
            else:
                st.error(f"Failed. {len(errors)} error(s):")
                st.code("\n".join(errors[:5]))

    # ── Repo switcher ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗂 Saved Repositories")

    repos = M["list_repos"]()
    if not repos:
        st.caption("No repositories indexed yet.")
    else:
        for r in repos:
            col_a, col_b, col_c = st.columns([4, 2, 1])
            col_a.markdown(f"<span style='font-size:.82rem;color:#7e8ba8'>📁 {r}</span>", unsafe_allow_html=True)
            if col_b.button("Load", key=f"load_{r}"):
                mgr = _get_index(r)
                if mgr:
                    st.session_state.index_mgr   = mgr
                    st.session_state.active_repo = r
                    st.session_state.search_results = None
                    st.session_state.uq_eval_results = None
                    st.session_state.uq_eval_labels  = {}
                    st.session_state.uq_eval_metrics = None
                    st.success(f"Loaded {r}")
                else:
                    st.error(f"Could not load {r}")
            if col_c.button("🗑", key=f"del_{r}", help=f"Delete {r}"):
                M["delete_repo"](r)
                if st.session_state.active_repo == r:
                    st.session_state.index_mgr   = None
                    st.session_state.active_repo = None
                st.rerun()

    if st.session_state.active_repo:
        st.info(f"Active: **{st.session_state.active_repo}**  "
                f"({(st.session_state.index_mgr.chunk_count() if st.session_state.index_mgr else 0)} chunks)")


# ─────────────────────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────────────────────

tab_search, tab_eval, tab_explain = st.tabs(["🔍 Search", "📊 Evaluation", "ℹ How it works"])


# ════════════════════════════════════════════════════════════════════════════
# SEARCH TAB
# ════════════════════════════════════════════════════════════════════════════

with tab_search:
    index = st.session_state.index_mgr

    if index is None:
        st.markdown("""
        <div class='empty'>
          <span>📭</span>
          <b>No repository loaded</b><br>
          <span style='font-size:.85rem'>Use the sidebar to index or load a repository.</span>
        </div>""", unsafe_allow_html=True)
    else:
        with st.form(key="search_form", clear_on_submit=False):
            qcol, kcol, bcol = st.columns([5, 1, 1])
            query = qcol.text_input(
                "Search query",
                placeholder="e.g. 'read file content'  or  'sort list of elements'",
                label_visibility="collapsed",
                key="query_box",
            )
            top_k = kcol.number_input("K", min_value=1, max_value=20, value=5, key="top_k")
            run = bcol.form_submit_button("🔍 Search", use_container_width=True)

        if run:
            if not query.strip():
                st.warning("Please enter a search query.")
            else:
                with st.spinner("Running all three search modes…"):
                    kw_res  = M["keyword_search"](index, query, top_k)
                    sem_res = M["semantic_search"](index, query, top_k)
                    hyb_res = M["hybrid_search"](index, query, top_k)

                st.session_state.search_results = {
                    "query": query,
                    "kw": kw_res,
                    "sem": sem_res,
                    "hyb": hyb_res,
                }
                st.session_state.last_searched_query = query.strip()
                st.session_state.last_searched_k = int(top_k)

        sr = st.session_state.search_results
        if sr:
            st.markdown(
                f"<p style='font-size:.8rem;color:#4a5578;margin-bottom:1rem'>"
                f"Results for: <b style='color:#9ca8cc'>{sr['query']}</b></p>",
                unsafe_allow_html=True,
            )

            def _confidence(raw: float, mode: str) -> tuple:
                if mode == "kw":
                    if raw >= 6.0:  return "#34d399", False
                    if raw >= 2.5:  return "#ffa048", False
                    if raw >= 0.5:  return "#f87171", False
                    return                  "#4a5578", True
                else:
                    if raw >= 0.50: return "#34d399", False
                    if raw >= 0.30: return "#ffa048", False
                    if raw >= 0.12: return "#f87171", False
                    return                  "#4a5578", True

            def _comparable_score(result: Dict, mode: str) -> float:
                compare_score = float((result or {}).get("compare_score", 0.0) or 0.0)
                if compare_score > 0:
                    return max(0.0, min(1.0, compare_score))
                final_score = float((result or {}).get("score", 0.0) or 0.0)
                return max(0.0, min(1.0, final_score))

            def _has_strong_match(results: List[Dict], query: str) -> bool:
                if not results:
                    return False
                top = results[0]
                fn = str(top.get("function", "") or "").lower()
                content = str(top.get("content", "") or "").lower()
                compare_score = float(top.get("compare_score", 0.0) or 0.0)
                raw_score = float(top.get("raw_score", 0.0) or 0.0)
                query_tokens = set(str(query or "").lower().split())

                lines = [line.strip() for line in content.splitlines() if line.strip()]
                import_ratio = 0.0
                if lines:
                    import_like = sum(1 for line in lines if line.startswith(("import ", "from ", "package ")))
                    import_ratio = import_like / len(lines)
                looks_generic = (
                    fn.startswith("ui_")
                    or fn in {"ui_display", "ui_components", "ui_components_part2"}
                    or import_ratio >= 0.5
                )
                if looks_generic:
                    return False

                short_query = len(query_tokens) <= 2
                if short_query:
                    return compare_score >= 0.58 and raw_score >= 0.45
                return compare_score >= 0.50 or (compare_score >= 0.40 and raw_score >= 0.45)

            def _detect_lang(filename: str) -> str:
                ext_map = {
                    ".py": "python", ".js": "javascript", ".ts": "typescript",
                    ".jsx": "jsx", ".tsx": "tsx", ".java": "java",
                    ".go": "go", ".rs": "rust", ".cpp": "cpp", ".c": "c",
                    ".cs": "csharp", ".rb": "ruby", ".php": "php",
                    ".swift": "swift", ".kt": "kotlin", ".scala": "scala",
                    ".sh": "bash",
                }
                from pathlib import Path as _P
                return ext_map.get(_P(filename).suffix.lower(), "text")

            def _render(results: List[Dict], mode: str):
                if not results:
                    st.markdown("<div class='empty'><span>🔍</span>No matches found</div>",
                                unsafe_allow_html=True)
                    return
                for r in results:
                    fn   = r["function"]
                    file = r["file"]
                    raw  = r.get("raw_score", 0.0)
                    col, poor = _confidence(raw, mode)
                    display_pct = int(round(_comparable_score(r, mode) * 100))
                    if mode == "kw":
                        raw_display = f"Keyword match: {display_pct}%"
                    elif mode == "sem":
                        raw_display = f"Semantic match: {display_pct}%"
                    else:
                        raw_display = f"Hybrid match: {display_pct}%"

                    st.markdown(f"""
                    <div class="rcard">
                      <div class="rcard-top">
                        <span class="fn-tag">ƒ {fn}</span>
                        <span style="font-size:.75rem;font-weight:600;color:{col}">●</span>
                      </div>
                      <div class="file-meta" title="{file}">
                        📄 {file}
                        &nbsp;·&nbsp;
                        <span style="color:#3d4665;font-size:.72rem">{raw_display}</span>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)
                    lang = _detect_lang(file)
                    st.code(r.get("snippet") or r["content"], language=lang)
                    if r.get("snippet") and r["snippet"] != r["content"]:
                        with st.expander("Show full chunk"):
                            st.code(r["content"], language=lang)

            all_mode_results = [sr["kw"], sr["sem"], sr["hyb"]]
            has_any_strong_match = any(_has_strong_match(results, sr["query"]) for results in all_mode_results)

            if not has_any_strong_match:
                st.warning("No strong match found for this query.")
                st.markdown("<div class='empty'><span>🔎</span>No relevant matches found in the active repository.</div>", unsafe_allow_html=True)
            else:
                st.markdown("#### Mode Comparison")

            comparison_specs = [
                ("⌨ Keyword",  "kw",  sr["kw"]),
                ("🧠 Semantic", "sem", sr["sem"]),
                ("⚡ Hybrid",   "hyb", sr["hyb"]),
            ]
            best_mode = None
            best_score = -1.0
            for label, mode_key, results in comparison_specs:
                if not results:
                    continue
                score = _comparable_score(results[0], mode_key)
                if score > best_score:
                    best_score = score
                    best_mode = label

            if has_any_strong_match:
                ckw, csem, chyb = st.columns(3)
                for col, (label, mode_key, results) in zip([ckw, csem, chyb], comparison_specs):
                    with col:
                        if not results:
                            st.metric(label, "No match")
                            continue
                        top = results[0]
                        pct = int(round(_comparable_score(top, mode_key) * 100))
                        delta = "Best" if label == best_mode else None
                        st.metric(label, f"{pct}%", delta=delta)
                        st.caption(f"Top hit: {top['function']} · {top['file']}")

                mode_kw, mode_sem, mode_hyb = st.tabs([
                    "⌨️  Keyword (BM25)",
                    "🧠  Semantic (ST)",
                    "⚡  Hybrid (Best)",
                ])
                with mode_kw:
                    _render(sr["kw"], "kw")
                with mode_sem:
                    _render(sr["sem"], "sem")
                with mode_hyb:
                    _render(sr["hyb"], "hyb")

        elif run and not query.strip():
            st.warning("Please enter a search query.")


# ════════════════════════════════════════════════════════════════════════════
# EVALUATION TAB
# ════════════════════════════════════════════════════════════════════════════

with tab_eval:
    index = st.session_state.index_mgr

    if index is None:
        st.info("Load a repository first (sidebar).")
    else:

        st.markdown("#### 🧑‍💻 User Query Evaluation")
        st.markdown(
            "<div class='info-banner'>"
            "Type any query → results appear across all 3 modes → "
            "tick the results that are <b>actually relevant</b> → "
            "press <b>Compute Metrics</b> to get Precision@K, Recall@K, and MRR."
            "</div>",
            unsafe_allow_html=True,
        )

        # ── Step 1: query + K ─────────────────────────────────────────
        with st.form(key="uq_eval_form", clear_on_submit=False):
            q_col, k_col, btn_col = st.columns([5, 1, 1])
            uq_query = q_col.text_input(
                "Your query",
                placeholder="e.g. 'train neural network model'",
                label_visibility="collapsed",
                key="uq_query_input",
            )
            uq_k = k_col.number_input("K", min_value=1, max_value=20, value=5, key="uq_k_input")
            run_uq = btn_col.form_submit_button("🔍 Fetch Results", use_container_width=True)

        if run_uq:
            if not uq_query.strip():
                st.warning("Please enter a query.")
            else:
                with st.spinner("Running all three search modes…"):
                    kw_res  = M["keyword_search"](index, uq_query, int(uq_k))
                    sem_res = M["semantic_search"](index, uq_query, int(uq_k))
                    hyb_res = M["hybrid_search"](index, uq_query, int(uq_k))

                st.session_state.uq_eval_results = {
                    "query": uq_query.strip(),
                    "k": int(uq_k),
                    "kw": kw_res,
                    "sem": sem_res,
                    "hyb": hyb_res,
                }
                # Reset labels and metrics when a new query is run
                st.session_state.uq_eval_labels  = {}
                st.session_state.uq_eval_metrics = None

        uq_state = st.session_state.uq_eval_results

        if uq_state:
            st.markdown(
                f"<p style='font-size:.8rem;color:#4a5578;margin-top:.5rem'>"
                f"Showing top-<b>{uq_state['k']}</b> results for: "
                f"<b style='color:#9ca8cc'>{uq_state['query']}</b></p>",
                unsafe_allow_html=True,
            )

            # ── Step 2: label results ─────────────────────────────────
            st.markdown(
                "**Step 2 — Mark relevant results** &nbsp;"
                "<span style='font-size:.78rem;color:#5a6384'>"
                "(tick any result that correctly answers your query)</span>",
                unsafe_allow_html=True,
            )

            def _result_key_str(r: Dict) -> str:
                return f"{r.get('file', '')}::{r.get('function', '')}"

            def _detect_lang_eval(filename: str) -> str:
                ext_map = {
                    ".py": "python", ".js": "javascript", ".ts": "typescript",
                    ".jsx": "jsx", ".tsx": "tsx", ".java": "java",
                    ".go": "go", ".rs": "rust", ".cpp": "cpp", ".c": "c",
                    ".cs": "csharp", ".rb": "ruby", ".php": "php",
                    ".swift": "swift", ".kt": "kotlin", ".scala": "scala",
                    ".sh": "bash",
                }
                from pathlib import Path as _P
                return ext_map.get(_P(filename).suffix.lower(), "text")

            MODE_SPECS = [
                ("⌨ Keyword (BM25)", "kw",  "#ffa048"),
                ("🧠 Semantic (ST)",  "sem", "#5b8fff"),
                ("⚡ Hybrid",         "hyb", "#34d399"),
            ]

            col_kw, col_sem, col_hyb = st.columns(3)
            cols = {"kw": col_kw, "sem": col_sem, "hyb": col_hyb}

            labels = st.session_state.uq_eval_labels

            for mode_label, mode_key, mode_color in MODE_SPECS:
                with cols[mode_key]:
                    st.markdown(
                        f"<div class='col-hdr' style='color:{mode_color};"
                        f"border-color:rgba(255,255,255,.1)'>{mode_label}</div>",
                        unsafe_allow_html=True,
                    )
                    results = uq_state.get(mode_key, [])
                    if not results:
                        st.markdown(
                            "<div class='empty'><span>🔍</span>No results</div>",
                            unsafe_allow_html=True,
                        )
                        continue

                    for rank_i, r in enumerate(results):
                        rkey   = _result_key_str(r)
                        cb_key = f"rel_{mode_key}_{rank_i}_{rkey}"
                        score_pct = int(round(float(r.get("score", 0)) * 100))
                        is_rel = labels.get(rkey, False)

                        # Checkbox label: function name + score
                        checked = st.checkbox(
                            f"ƒ {r['function']}  ·  {score_pct}%",
                            value=is_rel,
                            key=cb_key,
                        )
                        # Persist across reruns
                        labels[rkey] = checked

                        border = "#34d399" if checked else "#1e2336"
                        st.markdown(
                            f"<div class='file-meta' style='margin-top:-.3rem;"
                            f"border-left:2px solid {border};padding-left:.5rem'>"
                            f"📄 {r['file']}</div>",
                            unsafe_allow_html=True,
                        )
                        lang = _detect_lang_eval(r["file"])
                        with st.expander("View code", expanded=False):
                            st.code(r.get("snippet") or r["content"], language=lang)

            st.session_state.uq_eval_labels = labels

            # ── Step 3: compute metrics ───────────────────────────────
            st.markdown("---")
            relevant_count = sum(1 for v in labels.values() if v)

            if relevant_count == 0:
                st.info(
                    "Tick at least one relevant result above, "
                    "then press **Compute Metrics**."
                )
            else:
                st.markdown(
                    f"<p style='font-size:.82rem;color:#34d399'>"
                    f"✅ <b>{relevant_count}</b> result(s) marked as relevant</p>",
                    unsafe_allow_html=True,
                )

            if st.button("📊 Compute Metrics", key="uq_compute_btn", disabled=(relevant_count == 0)):
                relevant_keys = [k for k, v in labels.items() if v]

                test_case = [{
                    "query":         uq_state["query"],
                    "relevant_keys": relevant_keys,
                    "description":   "User-labeled evaluation",
                }]

                evaluate = M["evaluate"]
                eval_k   = uq_state["k"]

                kw_fn  = lambda q, k: M["keyword_search"](index, q, k)
                sem_fn = lambda q, k: M["semantic_search"](index, q, k)
                hyb_fn = lambda q, k: M["hybrid_search"](index, q, k)

                with st.spinner("Computing metrics…"):
                    kw_eval  = evaluate(kw_fn,  test_case, k=eval_k)
                    sem_eval = evaluate(sem_fn, test_case, k=eval_k)
                    hyb_eval = evaluate(hyb_fn, test_case, k=eval_k)

                st.session_state.uq_eval_metrics = {
                    "kw":  kw_eval,
                    "sem": sem_eval,
                    "hyb": hyb_eval,
                    "k":   eval_k,
                    "relevant_keys": relevant_keys,
                }

            # ── Render metrics ────────────────────────────────────────
            if st.session_state.uq_eval_metrics:
                m = st.session_state.uq_eval_metrics
                eval_k = m["k"]

                st.markdown("#### 📊 Evaluation Metrics")
                st.markdown(
                    f"<p style='font-size:.78rem;color:#5a6384'>"
                    f"Ground truth: <b>{len(m['relevant_keys'])}</b> relevant result(s) · "
                    f"K = <b>{eval_k}</b></p>",
                    unsafe_allow_html=True,
                )

                mc1, mc2, mc3 = st.columns(3)

                def _show_uq_metrics(col, label: str, ev: Dict, color: str):
                    pq = ev["per_query"][0]
                    with col:
                        st.markdown(
                            f"<div style='font-weight:700;font-size:.95rem;"
                            f"color:{color};margin-bottom:.6rem'>{label}</div>",
                            unsafe_allow_html=True,
                        )
                        st.metric(f"Precision@{eval_k}", f"{pq['precision@k']:.3f}")
                        st.metric(f"Recall@{eval_k}",    f"{pq['recall@k']:.3f}")
                        st.metric("Reciprocal Rank",      f"{pq['reciprocal_rank']:.3f}")

                        # Show which retrieved keys matched
                        hits = [k for k in pq["retrieved_keys"] if k in set(m["relevant_keys"])]
                        misses = [k for k in pq["retrieved_keys"] if k not in set(m["relevant_keys"])]
                        if hits:
                            st.markdown(
                                "<p style='font-size:.72rem;color:#34d399;margin-top:.4rem'>"
                                "✅ Hits: " + ", ".join(
                                    f"`{k.split('::')[1]}`" for k in hits[:3]
                                ) + ("…" if len(hits) > 3 else "") + "</p>",
                                unsafe_allow_html=True,
                            )
                        if misses:
                            st.markdown(
                                "<p style='font-size:.72rem;color:#f87171;margin-top:0'>"
                                "❌ Missed: " + ", ".join(
                                    f"`{k.split('::')[1]}`" for k in misses[:3]
                                ) + ("…" if len(misses) > 3 else "") + "</p>",
                                unsafe_allow_html=True,
                            )

                _show_uq_metrics(mc1, "⌨ Keyword (BM25)", m["kw"],  "#ffa048")
                _show_uq_metrics(mc2, "🧠 Semantic (ST)",  m["sem"], "#5b8fff")
                _show_uq_metrics(mc3, "⚡ Hybrid",         m["hyb"], "#34d399")

                # ── Bar chart ─────────────────────────────────────────
                st.markdown("---")
                st.markdown("#### Score Comparison")
                import pandas as pd

                kw_pq  = m["kw"]["per_query"][0]
                sem_pq = m["sem"]["per_query"][0]
                hyb_pq = m["hyb"]["per_query"][0]

                chart_df = pd.DataFrame({
                    "Metric":        [f"Precision@{eval_k}", f"Recall@{eval_k}", "Recip. Rank"],
                    "Keyword BM25":  [kw_pq["precision@k"],  kw_pq["recall@k"],  kw_pq["reciprocal_rank"]],
                    "Semantic ST":   [sem_pq["precision@k"], sem_pq["recall@k"], sem_pq["reciprocal_rank"]],
                    "Hybrid":        [hyb_pq["precision@k"], hyb_pq["recall@k"], hyb_pq["reciprocal_rank"]],
                }).set_index("Metric")

                st.bar_chart(chart_df, color=["#ffa048", "#5b8fff", "#34d399"])

                # ── Best mode callout ─────────────────────────────────
                scores = {
                    "⌨ Keyword":  kw_pq["precision@k"],
                    "🧠 Semantic": sem_pq["precision@k"],
                    "⚡ Hybrid":   hyb_pq["precision@k"],
                }
                best = max(scores, key=scores.get)
                if scores[best] > 0:
                    st.success(
                        f"**{best}** achieved the highest Precision@{eval_k} "
                        f"({scores[best]:.3f}) for this query."
                    )
                else:
                    st.warning(
                        "All modes scored 0 Precision@K — "
                        "the relevant results were not retrieved in the top-K. "
                        "Try increasing K or reviewing your relevance labels."
                    )

                # ── Retrieved keys detail ─────────────────────────────
                with st.expander("🔑 Retrieved keys detail"):
                    detail_cols = st.columns(3)
                    for dcol, (label, mode_key, color) in zip(
                        detail_cols,
                        [("Keyword", "kw", "#ffa048"), ("Semantic", "sem", "#5b8fff"), ("Hybrid", "hyb", "#34d399")]
                    ):
                        with dcol:
                            st.markdown(f"<b style='color:{color}'>{label}</b>", unsafe_allow_html=True)
                            pq = m[mode_key]["per_query"][0]
                            for rk in pq["retrieved_keys"]:
                                is_hit = rk in set(m["relevant_keys"])
                                icon = "✅" if is_hit else "❌"
                                fn = rk.split("::")[-1]
                                hit_color = "#34d399" if is_hit else "#f87171"
                                st.markdown(
                                    f"<div style='font-size:.72rem;font-family:monospace;"
                                    f"color:{hit_color};margin:.15rem 0'>{icon} {fn}</div>",
                                    unsafe_allow_html=True,
                                )


# ════════════════════════════════════════════════════════════════════════════
# HOW IT WORKS TAB
# ════════════════════════════════════════════════════════════════════════════

with tab_explain:
    st.markdown("### How CodeScope Works")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("""
**🔩 Chunking**
- Python files are parsed with the `ast` module
- Every `def` / `async def` is extracted as a separate chunk
- Non-Python files use heuristic line-block splitting
- Each chunk stores: `chunk_id`, `content`, `file`, `function`
- Duplicates removed via SHA-256 content hash

**⌨ Keyword Search (BM25)**
- BM25Okapi from `rank_bm25`
- Tokens: lowercase + camelCase/snake_case splitting
- Scores min-max normalised to [0, 1]
- Best for: exact identifier / function name queries
""")

    with col_b:
        st.markdown("""
**🧠 Semantic Search (SentenceTransformers)**
- SentenceTransformers (all-MiniLM-L6-v2) — 384-dim neural embeddings
- L2-normalised, stored in ChromaDB with cosine similarity
- Best for: paraphrased queries with no exact keyword match

**⚡ Hybrid Search**
- Retrieves a large candidate pool via semantic search
- Scores same pool with BM25 (no separate index)
- Combines: `0.65 × semantic + 0.35 × keyword`
- Final pass normalises hybrid scores to [0, 1]
- Best for: most real-world queries

**📊 Evaluation Metrics**
- **Precision@K**: fraction of top-K results that are relevant
- **Recall@K**: fraction of all relevant items found in top-K
- **MRR**: mean reciprocal rank of first relevant result
""")

    st.markdown("---")
    st.markdown("""
**📊 User Query Evaluation (new)**
- Type any query in the Evaluation tab
- Results shown side-by-side for all 3 modes
- Tick any result you judge as relevant
- Press **Compute Metrics** — Precision@K, Recall@K, MRR computed instantly
- Hits and misses shown per mode so you can see exactly what each mode got right

**Guarantees**
- 🚫 No hallucination — only actual stored code is returned
- 🔒 Scores strictly in [0.0, 1.0] (clamped after normalisation)
- 🔀 Hybrid uses no separate index — scores combined at runtime
- ➗ Division-by-zero safe in all normalisers
- 🗂 Multi-repo isolation — each repo has its own ChromaDB collection
""")