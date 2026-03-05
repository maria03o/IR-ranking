"""
app.py
======
Streamlit dashboard for the IR Ranking Toolkit.
Run with:  streamlit run app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from collections import defaultdict

from ir.indexing            import load_inverted_index, load_doc_term, preprocess
from ir.indexing            import build_binary_matrix, build_tfidf_matrix, build_freq_matrix
from ir.term_weighting      import compute_tfidf
from ir.boolean_model       import boolean_query, extended_boolean_query
from ir.vector_model        import rank_vsm, rank_vsm_with_feedback
from ir.lsi_model           import LSIModel
from ir.probabilistic_model import rank_bir, rank_bm25
from ir.inference_model     import rank_inference
from ir.language_model      import rank_all_smoothers
from ir.evaluation          import evaluate, precision_at_k, recall_at_k, ndcg_at_k, average_precision

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="IR Ranking Toolkit",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0d0f11;
    color: #c9cdd4;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 2.5rem 2rem 2.5rem; max-width: 1400px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #111418;
    border-right: 1px solid #1e2329;
}
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e6b44a;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    margin-bottom: 0.5rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #1e2329;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #111418;
    border: 1px solid #1e2329;
    border-radius: 6px;
    padding: 1rem;
}
[data-testid="metric-container"] label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.15em;
    color: #5a6272 !important;
    text-transform: uppercase;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    color: #e6b44a !important;
}

/* ── Tabs ── */
[data-testid="stTabs"] button {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #5a6272;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #e6b44a;
    border-bottom: 2px solid #e6b44a;
}

/* ── Buttons ── */
.stButton > button {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    background: transparent;
    border: 1px solid #e6b44a;
    color: #e6b44a;
    border-radius: 3px;
    padding: 0.5rem 1.5rem;
    transition: all 0.15s;
}
.stButton > button:hover {
    background: #e6b44a;
    color: #0d0f11;
}

/* ── Selectbox / inputs ── */
.stSelectbox > div > div,
.stTextInput > div > div > input,
.stTextArea textarea {
    background: #111418 !important;
    border: 1px solid #1e2329 !important;
    color: #c9cdd4 !important;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.82rem;
    border-radius: 4px;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] {
    border: 1px solid #1e2329;
    border-radius: 6px;
    overflow: hidden;
}

/* ── Divider ── */
hr { border-color: #1e2329; margin: 1.5rem 0; }

/* ── Custom header ── */
.ir-header {
    display: flex;
    align-items: baseline;
    gap: 1rem;
    margin-bottom: 2rem;
    padding-bottom: 1.2rem;
    border-bottom: 1px solid #1e2329;
}
.ir-header h1 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.4rem;
    font-weight: 600;
    color: #e8eaed;
    letter-spacing: -0.02em;
    margin: 0;
}
.ir-header .ir-sub {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #5a6272;
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.ir-badge {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    background: #1a2a1a;
    color: #4caf7d;
    border: 1px solid #2d4a2d;
    border-radius: 3px;
    padding: 2px 8px;
    margin-left: 0.5rem;
}

/* ── Rank table ── */
.rank-table { width: 100%; border-collapse: collapse; font-family: 'IBM Plex Mono', monospace; font-size: 0.78rem; }
.rank-table thead tr { border-bottom: 1px solid #2a2f38; }
.rank-table thead th { color: #5a6272; font-weight: 400; letter-spacing: 0.12em; text-transform: uppercase; padding: 0.5rem 0.75rem; text-align: left; }
.rank-table tbody tr { border-bottom: 1px solid #161b22; transition: background 0.1s; }
.rank-table tbody tr:hover { background: #161b22; }
.rank-table td { padding: 0.45rem 0.75rem; color: #c9cdd4; }
.rank-table .rank-num { color: #3d4451; font-size: 0.7rem; }
.rank-table .doc-id { color: #7eb8f7; font-weight: 500; }
.rank-table .score { color: #e6b44a; }
.rank-table .relevant { color: #4caf7d; font-weight: 600; }
.rank-table .bar-cell { width: 120px; }
.rank-bar-bg { background: #1e2329; border-radius: 2px; height: 4px; width: 100%; }
.rank-bar-fg { background: #e6b44a; border-radius: 2px; height: 4px; }

/* ── Section label ── */
.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: #5a6272;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}
.section-label::after {
    content: '';
    flex: 1;
    height: 1px;
    background: #1e2329;
}

/* ── Token pills ── */
.token-pill {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    background: #1e2329;
    color: #7eb8f7;
    border-radius: 3px;
    padding: 2px 8px;
    margin: 2px;
}

/* ── Info box ── */
.info-box {
    background: #111418;
    border: 1px solid #1e2329;
    border-left: 3px solid #e6b44a;
    border-radius: 4px;
    padding: 0.75rem 1rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    color: #8892a4;
    margin: 0.5rem 0 1rem 0;
}
</style>
""", unsafe_allow_html=True)


# ── Data loading ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_data():
    HERE    = os.path.dirname(os.path.abspath(__file__))
    ii_path = os.path.join(HERE, 'data', 'updated_inverted_index_porter.txt')
    dt_path = os.path.join(HERE, 'data', 'updated_doc_term_porter.txt')
    if not os.path.exists(ii_path):
        return None, None, None, None, None, None, None
    ii       = load_inverted_index(ii_path)
    dt       = load_doc_term(dt_path)
    terms    = sorted(ii.keys())
    docs     = sorted(dt.keys())
    freq_m   = build_freq_matrix(terms, docs, dt)
    tfidf_m  = compute_tfidf(freq_m, tf_scheme='log', idf_scheme='smooth')
    W, t2, d2 = build_tfidf_matrix(ii)
    return ii, dt, terms, docs, freq_m, tfidf_m, (W, t2, d2)


def run_model(model_name, tokens, ii, dt, terms, docs, tfidf_m, W, t2, d2, relevant=None):
    if model_name == "BM25":
        return rank_bm25(tokens, dt, terms, docs, relevant_docs=relevant)
    elif model_name == "BM25 + Feedback":
        return rank_bm25(tokens, dt, terms, docs, relevant_docs=relevant)
    elif model_name == "BIR":
        return rank_bir(tokens, W, t2, d2)
    elif model_name == "BIR + Feedback":
        return rank_bir(tokens, W, t2, d2, relevant_docs=relevant)
    elif model_name == "VSM":
        return rank_vsm(tokens, terms, docs, tfidf_m)
    elif model_name == "VSM + Rocchio":
        return rank_vsm_with_feedback(tokens, terms, docs, tfidf_m, relevant_docs=relevant)
    elif model_name == "Extended Boolean":
        return extended_boolean_query(tokens, terms, docs, W, p=2, mode='or')
    elif model_name == "Inference Network":
        return rank_inference(tokens, terms, docs, tfidf_m)
    elif model_name.startswith("LM"):
        sm_map = {"LM — Jelinek-Mercer": "jelinek_mercer",
                  "LM — Dirichlet": "dirichlet",
                  "LM — Abs. Discounting": "abs_discounting"}
        all_sm = rank_all_smoothers(tokens, dt, terms, docs)
        return all_sm.get(sm_map.get(model_name, "dirichlet"), {})
    elif model_name == "LSI":
        k   = min(10, len(docs) - 1)
        lsi = LSIModel(k=k).fit(tfidf_m, terms, docs)
        return lsi.rank(tokens)
    return {}


def render_rank_table(scores, relevant_set, top_k=10):
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    if not ranked:
        return "<p style='color:#5a6272;font-family:IBM Plex Mono,monospace;font-size:0.75rem;'>No results.</p>"
    max_score = max(abs(s) for _, s in ranked) or 1

    rows = ""
    for i, (doc_id, score) in enumerate(ranked, 1):
        is_rel  = doc_id in relevant_set
        pct     = min(abs(score) / max_score * 100, 100)
        rel_tag = '<span class="relevant">✓ rel</span>' if is_rel else '<span style="color:#3d4451">—</span>'
        rows += f"""
        <tr>
          <td class="rank-num">{i:02d}</td>
          <td class="doc-id">{doc_id}</td>
          <td class="score">{score:+.4f}</td>
          <td>{rel_tag}</td>
          <td class="bar-cell">
            <div class="rank-bar-bg"><div class="rank-bar-fg" style="width:{pct:.1f}%"></div></div>
          </td>
        </tr>"""

    return f"""
    <table class="rank-table">
      <thead><tr>
        <th>#</th><th>Doc</th><th>Score</th><th>Relevance</th><th>Magnitude</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table>"""


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:1.2rem 0 1.5rem 0;">
      <div style="font-family:'IBM Plex Mono',monospace;font-size:1rem;font-weight:600;color:#e8eaed;letter-spacing:-0.01em;">
        ⚡ IR Toolkit
      </div>
      <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#5a6272;letter-spacing:0.15em;text-transform:uppercase;margin-top:2px;">
        Ranking Engine v1.0
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Query")
    query_text = st.text_area(
        "Input query",
        value="large language models for information retrieval and ranking",
        height=90,
        label_visibility="collapsed",
    )

    st.markdown("### Model")
    model_choice = st.selectbox("Select model", [
        "BM25", "BIR", "VSM", "LSI",
        "BM25 + Feedback", "BIR + Feedback", "VSM + Rocchio",
        "Extended Boolean", "Inference Network",
        "LM — Jelinek-Mercer", "LM — Dirichlet", "LM — Abs. Discounting",
    ], label_visibility="collapsed")

    st.markdown("### Relevant Docs")
    rel_input = st.text_input(
        "Comma-separated doc IDs for feedback",
        value="D2, D4",
        label_visibility="collapsed",
    )

    st.markdown("### Display")
    top_k = st.slider("Top-K results", 3, 10, 10, label_visibility="collapsed")

    st.markdown("---")
    run_btn = st.button("▶  Run Query", use_container_width=True)

    st.markdown("### Compare")
    compare_models = st.multiselect(
        "Models to compare",
        ["BM25", "BIR", "VSM", "LSI", "LM — Dirichlet", "Inference Network"],
        default=["BM25", "VSM", "LSI"],
        label_visibility="collapsed",
    )
    compare_btn = st.button("⊞  Run Comparison", use_container_width=True)


# ── Load data ─────────────────────────────────────────────────────────────────
ii, dt, terms, docs, freq_m, tfidf_m, tfidf_tuple = load_data()
data_ok = ii is not None

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="ir-header">
  <div>
    <h1>Information Retrieval Ranking Toolkit
      <span class="ir-badge">operational</span>
    </h1>
    <div class="ir-sub">BM25 · BIR · VSM · LSI · Language Models · Inference Networks · LETOR</div>
  </div>
</div>
""", unsafe_allow_html=True)

if not data_ok:
    st.markdown("""
    <div class="info-box">
      ⚠ Index files not found. Run <code>python generate_sample_data.py</code> first, then reload.
    </div>
    """, unsafe_allow_html=True)
    st.stop()

W, t2, d2 = tfidf_tuple

# ── Corpus stats ──────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Documents", len(docs))
col2.metric("Unique Terms", len(terms))
col3.metric("Total Postings", sum(len(v) for v in ii.values()))
col4.metric("Avg Doc Length",
            f"{np.mean([sum(v['freq'] for v in dt[d].values()) for d in docs]):.0f}")

st.markdown("<hr>", unsafe_allow_html=True)

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["  Query  ", "  Compare  ", "  Corpus  ", "  Evaluate  "])

# ══ Tab 1: Single query ═══════════════════════════════════════════════════════
with tab1:
    tokens      = preprocess(query_text)
    relevant_set = {r.strip() for r in rel_input.split(",") if r.strip()}

    # Token display
    token_pills = "".join(f'<span class="token-pill">{t}</span>' for t in tokens)
    st.markdown(
        f'<div class="section-label">Preprocessed tokens</div>'
        f'<div style="margin-bottom:1.2rem;">{token_pills if token_pills else "<span style=\'color:#5a6272;font-size:0.75rem;font-family:IBM Plex Mono,monospace;\'>no tokens after stopword removal</span>"}</div>',
        unsafe_allow_html=True,
    )

    if run_btn or True:  # always show on load
        scores = run_model(
            model_choice, tokens, ii, dt, terms, docs,
            tfidf_m, W, t2, d2,
            relevant=list(relevant_set) if relevant_set else None,
        )
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        left, right = st.columns([3, 2], gap="large")

        with left:
            st.markdown(f'<div class="section-label">{model_choice} — Top {top_k}</div>', unsafe_allow_html=True)
            st.markdown(render_rank_table(scores, relevant_set, top_k), unsafe_allow_html=True)

        with right:
            st.markdown('<div class="section-label">Score distribution</div>', unsafe_allow_html=True)
            if ranked:
                top_docs   = [d for d, _ in ranked[:top_k]]
                top_scores = [s for _, s in ranked[:top_k]]
                colors     = ["#4caf7d" if d in relevant_set else "#e6b44a" for d in top_docs]

                fig = go.Figure(go.Bar(
                    x=top_scores,
                    y=top_docs,
                    orientation='h',
                    marker_color=colors,
                    marker_line_width=0,
                ))
                fig.update_layout(
                    paper_bgcolor='#111418',
                    plot_bgcolor='#111418',
                    font=dict(family='IBM Plex Mono', size=11, color='#8892a4'),
                    margin=dict(l=10, r=10, t=10, b=10),
                    height=320,
                    xaxis=dict(gridcolor='#1e2329', zeroline=False, tickfont=dict(size=10)),
                    yaxis=dict(gridcolor='#1e2329', autorange='reversed', tickfont=dict(size=11, color='#7eb8f7')),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

            # Quick metrics
            if relevant_set:
                ap  = average_precision(scores, relevant_set)
                p5  = precision_at_k(scores, relevant_set, 5)
                r5  = recall_at_k(scores, relevant_set, 5)
                st.markdown(f"""
                <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:0.5rem;margin-top:0.5rem;">
                  <div style="background:#111418;border:1px solid #1e2329;border-radius:4px;padding:0.6rem;text-align:center;">
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#5a6272;letter-spacing:0.12em;text-transform:uppercase;">AP</div>
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:1.1rem;color:#e6b44a;">{ap:.3f}</div>
                  </div>
                  <div style="background:#111418;border:1px solid #1e2329;border-radius:4px;padding:0.6rem;text-align:center;">
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#5a6272;letter-spacing:0.12em;text-transform:uppercase;">P@5</div>
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:1.1rem;color:#e6b44a;">{p5:.3f}</div>
                  </div>
                  <div style="background:#111418;border:1px solid #1e2329;border-radius:4px;padding:0.6rem;text-align:center;">
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#5a6272;letter-spacing:0.12em;text-transform:uppercase;">R@5</div>
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:1.1rem;color:#e6b44a;">{r5:.3f}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)


# ══ Tab 2: Model comparison ════════════════════════════════════════════════════
with tab2:
    tokens       = preprocess(query_text)
    relevant_set = {r.strip() for r in rel_input.split(",") if r.strip()}

    if compare_btn or compare_models:
        st.markdown('<div class="section-label">Side-by-side rankings</div>', unsafe_allow_html=True)

        all_scores = {}
        for m in compare_models:
            all_scores[m] = run_model(
                m, tokens, ii, dt, terms, docs, tfidf_m, W, t2, d2,
                relevant=list(relevant_set) if relevant_set else None,
            )

        if all_scores:
            # Score heatmap
            score_df = pd.DataFrame({m: all_scores[m] for m in compare_models}).fillna(0)
            # Normalise each column to [0,1]
            norm_df  = (score_df - score_df.min()) / (score_df.max() - score_df.min() + 1e-10)

            fig = go.Figure(go.Heatmap(
                z=norm_df.values,
                x=norm_df.columns.tolist(),
                y=norm_df.index.tolist(),
                colorscale=[[0, '#111418'], [0.5, '#7a5c1e'], [1, '#e6b44a']],
                showscale=True,
                colorbar=dict(
                    tickfont=dict(family='IBM Plex Mono', size=10, color='#5a6272'),
                    outlinewidth=0,
                ),
            ))
            fig.update_layout(
                paper_bgcolor='#0d0f11',
                plot_bgcolor='#0d0f11',
                font=dict(family='IBM Plex Mono', size=11, color='#8892a4'),
                margin=dict(l=10, r=10, t=10, b=10),
                height=380,
                xaxis=dict(tickfont=dict(size=11, color='#e6b44a'), side='top'),
                yaxis=dict(tickfont=dict(size=11, color='#7eb8f7'), autorange='reversed'),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Rank overlap table
            st.markdown('<div class="section-label">Rank positions per model</div>', unsafe_allow_html=True)
            rank_data = {}
            for m, sc in all_scores.items():
                ranked = sorted(sc.items(), key=lambda x: x[1], reverse=True)
                rank_data[m] = {doc: i+1 for i, (doc, _) in enumerate(ranked)}

            rows_html = ""
            for doc in docs:
                rel_mark = "✓" if doc in relevant_set else ""
                cells    = f'<td style="color:#7eb8f7;font-family:IBM Plex Mono,monospace;">{doc}</td>'
                cells   += f'<td style="color:#4caf7d;font-family:IBM Plex Mono,monospace;">{rel_mark}</td>'
                for m in compare_models:
                    r = rank_data.get(m, {}).get(doc, "—")
                    color = "#e6b44a" if isinstance(r, int) and r <= 3 else "#c9cdd4"
                    cells += f'<td style="font-family:IBM Plex Mono,monospace;color:{color};text-align:center;">{r}</td>'
                rows_html += f"<tr>{cells}</tr>"

            headers = '<th style="color:#5a6272;font-family:IBM Plex Mono,monospace;font-size:0.65rem;letter-spacing:0.1em;text-transform:uppercase;padding:0.4rem 0.6rem;text-align:left;">Doc</th>'
            headers += '<th style="color:#5a6272;font-family:IBM Plex Mono,monospace;font-size:0.65rem;letter-spacing:0.1em;text-transform:uppercase;padding:0.4rem 0.6rem;">Rel</th>'
            for m in compare_models:
                headers += f'<th style="color:#5a6272;font-family:IBM Plex Mono,monospace;font-size:0.65rem;letter-spacing:0.1em;text-transform:uppercase;padding:0.4rem 0.6rem;text-align:center;">{m}</th>'

            st.markdown(f"""
            <table style="width:100%;border-collapse:collapse;margin-top:0.5rem;">
              <thead><tr style="border-bottom:1px solid #2a2f38;">{headers}</tr></thead>
              <tbody>{rows_html}</tbody>
            </table>
            """, unsafe_allow_html=True)


# ══ Tab 3: Corpus explorer ════════════════════════════════════════════════════
with tab3:
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="section-label">Document lengths</div>', unsafe_allow_html=True)
        lengths = {d: sum(v['freq'] for v in dt[d].values()) for d in docs}
        fig = go.Figure(go.Bar(
            x=list(lengths.keys()),
            y=list(lengths.values()),
            marker_color='#e6b44a',
            marker_line_width=0,
        ))
        fig.update_layout(
            paper_bgcolor='#111418', plot_bgcolor='#111418',
            font=dict(family='IBM Plex Mono', size=10, color='#8892a4'),
            margin=dict(l=10, r=10, t=10, b=10), height=260,
            xaxis=dict(gridcolor='#1e2329', tickfont=dict(color='#7eb8f7')),
            yaxis=dict(gridcolor='#1e2329'),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown('<div class="section-label">Top 20 terms by document frequency</div>', unsafe_allow_html=True)
        df_counts = {t: len(postings) for t, postings in ii.items()}
        top_terms = sorted(df_counts.items(), key=lambda x: x[1], reverse=True)[:20]
        fig = go.Figure(go.Bar(
            x=[t for t, _ in top_terms],
            y=[c for _, c in top_terms],
            marker_color='#7eb8f7',
            marker_line_width=0,
        ))
        fig.update_layout(
            paper_bgcolor='#111418', plot_bgcolor='#111418',
            font=dict(family='IBM Plex Mono', size=10, color='#8892a4'),
            margin=dict(l=10, r=10, t=10, b=10), height=260,
            xaxis=dict(gridcolor='#1e2329', tickangle=-35, tickfont=dict(size=9, color='#c9cdd4')),
            yaxis=dict(gridcolor='#1e2329'),
        )
        st.plotly_chart(fig, use_container_width=True)

    # TF-IDF heatmap
    st.markdown('<div class="section-label">TF-IDF matrix — top 25 terms</div>', unsafe_allow_html=True)
    top25 = [t for t, _ in sorted(df_counts.items(), key=lambda x: x[1], reverse=True)[:25]]
    idx25 = [terms.index(t) for t in top25]
    heat  = tfidf_m[idx25, :]

    fig = go.Figure(go.Heatmap(
        z=heat,
        x=docs,
        y=top25,
        colorscale=[[0,'#0d0f11'],[0.4,'#1a2a3a'],[1,'#e6b44a']],
        showscale=True,
        colorbar=dict(tickfont=dict(family='IBM Plex Mono', size=9, color='#5a6272'), outlinewidth=0),
    ))
    fig.update_layout(
        paper_bgcolor='#0d0f11', plot_bgcolor='#0d0f11',
        font=dict(family='IBM Plex Mono', size=10, color='#8892a4'),
        margin=dict(l=10, r=10, t=10, b=10), height=420,
        xaxis=dict(tickfont=dict(size=10, color='#7eb8f7'), side='top'),
        yaxis=dict(tickfont=dict(size=9, color='#c9cdd4')),
    )
    st.plotly_chart(fig, use_container_width=True)


# ══ Tab 4: Evaluation ═════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-label">Multi-query evaluation suite</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
      Define multiple queries and relevance judgements below, then evaluate all models across MAP, MRR, NDCG@5, P@5.
    </div>
    """, unsafe_allow_html=True)

    # Default queries
    default_queries = {
        "q1": ("large language models for information retrieval and ranking", "D2,D4"),
        "q2": ("query reformulation in information retrieval", "D4,D1"),
        "q3": ("ranking documents probabilistic model", "D2,D8"),
        "q4": ("recommendation systems item metadata", "D3,D6"),
        "q5": ("learning to rank features training", "D10,D7"),
    }

    eval_queries, eval_rel = {}, {}
    with st.expander("Edit queries & relevance judgements", expanded=False):
        for qid, (default_q, default_r) in default_queries.items():
            c1, c2 = st.columns([3, 1])
            q = c1.text_input(f"Query {qid}", value=default_q, key=f"q_{qid}")
            r = c2.text_input(f"Relevant ({qid})", value=default_r, key=f"r_{qid}")
            eval_queries[qid] = q
            eval_rel[qid]     = {x.strip() for x in r.split(",") if x.strip()}

    eval_models = ["BM25", "BIR", "VSM", "LSI", "LM — Dirichlet", "Inference Network"]

    if st.button("▶  Run Full Evaluation", use_container_width=False):
        results_table = []
        all_model_scores = {}

        progress = st.progress(0)
        for mi, m in enumerate(eval_models):
            all_scores = {}
            for qid, qtext in eval_queries.items():
                qtok = preprocess(qtext)
                all_scores[qid] = run_model(
                    m, qtok, ii, dt, terms, docs, tfidf_m, W, t2, d2,
                    relevant=list(eval_rel.get(qid, [])),
                )
            all_model_scores[m] = all_scores
            res = evaluate(all_scores, eval_rel, ks=[5, 10])
            results_table.append({
                "Model":    m,
                "MAP":      res['MAP'],
                "MRR":      res['MRR'],
                "P@5":      res['P@5'],
                "R@5":      res['R@5'],
                "NDCG@5":   res['NDCG@5'],
                "NDCG@10":  res['NDCG@10'],
            })
            progress.progress((mi + 1) / len(eval_models))

        progress.empty()

        df = pd.DataFrame(results_table).set_index("Model")
        best = df.idxmax()

        # Styled table
        rows_html = ""
        for model, row in df.iterrows():
            cells = f'<td style="font-family:IBM Plex Mono,monospace;color:#7eb8f7;padding:0.5rem 0.75rem;">{model}</td>'
            for col in df.columns:
                val   = row[col]
                is_b  = best[col] == model
                color = "#4caf7d" if is_b else "#c9cdd4"
                bold  = "font-weight:600;" if is_b else ""
                cells += f'<td style="font-family:IBM Plex Mono,monospace;color:{color};{bold}text-align:center;padding:0.5rem 0.75rem;">{val:.4f}</td>'
            rows_html += f"<tr style='border-bottom:1px solid #161b22;'>{cells}</tr>"

        headers_html = '<th style="color:#5a6272;font-family:IBM Plex Mono,monospace;font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;padding:0.5rem 0.75rem;text-align:left;">Model</th>'
        for col in df.columns:
            headers_html += f'<th style="color:#5a6272;font-family:IBM Plex Mono,monospace;font-size:0.65rem;letter-spacing:0.12em;text-transform:uppercase;padding:0.5rem 0.75rem;text-align:center;">{col}</th>'

        st.markdown(f"""
        <table style="width:100%;border-collapse:collapse;margin-bottom:1.5rem;">
          <thead><tr style="border-bottom:1px solid #2a2f38;">{headers_html}</tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:#5a6272;margin-top:-0.5rem;">
          ✦ green = best per metric
        </div>
        """, unsafe_allow_html=True)

        # Radar chart
        st.markdown('<div class="section-label" style="margin-top:1.5rem;">Model radar</div>', unsafe_allow_html=True)
        metrics = ["MAP", "MRR", "P@5", "NDCG@5"]
        colors  = ["#e6b44a", "#7eb8f7", "#4caf7d", "#c47ef5", "#f07b6e", "#a8c8e8"]

        fig = go.Figure()
        for i, (model, row) in enumerate(df.iterrows()):
            vals = [row[m] for m in metrics] + [row[metrics[0]]]
            fig.add_trace(go.Scatterpolar(
                r=vals,
                theta=metrics + [metrics[0]],
                fill='toself',
                fillcolor=colors[i % len(colors)],
                line=dict(color=colors[i % len(colors)], width=2),
                opacity=0.25,
                name=model,
            ))
        fig.update_layout(
            polar=dict(
                bgcolor='#111418',
                radialaxis=dict(visible=True, range=[0, 1], gridcolor='#2a2f38',
                                tickfont=dict(size=9, color='#5a6272'), linecolor='#2a2f38'),
                angularaxis=dict(gridcolor='#2a2f38', linecolor='#2a2f38',
                                 tickfont=dict(family='IBM Plex Mono', size=11, color='#c9cdd4')),
            ),
            paper_bgcolor='#0d0f11',
            font=dict(family='IBM Plex Mono', size=11, color='#8892a4'),
            legend=dict(font=dict(family='IBM Plex Mono', size=10, color='#8892a4'),
                        bgcolor='#111418', bordercolor='#1e2329', borderwidth=1),
            margin=dict(l=40, r=40, t=30, b=30),
            height=400,
        )
        st.plotly_chart(fig, use_container_width=True)