<div align="center">

```
██╗██████╗       ██████╗  █████╗ ███╗   ██╗██╗  ██╗██╗███╗   ██╗ ██████╗
██║██╔══██╗      ██╔══██╗██╔══██╗████╗  ██║██║ ██╔╝██║████╗  ██║██╔════╝
██║██████╔╝█████╗██████╔╝███████║██╔██╗ ██║█████╔╝ ██║██╔██╗ ██║██║  ███╗
██║██╔══██╗╚════╝██╔══██╗██╔══██║██║╚██╗██║██╔═██╗ ██║██║╚██╗██║██║   ██║
██║██║  ██║      ██║  ██║██║  ██║██║ ╚████║██║  ██╗██║██║ ╚████║╚██████╔╝
╚═╝╚═╝  ╚═╝      ╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═══╝╚═╝  ╚═╝╚═╝╚═╝  ╚═══╝ ╚═════╝
```

**Probabilistic ranking, from scratch.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org)
[![NLTK](https://img.shields.io/badge/NLTK-3.8%2B-4cae4c?style=flat-square)](https://www.nltk.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-e6b44a?style=flat-square)](LICENSE)

A modular Information Retrieval library implementing every major ranking paradigm — BM25, VSM, LSI, Language Models, Belief Networks, and Learning to Rank — with a research-grade evaluation suite and an interactive Streamlit dashboard.

[**Dashboard**](#-dashboard) · [**Models**](#-models) · [**Quickstart**](#-quickstart) · [**API**](#-python-api) · [**Evaluation**](#-evaluation)

</div>

---

##  Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate sample index (10 IR/ML documents, 82 terms)
python generate_sample_data.py

# 3a. Launch the interactive dashboard
streamlit run app.py

# 3b. Or run all models in the terminal
python run.py
```

> **Your own data?** Drop your `inverted_index.txt` and `doc_term.txt` into `data/` and everything works immediately. See [index format](#-index-file-format).

---

##  Dashboard

```
streamlit run app.py  →  http://localhost:8501
```

| Tab | What it shows |
|---|---|
| **Query** | Run any model · ranked result table · score bar chart · AP / P@5 / R@5 live |
| **Compare** | Side-by-side heatmap of normalised scores · rank-position matrix across models |
| **Corpus** | Document length distribution · top terms by DF · full TF-IDF matrix heatmap |
| **Evaluate** | MAP / MRR / NDCG@5 / NDCG@10 table across all models · radar comparison chart |

---

##  Models

### Term Weighting  `ir/term_weighting.py`

| Scheme | Formula |
|---|---|
| TF — raw | `f(t,d)` |
| TF — log | `1 + log₁₀ f(t,d)` |
| TF — augmented | `0.5 + 0.5 · f / max_f(d)` |
| IDF — standard | `log₁₀(N / df)` |
| IDF — smooth | `log₁₀(1 + N / df)` |
| IDF — probabilistic | `log₁₀((N − df) / df)` |
| BM25 TF-norm | `(k₁+1)·f / (f + k₁·(1−b+b·\|d\|/avgdl))` |

### Retrieval Models

```
ir/
├── boolean_model.py        Boolean · Extended Boolean (p-norm)
├── vector_model.py         VSM · Rocchio · Dice · Jaccard
├── lsi_model.py            LSI / LSA via truncated SVD
├── probabilistic_model.py  BIR · BM25
├── inference_model.py      Belief Network · Dempster–Shafer
├── language_model.py       Jelinek–Mercer · Dirichlet · Abs. Discounting
└── letor.py                Pointwise · Pairwise (RankNet) · Listwise (ListNet)
```

<details>
<summary><strong>Boolean Model</strong></summary>

- Full `AND / OR / NOT` expression parser with parentheses
- Extended Boolean **p-norm** model — soft AND/OR with continuous scores
  - `sim_OR(q,d) = (Σ wᵢᵖ / |Q|)^(1/p)`
  - `sim_AND(q,d) = 1 − (Σ (1−wᵢ)ᵖ / |Q|)^(1/p)`
- p → ∞ recovers strict Boolean; p = 1 gives standard OR/AND

</details>

<details>
<summary><strong>Vector Space Model</strong></summary>

- Cosine similarity in TF-IDF space
- **Rocchio relevance feedback** with α, β, γ parameters
  - `q_new = α·q + β·(1/|R|)Σd_r − γ·(1/|NR|)Σd_nr`
- Dice and Jaccard similarity as alternatives to cosine

</details>

<details>
<summary><strong>LSI / LSA</strong></summary>

- Truncated SVD: `M ≈ U_k Σ_k V_k^T`
- Query folding into latent space: `q_lsi = Σ⁻¹ U^T q`
- Term similarity, most-similar-terms lookup, cumulative variance analysis
- Handles synonymy and polysemy that bag-of-words models miss

</details>

<details>
<summary><strong>BIR — Binary Independence Retrieval</strong></summary>

Without feedback (IDF approximation):
```
w(t) = log₁₀( (N − n_t + 0.5) / (n_t + 0.5) )
```
With relevance feedback (Robertson–Sparck Jones weights):
```
w(t) = log₁₀( (r_t+0.5)/(R−r_t+0.5) ÷ (n_t−r_t+0.5)/(N−n_t−R+r_t+0.5) )
```
Works with both binary and TF-IDF weighted matrices.

</details>

<details>
<summary><strong>BM25</strong></summary>

```
score(t,d) = IDF(t) · (k₁+1)·tf / (tf + k₁·(1−b+b·|d|/avgdl))
```
- Tunable `k1` (default 1.2) and `b` (default 0.75)
- IDF: Robertson smoothing without feedback; RSJ update with feedback
- Relevance feedback shifts term weights using known-relevant documents

</details>

<details>
<summary><strong>Language Models</strong></summary>

Query likelihood `P(q | M_d)` with three smoothers:

| Smoother | Formula |
|---|---|
| Jelinek–Mercer | `(1−λ)·P(t\|d) + λ·P(t\|C)` |
| Dirichlet | `(tf(t,d) + μ·P(t\|C)) / (\|d\| + μ)` |
| Absolute Discounting | `max(tf−δ,0)/\|d\| + (δ·\|d_uniq\|/\|d\|)·P(t\|C)` |

</details>

<details>
<summary><strong>Inference Network (Turtle & Croft, 1991)</strong></summary>

Bayesian belief network over query → term → document:
```
P(d|q) = 1 − ∏_{t∈q} (1 − P(t|q) · P(d|t))
```
Also includes a **Dempster–Shafer** variant:
```
Bel(d) = 1 − ∏_t (1 − m_t(d))   [Dempster's orthogonal sum]
```

</details>

<details>
<summary><strong>LETOR — Learning to Rank</strong></summary>

7 features per (query, document) pair:

| # | Feature | Source |
|---|---|---|
| 0 | BM25 score | `probabilistic_model` |
| 1 | BIR score | `probabilistic_model` |
| 2 | VSM cosine | `vector_model` |
| 3 | LM Dirichlet | `language_model` |
| 4 | Log doc length | `doc_term` |
| 5 | Sum TF for query terms | `freq_matrix` |
| 6 | Sum IDF for query terms | `inverted_index` |

Three training paradigms:

| Paradigm | Algorithm | Loss |
|---|---|---|
| **Pointwise** | Ridge Regression | `‖Xw − y‖² + λ‖w‖²` |
| **Pairwise** | RankNet | Cross-entropy on `P(dᵢ > dⱼ)` |
| **Listwise** | ListNet | KL-divergence over permutation probs |

</details>

---

##  Evaluation

`ir/evaluation.py` — all standard TREC metrics from scratch:

| Metric | Function | Notes |
|---|---|---|
| **P@k** | `precision_at_k` | Precision at cutoff k |
| **R@k** | `recall_at_k` | Recall at cutoff k |
| **F1@k** | `f1_at_k` | Harmonic mean of P and R |
| **AP** | `average_precision` | Area under P-R curve |
| **MAP** | `evaluate` | Macro-averaged AP |
| **MRR** | `reciprocal_rank` | 1 / rank of first relevant doc |
| **NDCG@k** | `ndcg_at_k` | Graded relevance, log-discounted |
| **R-Precision** | `r_precision` | Precision at rank \|R\| |
| **P-R curve** | `pr_curve` | Full curve + 11-point interpolated |

```python
from ir import evaluate, print_evaluation_report

results = evaluate(
    all_scores   = {"q1": scores_q1, "q2": scores_q2},
    all_relevant = {"q1": {"D2","D4"}, "q2": {"D1","D3"}},
    ks = [5, 10]
)
print_evaluation_report(results)
# ════════════════════════════════════════════
#   Metric                Value
# ────────────────────────────────────────────
#   MAP                  0.6250
#   MRR                  0.7500
#   P@5                  0.4000
#   NDCG@5               0.5813
# ════════════════════════════════════════════
```

---

##  Python API

```python
from ir import (
    load_inverted_index, load_doc_term, preprocess,
    build_tfidf_matrix, compute_tfidf,
    rank_bm25, rank_bir, rank_vsm, LSIModel,
    rank_dirichlet, rank_jelinek_mercer,
    rank_inference, rank_dempster_shafer,
    boolean_query, extended_boolean_query,
    evaluate, print_evaluation_report,
    PointwiseRanker, PairwiseRanker, ListwiseRanker,
)

# ── Load ──────────────────────────────────────────────────────
ii       = load_inverted_index('data/updated_inverted_index_porter.txt')
doc_term = load_doc_term('data/updated_doc_term_porter.txt')
terms    = sorted(ii.keys())
docs     = sorted(doc_term.keys())

# ── Preprocess ────────────────────────────────────────────────
tokens = preprocess("neural information retrieval ranking")
# → ['neural', 'inform', 'retriev', 'rank']

# ── BM25 (no feedback) ────────────────────────────────────────
scores = rank_bm25(tokens, doc_term, terms, docs)

# ── BM25 (with relevance feedback) ───────────────────────────
scores = rank_bm25(tokens, doc_term, terms, docs,
                   relevant_docs=["D2", "D4"])

# ── VSM + Rocchio ─────────────────────────────────────────────
from ir import rank_vsm_with_feedback, compute_tfidf, build_freq_matrix
freq_m  = build_freq_matrix(terms, docs, doc_term)
tfidf_m = compute_tfidf(freq_m, tf_scheme='log', idf_scheme='smooth')
scores  = rank_vsm_with_feedback(tokens, terms, docs, tfidf_m,
                                  relevant_docs=["D2"], alpha=1.0, beta=0.75)

# ── LSI ───────────────────────────────────────────────────────
W, t2, d2 = build_tfidf_matrix(ii)
lsi    = LSIModel(k=20).fit(W, t2, d2)
scores = lsi.rank(tokens)
print(lsi.most_similar_terms('retriev', n=3))

# ── Language Model ────────────────────────────────────────────
from ir import rank_all_smoothers
results = rank_all_smoothers(tokens, doc_term, terms, docs)
# → {'jelinek_mercer': {...}, 'dirichlet': {...}, 'abs_discounting': {...}}

# ── Boolean ───────────────────────────────────────────────────
from ir import build_binary_matrix
binary_m = build_binary_matrix(terms, docs, doc_term)
matched  = boolean_query("retriev AND (rank OR neural)", terms, docs, binary_m)

# ── Evaluate ──────────────────────────────────────────────────
results = evaluate({"q1": scores}, {"q1": {"D2", "D4"}}, ks=[5, 10])
print_evaluation_report(results)
```

---

##  Project Structure

```
ir-ranking-toolkit/
│
├── ir/                             Python package
│   ├── __init__.py                 Clean public API — import everything from here
│   ├── indexing.py                 Preprocessing · loaders · matrix builders
│   ├── term_weighting.py           TF / IDF schemes · BM25 term weight · L2 norm
│   ├── boolean_model.py            Standard Boolean · Extended Boolean (p-norm)
│   ├── vector_model.py             VSM cosine · Rocchio · Dice · Jaccard
│   ├── lsi_model.py                LSI via truncated SVD · term similarity
│   ├── probabilistic_model.py      BIR · BM25  (both ± relevance feedback)
│   ├── inference_model.py          Belief Network · Dempster–Shafer
│   ├── language_model.py           Jelinek–Mercer · Dirichlet · Abs. Discounting
│   ├── evaluation.py               MAP · MRR · NDCG · P@k · R@k · P-R curve
│   └── letor.py                    Pointwise · Pairwise · Listwise LTR
│
├── app.py                          Streamlit dashboard
├── run.py                          CLI demo — runs all models in sequence
├── generate_sample_data.py         Generates sample index files in data/
├── index.html                      Portfolio landing page (GitHub Pages ready)
├── requirements.txt
└── data/
    ├── updated_inverted_index_porter.txt
    └── updated_doc_term_porter.txt
```

---

## Index File Format

Both files use space-separated plain text. One entry per line.

**Inverted index** — `term  doc_id  freq  tfidf`
```
retriev  D1  5  0.4231
retriev  D2  2  0.1893
neural   D2  6  0.5012
```

**Document-term file** — `doc_id  term  freq  tfidf`
```
D1  retriev  5  0.4231
D1  inform   8  0.3890
D2  neural   6  0.5012
```

Terms should be **Porter-stemmed** to match the preprocessor.  
Use `generate_sample_data.py` as a reference implementation.

---

## Requirements

```
numpy>=1.26
nltk>=3.8
streamlit>=1.32
plotly>=5.18
pandas>=2.0
```

Install all at once:
```bash
pip install -r requirements.txt
```

