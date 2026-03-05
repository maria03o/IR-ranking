"""
run.py
======
Demo entrypoint — mirrors the original main.py but uses the full toolkit.

Runs every model variant against the same 5 queries and prints a ranked
results table plus an evaluation report for each.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from ir.indexing             import load_inverted_index, load_doc_term, preprocess
from ir.indexing             import build_binary_matrix, build_tfidf_matrix, build_freq_matrix
from ir.term_weighting       import compute_tfidf
from ir.boolean_model        import boolean_query, extended_boolean_query
from ir.vector_model         import rank_vsm, rank_vsm_with_feedback
from ir.lsi_model            import LSIModel
from ir.probabilistic_model  import rank_bir, rank_bm25
from ir.inference_model      import rank_inference
from ir.language_model       import rank_all_smoothers
from ir.evaluation           import evaluate, print_evaluation_report
from ir.letor                import extract_features, train_and_rank_all

# ── File paths ────────────────────────────────────────────────────────────────
_HERE   = os.path.dirname(os.path.abspath(__file__))
II_PATH = os.path.join(_HERE, 'data', 'updated_inverted_index_porter.txt')
DT_PATH = os.path.join(_HERE, 'data', 'updated_doc_term_porter.txt')

if not os.path.exists(II_PATH) or not os.path.exists(DT_PATH):
    print("  [!] Index files not found.")
    print("      Run first:  python generate_sample_data.py")
    sys.exit(1)

# ── Queries & relevance judgements ────────────────────────────────────────────
QUERIES = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

RELEVANCE = {
    "q1": ["D2", "D4"],
    "q2": ["D2", "D4"],
    "q3": ["D4", "D1"],
    "q4": ["D2", "D1"],
    "q5": ["D3", "D6"],
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def sorted_scores(scores: dict) -> dict:
    return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))


def print_ranking(qid: str, scores: dict, relevant: list) -> None:
    rel_set = set(relevant)
    print(f"\n  Query {qid}")
    for rank, (doc_id, score) in enumerate(scores.items(), 1):
        marker = " ✓" if doc_id in rel_set else ""
        print(f"    {rank:>2}. {doc_id}  {score:+.6f}{marker}")


def run_section(title: str, all_scores: dict, all_relevant: dict) -> None:
    width = 58
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)
    for qid, scores in all_scores.items():
        print_ranking(qid, sorted_scores(scores), all_relevant.get(qid, []))

    results = evaluate(all_scores, {q: set(v) for q, v in all_relevant.items()})
    print_evaluation_report(results)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── Load index ────────────────────────────────────────────────────────────
    print("Loading index…", end=" ", flush=True)
    inverted_index = load_inverted_index(II_PATH)
    doc_term       = load_doc_term(DT_PATH)
    terms          = sorted(inverted_index.keys())
    docs           = sorted(doc_term.keys())
    print(f"done. {len(terms)} terms, {len(docs)} docs.")

    # ── Build matrices ────────────────────────────────────────────────────────
    binary_matrix  = build_binary_matrix(terms, docs, doc_term)
    tfidf_w, t2, d2 = build_tfidf_matrix(inverted_index)
    freq_matrix    = build_freq_matrix(terms, docs, doc_term)
    tfidf_computed = compute_tfidf(freq_matrix, tf_scheme='log', idf_scheme='smooth')

    # ── Preprocess queries ────────────────────────────────────────────────────
    pq = {k: preprocess(v) for k, v in QUERIES.items()}

    # ══ 1. Boolean ════════════════════════════════════════════════════════════
    bool_scores = {}
    for qid, tokens in pq.items():
        query_str = " OR ".join(tokens)
        matched   = boolean_query(query_str, terms, docs, binary_matrix)
        # Convert to scored dict (all matched = score 1)
        bool_scores[qid] = {d: 1.0 if d in matched else 0.0 for d in docs}
    run_section("Boolean Model (OR)", bool_scores, RELEVANCE)

    # Extended Boolean
    ext_bool = {qid: extended_boolean_query(tokens, terms, docs, tfidf_w, p=2, mode='or')
                for qid, tokens in pq.items()}
    run_section("Extended Boolean p-norm (OR, p=2)", ext_bool, RELEVANCE)

    # ══ 2. Vector Space Model ══════════════════════════════════════════════════
    vsm_no_fb = {qid: rank_vsm(tokens, terms, docs, tfidf_computed)
                 for qid, tokens in pq.items()}
    run_section("VSM — Cosine (no feedback)", vsm_no_fb, RELEVANCE)

    vsm_fb = {qid: rank_vsm_with_feedback(
                    tokens, terms, docs, tfidf_computed,
                    relevant_docs=RELEVANCE.get(qid))
              for qid, tokens in pq.items()}
    run_section("VSM — Cosine + Rocchio Feedback", vsm_fb, RELEVANCE)

    # ══ 3. LSI ════════════════════════════════════════════════════════════════
    k_lsi = min(10, len(docs) - 1)
    lsi   = LSIModel(k=k_lsi).fit(tfidf_computed, terms, docs)
    ev    = lsi.cumulative_variance()
    print(f"\n  LSI: k={k_lsi}, cumulative variance = {ev[-1]:.2%}")

    lsi_scores = {qid: lsi.rank(tokens) for qid, tokens in pq.items()}
    run_section(f"LSI (k={k_lsi})", lsi_scores, RELEVANCE)

    # ══ 4. BIR ════════════════════════════════════════════════════════════════
    bir_no_fb = {qid: rank_bir(tokens, tfidf_w, t2, d2)
                 for qid, tokens in pq.items()}
    run_section("BIR (extended TF-IDF) — no feedback", bir_no_fb, RELEVANCE)

    bir_fb = {qid: rank_bir(tokens, tfidf_w, t2, d2, RELEVANCE.get(qid))
              for qid, tokens in pq.items()}
    run_section("BIR (extended TF-IDF) — with feedback", bir_fb, RELEVANCE)

    # ══ 5. BM25 ═══════════════════════════════════════════════════════════════
    bm25_no_fb = {qid: rank_bm25(tokens, doc_term, terms, docs)
                  for qid, tokens in pq.items()}
    run_section("BM25 — no feedback", bm25_no_fb, RELEVANCE)

    bm25_fb = {qid: rank_bm25(tokens, doc_term, terms, docs, RELEVANCE.get(qid))
               for qid, tokens in pq.items()}
    run_section("BM25 — with feedback", bm25_fb, RELEVANCE)

    # ══ 6. Inference Model ════════════════════════════════════════════════════
    inf_scores = {qid: rank_inference(tokens, terms, docs, tfidf_computed)
                  for qid, tokens in pq.items()}
    run_section("Inference (Belief Network) Model", inf_scores, RELEVANCE)

    # ══ 7. Language Models ════════════════════════════════════════════════════
    for smoother_name in ['jelinek_mercer', 'dirichlet', 'abs_discounting']:
        lm_all = rank_all_smoothers(list(pq.values())[0], doc_term, terms, docs)
        lm_scores = {}
        for qid, tokens in pq.items():
            all_sm = rank_all_smoothers(tokens, doc_term, terms, docs)
            lm_scores[qid] = all_sm[smoother_name]
        run_section(f"Language Model — {smoother_name}", lm_scores, RELEVANCE)

    # ══ 8. LETOR ══════════════════════════════════════════════════════════════
    print("\n" + "═" * 58)
    print("  Learning to Rank (LETOR)")
    print("═" * 58)

    # Build feature matrix for first query as demo
    demo_qid    = "q1"
    demo_tokens = pq[demo_qid]
    X           = extract_features(demo_tokens, doc_term, inverted_index,
                                   terms, docs, tfidf_computed)
    y           = np.array([1.0 if d in RELEVANCE[demo_qid] else 0.0 for d in docs])

    print(f"\n  Feature matrix shape: {X.shape}  (docs × features)")
    print(f"  Features: BM25 | BIR | VSM | LM-Dirichlet | doc_len | TF_sum | IDF_sum")

    if len(docs) >= 2:
        letor_results = train_and_rank_all(X, y, X, docs)
        for paradigm, scores in letor_results.items():
            print(f"\n  [{paradigm}]")
            for rank, (doc_id, score) in enumerate(sorted_scores(scores).items(), 1):
                marker = " ✓" if doc_id in set(RELEVANCE[demo_qid]) else ""
                print(f"    {rank:>2}. {doc_id}  {score:+.6f}{marker}")
    else:
        print("  (Need ≥ 2 documents for LETOR demo)")

    print("\n  Done.")


if __name__ == "__main__":
    main()