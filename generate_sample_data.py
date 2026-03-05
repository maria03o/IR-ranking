"""
generate_sample_data.py
=======================
Generates realistic sample index files so run.py works out of the box.
Run once before run.py:  python generate_sample_data.py
"""

import os

os.makedirs("data", exist_ok=True)

# ── 10 fake academic documents ────────────────────────────────────────────────
# Each entry: (doc_id, [(term, freq, tfidf), ...])
DOC_TERMS = {
    "D1": [
        ("inform", 8, 0.412), ("retriev", 7, 0.389), ("query", 5, 0.301),
        ("rank", 4, 0.278), ("document", 6, 0.334), ("model", 3, 0.201),
        ("term", 5, 0.290), ("weight", 3, 0.198), ("index", 4, 0.267),
        ("vector", 2, 0.154), ("base", 2, 0.134), ("system", 3, 0.187),
    ],
    "D2": [
        ("llm", 9, 0.501), ("languag", 8, 0.478), ("model", 7, 0.421),
        ("retriev", 5, 0.312), ("rank", 6, 0.367), ("neural", 6, 0.389),
        ("learn", 5, 0.298), ("large", 4, 0.267), ("transform", 4, 0.271),
        ("inform", 3, 0.198), ("embed", 4, 0.289), ("context", 3, 0.201),
    ],
    "D3": [
        ("recommend", 10, 0.534), ("system", 8, 0.445), ("item", 7, 0.412),
        ("user", 9, 0.489), ("filter", 6, 0.356), ("collabor", 5, 0.312),
        ("llm", 4, 0.278), ("metadata", 5, 0.334), ("optim", 4, 0.267),
        ("prefer", 3, 0.198), ("matrix", 3, 0.201), ("factor", 3, 0.187),
    ],
    "D4": [
        ("query", 8, 0.445), ("reformul", 7, 0.412), ("expans", 6, 0.378),
        ("retriev", 6, 0.367), ("inform", 5, 0.312), ("feedback", 5, 0.323),
        ("relev", 6, 0.389), ("pseudo", 4, 0.267), ("term", 4, 0.256),
        ("rocchio", 3, 0.234), ("rank", 3, 0.198), ("model", 4, 0.267),
    ],
    "D5": [
        ("neural", 9, 0.489), ("network", 8, 0.456), ("deep", 7, 0.423),
        ("learn", 8, 0.445), ("represent", 5, 0.312), ("embed", 6, 0.367),
        ("bert", 5, 0.345), ("pretrain", 4, 0.289), ("fine", 3, 0.201),
        ("tune", 3, 0.198), ("classif", 4, 0.256), ("text", 5, 0.312),
    ],
    "D6": [
        ("recommend", 7, 0.412), ("llm", 6, 0.378), ("item", 5, 0.312),
        ("metadata", 6, 0.367), ("leverag", 5, 0.323), ("optim", 5, 0.312),
        ("collabor", 4, 0.267), ("neural", 4, 0.256), ("user", 5, 0.301),
        ("prefer", 4, 0.267), ("content", 3, 0.198), ("hybrid", 3, 0.201),
    ],
    "D7": [
        ("evalu", 9, 0.489), ("metric", 8, 0.456), ("precis", 7, 0.423),
        ("recal", 7, 0.412), ("ndcg", 6, 0.389), ("map", 5, 0.312),
        ("rank", 5, 0.301), ("retriev", 4, 0.267), ("benchmark", 4, 0.278),
        ("mrr", 4, 0.267), ("trec", 3, 0.212), ("test", 3, 0.189),
    ],
    "D8": [
        ("probabilist", 8, 0.445), ("model", 7, 0.412), ("bm25", 7, 0.423),
        ("retriev", 6, 0.367), ("term", 6, 0.356), ("frequenc", 5, 0.312),
        ("idf", 5, 0.323), ("weight", 5, 0.301), ("okapi", 4, 0.278),
        ("rank", 4, 0.267), ("score", 4, 0.256), ("smooth", 3, 0.198),
    ],
    "D9": [
        ("latent", 7, 0.412), ("semant", 7, 0.401), ("index", 6, 0.367),
        ("svd", 6, 0.378), ("decomposit", 5, 0.312), ("concept", 5, 0.301),
        ("similar", 5, 0.289), ("matrix", 4, 0.256), ("reduc", 4, 0.267),
        ("dimens", 4, 0.256), ("retriev", 3, 0.198), ("approxim", 3, 0.189),
    ],
    "D10": [
        ("learn", 8, 0.445), ("rank", 8, 0.434), ("letor", 6, 0.378),
        ("featur", 7, 0.412), ("train", 6, 0.367), ("model", 5, 0.312),
        ("pairwis", 5, 0.323), ("listwis", 4, 0.289), ("pointwis", 4, 0.278),
        ("retriev", 4, 0.256), ("gradient", 3, 0.201), ("loss", 3, 0.198),
    ],
}

# ── Write inverted index: term doc_id freq tfidf ──────────────────────────────
inverted = {}
for doc_id, terms in DOC_TERMS.items():
    for term, freq, tfidf in terms:
        inverted.setdefault(term, []).append((doc_id, freq, tfidf))

ii_path = "data/updated_inverted_index_porter.txt"
with open(ii_path, "w") as f:
    for term in sorted(inverted):
        for doc_id, freq, tfidf in inverted[term]:
            f.write(f"{term} {doc_id} {freq} {tfidf}\n")

# ── Write doc-term file: doc_id term freq tfidf ───────────────────────────────
dt_path = "data/updated_doc_term_porter.txt"
with open(dt_path, "w") as f:
    for doc_id in sorted(DOC_TERMS):
        for term, freq, tfidf in DOC_TERMS[doc_id]:
            f.write(f"{doc_id} {term} {freq} {tfidf}\n")

print(f"[✓] {ii_path}  ({sum(len(v) for v in inverted.values())} postings)")
print(f"[✓] {dt_path}  ({sum(len(v) for v in DOC_TERMS.values())} entries)")
print(f"    {len(inverted)} unique terms across {len(DOC_TERMS)} documents")
print("\nYou can now run:  python run.py")