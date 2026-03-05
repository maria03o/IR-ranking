import numpy as np
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords
from nltk import RegexpTokenizer
from nltk.stem import PorterStemmer


def preprocess(text):
    tokenizer = RegexpTokenizer(
        r'(?:[A-Za-z]\.)+|[A-Za-z]+[\-@]\d+(?:\.\d+)?|\d+(?:[\.\,\-]\d+)*%?|[A-Za-z]+'
    )
    tokens     = tokenizer.tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens     = [t for t in tokens if t.lower() not in stop_words]
    stemmer    = PorterStemmer()
    return [stemmer.stem(t) for t in tokens]


def load_inverted_index(filepath):
    """term doc_id freq tfidf  →  {term: {doc_id: {freq, tfidf}}}"""
    index = {}
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 4:
                continue
            term, doc_id, freq, tfidf = parts[0], parts[1], int(parts[2]), float(parts[3])
            index.setdefault(term, {})[doc_id] = {'freq': freq, 'tfidf': tfidf}
    return index


def load_doc_term(filepath):
    """doc_id term freq tfidf  →  {doc_id: {term: {freq, tfidf}}}"""
    doc_term = {}
    with open(filepath) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 4:
                continue
            doc_id, term, freq, tfidf = parts[0], parts[1], int(parts[2]), float(parts[3])
            doc_term.setdefault(doc_id, {})[term] = {'freq': freq, 'tfidf': tfidf}
    return doc_term


def build_binary_matrix(terms, docs, doc_term):
    M = np.zeros((len(terms), len(docs)), dtype=np.int8)
    for j, doc_id in enumerate(docs):
        for i, term in enumerate(terms):
            if term in doc_term.get(doc_id, {}):
                M[i, j] = 1
    return M


def build_tfidf_matrix(inverted_index):
    terms = sorted(inverted_index.keys())
    docs  = sorted({d for postings in inverted_index.values() for d in postings})
    t2i   = {t: i for i, t in enumerate(terms)}
    d2i   = {d: j for j, d in enumerate(docs)}
    W     = np.zeros((len(terms), len(docs)))
    for term, postings in inverted_index.items():
        i = t2i[term]
        for doc_id, stats in postings.items():
            W[i, d2i[doc_id]] = stats['tfidf']
    return W, terms, docs


def build_freq_matrix(terms, docs, doc_term):
    M = np.zeros((len(terms), len(docs)), dtype=np.int32)
    for j, doc_id in enumerate(docs):
        for i, term in enumerate(terms):
            if term in doc_term.get(doc_id, {}):
                M[i, j] = doc_term[doc_id][term]['freq']
    return M