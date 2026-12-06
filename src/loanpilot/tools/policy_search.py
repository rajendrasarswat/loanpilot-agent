"""Hybrid retrieval over policy clauses: BM25 + TF-IDF (word & char n-gram) fused with RRF."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from loanpilot.paths import project_root
from loanpilot.schemas import PolicyClause

POLICY_PATH = project_root() / "data" / "policy" / "credit_policy.md"

_STOP = set("a an the of to for and or in on is are be by with as at from that this any must not no its it".split())
_SYN = {  # light domain query expansion
    "foir": "foir obligation income emi repayment",
    "ltv": "ltv loan-to-value property value",
    "dpd": "dpd days past due delinquency",
    "cibil": "bureau score",
    "ntc": "new to credit no bureau history",
    "se": "self-employed",
    "vintage": "vintage business operating years",
    "enquiries": "enquiries credit hunger",
    "pd": "probability default risk model",
}


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
    return [t for t in toks if t not in _STOP]


def parse_policy(md: str) -> list[PolicyClause]:
    clauses: list[PolicyClause] = []
    section = ""
    cur: dict | None = None
    for line in md.splitlines():
        if m := re.match(r"^## (HL-\d+) (.+)", line):
            section = m.group(2).strip()
            continue
        if m := re.match(r"^### (HL-\d+\.\d+) (.+)", line):
            if cur:
                clauses.append(PolicyClause(**cur))
            cur = {"clause_id": m.group(1), "title": f"{section} / {m.group(2).strip()}", "text": ""}
            continue
        if cur is not None and line.strip():
            cur["text"] = (cur["text"] + " " + line.strip()).strip()
    if cur:
        clauses.append(PolicyClause(**cur))
    return clauses


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, q: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs, strict=True)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            out[i] = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return out


class PolicyIndex:
    def __init__(self, clauses: list[PolicyClause]):
        self.clauses = clauses
        corpus = [f"{c.clause_id} {c.title} {c.text}" for c in clauses]
        self.bm25 = BM25([tokenize(t) for t in corpus])
        self.vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        self.mat = self.vec.fit_transform(corpus)
        self.by_id = {c.clause_id: c for c in clauses}

    @staticmethod
    def _expand(query: str) -> str:
        extra = [_SYN[t] for t in tokenize(query) if t in _SYN]
        return " ".join([query, *extra])

    def rank(self, query: str, method: str = "hybrid") -> list[tuple[int, float]]:
        q = self._expand(query)
        bm = self.bm25.scores(tokenize(q))
        qv = self.vec.transform([q])
        tf = (self.mat @ qv.T).toarray().ravel()
        if method == "bm25":
            s = bm
        elif method == "tfidf":
            s = tf
        else:  # reciprocal rank fusion
            k = 60
            rb = np.empty(len(bm))
            rb[np.argsort(-bm)] = np.arange(len(bm))
            rt = np.empty(len(tf))
            rt[np.argsort(-tf)] = np.arange(len(tf))
            s = 1 / (k + rb + 1) + 1 / (k + rt + 1)
        order = np.argsort(-s)
        return [(int(i), float(s[i])) for i in order]

    def search(self, query: str, k: int = 4, method: str = "hybrid") -> list[PolicyClause]:
        # exact clause-id lookup short-circuit, e.g. "HL-3.2"
        ids = re.findall(r"HL-\d+\.\d+", query.upper())
        hits = [self.by_id[i].model_copy() for i in ids if i in self.by_id]
        for i, s in self.rank(query, method):
            if len(hits) >= k:
                break
            c = self.clauses[i]
            if all(h.clause_id != c.clause_id for h in hits):
                hits.append(c.model_copy(update={"score": round(s, 4)}))
        return hits[:k]


@lru_cache(maxsize=1)
def get_index() -> PolicyIndex:
    return PolicyIndex(parse_policy(POLICY_PATH.read_text()))


def valid_clause_ids() -> set[str]:
    return set(get_index().by_id)
