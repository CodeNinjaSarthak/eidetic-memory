"""BM25 lexical retrieval component for MemoryFact ranking."""

import re

from rank_bm25 import BM25Okapi

from storage.models import MemoryFact


def tokenize(text: str) -> list[str]:
    """Simple, deterministic word-level tokenization."""
    return re.findall(r"\w+", text.lower())


class BM25Index:
    """BM25 index for ranking MemoryFact objects by lexical query match."""

    def __init__(self, facts: list[MemoryFact]) -> None:
        self._facts = list(facts)
        tokenized_corpus = [tokenize(f.content) for f in self._facts]
        if tokenized_corpus:
            self._bm25 = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def search(self, query: str, top_k: int) -> list[MemoryFact]:
        """Return top_k MemoryFact objects matching query ordered by BM25 score.

        Preserves relative order for facts with equal BM25 scores.
        """
        if not self._facts or not self._bm25 or top_k <= 0:
            return []

        tokenized_query = tokenize(query)
        if not tokenized_query:
            return self._facts[:top_k]

        scores = self._bm25.get_scores(tokenized_query)
        scored_facts = list(zip(self._facts, scores, range(len(self._facts))))
        scored_facts.sort(key=lambda item: (-item[1], item[2]))

        matching_facts = [fact for fact, score, _idx in scored_facts if score != 0]
        return matching_facts[:top_k]


