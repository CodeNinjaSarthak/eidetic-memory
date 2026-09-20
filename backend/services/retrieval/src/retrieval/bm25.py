"""BM25 lexical retrieval component for MemoryFact ranking."""

from dataclasses import dataclass
import re

from rank_bm25 import BM25Okapi

from storage.models import MemoryFact


@dataclass
class BM25SearchResult:
    """A memory fact paired with its BM25 score from a search query."""

    fact: MemoryFact
    score: float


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

    def search_scored(self, query: str, top_k: int) -> list[BM25SearchResult]:
        """Return top_k BM25SearchResult matching query ordered by BM25 score.

        Preserves relative order for facts with equal BM25 scores.
        """
        if not self._facts or not self._bm25 or top_k <= 0:
            return []

        tokenized_query = tokenize(query)
        if not tokenized_query:
            return [BM25SearchResult(fact=f, score=1.0) for f in self._facts[:top_k]]

        scores = self._bm25.get_scores(tokenized_query)
        scored_facts = list(zip(self._facts, scores, range(len(self._facts))))
        scored_facts.sort(key=lambda item: (-item[1], item[2]))

        matching_results = [
            BM25SearchResult(fact=fact, score=float(score))
            for fact, score, _idx in scored_facts
            if score != 0
        ]
        return matching_results[:top_k]

    def search(self, query: str, top_k: int) -> list[MemoryFact]:
        """Return top_k MemoryFact objects matching query ordered by BM25 score.

        Preserves relative order for facts with equal BM25 scores.
        """
        return [res.fact for res in self.search_scored(query=query, top_k=top_k)]



