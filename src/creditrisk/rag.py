"""Retrieval-augmented answers over credit policy documents.

Retrieval is TF-IDF. By default the answer quotes the best passage; pass `generator`
(any function prompt -> text, e.g. an LLM call) to write an answer from the passages.
"""
from pathlib import Path
from typing import Callable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from .config import KNOWLEDGE_DIR

NOT_FOUND = "I could not find this in the policy documents."


def load_chunks(folder: Path) -> list[dict]:
    chunks = []
    for path in sorted(folder.glob("*.md")):
        for section in path.read_text().split("\n## ")[1:]:
            title, _, body = section.partition("\n")
            chunks.append({"source": f"{path.name} > {title.strip()}", "title": title.strip(),
                           "text": body.strip()})
    return chunks


class PolicyRAG:
    def __init__(self, folder: Path = KNOWLEDGE_DIR, generator: Callable[[str], str] | None = None,
                 min_score: float = 0.1):
        self.chunks = load_chunks(folder)
        if not self.chunks:
            raise ValueError(f"no policy sections found in {folder}")
        self.generator, self.min_score = generator, min_score
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(f"{c['title']} {c['text']}" for c in self.chunks)

    def retrieve(self, question: str, k: int = 3) -> list[dict]:
        sims = linear_kernel(self.vectorizer.transform([question]), self.matrix)[0]
        order = sims.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": round(float(sims[i]), 3)}
                for i in order if sims[i] >= self.min_score]

    def answer(self, question: str) -> dict:
        hits = self.retrieve(question)
        if not hits:
            return {"answer": NOT_FOUND, "sources": []}
        if self.generator:
            context = "\n\n".join(f"[{h['source']}] {h['text']}" for h in hits)
            text = self.generator(
                f"Answer only from this policy text and cite it.\n\n{context}\n\nQuestion: {question}")
        else:
            text, hits = hits[0]["text"], hits[:1]
        return {"answer": text, "sources": [h["source"] for h in hits]}
