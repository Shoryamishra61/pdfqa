#!/usr/bin/env python3
"""pdfqa: ask questions about a PDF using retrieval.

Pipeline: extract text per page -> split into overlapping chunks -> rank chunks
with BM25 -> pick the best sentences from the top chunks -> print them with
page numbers. No model or API key needed; everything runs locally.

Usage:
    python pdfqa.py paper.pdf "How many attention heads does the base model use?"
    python pdfqa.py paper.pdf            # interactive mode
"""
import math
import re
import sys
from collections import Counter

from pypdf import PdfReader

STOPWORDS = set(
    "a an the of and or to in on for with by is are was were be been being as at "
    "from that this these those it its which who what when where why how do does "
    "did can could should would will than then into about over under not no yes "
    "i we you they he she them our their your has have had".split()
)
CHUNK_WORDS = 120
CHUNK_STRIDE = 60
K1, B = 1.5, 0.75


def tokenize(text):
    words = re.findall(r"[a-z0-9]+(?:[.\-][0-9]+)?", text.lower())
    return [stem(w) for w in words if w not in STOPWORDS]


def stem(w):
    # tiny suffix stripper, enough to match "heads"/"head" and "trained"/"train"
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def load_pages(path):
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"-\n(?=[a-z])", "", text)  # undo hyphenation at line breaks
        text = re.sub(r"\s*\n\s*", " ", text)
        pages.append((i, text.strip()))
    return pages


def make_chunks(pages):
    chunks = []
    for page_no, text in pages:
        words = text.split()
        if not words:
            continue
        for start in range(0, max(len(words) - CHUNK_WORDS + CHUNK_STRIDE, 1), CHUNK_STRIDE):
            piece = words[start : start + CHUNK_WORDS]
            if piece:
                chunks.append({"page": page_no, "text": " ".join(piece)})
    return chunks


class BM25:
    def __init__(self, docs):
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def score(self, query_tokens, i):
        s = 0.0
        for t in query_tokens:
            f = self.tf[i].get(t, 0)
            if not f:
                continue
            denom = f + K1 * (1 - B + B * self.len[i] / self.avg)
            s += self.idf[t] * f * (K1 + 1) / denom
        return s


class PdfQA:
    def __init__(self, path):
        self.chunks = make_chunks(load_pages(path))
        if not self.chunks:
            raise SystemExit("No extractable text. Scanned PDFs are not supported (no OCR).")
        self.index = BM25([tokenize(c["text"]) for c in self.chunks])

    def ask(self, question, top_chunks=4, top_sentences=3):
        q = tokenize(question)
        if not q:
            return []
        ranked = sorted(
            ((self.index.score(q, i), i) for i in range(len(self.chunks))), reverse=True
        )[:top_chunks]
        qset = set(q)
        cands = []
        for score, i in ranked:
            if score <= 0:
                continue
            chunk = self.chunks[i]
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", chunk["text"]):
                toks = tokenize(sent)
                if len(toks) < 4:
                    continue
                overlap = len(qset & set(toks))
                if overlap:
                    # reward coverage of question terms, lightly favour the better chunk
                    cands.append((overlap / len(qset) + 0.02 * score, sent.strip(), chunk["page"]))
        cands.sort(reverse=True)
        out, seen = [], set()
        for _, sent, page in cands:
            key = sent[:60]
            if key in seen:
                continue
            seen.add(key)
            out.append((sent, page))
            if len(out) == top_sentences:
                break
        return out


def show(answers):
    if not answers:
        print("No relevant passage found.")
        return
    for sent, page in answers:
        if len(sent) > 350:
            sent = sent[:350].rsplit(" ", 1)[0] + " ..."
        print(f"- (p.{page}) {sent}")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    qa = PdfQA(sys.argv[1])
    if len(sys.argv) > 2:
        show(qa.ask(" ".join(sys.argv[2:])))
        return
    while True:
        try:
            q = input("question> ").strip()
        except EOFError:
            break
        if q:
            show(qa.ask(q))


if __name__ == "__main__":
    main()
