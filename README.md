# pdfqa

A small Python tool that answers questions over a PDF using retrieval. It runs locally with no model and no API key.

## How to run

```bash
pip install -r requirements.txt
curl -L -o attention.pdf https://arxiv.org/pdf/1706.03762   # any text PDF works

python pdfqa.py attention.pdf "What optimizer was used for training?"
python pdfqa.py attention.pdf          # interactive mode, one question per line
```

Output is the best matching sentences, each with its page number.

Example (run on "Attention Is All You Need"):

```
$ python pdfqa.py attention.pdf "What optimizer was used for training?"
- (p.7) 5.3 Optimizer We used the Adam optimizer [20] with β1 = 0.9, β2 = 0.98 and ϵ = 10−9.
```

```
$ python pdfqa.py attention.pdf "What BLEU score did the big model get on English-to-German?"
- (p.8) ... the big transformer model (Transformer (big) in Table 2) outperforms the best previously reported models (including ensembles) by more than 2.0 BLEU, establishing a new state-of-the-art BLEU score of 28.4.
```

## Design choices

- **Extraction:** `pypdf`, page by page, so every answer can cite a page. Line-break hyphenation is undone.
- **Chunking:** 120-word windows with a 60-word stride. Overlap keeps a fact from being cut in half at a chunk edge.
- **Retrieval:** BM25 written from scratch (about 25 lines) over lowercased tokens, with a stopword list and a tiny suffix stripper. For a single document, BM25 is fast, needs no training, and is easy to debug. I chose it over embeddings to keep the tool dependency-light and deterministic.
- **Answering:** extractive. The top 4 chunks are split into sentences, and sentences are ranked by how many question terms they cover (plus a small bonus from the chunk's BM25 score). The tool returns the 3 best, so every claim is a quote from the document and nothing is invented.
- **Why no LLM:** the task allows any approach. An extractive answer cannot hallucinate, and the tool works offline. The cost is that it cannot paraphrase, combine facts or do arithmetic.

## A case where it fails

Question: `How many attention heads does the base model use?`

The paper says "we employ h = 8 parallel attention layers, or heads" on page 5. The tool does not return it. It returns a sentence about single-head attention being worse (p.9), a table of complexity figures (p.6) and a figure caption (p.15).

Cause: the question says "attention heads" and "how many", but the answer sentence says "h = 8 parallel attention layers, or heads". Lexical matching scores the passages that repeat the words "attention" and "heads" more than the one that holds the number. Rephrasing the question as `How many parallel attention layers or heads are employed?` finds it on the first try, which confirms it is a vocabulary mismatch and not an extraction bug.

Other known limits: scanned PDFs (no OCR), table cells and figure captions that pass for sentences, and questions that need several facts combined. Next step would be a dense-embedding reranker over the BM25 top 20.
