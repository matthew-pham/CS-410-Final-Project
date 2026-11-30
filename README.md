# Benchmarking Retrieval Models on Forums: BM25 vs. Semantic vs. Hybrid Search

[Project Proposal](https://textdata.org/submissions/6aca700fa8567d79c2f70b63)
   
## Dataset
1. [AskUbuntu](https://github.com/taolei87/askubuntu)

## Setup
```
git clone https://github.com/taolei87/askubuntu.git data/askubuntu
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Semantic Search
`semantic_search.py` embeds each question (title + body) with a sentence-transformers model (`all-MiniLM-L6-v2` by default) and scores candidates by cosine similarity.

```
python semantic_search.py                    # reranks dev + test, writes results/semantic_{dev,test}.txt
python semantic_search.py --model sentence-transformers/all-mpnet-base-v2
python semantic_search.py --query "wifi not working after upgrade"   # search the full corpus
```

The output files use the same format as the BM25 files in the dataset (`dev.txt` / `test.txt`):
```
query_id \t similar_ids \t candidate_ids \t scores
```
The BM25 baseline from the dataset is included as `results/bm25_dev.txt` and `results/bm25_test.txt` (copied unchanged from the dataset's `dev.txt` / `test.txt`). Candidates are sorted by score, highest first, so any metric code written against the BM25 files works on these unchanged. For the hybrid approach, both files cover the same 20 candidates per query, so the scores can be combined per candidate. `data_loader.py` has helpers to load the corpus, read these files, and write rankings in this format.

Note: some queries have no similar questions among the candidates (11 in dev, 14 in test). These are kept in the output to match the BM25 files and are usually skipped during evaluation.

## Hybrid Search
`hybrid_search.py` combines the BM25 and semantic scores for the same 20 candidates per query.

```
python hybrid_search.py                  # weighted fusion, alpha tuned on dev
python hybrid_search.py --alpha 0.3      # fixed BM25 weight
python hybrid_search.py --method rrf     # reciprocal rank fusion (k=60)
```

- **Weighted:** `alpha * bm25 + (1 - alpha) * semantic`, with both scores min-max normalized per query. If `--alpha` isn't given, it tries 0.0 to 1.0 on dev and picks the best MAP.
- **RRF:** `1/(k + rank_bm25) + 1/(k + rank_semantic)`.

Output goes to `results/hybrid_{dev,test}.txt` and `results/hybrid_rrf_{dev,test}.txt` in the same format as the other results.

## NDCG Evaluation

`ndcg.py` calculates Normalized Discounted Cumulative Gain (NDCG)
at cutoffs of 5, 10, and 20. NDCG measures how highly relevant
questions are ranked with higher scores indicating better rankings.

### Usage

Evaluate the BM25 baseline:

```bash
python3 ndcg.py results/bm25_dev.txt results/bm25_test.txt
```

Evaluate all four methods:

```bash
python3 ndcg.py \
  results/bm25_dev.txt results/bm25_test.txt \
  results/semantic_dev.txt results/semantic_test.txt \
  results/hybrid_dev.txt results/hybrid_test.txt \
  results/hybrid_rrf_dev.txt results/hybrid_rrf_test.txt
```

Evaluate at a specific cutoff:

```bash
python3 ndcg.py results/bm25_dev.txt results/bm25_test.txt --k 10
```

The script uses only Python's standard library and accepts the
four-column ranking format used by the project's result files:

```text
query_id \t similar_ids \t candidate_ids \t scores
```

### Implementation

Relevance is binary: candidates listed in `similar_ids` have
a relevance value of 1, and other candidates have 0.

For each query, the script:

1. Sorts candidates by descending score while preserving file order for ties.
2. Computes DCG@K by summing `relevance / log2(rank + 1)` over the
   top K candidates. Ranks start at 1.
3. Computes ideal DCG@K by placing all relevant candidates first
   up to the cutoff K.
4. Divides DCG@K by ideal DCG@K to obtain NDCG@K.

Scores are averaged equally across evaluated queries. Queries with
no relevant candidates are skipped because their ideal DCG is zero.
This excludes 11 development queries and 14 test queries, leaving
189 development queries and 186 test queries.

The script checks for malformed rows, mismatched candidate and score
counts, duplicate candidates, and relevant IDs missing from the
candidate set.

### Validation

The scoring function was checked with two simple rankings:

- One relevant question at rank 1 produces NDCG@2 = 1.0.
- One relevant question at rank 2 produces NDCG@2 ≈ 0.63093.

Run these checks with:

```bash
python3 -c 'from ndcg import ndcg_at_k; print(ndcg_at_k(["a", "b"], {"a"}, 2)); print(ndcg_at_k(["b", "a"], {"a"}, 2))'
```

### Results

All methods were evaluated on the same candidate sets.

| Method | Dev NDCG@5 | Dev NDCG@10 | Dev NDCG@20 | Test NDCG@5 | Test NDCG@10 | Test NDCG@20 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.506723 | 0.554330 | 0.700360 | 0.540961 | 0.613038 | 0.726119 |
| Semantic | 0.694110 | 0.747442 | 0.817650 | 0.723972 | 0.788904 | 0.840825 |
| Weighted hybrid | 0.694110 | 0.747442 | 0.817650 | 0.723972 | 0.788904 | 0.840825 |
| RRF hybrid | 0.617656 | 0.674748 | 0.768015 | 0.677035 | 0.746970 | 0.812331 |

### Analysis

Semantic search and weighted hybrid achieved the highest NDCG at
every evaluated cutoff on both splits. RRF hybrid improved over
BM25 but scored below semantic search.

Weighted fusion was tuned using development MAP, testing BM25
weights from 0.0 to 1.0 in increments of 0.1. The best weight was
alpha = 0.0, with development MAP = 0.6949. Increasing the BM25
weight reduced MAP across the tested values.

At alpha = 0.0, weighted fusion uses only normalized semantic scores.
This explains why its NDCG scores match semantic search. The saved
weighted hybrid results were regenerated with this setting and
reevaluated to confirm the scores:

```bash
python3 hybrid_search.py --alpha 0.0
python3 ndcg.py results/hybrid_dev.txt results/hybrid_test.txt
```

These results do not support the hypothesis that the evaluated hybrid
methods outperform semantic search on this benchmark.

### Evaluation Scope

This experiment evaluates reranking of the 20 provided candidates
per query, rather than retrieval across the entire corpus. Relevance
labels identify similar questions, not accepted answers. The findings
therefore apply to this candidate reranking task and do not establish
which method performs best for full-corpus forum search.