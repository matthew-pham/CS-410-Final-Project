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

## Precision@k Evaluation

`precision.py` calculates Precision@k at cutoffs of 1, 5, and 10.
Precision@k is the fraction of the top k ranked candidates that are
relevant. P@1 and P@5 are the standard metrics for AskUbuntu, so these
numbers can be compared with published results.

### Usage

Evaluate the BM25 baseline:

```bash
python3 precision.py results/bm25_dev.txt results/bm25_test.txt
```

Evaluate all four methods:

```bash
python3 precision.py \
  results/bm25_dev.txt results/bm25_test.txt \
  results/semantic_dev.txt results/semantic_test.txt \
  results/hybrid_dev.txt results/hybrid_test.txt \
  results/hybrid_rrf_dev.txt results/hybrid_rrf_test.txt
```

Evaluate at specific cutoffs (k must be between 1 and 20):

```bash
python3 precision.py results/bm25_dev.txt results/bm25_test.txt --k 1 5
```

### Implementation

`precision.py` is standalone and uses only Python's standard library.
Its file parsing, validation, and tie handling match `ndcg.py`, so
both metrics are averaged over the same queries (11 dev and 14 test
queries with no relevant candidates are skipped). For each query, it counts the
relevant candidates in the top k and divides by k. Scores are averaged
equally across evaluated queries.

Every query has exactly 20 candidates, so k values above 20 are
rejected rather than silently dividing by fewer than k.

### Validation

The scoring function was checked with three simple rankings:

- One relevant question at rank 1 produces P@1 = 1.0.
- One relevant question at rank 2 produces P@1 = 0.0.
- One relevant question at rank 1 produces P@2 = 0.5.

```bash
python3 -c 'from precision import precision_at_k as p; print(p(["a","b"],{"a"},1), p(["b","a"],{"a"},1), p(["a","b"],{"a"},2))'
```

All relevant questions are among the 20 candidates, so P@20 must be
the same for every method on a given split. Running with `--k 20`
confirms this: P@20 is 0.311376 on dev and 0.289785 on test for all
four methods.

### Results

| Method | Dev P@1 | Dev P@5 | Dev P@10 | Test P@1 | Test P@5 | Test P@10 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.518519 | 0.421164 | 0.359259 | 0.537634 | 0.424731 | 0.360753 |
| Semantic | 0.693122 | 0.552381 | 0.443386 | 0.731183 | 0.537634 | 0.431183 |
| Weighted hybrid | 0.693122 | 0.552381 | 0.443386 | 0.731183 | 0.537634 | 0.431183 |
| RRF hybrid | 0.603175 | 0.507937 | 0.421164 | 0.693548 | 0.505376 | 0.413441 |

### Analysis

Precision@k gives the same ordering as NDCG: semantic search (and
weighted hybrid, which equals it at alpha = 0.0) is best at every
cutoff on both splits, RRF hybrid is second, and BM25 is last. The
gap is largest at P@1, where semantic search ranks a relevant
question first for about 69% of dev queries and 73% of test queries,
compared with about 52% and 54% for BM25.

Unlike NDCG, Precision@k is not normalized by the number of relevant
questions. A query with only two relevant questions can score at most
0.2 at P@10. This is why precision falls as k grows for every method,
and why P@1 and P@5 are more useful than larger cutoffs for comparing
methods.


## MRR Evaluation

`mrr.py` calculates Mean Reciprocal Rank (MRR@K) at cutoffs of 5, 10,
and 15. MRR measures how highly relevant questions are ranked, with
higher scores indicating that relevant candidates appear closer to the
top.

### Usage

Evaluate the BM25 Search method baseline:

```bash
python3 mrr.py results/bm25_dev.txt results/bm25_test.txt
```

Evaluate all the four search methods:
```bash
python3 mrr.py \
  results/bm25_dev.txt results/bm25_test.txt \
  results/semantic_dev.txt results/semantic_test.txt \
  results/hybrid_dev.txt results/hybrid_test.txt \
  results/hybrid_rrf_dev.txt results/hybrid_rrf_test.txt
```

Evaluate at specific cutoffs:
```bash
python3 mrr.py results/bm25_dev.txt results/bm25_test.txt --k 5 10 15

python3 mrr.py \
  results/bm25_dev.txt results/bm25_test.txt \
  results/semantic_dev.txt results/semantic_test.txt \
  results/hybrid_dev.txt results/hybrid_test.txt \
  results/hybrid_rrf_dev.txt results/hybrid_rrf_test.txt --k 5 10 15
```


### Implementation

`mrr.py` measures the average reciprocal rank of the earliest relevant candidate
at each cutoff. A query with no relevant candidate in the evaluated
range contributes 0, so it is skipped.
Data parsing and validation match `precision.py` and `ndcg.py`.

Relevance is binary: candidates listed in `similar_ids` have
a relevance value of 1, and other candidates have 0.

For each query, the script:

1. Sorts candidates by descending score while preserving file order for ties.
2. Examines the top K candidates and sums the reciprocal rank `1/rank` of each each relevant candidate found, where ranks start at 1. If no relevant candidate is found it is skipped within the cutoff.
3. We then average the reciprocal rank based on the `number of relevant candidates` to obtain the MRR@K score.

Scores are averaged equally across evaluated queries. Queries with
no relevant candidates are skipped because no reciprocal-rank score
can be computed.

Every query has exactly 20 candidates, so k values above 20 are
rejected rather than silently dividing by fewer than k.

The script checks for malformed rows, mismatched candidate and score counts, duplicate candidates, and relevant IDs missing from the candidate set.

### Validation

<b>Formulas</b>
<u>Reciprocal_Rank</u>
$$
\mathrm{RR} = \frac{1}{r}
$$
<u>Mean Reciprocal Rank</u>
$$
\mathrm{MRR@K} = \frac{1}{N}\sum_{i=1}^{N} RR_i@K
$$
The scoring function was checked with three simple rankings:

- One relevant question at rank 1 gives Reciprocal Rank of = 1
- One relevant question at rank 2 gives Reciprocal Rank of = 0.5
- One relevant question at rank 3 gives Reciprocal Rank of = 0.33
- Three relevant question with their respective rankings 1, 2, 3  produces MRR@3 = 0.61 

Run these checks with:

```bash
python3 -c 'from mrr import mrr_at_k; mrr=mrr_at_k(["a", "b", "c"], {"a","b","c"}, 3); print(f"{mrr:.2f}");'
```


### Results
All methods were evaluated on the same candidate sets.

| Method | Dev MRR@5 | Dev MRR@10 | Dev MRR@15 | Test MRR@5 | Test MRR@10 | Test MRR@15 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.6413 | 0.6554 | 0.6581 | 0.6608 | 0.6785 | 0.6797 |
| Semantic | 0.7896 | 0.7971 | 0.7980 | 0.8299 | 0.8346 | 0.8346 |
| Weighted hybrid | 0.7896 | 0.7971 | 0.7980 | 0.8299 | 0.8346 | 0.8346 |
| RRF hybrid | 0.7303 | 0.7365 | 0.7378 | 0.8099 | 0.8127 | 0.8131 |


### Analysis

Semantic search achieved the highest MRR on both splits and matched the
weighted hybrid exactly at every cutoff. This indicates that weighting
BM25 and semantic scores did not change the ordering of the highest-ranked
relevant candidate for these result files.

RRF hybrid ranked second among the enhanced methods, outperforming BM25
but trailing semantic and weighted hybrid search. RRF improved BM25 by
0.0890 at MRR@5 on development and 0.1491 at MRR@5 on test.

MRR increased as the cutoff expanded from 5 to 10 and remained nearly
unchanged from 10 to 15. Therefore, most additional relevant candidates
found beyond rank 5 are already retrieved by rank 10. Test-set scores
were consistently higher than development-set scores for all methods.


## Conclusion
Semantic search consistently outperformed BM25 across NDCG, Precision, and MRR, especially in ranking a relevant question first. Weighted hybrid matched semantic search because development-set tuning selected alpha = 0, while RRF improved on BM25 but did not surpass semantic search. 
These findings apply to reranking the 20 provided candidates per query, not full-corpus retrieval.