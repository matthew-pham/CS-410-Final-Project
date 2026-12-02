import argparse

# Every query in the project's result files has exactly 20 candidates.
MAX_K = 20


def precision_at_k(ranked_ids, relevant_ids, k):
    hits = sum(1 for question_id in ranked_ids[:k] if question_id in relevant_ids)
    return hits / k


def read_ranked_queries(path):
    """Parse and validate a ranking file.

    Returns (queries, skipped), where queries is a list of
    (query_id, ranked_ids, relevant_ids) for every query with at least
    one relevant candidate, and skipped counts queries with none.
    Parsing, validation and tie handling match ndcg.py.
    """
    queries = []
    skipped = 0

    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            # Preserve empty fields
            fields = line.rstrip("\r\n").split("\t")
            if len(fields) != 4:
                raise ValueError(
                    f"{path}, line {line_number}: expected 4 tab-separated fields"
                )

            query_id, similar_ids, candidate_ids, score_text = fields
            relevant_ids = set(similar_ids.split())
            candidates = candidate_ids.split()
            scores = [float(score) for score in score_text.split()]

            if len(candidates) != len(scores):
                raise ValueError(
                    f"Query {query_id}: candidate and score counts differ"
                )
            if len(candidates) != len(set(candidates)):
                raise ValueError(f"Query {query_id}: duplicate candidates")
            if not relevant_ids.issubset(set(candidates)):
                raise ValueError(
                    f"Query {query_id}: relevant IDs missing from candidates"
                )

            if not relevant_ids:
                skipped += 1
                continue

            # Sort by descending score; keep file order for ties.
            ranked = sorted(
                zip(candidates, scores),
                key=lambda item: item[1],
                reverse=True,
            )
            ranked_ids = [question_id for question_id, _ in ranked]
            queries.append((query_id, ranked_ids, relevant_ids))

    return queries, skipped


def evaluate_file(path, cutoffs):
    queries, skipped = read_ranked_queries(path)
    evaluated = len(queries)
    totals = {k: 0.0 for k in cutoffs}

    for query_id, ranked_ids, relevant_ids in queries:
        if len(ranked_ids) < max(cutoffs):
            raise ValueError(
                f"Query {query_id}: only {len(ranked_ids)} candidates, "
                f"cannot compute P@{max(cutoffs)}"
            )
        for k in cutoffs:
            totals[k] += precision_at_k(ranked_ids, relevant_ids, k)

    print(f"\nFile: {path}")
    print(f"Evaluated: {evaluated} | Skipped: {skipped}")

    for k in cutoffs:
        if evaluated:
            print(f"P@{k}: {totals[k] / evaluated:.6f}")
        else:
            print(f"P@{k}: N/A (no evaluable queries)")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ranking files with Precision@k"
    )
    parser.add_argument("files", nargs="+", help="Ranking files to evaluate")
    parser.add_argument("--k", nargs="+", type=int, default=[1, 5, 10])
    args = parser.parse_args()

    if any(k <= 0 or k > MAX_K for k in args.k):
        parser.error(f"All k values must be between 1 and {MAX_K}")

    for path in args.files:
        evaluate_file(path, sorted(set(args.k)))


if __name__ == "__main__":
    main()
