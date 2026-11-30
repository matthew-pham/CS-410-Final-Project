import argparse
import math


def ndcg_at_k(ranked_ids, relevant_ids, k):
    dcg = 0.0

    for rank, question_id in enumerate(ranked_ids[:k], start=1):
        if question_id in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)

    # Ideal ranking: all relevant questions first
    ideal_count = min(len(relevant_ids), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_file(path, cutoffs):
    totals = {k: 0.0 for k in cutoffs}
    evaluated = 0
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

            for k in cutoffs:
                totals[k] += ndcg_at_k(ranked_ids, relevant_ids, k)

            evaluated += 1

    print(f"\nFile: {path}")
    print(f"Evaluated: {evaluated} | Skipped: {skipped}")

    for k in cutoffs:
        if evaluated:
            print(f"NDCG@{k}: {totals[k] / evaluated:.6f}")
        else:
            print(f"NDCG@{k}: N/A (no evaluable queries)")


def main():
    parser = argparse.ArgumentParser(description="Evaluate ranking files with NDCG")
    parser.add_argument("files", nargs="+", help="Ranking files to evaluate")
    parser.add_argument("--k", nargs="+", type=int, default=[5, 10, 20])
    args = parser.parse_args()

    if any(k <= 0 for k in args.k):
        parser.error("All k values must be positive")

    for path in args.files:
        evaluate_file(path, sorted(set(args.k)))


if __name__ == "__main__":
    main()