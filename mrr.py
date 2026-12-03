import argparse
import os



def mrr_at_k(ranked_ids, relevant_ids, k):
    # Compute Reciprocal Rank (RR) at cutoff k for a single query.
    for rank, question_id in enumerate(ranked_ids[:k], start=1):
        if question_id in relevant_ids:
            return 1.0 / rank
    return 0.0

def read_ranked_queries(path, cutoffs):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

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
                totals[k] += mrr_at_k(ranked_ids, relevant_ids, k)
            evaluated += 1

        print(f"\nFile: {path}")
        print(f"Evaluated queries: {evaluated} | Skipped queries: {skipped}")

        for k in cutoffs:
            if evaluated:
                print(f"MRR@{k}: {totals[k] / evaluated:.4f}")
            else:
                print(f"MRR@{k}: No evaluated queries")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ranking files with MRR")
    parser.add_argument("files", nargs="+", help="Ranking files to evaluate")
    parser.add_argument("--k", nargs="+", type=int, default=[5, 10, 20])
    args = parser.parse_args()
    if not args.files:
        parser.error("At least one ranking file must be specified")
    if any(k <= 0 for k in args.k):
        parser.error("Cutoff values must be positive integers")
    for file_path in args.files:
        read_ranked_queries(file_path, sorted(set(args.k)))