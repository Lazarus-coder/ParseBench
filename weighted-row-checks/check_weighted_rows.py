"""Check weighted JSON extraction on small lists against exhaustive one-to-one assignments.

Run from a ParseBench checkout with its runtime dependencies installed.
    PYTHONPATH=src python /path/to/check_weighted_rows.py

The rows contain one to three single-character strings. In this restricted domain,
Levenshtein credit is exactly 1 for equal leaves and 0 otherwise. This oracle
does not model partial string or numeric similarity. No PDFs, APIs or models.
"""

from hashlib import sha256
from itertools import permutations, product

from parse_bench.evaluation.metrics.extract.json_subset_match import json_subset_match_score


def optimum(expected, actual):
    """Enumerate every matching, padding missing predictions with empty dicts."""
    padded = actual + [{}] * max(0, len(expected) - len(actual))
    weights = sum(len(row) for row in expected)
    correct = max(
        sum(pred.get(k) == v for ref, pred in zip(expected, order, strict=True) for k, v in ref.items())
        for order in permutations(padded, len(expected))
    )
    return correct / weights


def check(n, m, width):
    alphabet = [
        dict(zip("abc"[:size], values, strict=True))
        for size in range(1, width + 1)
        for values in product("xy", repeat=size)
    ]
    disagreements = 0
    controls = sha256()
    count = 0
    for rows in product(alphabet, repeat=n + m):
        expected, actual = list(rows[:n]), list(rows[n:])
        got = json_subset_match_score(expected, actual)
        disagreements += abs(got - optimum(expected, actual)) > 1e-12
        # Across revisions compare all unweighted results plus the weighted
        # results for balanced and overpredicted lists.
        unweighted = json_subset_match_score(expected, actual, weighted=False)
        controls.update(f"{unweighted.hex()}\n".encode())
        if n <= m:
            controls.update(f"{got.hex()}\n".encode())
        count += 1
    print(
        f"{n} expected, {m} predicted, width <= {width}, "
        f"{disagreements}/{count} differ, controls {controls.hexdigest()}"
    )


if __name__ == "__main__":
    for dimensions in ((2, 1, 3), (3, 2, 2), (2, 2, 3), (1, 2, 3), (2, 3, 2)):
        check(*dimensions)
