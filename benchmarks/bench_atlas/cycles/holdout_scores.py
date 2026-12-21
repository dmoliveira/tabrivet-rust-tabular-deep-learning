"""Necessary score checks when a pass retains scalar metrics but not the confusion matrix."""
from bisect import bisect_left
from math import isclose, log, sqrt

from evidence import check, check_auc_pairs


def binary_f1(counts, hits, errors, score):
    # With the error count fixed, each class F1 depends only on that
    # class's hits. The mean increases as the smaller hit count approaches half.
    def possible(smaller):
        larger = hits - smaller
        return smaller / (2 * smaller + errors) + larger / (2 * larger + errors)

    low = max(0, hits - max(counts))
    high = min(hits // 2, min(counts))
    choices = range(low, high + 1)
    i = bisect_left(choices, score, key=possible)
    check(any(abs(possible(v) - score) <= 1e-12 for v in choices[max(0, i - 1):i + 1]),
          "binary macro-F1 inconsistent with accuracy or class counts")


def check_holdout(scores, test, original):
    rows = test["rows"]
    if "mae" in scores:
        # For fixed sum of absolute errors, one nonzero error maximizes RMSE.
        mae, rmse = scores["mae"], scores["rmse"]
        upper = sqrt(rows) * mae
        check(rmse <= upper or isclose(rmse, upper, rel_tol=1e-12),
              "regression scores inconsistent with row count")
        if "scored" in scores:
            check(type(scores["scored"]) is int and 0 < scores["scored"] == original["scored"] <= rows,
                  "Rossmann positive sales count")
        return

    counts = test["counts"]
    accuracy = scores["accuracy"]
    hits = round(accuracy * rows)
    errors = rows - hits
    check(hits / rows == accuracy, "non-integral correct count")
    if len(counts) == 2:
        negatives, positives = counts
        check_auc_pairs(scores["auc"], negatives, positives, "binary classifier")
        check(scores["ap"] >= 1 / (negatives + 1) - 1e-12, "AP below minimum precision")
        binary_f1(counts, hits, errors, scores["macro_f1"])
    if "log_loss" not in scores:
        return  # signed margins

    # verify.classification allows 1e-6 mass error and clips log inputs at 1e-15.
    # An error requires a rival at least as probable as the true class.
    half = (1 + 1e-6) / 2
    minimum = -errors * log(half) / rows
    maximum = -(hits * log((1 - 1e-6) / len(counts)) + errors * log(1e-15)) / rows
    check(minimum - 1e-12 <= scores["log_loss"] <= maximum + 1e-12,
          "log loss inconsistent with correct count")
    if "brier" in scores:
        check(errors * (1 - half)**2 / rows - 1e-12 <= scores["brier"]
              <= (errors + hits * half**2) / rows + 1e-12, "Brier score inconsistent with correct count")
