"""Check the M5 hierarchy, RelBench churn holdout and Criteo parser in any pass."""
from datetime import date
from math import isclose, isfinite
from statistics import mean

from evidence import check, check_auc_pairs

LEVELS = {"total": 1, "state": 3, "store": 10, "cat": 3, "dept": 7, "state cat": 9,
          "state dept": 21, "store cat": 30, "store dept": 70, "item": 3049,
          "item state": 9147, "item store": 30490}


def counts(row, **expected):
    return all(type(row[k]) is int and row[k] == n for k, n in expected.items())


def check_m5(record):
    levels = record["levels"]
    check(counts(record, history_days=1913, horizon=28, bottom_series=LEVELS["item store"],
                 all_series=sum(LEVELS.values())) and levels.keys() == LEVELS.keys(),
          "M5 history, horizon or hierarchy")
    for key, n in LEVELS.items():
        row = levels[key]
        value = row["weighted_rmsse"]
        check(counts(row, series=n) and type(value) in (int, float) and isfinite(value) and value >= 0,
              f"M5 {key} series or weighted RMSSE")
    # Weight by sales within each level, then give all twelve levels equal weight.
    score = record["wrmsse"]
    check(type(score) in (int, float) and score >= 0
          and isclose(score, mean(row["weighted_rmsse"] for row in levels.values()), rel_tol=1e-12),
          "M5 WRMSSE")


def check_churn(record, original, task):
    splits = record["splits"]
    check(record["task"] == "user-churn" and record["scored"] == "test"
          and counts(record, review_rows=20_862_040, indexed_rows=12_637_638)
          and splits.keys() == {"train", "val", "test"} and splits == original["splits"],
          "RelBench review index or scored split")
    previous = None
    for name, key, cuts in (("train", "fit", 31), ("val", "valid", 1), ("test", "test", 1)):
        row = splits[name]
        first, last = date.fromisoformat(row["first"]), date.fromisoformat(row["last"])
        check(counts(row, rows=task["partitions"][key]["rows"], cuts=cuts)
              and (last - first).days == 91 * (cuts - 1)
              and (previous is None or (first - previous).days >= 91), "RelBench outcome windows")
        previous = last
        # Only train and test are featurized by the logistic control.
        if name != "val":
            check(type(row["no_history"]) is int and 0 <= row["no_history"] <= row["rows"],
                  "RelBench missing history")
        else:
            check("no_history" not in row, "unexpected RelBench validation features")
    test = task["partitions"]["test"]
    negatives, positives = test["counts"]
    check_auc_pairs(record["roc_auc"], negatives, positives, "RelBench")
    check(negatives + positives == test["rows"], "RelBench test labels")


def check_temporal(records, original, reference):
    if "m5" in records:
        check_m5(records["m5"])
    if "churn" in records:
        check_churn(records["churn"], original["churn"], reference["main"]["rel"])
    if "click" in records:
        row = records["click"]
        check(counts(row, shards=1, rows=1_529_035, numeric=13, categorical=26, positives=49_044,
                     numeric_nulls=3_346_350, categorical_nulls=2_454_958, categorical_empty=0)
              and row["log_loss"] is None and row["fit_s"] is None, "Criteo single-shard parser")
