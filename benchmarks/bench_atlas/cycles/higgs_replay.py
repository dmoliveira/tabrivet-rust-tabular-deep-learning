"""Check the three HIGGS protocols against the same ordered labels, even in partial passes."""
from math import isclose, isfinite, log

from cycle_clocks import positive
from cycles.companion_times import balance
from evidence import HERE, check, check_auc_pairs, exact, scores, sha, valid_sha

ROWS = (10_000_000, 500_000, 500_000)
POSITIVES = (5_299_505, 265_111, 264_507)

# Early workers did not report the input layout. Match their executable
# digests, never a pass number, RSS threshold or checkout's current default.
PILOT_LAYOUTS = {
    "2a94ac28e3a577ea25014e968ed277f79db6bb9520c80f0caf8bdd7c202f9e10": "CSR",
    "eb40829444f11dcabc9c8576eae184f5de7e3b166a4ed19d4ed6bb49d84dee98": "CSR",
    "bfff3f9a41351060075b263cce82787ab7735ac129eae386cf647ea6729a3786": "CSR",
    "d34697229e4b194c05965cdb2467b262c2c56933e37f4d707bd674e8dcdfb8c1": "dense",
    "19a342a0eaa735a3267de8640cdf8964398269c5a3117ce9c05936e2af80148a": "dense",
}


def pilot_layout(manifest):
    return PILOT_LAYOUTS.get(manifest["workers"]["atlas_higgs"])


def counts(values, expected):
    return tuple(values) == expected and all(type(v) is int for v in values)


def check_auc(auc):
    check_auc_pairs(auc, ROWS[2] - POSITIVES[2], POSITIVES[2], "HIGGS")


def check_loss(accuracy, loss, rows):
    # At threshold 0.5 each error costs at least log(2) in natural log loss.
    check(0 <= accuracy <= 1 and round(accuracy * rows) / rows == accuracy
          and isfinite(loss) and loss >= 0 and loss + 1e-12 >= (1 - accuracy) * log(2),
          "HIGGS correct count or log loss")


def check_stream(stream, workload_s=None):
    # The streaming networks train on the pilot's validation rows too.
    check(counts([stream[k] for k in ("train", "test", "train_positive", "test_positive")],
                 (sum(ROWS[:2]), ROWS[2], sum(POSITIVES[:2]), POSITIVES[2]))
          and stream["variants"].keys() == {"combined", "low", "derived"}, "HIGGS streaming split")
    spent = 0.0
    for row in stream["variants"].values():
        check_auc(row["roc_auc"])
        check(positive(row["fit_s"]) and positive(row["test_rows_s"]), "HIGGS streaming clocks")
        spent += row["fit_s"] + ROWS[2] / row["test_rows_s"]
    if workload_s is not None:
        balance(workload_s, spent)


def check_pilot(pilot, digest):
    engines = pilot["engines"]
    check(pilot["dataset"] == "HIGGS" and pilot["sha256"] == digest
          and pilot["split"] == ["fit", "validation", "test"] and counts(pilot["rows"], ROWS)
          and counts(pilot["positives"], POSITIVES) and counts([pilot["seed"], pilot["threads"]], (42, 1))
          and engines.keys() == {"tabrivet", "xgboost", "sklearn"}, "HIGGS pilot split")
    tree = engines["xgboost"]
    best, trained = tree["best_round"], tree["trained_rounds"]
    check(tree["version"] == "3.4.1" and engines["sklearn"]["version"] == pilot["sklearn"]
          and type(best) is int and type(trained) is int and 1 <= best <= trained == min(60, best + 20),
          "HIGGS pilot version or stopping round")
    for row in engines.values():
        check_auc(row["roc_auc"])
        check_loss(row["accuracy"], row["logloss"], ROWS[2])
        check(type(row["peak_rss_bytes"]) is int and 0 < row["peak_rss_bytes"] < 10 * 2**30
              and min(row["infer_s"], row["fit_s"]) > 0
              and isclose(ROWS[2] / row["infer_s"], row["test_rows_s"], rel_tol=1e-12),
              "HIGGS pilot cost or throughput")


def check_dense(dense, digest):
    folder = HERE.parent / "atlas_higgs"
    run, encoded = dense["run"], dense["encoding"]
    fit, serve, metrics = run["fit"], run["serving"], run["metrics"]
    check(dense["id"] == "higgs" and dense["sha256"] == digest and run["engine"] == "native"
          and counts([dense["classes"], run["seed"]], (2, 42)), "HIGGS dense recipe")
    for key, n, pos in zip(("fit", "valid", "test"), ROWS, POSITIVES, strict=True):
        part = dense["partitions"][key]
        check(counts([part["rows"], *part["counts"]], (n, n - pos, pos))
              and valid_sha(part["csv_sha256"]), f"HIGGS {key} partition")
    losses, valid = dense["validation_losses"], fit["validation"]
    check(dense["protocol_sha256"] == sha(folder / "dense.md")
          and fit["recipe_sha256"] == sha(folder / "dense.yaml")
          and len(losses) == 4 and all(isfinite(v) and v >= 0 for v in losses)
          and counts([fit["epochs"], fit["selected"], valid["rows"]], (4, losses.index(min(losses)) + 1, ROWS[1]))
          and valid["kind"] == "classification" and 0 <= valid["macro_f1"] <= 1
          and valid["log_loss"] == min(losses), "HIGGS checkpoint")
    check_loss(valid["accuracy"], valid["log_loss"], ROWS[1])
    check_loss(metrics["accuracy"], metrics["log_loss"], ROWS[2])
    check_auc(metrics["auc"])
    scores(metrics, dense["partitions"]["test"]["counts"])
    # At a common threshold every TP outranks every TN, and every FP
    # outranks every FN. Other pairs may be in either order or tied.
    (tn, fp), (fn, tp) = metrics["confusion"]
    pairs = (tn + fp) * (fn + tp)
    check(tn * tp / pairs - 1e-12 <= metrics["auc"] <= 1 - fp * fn / pairs + 1e-12,
          "HIGGS ranking contradicts the confusion matrix")
    check(all(type(n) is int for row in metrics["confusion"] for n in row)
          and all(0 <= metrics[k] <= 1 for k in ("ap", "brier")) and metrics["log_loss"] > 0
          and counts([encoded["rows"], encoded["width"]], (ROWS[2], 56))
          and exact(run["raw_vs_encoded"]) and exact(run["probe"])
          and all(map(valid_sha, (fit["content_sha256"], run["answers_sha256"], run["previous_sha256"]))),
          "HIGGS dense replay")
    check(min(dense["preparation_s"], encoded["wall_s"], fit["wall_s"]) > 0
          and all(type(n) is int and n > 0 for n in (encoded["peak_rss_bytes"], fit["peak_rss_bytes"],
                  serve["peak_rss_bytes"], serve["load_ns"], serve["first_ns"], run["model_bytes"])),
          "HIGGS costs")
    for key in ("single_ns", "batch_ns"):
        p50, p95, p99 = serve[key]
        check(0 < p50 <= p95 <= p99, "HIGGS latency order")


def check_pilot_runtime(record, manifest):
    packages = manifest["packages"]
    versions = dict(python=manifest["python"], sklearn=packages["scikit-learn"],
                    **{k: packages[k] for k in ("numpy", "scipy", "pandas")})
    check([record["platform"], record["arch"]] == manifest["system"]
          and all(record[k] == v for k, v in versions.items()), "HIGGS pilot runtime")
