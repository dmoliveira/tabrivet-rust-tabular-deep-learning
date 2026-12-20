"""Reconcile non-overlapping clocks for HIGGS and the temporal replays."""
from math import fsum, isclose, isfinite

from evidence import check
from ieee_report import minimum_elapsed_ns


def elapsed(count, rate):
    """Recover a duration only for rates computed from the full count and elapsed time."""
    check(type(count) is int and count > 0 and rate > 0, "invalid throughput")
    return count / rate


def balance(wall, *parts):
    check(all(isfinite(v) and v > 0 for v in parts), "invalid companion clock")
    total = fsum(parts)
    check(total <= wall, "companion clocks exceed their enclosing interval")
    return wall - total


def phases(job, rec, wall):
    """Whole job, named phases and remainder. Inner walls are checks, never extra phases."""
    if job == "pilot":
        rows = [rec["engines"][k] for k in ("tabrivet", "xgboost", "sklearn")]
        parts = {k: r["fit_s"] for k, r in zip(("Rust fit", "XGBoost fit", "MLP fit"), rows)}
        parts["Predict"] = fsum(r["infer_s"] for r in rows)
    elif job == "dense":
        run = rec["run"]
        parts = {"Prepare": rec["preparation_s"], "Rust fit": run["fit"]["wall_s"],
                 "Encode": rec["encoding"]["wall_s"]}
        s = run["serving"]
        minimum = (s["load_ns"] + s["first_ns"] + minimum_elapsed_ns(512, s["single_ns"])
                   + minimum_elapsed_ns(128, s["batch_ns"]))
        check(minimum <= balance(wall, *parts.values()) * 1e9, "dense serving time exceeds remainder")
    elif job == "higgs":
        stream = rec["results"]
        variants = stream["variants"]
        parts = {k.title() + " fit": variants[k]["fit_s"] for k in ("combined", "low", "derived")}
        parts["Predict"] = fsum(elapsed(stream["test"], r["test_rows_s"]) for r in variants.values())
        balance(rec["workload_s"], *parts.values())
        balance(wall, rec["verify_s"], rec["workload_s"])
        parts = {"Verify": rec["verify_s"], **parts}
    elif job in ("session", "fill"):
        rate = rec["mix_sessions_s" if job == "session" else "fill_sessions_s"]
        generate = elapsed(rec["sessions"], rate)
        blocks, times = rec["blocks"], rec["block_ns"]
        check(type(blocks) is int and blocks == (rec["sessions"] + 4095) // 4096
              and all(type(t) is int and t > 0 for t in times) and times == sorted(times)
              and minimum_elapsed_ns(blocks, times) <= round(generate * 1e9), "OTTO block clocks")
        parts = {"Read + fit": rec["fit_s"], "Generate": generate}
        balance(rec["wall_s"], *parts.values())
        balance(wall, rec["wall_s"])
    elif job in ("otto", "m5", "churn", "click"):
        if job == "otto":
            check(rec["suffixes"] == rec["sessions"] - rec["singletons"], "OTTO suffix count")
            parts = {"Read + fit": rec["fit_s"],
                     "Score": elapsed(rec["suffixes"], rec["scored_suffixes_s"])}
        elif job == "click":
            check(isclose(rec["parse_s"], elapsed(rec["rows"], rec["rows_per_s"]), rel_tol=1e-12),
                  "click parse throughput")
            parts = {"Parse": rec["parse_s"]}
        else:
            if job == "m5":
                inferred = elapsed(rec["bottom_series"] * rec["horizon"], rec["bottom_forecasts_per_s"])
                parts = {"Load + weights": rec["load_weights_s"]}
            else:
                check(rec["scored"] in ("val", "test"), "churn scoring split")
                inferred = elapsed(rec["splits"][rec["scored"]]["rows"], rec["queries_per_s"])
                parts = {"Index": rec["index_s"]}
            check(isclose(rec["inference_s"], inferred, rel_tol=1e-12), "temporal inference throughput")
            parts.update(Fit=rec["fit_s"], Predict=rec["inference_s"])
        balance(rec["wall_s"], *parts.values())
        balance(wall, rec["sha256_check_s"], rec["wall_s"])
        parts = {"Verify": rec["sha256_check_s"], **parts}
    else:
        return None
    return {"Total": wall, **parts, "Other": balance(wall, *parts.values())}
