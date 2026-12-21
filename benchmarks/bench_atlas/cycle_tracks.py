"""Show measurements from the independent tracks in their original units."""
from statistics import median

from companions import SPECIAL, published_tracks
from cycle import EVENTS, VECTORS
from cycle_records import positive
from cycles.higgs_replay import pilot_layout
from evidence import check

MIB = 2**20
SPECIAL_METRIC = dict(thyroid="AP", shuttle="AP", electricity="Rolling accuracy",
                      veterans="Harrell C", digits="ARI", mnist="ARI")


def rate(value):
    check(positive(value), "invalid throughput")
    return f"{value:,.1f}/s"


def latency(value, unit="µs"):
    check(positive(value), "invalid latency")
    return f"{value:.3f} {unit}"


def rows(name, rec):
    """Method, holdout, primary, mean, SD, fit/build seconds, serving, RSS MiB."""
    if name in SPECIAL:
        for method in sorted(rec["mean_sd"]):
            trials = [r for r in rec["trials"] if r["method"] == method]
            n = [next(r[k] for k in ("test", "scored", "streamed") if k in r) for r in trials]
            count = f"{min(n):,}" if min(n) == max(n) else f"{min(n):,}–{max(n):,}"
            quality, sd = rec["mean_sd"][method]["quality"]
            yield (method, f"{count} × {len(n)}", SPECIAL_METRIC[name], quality,
                   sd if len(n) > 1 else None, median(t["fit_s"] for t in trials),
                   rate(median(t["rows_s"] for t in trials)), rec["peak_mib"])
    elif name in EVENTS:
        perf, quality = rec["performance"], rec["quality"]["all"]
        metric, key = ("NDCG@10", "ndcg") if name == "amazon" else ("Recall@20", "recall")
        for kind, label in (("pop", "Popularity"), ("native", "Rust cosine")):
            yield (label, f'{quality["requests"]:,}', metric, quality[f"{kind}_{key}"], None,
                   perf[f"{kind}_build_ns"]["p50"] / 1e9,
                   latency(perf[f"{kind}_request_ns"]["p95"] / 1000), perf["worker_peak_rss_bytes"] / MIB)
    elif name in VECTORS:
        yield ("Rust search", f'{rec["queries"]:,}', "Recall@10", rec["recall_at_10"], None,
               rec["build_s"], latency(rec["batch_ms"]["p95"], "ms/8"), rec["worker_peak_rss_bytes"] / MIB)
    elif name == "beir":
        cost = rec["sample"]
        yield ("Rust BM25", f'{rec["queries"]:,}', "NDCG@10", rec["quality"]["ndcg@10"], None,
               cost["build_ns"] / 1e9, latency(cost["query_ns"]["p95"] / 1000),
               cost["worker_peak_rss_bytes"] / MIB)
    elif name == "m5":
        yield ("Seasonal", "42,840 × 28", "WRMSSE", rec["wrmsse"], None, rec["fit_s"],
               rate(rec["bottom_forecasts_per_s"]), rec["peak_rss_mib"])
    elif name == "churn":
        yield ("Logistic", f'{rec["splits"][rec["scored"]]["rows"]:,}', "ROC-AUC", rec["roc_auc"],
               None, rec["fit_s"], rate(rec["queries_per_s"]), rec["peak_rss_mib"])
    elif name == "otto":
        yield ("Popularity", f'{rec["suffixes"]:,}', "Weighted R@20", rec["weighted_recall20"],
               None, rec["fit_s"], rate(rec["scored_suffixes_s"]), rec["peak_rss_mib"])
    elif name in ("session", "fill"):
        method = "mix" if name == "session" else "fill"
        for key in ("recent", method):
            label = f"Rust recent ({method})" if key == "recent" else f"Rust {key}"
            yield (label, f'{rec["sessions"]:,}', "Weighted R@20",
                   rec["weighted_recall20"][key], None, rec["fit_s"],
                   rate(rec[f"{method}_sessions_s"]) if key == method else "—", rec["peak_bytes"] / MIB)
    elif name == "topics":
        yield ("Rust index", f'{rec["rows"]:,}', "Micro-F1", rec["micro_f1"], None,
               rec["build_ns"] / 1e9, rate(rec["rows_s"]), rec["peak_bytes"] / MIB)
    elif name in ("uplift", "rcv1", "higgs"):
        ref, peak = rec["results"], rec["process_peak_bytes"] / MIB
        if name == "uplift":
            yield ("Logistic pair", f'{ref["rows"][2]:,}', "AUUC", ref["test"]["auuc"], None,
                   ref["fit_s"], rate(ref["test"]["rows_s"]), peak)
        elif name == "rcv1":
            yield ("Centroids", f'{ref["test"]:,}', "Micro-F1", ref["micro_f1"], None,
                   ref["fit_s"], rate(ref["test_rows_s"]), peak)
        else:
            for variant, score in ref["variants"].items():
                yield (f"Stream · {variant}", f'{ref["test"]:,}', "ROC-AUC", score["roc_auc"], None,
                       score["fit_s"], rate(score["test_rows_s"]), peak)
    elif name == "pilot":
        for key, label in (("tabrivet", "Rust online"), ("xgboost", "XGBoost"), ("sklearn", "sklearn MLP")):
            row = rec["engines"][key]
            yield (label, f'{rec["rows"][2]:,}', "ROC-AUC", row["roc_auc"], None,
                   row["fit_s"], rate(row["test_rows_s"]), row["peak_rss_bytes"] / MIB)
    elif name == "dense":
        run = rec["run"]
        yield ("Rust dense", f'{rec["partitions"]["test"]["rows"]:,}', "ROC-AUC", run["metrics"]["auc"],
               None, run["fit"]["wall_s"], latency(run["serving"]["single_ns"][1] / 1000),
               run["fit"]["peak_rss_bytes"] / MIB)
    else:
        check(name == "click", "unreported companion workload")


def tracks(data, catalogue):
    yield "## Retrieval, streams and specialist controls"
    yield ""
    yield ("Higher scores are better except WRMSSE. Fit/build seconds exclude source verification. "
           "Response is p95 per request or throughput per second. Vector batches contain eight queries. "
           "RSS is the measured worker’s lifetime peak, shared by methods in one process. "
           "For dense HIGGS it is the streaming trainer’s peak. "
           "Read [the protocols](README.md#what-counts-as-a-pass) before comparing methods.")
    yield ""
    yield "| Dataset | Method | Scored | Metric | Earlier → fresh ± SD | Fit/build s | Response | RSS MiB |"
    yield "|---|---|---:|---|---:|---:|---:|---:|"
    prior = published_tracks()
    sources = dict(session="otto", fill="otto", topics="rcv1", pilot="higgs", dense="higgs", churn="rel")
    records = data["companions"]
    layout = pilot_layout(data["manifest"]) if "pilot" in records else None
    methods = changed = 0
    for name, rec in records.items():
        label = catalogue[sources.get(name, name)]["name"]
        for current, old in zip(rows(name, rec), rows(name, prior[name]), strict=True):
            method, count, metric, score, sd, fit, response, rss = current
            check(current[:3] == old[:3] and (metric in ("AUUC", "ARI") or score >= 0)
                  and positive(fit) and positive(rss), name)
            # The input representation can change without changing the online
            # algorithm. Keep the original CSR label for the archived reports.
            if name == "pilot" and method == "Rust online":
                method = {"CSR": "Rust CSR", "dense": "Rust online · dense"}.get(layout, method)
            methods += 1
            changed += score != old[3]
            spread = "" if sd is None else f" ± {sd:.6f}"
            yield (f"| {label} | {method} | {count} | {metric} | {old[3]:.6f} → {score:.6f}{spread} "
                    f"| {fit:.6f} | {response} | {rss:,.2f} |")
    yield ""
    yield (f"**{changed}/{methods} primary values changed** before display rounding. "
           "These are method rows, including controls and the two OTTO recency checks. "
           "Matching aggregate scores alone cannot establish identical predictions.")
    yield ""
    if "m5" in records:
        yield (f'* M5: forecasting tiles the last week. Reading, joining, forecasting and scoring all levels '
               f'took **{records["m5"]["wall_s"]:.3f} s** after verification.')
    if "topics" in records:
        r = records["topics"]
        yield (f'* RCV1: {r["different"]:,} differing decisions out of {r["rows"] * r["topics"]:,}; '
               f'macro-F1 {r["macro_f1"]:.6f}.')
    for key in EVENTS:
        if key in records:
            r = records[key]["performance"]["known_seed_request_ns"]
            q = records[key]["quality"]["all"]
            k = 10 if key == "amazon" else 20
            yield (f'* {catalogue[key]["name"]}: Rust Recall@{k} {q["native_recall"]:.6f}, '
                   f'NDCG@{k} {q["native_ndcg"]:.6f}. The catalogue covers {q["reachable"]:,} '
                   f'of {q["targets"]:,} targets. {r["n"]:,} requests with a known seed, '
                   f'p95 {latency(r["p95"] / 1000)}. The table includes popularity fallback.')
    if "fill" in records:
        parts = records["fill"]["per_type"].values()
        yield (f'* OTTO: popularity filled spare slots for {sum(p["fill_new_hits"] for p in parts):,} '
               f'new-product hits, retaining {sum(p["fill_repeat_hits"] for p in parts):,} repeat hits.')
    if "pilot" in records:
        if layout == "dense":
            yield ("* HIGGS: **Rust online · dense** uses [dense inputs](../../atlas_higgs/layout-scores.md) "
                   "for one epoch in place of the original CSR inputs. **Rust dense** trains for four epochs on CSV.")
        for key, row in records["pilot"]["engines"].items():
            yield (f'* HIGGS pilot · {key}: accuracy {row["accuracy"]:.6f}, '
                   f'log loss {row["logloss"]:.6f}, 500,000-row inference {row["infer_s"]:.3f} s.')
    if "dense" in records:
        r = records["dense"]["run"]
        s = r["serving"]
        yield (f'* HIGGS dense: accuracy {r["metrics"]["accuracy"]:.6f}, log loss '
               f'{r["metrics"]["log_loss"]:.6f}, batch-64 p95 {latency(s["batch_ns"][1] / 1000)}, '
               f'serving peak {s["peak_rss_bytes"] / MIB:.2f} MiB. The streaming control trains on '
               '500,000 additional examples.')
    yield ""
    yield ("Digits scores the training set. Electricity uses rolling accuracy after warm-up; "
           "Veterans reports within-fold concordance. SD describes seeds or folds. "
           "OTTO recent-item scores share each combined process; no separate recent-only clock.")


def parsers(data, catalogue):
    yield "## Partial inputs and missing access"
    yield ""
    yield "No model quality is inferred from these six entries."
    yield ""
    yield "| Dataset | Checked | Bytes | Parse s | Peak MiB |"
    yield "|---|---|---:|---:|---:|"
    for name, r in data["samples"].items():
        unit, column = {"cam": ("metadata rows", "rows"), "speech": ("clips", "clips"),
                        "coco": ("annotations", "annotations"), "mvtec": ("image/mask pair", "image_mask_pairs")}[name]
        yield (f'| {catalogue[name]["name"]} | {r[column]:,} {unit} | {r["bytes"]:,} | '
               f'{r["parse_s"]:.4f} | {r["peak_bytes"] / MIB:.2f} |')
    if "click" in data["companions"]:
        r = data["companions"]["click"]
        yield (f'| Criteo Click Logs | {r["rows"]:,} rows · one shard | {r["verified_bytes"]:,} | '
               f'{r["parse_s"]:.4f} | {r["peak_rss_mib"]:.2f} |')
    yield "| MSLR-WEB10K | Archive unavailable | — | — | — |"
