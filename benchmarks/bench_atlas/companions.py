"""Cross-check the independent tracks against the same catalogue, without local inputs."""
from math import isclose
from statistics import mean, median, pstdev

from evidence import BASE, HERE, SEEDS, VERSIONS, check, exact, read, scores, sha, source, valid_sha

BENCH = HERE.parent
SPECIAL = dict(thyroid=3, shuttle=3, electricity=2, veterans=5, digits=60, mnist=6)
OTHER = dict(higgs="HIGGS pilot + dense", beir="BM25", amazon="Events", rocket="Events",
             sift="Vectors", glove="Vectors", rcv1="Topic inference", otto="Session replay",
             click="One shard · parse only", mslr="Missing",
             **dict.fromkeys(("cam", "speech", "mvtec", "coco"), "Sample · parse only"),
             **dict.fromkeys((*SPECIAL, "m5", "uplift"), "Reference only"))


def check_sessions(control, digest, replay):
    weights = dict(clicks=.1, carts=.3, orders=.6)
    previous = None
    for file, mode in (("session", "mix"), ("fill", "fill")):
        record = replay[file]
        parts = record["per_type"]
        check(record["sha256"] == digest and set(parts) == set(weights)
              and record["sessions"] == sum(p["targets"] for p in parts.values())
              and record["sessions"] + record["fit_events"] == record["events"]
              and record["blocks"] == (record["sessions"] + 4095) // 4096
              and 0 < record["fit_s"] < record["wall_s"] and record["peak_bytes"] > 0
              and len(record["block_ns"]) == 3 and sorted(record["block_ns"]) == record["block_ns"]
              and record["block_ns"][0] > 0 and record[mode+"_sessions_s"] > 0
              and all(record[k] == control[k] for k in ("events", "fit_events", "sessions",
                                                        "equal_time_boundaries")), "session split")
        for action, counts in parts.items():
            ref = control["per_type"][action]
            check(counts["targets"] == ref["targets"] and counts["pop_hits"] == ref["hits"]
                  and 0 <= counts[mode+"_new_hits"] <= counts["targets"] - counts["repeats"]
                  and 0 <= counts[mode+"_repeat_hits"] <= counts["repeats"]
                  and counts[mode+"_hits"] == counts[mode+"_new_hits"] + counts[mode+"_repeat_hits"],
                  "session hit accounting")
            if previous:
                check(counts["repeats"] == previous[action]["repeats"] and
                      counts["fill_repeat_hits"] == previous[action]["recent_hits"] == counts["recent_hits"],
                      "lost recent hit")
        for key in ("pop", "recent", mode):
            value = sum(w * parts[a][key+"_hits"] / parts[a]["targets"] for a, w in weights.items())
            check(isclose(value, record["weighted_recall20"][key], rel_tol=1e-14), "weighted recall")
        previous = parts


def check_direct(data):
    api = read(HERE / "direct.json")
    check(api["protocol_sha256"] == sha(HERE / "direct.md") and valid_sha(api["header_sha256"])
          and list(api["runs"]) == BASE and tuple(api["libraries"]) == VERSIONS
          and all(map(valid_sha, api["libraries"].values())), "direct API coverage")
    for i, (name, trials) in enumerate(api["runs"].items()):
        expected = [(s, v) for j, s in enumerate(SEEDS)
                    for v in (VERSIONS if (i+j) % 2 == 0 else VERSIONS[::-1])]
        check([(r["seed"], r["runtime"]) for r in trials] == expected, "in-place schedule")
        trees = {r["seed"]: r["fit"]["model_sha256"] for r in data["main"][name]["runs"]
                 if r["engine"] == "tree"}
        for trial in trials:
            check(trees[trial["seed"]] == trial["model_sha256"]
                  and min(trial["first_ns"], trial["peak_rss_bytes"]) > 0, "in-place model")
            for key in ("single_ns", "batch_ns"):
                p50, p95, p99 = trial[key]
                check(0 < p50 <= p95 <= p99, "in-place latency order")
    return api["runs"]


def check_higgs(digest, stream, replay):
    folder = BENCH / "atlas_higgs"
    pilot, dense = replay["pilot"], replay["dense"]
    run = dense["run"]
    fit, serve, encoded = run["fit"], run["serving"], dense["encoding"]
    check(pilot["sha256"] == dense["sha256"] == digest
          and pilot["rows"] == [10_000_000, 500_000, 500_000]
          and sum(pilot["rows"][:2]) == stream["train"] and pilot["rows"][2] == stream["test"]
          and pilot["engines"].keys() == {"tabrivet", "xgboost", "sklearn"}
          and pilot["seed"] == run["seed"] == 42 and pilot["threads"] == 1, "HIGGS pilot")
    for key, n, pos in zip(("fit", "valid", "test"), pilot["rows"], pilot["positives"], strict=True):
        part = dense["partitions"][key]
        check(part["rows"] == n and part["counts"] == [n - pos, pos]
              and valid_sha(part["csv_sha256"]), f"HIGGS {key} partition")
    losses = dense["validation_losses"]
    check(dense["protocol_sha256"] == sha(folder / "dense.md")
          and fit["recipe_sha256"] == sha(folder / "dense.yaml")
          and len(losses) == fit["epochs"] == 4 and fit["selected"] == losses.index(min(losses)) + 1
          and fit["validation"]["rows"] == pilot["rows"][1]
          and fit["validation"]["log_loss"] == min(losses), "HIGGS checkpoint")
    scores(run["metrics"], dense["partitions"]["test"]["counts"])
    check(0 <= run["metrics"]["auc"] <= 1 and run["metrics"]["log_loss"] > 0
          and encoded["rows"] == pilot["rows"][2] and encoded["width"] == 56
          and exact(run["raw_vs_encoded"]) and exact(run["probe"])
          and all(map(valid_sha, (fit["content_sha256"], run["answers_sha256"], run["previous_sha256"]))),
          "HIGGS dense replay")
    check(min(dense["preparation_s"], encoded["wall_s"], fit["wall_s"], fit["peak_rss_bytes"],
              serve["peak_rss_bytes"], serve["load_ns"], serve["first_ns"], run["model_bytes"]) > 0,
          "HIGGS costs")
    for key in ("single_ns", "batch_ns"):
        p50, p95, p99 = serve[key]
        check(0 < p50 <= p95 <= p99, "HIGGS latency order")


def published_tracks():
    records = read(BENCH / "atlas_special/results.json")["tasks"]
    for folder, names in [
        ("temporal", ("otto", "rel", "m5", "click", "session", "fill")),
        ("stream", ("rcv1", "uplift", "higgs", "native")),
        ("events", ("amazon", "rocket")),
        ("vectors", ("sift", "glove")),
        ("higgs", ("results", "dense")),
    ]:
        for name in names:
            key = {"rel": "churn", "native": "topics", "results": "pilot"}.get(name, name)
            records[key] = read(BENCH / f"atlas_{folder}/{name}.json")
    records["beir"] = read(BENCH / "scifact/direct.json")
    return records


def validate_tracks(data, records, samples):
    catalogue = data["catalogue"]
    main = {source(k) for k in data["main"]}
    check(len(main) == 28 and main.isdisjoint(OTHER) and main | OTHER.keys() == catalogue.keys(),
          "catalogue assignment")

    def digest(key):
        file, = catalogue[key]["files"]
        return file["sha256"]

    for key, count in SPECIAL.items():
        rec = records[key]
        check(rec["verified"] and rec["sha256"] == digest(key) and len(rec["trials"]) == count, key)
        for method, metrics in rec["mean_sd"].items():
            values = [r["quality"] for r in rec["trials"] if r["method"] == method]
            check(all(isclose(a, b, abs_tol=1e-12) for a, b in
                      zip((mean(values), pstdev(values)), metrics["quality"], strict=True)), key)
    for key in ("otto", "rel", "m5", "click"):
        rec = records["churn" if key == "rel" else key]
        check(rec["verified_bytes"] == catalogue[key]["source_bytes"] and rec["wall_s"] > 0
              and rec["peak_rss_mib"] > 0, key)
        if key == "otto":
            check_sessions(rec, digest(key), records)
        elif key == "rel":
            check([rec["splits"][p]["rows"] for p in ("train", "val", "test")] ==
                  [p["rows"] for p in data["main"]["rel"]["partitions"].values()], key)
        elif key == "m5":
            check(len(rec["levels"]) == 12 and isclose(rec["wrmsse"],
                  mean(v["weighted_rmsse"] for v in rec["levels"].values())), key)
        else:
            check(rec["shards"] == 1 and rec["log_loss"] is None and rec["fit_s"] is None, key)
    for key in ("rcv1", "uplift", "higgs"):
        rec = records[key]
        check(sorted(r["sha256"] for r in rec["compressed"]) ==
              sorted(r["sha256"] for r in catalogue[key]["files"]), key)
        ref = rec["results"]
        if key == "rcv1":
            native = records["topics"]
            check(native["different"] == 0 and native["rows"] == ref["test"] and all(
                native[k] == ref[k] for k in ("predicted", "actual", "correct", "threshold", "micro_f1", "macro_f1"))
                and native["micro_f1"] == 2 * native["correct"] / (native["actual"] + native["predicted"]), key)
        elif key == "uplift":
            check([sum(r) for r in ref["strata"]] == ref["rows"], key)
        else:
            check_higgs(digest(key), ref, records)
    for key in ("sift", "glove"):
        rec = records[key]
        check(rec["sha256"] == digest(key) and rec["scipy"]["ordered_matches_of_10"] == 10
              and rec["total_hits"] / (10 * rec["queries"]) == rec["recall_at_10"], key)
    doc = records["beir"]
    check(doc["sha256"]["zip"] == digest("beir") and doc["oracle_exact_top100_queries"] == doc["queries"], "SciFact")
    for key in ("amazon", "rocket"):
        rec = records[key]
        check(rec["protocol_sha256"] == sha(BENCH / "atlas_events/PROTOCOL.md")
              and rec["data"]["sha256"] == digest(key), key)
    check(samples.keys() == {k for k, r in catalogue.items() if r["status"] == "sample_only"}
          and sum(r["bytes"] for r in samples.values()) == 148155525, "samples")


def validate_companions(data):
    records = published_tracks()
    validate_tracks(data, records, read(HERE / "samples.json"))
    folder = BENCH / "atlas_events"
    pairs = read(folder / "paired.json")
    check(pairs["protocol_sha256"] == sha(folder / "paired.md"), "paired protocol")
    for key in ("amazon", "rocket"):
        rec, pair = records[key], pairs[key]
        check(pair["requests"] == rec["quality"]["all"]["requests"] and valid_sha(pair["ordered_ids_sha256"])
              and pair["ids"] == pair["requests"] * rec["k"], key)
        trials = pair["trials"]
        wins = sum(all(t["after"]["known_ns"][k] < t["before"]["known_ns"][k] for k in ("sum", "p50"))
                   for t in trials)
        before, after = [median(t[tag]["known_ns"]["p95"] for t in trials) for tag in ("before", "after")]
        check(len(trials) == 3 and wins == pair["paired_wins"] and pair["qualified"] == (wins >= 2 and after <= before),
              "paired decision")
    print("50 sources: 36 native, 8 reference-only, 5 parser-only, 1 absent")
    return check_direct(data)
