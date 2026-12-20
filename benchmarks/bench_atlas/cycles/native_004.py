"""Verify the pass 004 fit and batch replays without the data or training libraries."""
import argparse
from math import fsum
from pathlib import Path
import signal
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas_paths import resolve
from cycle import check_fit_cpu
from cycle_clocks import check_requests, fingerprint, positive
from cycle_guard import MIB
from evidence import SEEDS, check, read, sha, valid_sha
from fit_pairs import crosses as fit_increase
from ieee_report import minimum_elapsed_ns
from latency import balanced_orders, crosses, paired_decision
from report import METRICS, NAMES
from request_clocks import clocks

PROTOCOL = HERE / "native-004.md"
STUDY = HERE.parent / "results.json"
PASS = HERE / "004.json"
ARMS = ("original", "004", "tree")
SPLITS = {
    "ecg": "3a5548f508ffac8f75093dcd404ebf4d3bfe6a9e185c69409400398c02dce69d",
    "credit": "4f171e8d4e8fac973c40c6203ab91e56d9e90daadf744b04629cb941f69893fe",
    "ieee": "12339b7e0f11bfe2246e412accb45abfc98aef452ad29ef68fabfc3de41a9eb6",
    "news": "2dec479488fa98c798136b23b7d832741178e471049be385dcd0c4a9912623f9",
}
TREES = {
    "credit": "b0f73a8fa9a49cfcb8c4da858f0a2fc56f0cce3727eb4350449bea813d34d718",
    "ieee": "9e8ebbe3fd948f9a4fcdfbd97ed1d91499fa1c3216f63b59ba5e80fa6025a507",
}
SAVED = "baef4dab8c1341ab6229a647aca605fe86fcf4edd040cbddbace2604a858e3fa"
RECOVERED = "5cadb28a38ef0efbecf88d4cabcc9f588dcdcbf749adf9feac3c1e988977724b"


def cases(name):
    return [f"{name}-{s}" for s in (SEEDS[:1] if name in TREES else SEEDS)]


def references():
    main = read(STUDY)["main"]
    refs = {}
    for key in SPLITS:
        for tag in cases(key):
            rows = {r["engine"]: r for r in main[key]["runs"]
                    if r["seed"] == int(tag.split("-")[1])}
            refs[tag] = main[key], rows["native"], rows["tree"]
    return refs


def schedule():
    tags = [tag for name in SPLITS for tag in cases(name)]
    yield from balanced_orders(ARMS, tags)


def fit_order():
    for block, _, order in balanced_orders(ARMS[:2], cases("credit")):
        yield block, order


def fit_location(block, arm):
    # The first pass-004 fit is also the model used in all serving triples.
    return "credit/native-42" if (block, arm) == (1, "004") else f"fit-{block}-{arm}"


def check_fit_record(row, ref, curve, cpus):
    fit = ref["fit"]
    check(row.keys() == {"selected", "model", "trace", "wall_s", "cpu_s", "loop_s", "peak_bytes"}
          and row["trace"] == fingerprint(curve) and type(row["selected"]) is int
          and row["selected"] == fit["selected"]
          and row["model"] == fit["content_sha256"], "training identity")
    check(positive(row["wall_s"]) and positive(row["loop_s"]) and row["loop_s"] <= row["wall_s"]
          and positive(row["cpu_s"]) and row["cpu_s"] <= row["wall_s"] * cpus + .01
          and type(row["peak_bytes"]) is int and row["peak_bytes"] > 0, "fit clocks")


def check_fit(row, ref, curve, cpus):
    measured = row.copy()
    check(measured.pop("answers", None) == ref["answers_sha256"], "fit export changed")
    check_fit_record(measured, ref, curve, cpus)
    return measured


def check_recovery(note, saved, epochs):
    stop = note["process"]
    check(stop.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and type(stop["exit"]) is int and stop["exit"] != 0 and stop["stop"] == "host pressure"
          and positive(stop["wall_s"]) and stop["wall_s"] <= 5402
          and all(type(stop[k]) is int and stop[k] > 0 for k in ("samples", "sampled_group_bytes", "minimum_free_bytes"))
          and stop["sampled_group_bytes"] < 4608*MIB and stop["minimum_free_bytes"] >= 1024*MIB,
          "previous guard stop")
    prep = note["preparation_s"]
    check(note.keys() == {"source", "process", "pairs", "fits", "preparation_s", "epochs", "loop_s"}
          and valid_sha(note["source"]) and note["fits"] == fingerprint(saved)
          and type(note["pairs"]) is int and 0 < note["pairs"] < 6 and len(saved) == 2 * note["pairs"]
          and type(note["epochs"]) is int and 0 < note["epochs"] < epochs and positive(note["loop_s"])
          and prep.keys() == TREES.keys() and all(map(positive, prep.values()))
          and fsum([*prep.values(), *(r["wall_s"] for r in saved.values()), note["loop_s"]]) <= stop["wall_s"],
          "recovered fits or previous clock")


def check_call(row, seen, served, cpu):
    check(row.keys() == {"load_ns", "first_ns", "single_ns", "batch_ns", "peak_rss_bytes",
                         "single_zeros", "batch_zeros", "wall_s", "cpu_s", "requests", "served",
                         "batch_total_ns", "slowest_seven_ns"}
          and row["served"] == served and positive(row["wall_s"]), "serving fields or probe outputs")
    check_fit_cpu(row, cpu)
    check_requests([row["requests"]], 1, seen)
    minimum = clocks(row)
    total, tail = row["batch_total_ns"], row["slowest_seven_ns"]
    p50, p95, p99 = row["batch_ns"]
    zeros = row["batch_zeros"]
    # Ranks 122–126 are at least p95, 127–128 at least p99. Also constrain
    # the other 121 calls, including any samples below timer resolution.
    lower = 63 - zeros + 58*p50 if p50 else 121 - zeros
    upper = (64 - zeros)*p50 + 57*p95 if p50 else (121 - zeros)*p95
    check(type(total) is int and type(tail) is int and tail >= 5*p95 + 2*p99
          and lower <= total - tail <= upper, "batch wall or tail")
    batch_floor = minimum_elapsed_ns(128, row["batch_ns"]) + (63 if p50 else 121) - zeros
    check(minimum - batch_floor + total <= row["wall_s"] * 1e9, "requests exceed process wall")


def validate(data, *, published=False):
    history = read(PASS)["manifest"]
    fields = {"protocol", "study", "pass_004", "splits", "workers", "runtime", "curves", "trees",
              "fits", "ieee", "exports", "triples", "process"}
    if "recovered" in data:
        fields.add("recovered")
    check(data.keys() == fields
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY)
          and data["pass_004"] == sha(PASS) and data["splits"] == SPLITS and data["trees"] == TREES,
          "study, split or tree validation drift")
    runtime = data["runtime"]
    check(runtime == {k: history[k] for k in ("system", "python", "packages", "fit_cpu")}, "runtime drift")
    cpu = runtime["fit_cpu"]
    workers = data["workers"]
    check(tuple(workers) == ARMS and all(isinstance(w, list) and len(w) == 2
                                         and all(map(valid_sha, w)) for w in workers.values())
          and len({h for pair in workers.values() for h in pair}) == 6, "worker identities")
    w = history["workers"]
    check(workers["tree"][1] == w["3.4.1"], "unexpected tree library")
    if published:
        check(workers["original"] == read(HERE / "bike.json")["workers"]["7ed8b30"]
              and workers["004"] == [w["cli"], w["atlas_native"]]
              and workers["tree"][0] == w["atlas_tree"], "unexpected published releases")
    refs = references()
    check(data["curves"].keys() == TREES.keys(), "missing scale losses")
    for key, curve in data["curves"].items():
        fit = refs[key+"-42"][1]["fit"]
        check(len(curve) == fit["epochs"] and all(map(positive, curve))
              and curve.index(min(curve)) + 1 == fit["selected"]
              and min(curve) == fit["validation"]["log_loss"], "validation minimum")
    check_fit(data["ieee"], refs["ieee-42"][1], data["curves"]["ieee"], cpu["logical_cpus"])
    walls = [data["ieee"]["wall_s"]]
    retained = {}
    pairs = data.get("recovered", {}).get("pairs", 0)
    check(type(pairs) is int and 0 <= pairs < 6, "invalid recovery prefix")
    for rec, (block, order) in zip(data["fits"], fit_order(), strict=True):
        check(rec.keys() == {"block", "case", "pair"} and type(rec["block"]) is int and rec["case"] == "credit-42"
              and rec["block"] == block and tuple(rec["pair"]) == order, "fit order")
        for arm, row in rec["pair"].items():
            fit = check_fit(row, refs["credit-42"][1], data["curves"]["credit"], cpu["logical_cpus"])
            if block <= pairs:
                retained[fit_location(block, arm)] = fit
            else:
                walls.append(row["wall_s"])
    if "recovered" in data:
        check_recovery(data["recovered"], retained, len(data["curves"]["credit"]))
        if published:
            check(fingerprint(data["recovered"]) == RECOVERED, "changed pressure stop or retained fits")
    saved = {}
    check(data["exports"].keys() == refs.keys(), "export coverage")
    for tag, (task, native, tree) in refs.items():
        records = data["exports"][tag]
        check(tuple(records) == ARMS and records["original"] == records["004"], "native disagreement")
        for arm, row in records.items():
            ref = tree if arm == "tree" else native
            key = "model_sha256" if arm == "tree" else "content_sha256"
            check(row.keys() == {"model", "answers", "served", "primary"} and valid_sha(row["served"])
                  and row["model"] == ref["fit"][key] and row["answers"] == ref["answers_sha256"]
                  and row["primary"] == ref["metrics"][task["primary"]], "model, score or metric")
            if task["id"] not in TREES:
                saved[f'{task["id"]}-{ref["engine"]}-{ref["seed"]}'] = row["served"]
    check(fingerprint(saved) == SAVED, "archived probe drift")
    seen = set()
    for rec, (block, tag, order) in zip(data["triples"], schedule(), strict=True):
        check(rec.keys() == {"block", "case", "pair"} and type(rec["block"]) is int and rec["case"] == tag
              and rec["block"] == block and tuple(rec["pair"]) == order, "serving order")
        for arm, row in rec["pair"].items():
            check_call(row, seen, data["exports"][tag][arm]["served"], cpu)
            walls.append(row["wall_s"])
    p = data["process"]
    check(p.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and type(p["exit"]) is int and p["exit"] == 0 and p["stop"] is None
          and fsum(walls) <= p["wall_s"] <= 5402
          and all(type(p[k]) is int and p[k] > 0 for k in ("samples", "sampled_group_bytes", "minimum_free_bytes"))
          and p["sampled_group_bytes"] < 4608*MIB and p["minimum_free_bytes"] >= 1024*MIB,
          "guard or process wall")


def decisions(data):
    yield "Home Credit fit", ARMS[:2], paired_decision(
        data["fits"], cases("credit"), ARMS[:2], lambda r: r["wall_s"], lambda a, b: fit_increase((a, b)))
    for name in SPLITS:
        yield NAMES[name], ARMS[:2], paired_decision(
            data["triples"], cases(name), ARMS[:2], lambda r: r["batch_ns"][1], lambda a, b: crosses(a, b, "batch"))
    for name in ("ecg", "credit", "ieee"):
        yield NAMES[name], ARMS[1:], paired_decision(
            data["triples"], cases(name), ARMS[1:], lambda r: r["batch_ns"][1], lambda a, b: a > b)


def render(data):
    results = list(decisions(data))
    yield "# Pass 004 · native cost flags and batch reversals"
    yield ""
    yield (f'**{sum(row[2][-1] for row in results[:5])}/5 native cost flags reproduced.** '
           f'The native batch p95 remained above XGBoost under the paired rule on '
           f'**{sum(row[2][-1] for row in results[5:])}/3** selected splits.')
    yield ""
    yield ("A is the original native worker, B is native 004 and C is XGBoost 3.4.1 through "
           "DMatrix. Compare A → B using both 25% and 1 s per fit or 10 µs per batch. "
           "B versus C tests strictly higher native batch p95. Each decision needs the median "
           "of seed medians, most seeds and most pairs in both relative orders.")
    yield ""
    yield "| Split | Contrast | Fit s or batch-64 p95 µs | Seeds | Left first | Right first | Reproduced? |"
    yield "|---|---|---:|---:|---:|---:|---|"
    for i, (name, arms, ((a, b), hits, counts, found)) in enumerate(results):
        divisor = 1000 if i else 1
        n = 3 if name in (NAMES["news"], NAMES["ecg"]) else 1
        contrast = "A → B" if arms == ARMS[:2] else "B > C"
        yield (f'| {name} | {contrast} | {a/divisor:,.3f} / {b/divisor:,.3f} | {hits}/{n} | '
               f'{counts[arms[0]]}/{3*n} | {counts[arms[1]]}/{3*n} | {"Yes" if found else "No"} |')
    yield ""
    yield "## Home Credit · six training pairs"
    yield ""
    yield "| Release | Median fit s (range) | Training loop s | Fit CPU s | Fit peak MiB |"
    yield "|---|---:|---:|---:|---:|"
    for arm in ARMS[:2]:
        rows = [p["pair"][arm] for p in data["fits"]]
        t = [r["wall_s"] for r in rows]
        yield (f'| {arm} | {median(t):.3f} ({min(t):.3f}–{max(t):.3f}) | '
               f'{median(r["loop_s"] for r in rows):.3f} | {median(r["cpu_s"] for r in rows):.3f} | '
               f'{median(r["peak_bytes"] for r in rows)/MIB:.2f} |')
    yield ""
    yield ("Fit includes startup and input. The loop includes validation and checkpointing. "
           "All 12 fits agreed on losses, selection, content and predictions. "
           "The IEEE-CIS native fit and two tree refits only restored missing models.")
    if "recovered" in data:
        note = data["recovered"]
        p = note["process"]
        yield ""
        yield (f'Host memory pressure stopped the first process group after {p["wall_s"]:.2f} s '
               f'({p["sampled_group_bytes"]/MIB:,.2f} MiB sampled peak). The first {note["pairs"]} pairs '
               f'keep their original clocks and checkpoints. The next fit stopped after {note["epochs"]} '
               'complete epochs. It restarted from seed 42. All exports and serving calls ran after restart.')
    yield ""
    yield "## Serving · six processes per seed and worker"
    yield ""
    yield ("Each process timed 512 singles and 128 batches after warm-up. Cells are medians "
           "across six processes. Tail share is the fraction of batch wall in the slowest "
           "seven calls. Hits count p95s at or above the pass 004 native cutoff, even for "
           "the other engines. Serve CPU includes startup, loading, warm-up and output. "
           "It is not a per-request clock. RSS is the worker high-water mark.")
    history = read(PASS)["main"]
    refs = references()
    for name in SPLITS:
        threshold = median(r["serving"]["batch_ns"][1] for r in history[name]["runs"] if r["engine"] == "native")
        yield ""
        yield f"### {NAMES[name]}"
        yield ""
        tasks = [refs[tag] for tag in cases(name)]
        metric = tasks[0][0]["primary"]
        scores = [mean(r[i]["metrics"][metric] for r in tasks) for i in (1, 2)]
        yield (f'{METRICS[metric]}: native {scores[0]:.6f}, tree {scores[1]:.6f} '
               f'({len(tasks)} seed{"s" if len(tasks)>1 else ""}). Cutoff {threshold/1000:,.3f} µs.')
        yield ""
        yield "| Seed | Worker | Single p95 µs | Batch p50 / p95 / p99 µs | Batch p95 range | Hits | Tail share | Serve CPU ms | Peak MiB |"
        yield "|---:|---|---:|---:|---:|---:|---:|---:|---:|"
        for tag in cases(name):
            for arm in ARMS:
                rows = [v["pair"][arm] for v in data["triples"] if v["case"] == tag]
                single = median(r["single_ns"][1] for r in rows)
                times = [r["batch_ns"][1] for r in rows]
                batch = " / ".join(f'{median(q)/1000:,.3f}' for q in zip(*(r["batch_ns"] for r in rows)))
                share = median(r["slowest_seven_ns"]/r["batch_total_ns"] for r in rows)
                cpu = median(sum(r["cpu_s"].values()) for r in rows)
                yield (f'| {tag.split("-")[1]} | {arm} | {single/1000:,.3f} | {batch} | '
                       f'{min(times)/1000:,.3f}–{max(times)/1000:,.3f} | {sum(t >= threshold for t in times)}/6 | '
                       f'{share:.1%} | {cpu*1000:,.2f} | {median(r["peak_rss_bytes"] for r in rows)/MIB:.2f} |')
    yield ""
    p = data["process"]
    zeros = sum(row[k+"_zeros"] for t in data["triples"] for row in t["pair"].values() for k in ("single", "batch"))
    group = "Restarted group" if "recovered" in data else "Group"
    yield (f'Checked 24 full exports (647,121 rows) and 18,576 probe rows. The 48 triples '
           f'include all 92,160 requests ({zeros} zero ticks). {group} sampled peak '
           f'{p["sampled_group_bytes"]/MIB:,.2f} MiB in {p["wall_s"]:,.2f} s. These trials '
           'reuse known models and tests. A miss does not establish equivalence or explain a slow request.')
    yield ""
    yield ("[Protocol](native-004.md) · [Measurements](native-004.json) · "
           "[Reproduction](README.md#replay-the-pass-004-batch-reversals)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for action in ("input", "collect", "measure"):
        mode.add_argument("--" + action, type=resolve)
    for option in ("atlas", "data", "study", "original", "current"):
        cli.add_argument("--" + option, type=resolve)
    cli.add_argument("--recover-fits", type=resolve)
    cli.add_argument("--reviewed", help="verified SHA-256 of the stopped file inventory")
    args = cli.parse_args()
    if bool(args.recover_fits) != bool(args.reviewed) or (
            args.reviewed and (not valid_sha(args.reviewed) or not (args.collect or args.measure))):
        cli.error("use --recover-fits with --reviewed on a new collection")
    if args.collect or args.measure:
        if not all((args.atlas, args.study, args.original, args.current)):
            cli.error("need --atlas, --study, --original and --current")
        from batch_replay import collect, measure
        if args.measure:
            measure(args)
            sys.exit(0)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        data = collect(args)
    else:
        data = read(args.input or HERE / "native-004.json")
    validate(data, published=not (args.collect or args.input))
    text = "\n".join(render(data)) + "\n"
    if args.collect or args.input:
        print(text, end="")
    else:
        check(text == (HERE / "native-004-scores.md").read_text(encoding="utf-8"), "report drift")
        print("Verified six training pairs, 48 serving triples and eight pass 004 decisions")
