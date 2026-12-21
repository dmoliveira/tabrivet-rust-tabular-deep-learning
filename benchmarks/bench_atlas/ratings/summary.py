"""Check the aggregate MovieLens comparison and rebuild the tables offline."""
import argparse
import math
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from cycle_guard import MIB
from cycle_clocks import fingerprint, positive
from evidence import SEEDS, check, read, sha, valid_sha
from request_clocks import SCHEDULE, request_floor_ns

STUDY = HERE.parent / "results.json"
METHODS = {"bias": 0, "factors": 24}
LABELS = {"bias": "Bias only", "factors": "Bias + factors", "native": "Scalar network",
          "tree": "XGBoost 3.4.1", "linear": "sklearn ridge"}
METRICS = ("rmse", "mae", "known_rmse", "cold_rmse", "ndcg")
INPUTS = {"fit": "cc6ffa7c63351fd82a86740c00edeb0584c599e5f7e413e43ab202fa4ce05b7f",
          "valid": "57fa61793e164ed8ff6f14f063ca2032d53a640acf228722676ea71bc8deaa46",
          "queries": "7272bc81707791c19b27abe610dcc41978d3b6a30ae8badc05a81f816e25cdb6"}
ARCHIVE = "53e4a8613b8c78df80ad63738bf16bc4f4c3e05af38661d1f1f13f7f46f94581"
PUBLISHED = "a4df3dbf8279afe5aae3a9bfc0250702e052d6d4c278919a17ea5ab1707e1fa8"


def check_metrics(row):
    check(row.keys() == set(METRICS) and all(type(v) in (float, int) and math.isfinite(v) and v >= 0
                                             for v in row.values())
          and row["mae"] <= row["rmse"] and row["ndcg"] <= 1, "rating metrics")
    pooled = math.sqrt((19_964 * row["known_rmse"]**2 + 36 * row["cold_rmse"]**2) / 20_000)
    check(abs(pooled - row["rmse"]) <= 1e-10, "warm and cold denominators")


def check_serving(s):
    check(s.keys() == {"load_ns", "first_ns", "single", "batch", "clocks", "peak", "wall_s"}
          and all(type(s[k]) is int and s[k] >= 0 for k in ("load_ns", "first_ns", "peak"))
          and s["peak"] > 0 and s["load_ns"] > 0 and positive(s["wall_s"]) and valid_sha(s["clocks"]),
          "serving record")
    elapsed = s["load_ns"] + s["first_ns"]
    for key, n in SCHEDULE:
        t = s[key]
        check(t.keys() == {"ns", "zeros", "total"} and type(t["total"]) is int
              and t["total"] >= request_floor_ns(n, t["ns"], t["zeros"]), "request costs")
        elapsed += t["total"]
    check(elapsed <= s["wall_s"] * 1e9, "impossible serving wall")


def archive_digest(controls):
    rounded = {key: {k: round(v, 12) for k, v in r["metrics"].items()} for key, r in controls.items()}
    return fingerprint(rounded)


def validate(data, *, published=False):
    check(data.keys() == {"study", "protocol", "worker", "inputs", "python", "system", "archived", "pairs", "process"}
          and data["study"] == sha(STUDY) and data["protocol"] == sha(HERE / "protocol.md")
          and valid_sha(data["worker"]) and data["inputs"] == INPUTS, "study identity")
    if published:
        check(data["system"] == ["Darwin", "arm64"] and data["python"] == "3.12.16", "recorded environment")
    controls = data["archived"]
    task = read(STUDY)["main"]["movies"]
    check(len(controls) == len(task["runs"]) == 7 and archive_digest(controls) == ARCHIVE, "control schedule")
    for ref in task["runs"]:
        key = ref["engine"] if ref["seed"] is None else f'{ref["engine"]}-{ref["seed"]}'
        r = controls[key]
        check_metrics(r["metrics"])
        check(r.keys() == {"answers", "metrics"} and r["answers"] == ref["answers_sha256"]
              and all(abs(r["metrics"][m] - ref["metrics"][m]) <= 1e-10 for m in ("rmse", "mae")), "baseline")
    seen, elapsed = set(), 0.
    for i, (seed, pair) in enumerate(zip(SEEDS, data["pairs"], strict=True)):
        check(pair.keys() == {"seed", "runs", "user_counts"} and type(pair["seed"]) is int and pair["seed"] == seed
              and tuple(pair["runs"]) == tuple(METHODS)[::(-1 if i % 2 else 1)]
              and pair["user_counts"].keys() == {"bias", "native"}, "paired fit order")
        for counts in pair["user_counts"].values():
            check(len(counts) == 3 and all(type(n) is int and n >= 0 for n in counts)
                  and sum(counts) == 459, "per-user coverage")
        for name, row in pair["runs"].items():
            fit, k = row["fit"], METHODS[name]
            check(row.keys() == {"fit", "model", "model_bytes", "validation", "max_abs", "export_s",
                                 "scores", "probe", "metrics", "serving"}
                  and fit.keys() == {"seed", "factors", "curve", "selected", "rate", "decay", "penalty",
                                     "solver_s", "wall_s", "workspace", "peak"}
                  and all(type(fit[t]) is int for t in ("seed", "factors", "selected", "workspace"))
                  and fit["seed"] == seed and fit["factors"] == k and fit["rate"] == .01
                  and fit["decay"] == .98 and fit["penalty"] == .05, "optimizer or result fields")
            curve = fit["curve"]
            check(len(curve) == 40 and all(map(positive, curve))
                  and curve.index(min(curve)) + 1 == fit["selected"]
                  and positive(row["validation"]) and abs(min(curve) - row["validation"]) <= 1e-10
                  and type(row["max_abs"]) in (int, float) and 0 <= row["max_abs"] <= 1e-10,
                  "validation or reconstruction")
            check(fit["workspace"] == 2 * 2565 * (k + 1) * 8 + 68_000 * 4 + 40 * 8 <= 2*MIB
                  and type(fit["peak"]) is int and fit["peak"] > 0
                  and type(row["model_bytes"]) is int and row["model_bytes"] > 0
                  and positive(fit["solver_s"]) and positive(fit["wall_s"]) and fit["solver_s"] <= fit["wall_s"]
                  and positive(row["export_s"]), "fit memory or timings")
            for pin in (row["model"], row["probe"], row["scores"], row["serving"]["clocks"]):
                check(valid_sha(pin) and pin not in seen, "missing or repeated evidence")
                seen.add(pin)
            check_metrics(row["metrics"])
            check_serving(row["serving"])
            elapsed += fit["wall_s"] + row["export_s"] + row["serving"]["wall_s"]
    proc = data["process"]
    check(proc.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and all(type(proc[k]) is int for k in ("exit", "samples", "sampled_group_bytes", "minimum_free_bytes"))
          and proc["exit"] == 0 and proc["stop"] is None and positive(proc["wall_s"]) and elapsed <= proc["wall_s"] <= 902
          and proc["samples"] > 0 and 0 < proc["sampled_group_bytes"] < 768*MIB
          and proc["minimum_free_bytes"] >= 1024*MIB, "process guard")


def records(data, name):
    if name in METHODS:
        return [p["runs"][name] for p in data["pairs"]]
    if name == "linear":
        return [data["archived"]["linear"]]
    return [data["archived"][f"{name}-{seed}"] for seed in SEEDS]


def comparison(data, name):
    a, b = [[r["metrics"]["rmse"] for r in records(data, k)] for k in (name, "factors")]
    wins = sum(y < x for x, y in zip(a, b, strict=True))
    return wins, mean(b) < mean(a) and wins >= 2


def span(values):
    values = list(values)
    return f"{median(values):.3f} ({min(values):.3f}–{max(values):.3f})"


def render(data, *, published=False):
    validate(data, published=published)
    baseline = ("bias", "native")
    outcomes = [comparison(data, k) for k in baseline]
    won = all(ok for _, ok in outcomes)
    yield "# MovieLens 100K · explicit rating predictions"
    yield ""
    yield ("**The factor model beat both controls on RMSE.**" if won else
           "**The factor model missed the RMSE improvement rule.**")
    yield (f'It had lower test RMSE on {outcomes[0][0]}/3 paired seeds against biases alone and '
           f'{outcomes[1][0]}/3 against the scalar network. The [rule](protocol.md) also requires '
           "a lower three-seed mean against each. This is a known holdout.")
    yield ""
    yield "## Errors and ranking"
    yield ""
    yield "| Model | Fits | RMSE ↓ | MAE ↓ | Known item RMSE ↓ | Cold item RMSE ↓ | NDCG@10 ↑ |"
    yield "|---|---:|---:|---:|---:|---:|---:|"
    for key, label in LABELS.items():
        rows = records(data, key)
        cells = [f'{mean(r["metrics"][m] for r in rows):.6f}' for m in METRICS]
        yield f'| {label} | {len(rows)} | {" | ".join(cells)} |'
    yield ""
    yield ("The first two rows are fresh fits. The other three use the [original prediction files](../scores.md). "
           "Cells average metrics across seeds. Fit / validation / test: 68,000 / 12,000 / 20,000. "
           "All test users were known. The cold slice has only 36 ratings; the other 19,964 concern known movies. "
           "For a missing movie the new models use the fit mean plus the user bias.")
    yield ""
    for metric, label in (("known_rmse", "known movies"), ("cold_rmse", "unseen movies")):
        if all(pair["runs"]["factors"]["metrics"][metric] > pair["runs"]["bias"]["metrics"][metric]
               for pair in data["pairs"]):
            yield f"On **{label}**, the factor model had higher RMSE than biases alone on all three seeds."
            yield ""
    yield ("NDCG ranks **rated test movies only** for each user. Four or five stars count as relevant. "
           "Ties use the smaller movie ID. All 459 users count, including three with zero relevant movies. "
           "This does not measure retrieval from the full catalogue.")
    yield ""
    yield "| Seed | Epoch · bias / factors | RMSE · bias / factors / network | Users vs bias ↓ / = / ↑ | Users vs network ↓ / = / ↑ |"
    yield "|---|---:|---:|---:|---:|"
    for i, pair in enumerate(data["pairs"]):
        epochs = " / ".join(str(pair["runs"][k]["fit"]["selected"]) for k in METHODS)
        scores = " / ".join(f'{records(data, k)[i]["metrics"]["rmse"]:.6f}' for k in (*METHODS, "native"))
        counts = [" / ".join(map(str, pair["user_counts"][k])) for k in baseline]
        yield f'| {pair["seed"]} | {epochs} | {scores} | {counts[0]} | {counts[1]} |'
    yield ""
    yield ("User counts compare per-user mean squared errors: lower, equal or higher with factors. "
           "Every rating has equal weight in the main RMSE. The user counts weight every user equally.")
    yield ""
    yield "## Fresh costs"
    yield ""
    yield "| Model | Solver ms | Whole fit ms | Fit peak MiB | Model KiB | Numeric workspace KiB |"
    yield "|---|---|---|---|---|---:|"
    for k in METHODS:
        rows = records(data, k)
        cells = [span(r["fit"][m]*scale for r in rows) for m, scale in
                 (("solver_s", 1000), ("wall_s", 1000), ("peak", 1/MIB))]
        cells.append(span(r["model_bytes"]/1024 for r in rows))
        yield f'| {LABELS[k]} | {" | ".join(cells)} | {rows[0]["fit"]["workspace"]/1024:.2f} |'
    yield ""
    slowest = max((r["fit"] for k in METHODS for r in records(data, k)), key=lambda f: f["wall_s"])
    yield (f'The longest fit took {slowest["wall_s"]*1000:.3f} ms ({slowest["factors"]} factors, '
           f'seed {slowest["seed"]}). Its solver took {slowest["solver_s"]*1000:.3f} ms. '
           'The clocks do not separate the other costs of that process.')
    yield ""
    yield "| Model | Restore ms | One p95 µs | Batch-64 p95 µs | Serve peak MiB | Zero ticks · one / batch |"
    yield "|---|---|---|---|---|---:|"
    for k in METHODS:
        costs = [r["serving"] for r in records(data, k)]
        calls = ("single", "batch")
        cells = [span(c["load_ns"]/1e6 for c in costs)]
        cells.extend(span(c[m]["ns"][1]/1000 for c in costs) for m in calls)
        cells.append(span(c["peak"]/MIB for c in costs))
        zeros = " / ".join(str(sum(c[m]["zeros"] for c in costs)) for m in calls)
        yield f'| {LABELS[k]} | {" | ".join(cells)} | {zeros} |'
    yield ""
    yield (f'{" ".join(data["system"])}, Python {data["python"]}, one thread. Medians (ranges) over three seeds. '
           "Fit includes startup, mapped input, training, validation and saving JSON. Fresh serving processes "
           "timed 512 singles and 128 batches on mapped IDs after 64 warm-ups per size. Zeros are unresolved "
           "clock intervals, not free predictions. Worker peaks are separate high-water marks.")
    yield ""
    rows = [r for k in METHODS for r in records(data, k)]
    unresolved = sum(r["serving"]["single"]["zeros"] for r in rows)
    first = sum(r["serving"]["first_ns"] == 0 for r in rows)
    yield (f"The timer recorded zero for {unresolved:,} of 3,072 warm singles and {first} of six "
           "first calls. The single-call percentiles cannot resolve differences below a tick.")
    yield ""
    p = data["process"]
    yield (f'The collection took {p["wall_s"]:.3f} s. The highest sampled group RSS was '
           f'{p["sampled_group_bytes"]/MIB:.2f} MiB (samples: {p["samples"]}). '
           'Sampling can miss short peaks.')
    yield ""
    yield ("Python independently rebuilt all 192,000 validation and test scores from the six selected models "
           f'(largest absolute difference {max(r["max_abs"] for r in rows):.2g}). '
           "Each retained the earliest validation minimum. The first call and both exported batches matched "
           "the full scores exactly.")
    yield ""
    yield "[Design](protocol.md) · [Aggregates](ratings.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="check a fresh aggregate and print its report")
    args = cli.parse_args()
    if not args.input:
        check(sha(HERE / "ratings.json") == PUBLISHED, "changed published measurements")
    data = read(args.input or HERE / "ratings.json")
    text = "\n".join(render(data, published=not args.input)) + "\n"
    if args.input:
        print(text, end="")
    else:
        check(text == (HERE / "scores.md").read_text(encoding="utf-8"), "rating report drift")
        print("Verified MovieLens: six fits, seven archived controls, all slices and serving costs")
