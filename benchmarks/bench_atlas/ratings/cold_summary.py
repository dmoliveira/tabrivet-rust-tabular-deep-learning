"""Validate the MovieLens whole-item holdouts and regenerate their tables offline."""
import argparse
import math
from pathlib import Path
from statistics import mean

import summary as original
from summary import HERE, MIB, PUBLISHED, SEEDS, STUDY, check, check_serving, positive, read, sha, span, valid_sha

PROTOCOL = HERE / "cold-items.md"
COLD_STUDY = "df33b8a2871177992f8cbc3e01e0d4fbb7a245e90d1a8f299634563d50d2e5e2"
METADATA = {
    "u.genre": "9757e0d3e6b298159a80dd48eaf938114690e911e39af97a76949ef1663610bb",
    "u.item": "553841ebc7de3a0fd0d6b62a204ea30c1e651aacfb2814c7a6584ac52f2c5701",
}
BLOCKS = (
    (54369, 9551, 3916, 1300, 277), (54316, 9645, 3930, 1296, 273),
    (54660, 9656, 4013, 1300, 285), (53460, 9366, 4318, 1299, 289),
    (55195, 9782, 3823, 1293, 286), (68000, 12000, 20000, 1622, 1410),
)
# Each digest covers ordered fit rows, validation rows, fit movie tags and label-free queries.
IDS = (
    "ff4e96ca6bd909270a61dc6040a98d9aa14cbbca864c6686c1637f6255def0d2",
    "72d38f66f23ac8474ce11665ab604db079f98bcae486eb9aa0f572575930f057",
    "05c1166e22dcb3e761366a13e54d284caceed32d03e011afa8b15f7cba43aaf8",
    "15a23c7782e7fd6b0a0825821b9a439e692598930427cf3e220c15bb10703724",
    "65f5be69c0f12ebc22ae12aba17471ddee7cccdaa6ca8d3fbd0c758d5f85a0ef",
    "aaee8346c6396cb2041cc8d3ee70b1391e190704033408d3ef4d8967951bf2ed",
)
LABELS = {"user": "User only", "global": "Global genres", "personal": "Personal genres"}
CONTROLS = ("user", "global")


def schedule(block, j):
    if block == 5:
        return ()
    return ("user", "personal") if (block+j) % 2 == 0 else ("personal", "user")


def nonnegative(v):
    return type(v) in (int, float) and 0 <= v < math.inf


def metrics(rows, n, movies):
    check(rows.keys() == LABELS.keys(), "prediction variants")
    for r in rows.values():
        check(r.keys() == {"rmse", "mae", "movie_mse"} and all(map(nonnegative, r.values()))
              and r["mae"] <= r["rmse"] + 1e-12, "rating errors")
        # Each movie has at least one rating; at most n - movies + 1.
        equal = r["movie_mse"] * movies
        total = r["rmse"]**2 * n
        check(equal - 1e-8 <= total <= equal*(n-movies+1) + 1e-8, "movie and rating totals")


def validate_fit(fit, block, j):
    n, _, _, items, _ = BLOCKS[block]
    check(fit.keys() == {"seed", "factors", "rate", "penalty", "decay", "prior", "curve", "selected",
                         "workspace", "tag_workspace", "wall_s", "solver_s", "tags_s", "peak"}
          and all(type(fit[k]) is int for k in ("seed", "factors", "workspace", "tag_workspace", "selected", "peak"))
          and (fit["seed"], fit["factors"], fit["rate"], fit["decay"], fit["penalty"], fit["prior"])
          == (SEEDS[j], 24, .01, .98, .05, 10.), "optimizer settings or fit order")
    curve = fit["curve"]
    check(isinstance(curve, list) and len(curve) == 40 and all(map(positive, curve))
          and fit["selected"] == curve.index(min(curve))+1, "checkpoint")
    check(0 < fit["peak"] < 768*MIB
          and fit["workspace"] == (943+items)*25*16 + n*4 + 40*8 <= 2*MIB
          and fit["tag_workspace"] == 944*20*12 <= 512*1024
          and all(positive(fit[k]) for k in ("wall_s", "solver_s", "tags_s"))
          and fit["solver_s"] + fit["tags_s"] <= fit["wall_s"], "fit time or memory")


def validate(data):
    previous = HERE / "ratings.json"
    check(data.keys() == {"protocol", "study", "original", "metadata", "worker", "python", "system",
                          "blocks", "pooled", "process"}
          and data["protocol"] == sha(PROTOCOL) and data["study"] == sha(STUDY)
          and data["original"] == sha(previous) == PUBLISHED and data["metadata"] == METADATA
          and isinstance(data["worker"], str) and valid_sha(data["worker"]), "protocol and files")
    old = read(previous)
    original.validate(old, published=True)
    check(data["system"] == old["system"] and data["python"] == old["python"]
          and isinstance(data["blocks"], list) and len(data["blocks"]) == 6
          and isinstance(data["pooled"], list) and len(data["pooled"]) == 3, "runtime or coverage")
    seen = {r["serving"]["clocks"] for p in old["pairs"] for r in p["runs"].values()}

    def unique(digest):
        check(isinstance(digest, str) and valid_sha(digest) and digest not in seen,
              "invalid or repeated evidence")
        seen.add(digest)

    elapsed = 0.
    for b, block in enumerate(data["blocks"]):
        check(block.keys() == {"inputs", "runs"} and block["inputs"] == IDS[b]
              and isinstance(block["runs"], list) and len(block["runs"]) == 3, "fold inputs or seeds")
        for j, row in enumerate(block["runs"]):
            fit = row["fit"]
            validate_fit(fit, b, j)
            check(row.keys() == {"fit", "saved", "export_s", "validation", "max_abs", "tag_abs",
                                 "scores", "original", "serving", "metrics"}
                  and row["saved"].keys() == {"model", "tags"} and positive(row["export_s"])
                  and all(nonnegative(row[k]) and row[k] <= 1e-10 for k in ("max_abs", "tag_abs"))
                  and positive(row["validation"]) and abs(row["validation"]-min(fit["curve"])) <= 1e-10,
                  "export or reconstruction")
            elapsed += fit["wall_s"] + row["export_s"]
            for saved in row["saved"].values():
                check(isinstance(saved, list) and len(saved) == 2
                      and type(saved[1]) is int and saved[1] > 0, "saved bytes")
                unique(saved[0])
            unique(row["scores"])
            unique(row["original"])
            if b == 5:
                archive = old["pairs"][j]["runs"]["factors"]
                check(row["saved"]["model"] == [archive["model"], archive["model_bytes"]]
                      and row["original"] == archive["scores"] and fit["curve"] == archive["fit"]["curve"]
                      and abs(row["metrics"]["user"]["rmse"] - archive["metrics"]["cold_rmse"]) <= 1e-10,
                      "ordinary factor fit or cold slice changed")
                metrics(row["metrics"], 36, 36)
            else:
                metrics(row["metrics"], BLOCKS[b][2], BLOCKS[b][4])
            check(tuple(row["serving"]) == schedule(b, j), "serving order")
            for run in row["serving"].values():
                check(run.keys() == {"cost", "series", "probe"} and isinstance(run["series"], list)
                      and len(run["series"]) == 2, "probe or series")
                cost = run["cost"]
                for pin in [run["probe"], cost["clocks"], *run["series"]]:
                    unique(pin)
                check_serving(cost)
                check(cost["peak"] < 768*MIB, "worker peak")
                elapsed += cost["wall_s"]
    for j, pool in enumerate(data["pooled"]):
        check(pool.keys() == {"users", "metrics"} and pool["users"].keys() == set(CONTROLS),
              "pooled comparisons")
        for counts in pool["users"].values():
            check(isinstance(counts, list) and len(counts) == 3 and all(type(x) is int and x >= 0 for x in counts)
                  and sum(counts) == 459, "test users")
        metrics(pool["metrics"], 20_000, 1410)
        for key, row in pool["metrics"].items():
            split = [block["runs"][j]["metrics"][key] for block in data["blocks"][:5]]
            for name, power, index in (("rmse", 2, 2), ("mae", 1, 2), ("movie_mse", 1, 4)):
                weights = [shape[index] for shape in BLOCKS[:5]]
                avg = math.fsum(r[name]**power*w for r, w in zip(split, weights, strict=True))/sum(weights)
                check(abs(avg-row[name]**power) <= 1e-10, "pooled denominator or errors")
    p = data["process"]
    check(p.keys() == {"exit", "stop", "wall_s", "samples", "sampled_group_bytes", "minimum_free_bytes"}
          and all(type(p[k]) is int for k in ("exit", "samples", "sampled_group_bytes", "minimum_free_bytes"))
          and p["exit"] == 0 and p["stop"] is None and positive(p["wall_s"]) and elapsed <= p["wall_s"] <= 902
          and p["samples"] > 0 and 0 < p["sampled_group_bytes"] < 768*MIB
          and p["minimum_free_bytes"] >= 1024*MIB, "process guard")


def average(rows, key, field="rmse"):
    return mean(r["metrics"][key][field] for r in rows)


def comparison(data, key):
    pooled = data["pooled"]
    seeds = sum(v["metrics"]["personal"]["rmse"] < v["metrics"][key]["rmse"] for v in pooled)
    blocks = sum(average(b["runs"], "personal") < average(b["runs"], key) for b in data["blocks"][:5])
    return seeds, blocks, seeds >= 2 and blocks >= 4 and average(pooled, "personal") < average(pooled, key)


def ordinary(runs):
    """Recombine squared errors within a seed, then average the three RMSEs."""
    factors = original.records(read(HERE / "ratings.json"), "factors")
    known = [19_964*r["metrics"]["known_rmse"]**2 for r in factors]
    for key in LABELS:
        yield mean(math.sqrt((base + 36*r["metrics"][key]["rmse"]**2) / 20_000)
                   for base, r in zip(known, runs, strict=True))


def render(data):
    validate(data)
    blocks, pools = data["blocks"], data["pooled"]
    results = [comparison(data, k) for k in CONTROLS]
    yield "# MovieLens 100K · predicting ratings for unseen movies"
    yield ""
    yield ("**Personal genres beat both controls on blocked RMSE.**" if all(r[2] for r in results) else
           "**Personal genres missed the blocked RMSE rule.**")
    yield ("Each movie was absent from both fit and validation in the block where it was scored. "
           "The five blocks cover 20,000 ratings of 1,410 movies by 459 users per seed. "
           "The training sets overlap. These are known ratings, not a catalogue retrieval test.")
    yield ""
    yield "| Method | Pooled RMSE ↓ | MAE ↓ | Equal-movie MSE ↓ | Ordinary cold RMSE ↓ |"
    yield "|---|---:|---:|---:|---:|"
    for k, name in LABELS.items():
        cells = [average(pools, k, field) for field in ("rmse", "mae", "movie_mse")]
        cells.append(average(blocks[5]["runs"], k))
        yield f'| {name} | ' + " | ".join(f"{v:.6f}" for v in cells) + " |"
    yield ""
    yield ("Cells average three seed scores. Pooled errors count each rating once. Equal-movie MSE "
           "weights each movie equally. The last column uses the original split: just 36 ratings "
           "of 36 unseen movies from 15 users. The other 19,964 predictions were byte-identical "
           "to the [original factor scores](scores.md) on each seed.")
    yield ""
    user, global_tags, personal = ordinary(blocks[5]["runs"])
    yield (f"Across all 20,000 ratings on the **ordinary split**, mean RMSE was {user:.6f} with the "
           f"user fallback, {global_tags:.6f} with global genres and {personal:.6f} with personal genres. "
           "Only 0.18% of the ratings used the fallback.")
    yield ""
    yield "## Personal genres versus each control"
    yield ""
    yield "| Control | Seeds won | Blocks won | Lower / tied / higher user MSE (42 · 7 · 123) |"
    yield "|---|---:|---:|---|"
    for key, (seeds, wins, _) in zip(CONTROLS, results, strict=True):
        users = " · ".join(" / ".join(map(str, p["users"][key])) for p in pools)
        yield f"| {LABELS[key]} | {seeds}/3 | {wins}/5 | {users} |"
    yield ""
    yield ("The [rule](cold-items.md#decision) requires lower mean pooled RMSE and at least two seed "
           "and four block wins against each control. Block wins compare mean RMSE across seeds. "
           "The ordinary cold slice is descriptive only.")
    yield ""
    yield "| Block | Test ratings | User only ↓ | Global genres ↓ | Personal genres ↓ |"
    yield "|---|---:|---:|---:|---:|"
    for b, block in enumerate(blocks[:5]):
        values = " | ".join(f'{average(block["runs"], k):.6f}' for k in LABELS)
        yield f"| {b} | {BLOCKS[b][2]:,} | {values} |"
    yield ""
    yield "## Cost on the five held-out blocks"
    yield ""
    yield ("Median (range) over 15 fits or serving processes per method. Fit includes training, validation, "
           "computing both kinds of genre offsets and saving both models. Serving uses mapped inputs, "
           "loading either the factor model or the standalone genre table.")
    yield ""
    rows = [r for block in blocks[:5] for r in block["runs"]]
    yield "| Whole fit ms | Factor fit ms | Genre table ms | Fit peak MiB |"
    yield "|---:|---:|---:|---:|"
    fields = (("wall_s", 1000), ("solver_s", 1000), ("tags_s", 1000), ("peak", 1/MIB))
    yield "| " + " | ".join(span(r["fit"][k]*scale for r in rows) for k, scale in fields) + " |"
    yield ""
    yield "| Method | Saved KiB | Load + first µs | Single p95 µs | Batch-64 p95 µs | Serve peak MiB |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key, file in (("user", "model"), ("personal", "tags")):
        costs = [r["serving"][key]["cost"] for r in rows]
        cells = [span(r["saved"][file][1]/1024 for r in rows),
                 span((c["load_ns"]+c["first_ns"])/1000 for c in costs)]
        cells.extend(span(c[k]["ns"][1]/1000 for c in costs) for k in ("single", "batch"))
        cells.append(span(c["peak"]/MIB for c in costs))
        yield f'| {LABELS[key]} | {" | ".join(cells)} |'
    yield ""
    costs = [x["cost"] for r in rows for x in r["serving"].values()]
    single, batch = [sum(c[k]["zeros"] for c in costs) for k in ("single", "batch")]
    first = sum(c["first_ns"] == 0 for c in costs)
    yield (f"After 64 warm-ups per size, {single:,} of 15,360 singles and {batch:,} of 3,840 batches "
           f"took zero ticks, as did {first} of 30 first calls. Nearest ranks include unresolved intervals. "
           "All p95s resolved. Differences below a timer tick are not measurable.")
    yield ""
    p = data["process"]
    yield (f'The full collection, including the ordinary split, took {p["wall_s"]:.3f} s. '
           f'The largest process-group sample was {p["sampled_group_bytes"]/MIB:.2f} MiB. '
           f'One thread, {" ".join(data["system"])}, Python {data["python"]}.')
    yield ""
    yield "[Protocol](cold-items.md) · [Measurements](cold-items.json) · [Reproduction](README.md)"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path)
    args = cli.parse_args()
    if not args.input:
        check(sha(HERE / "cold-items.json") == COLD_STUDY, "changed published cold-item measurements")
    text = "\n".join(render(read(args.input or HERE / "cold-items.json"))) + "\n"
    if args.input:
        print(text, end="")
    else:
        check(text == (HERE / "cold-items-scores.md").read_text(encoding="utf-8"), "stale cold-item report")
        print("Verified five held-out movie blocks and the ordinary cold slice")
