"""Build the Pages comparison from verified public reports, without fitting or reading datasets."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from companions import published_tracks
from cycle_report import MIB, archive
from cycles.durations import attempt_times
from cycles.engines import COLUMNS, SPLITS
from cycles.higgs_replay import pilot_layout
from cycles.trends import summarize
from evidence import SEEDS, check, read
from report import METRICS, NAMES, observations, wins

OUTPUT = HERE.parents[2] / "docs/benchmarks/progress.json"
MEMORY = HERE.parents[2] / "docs/assets/atlas-memory.svg"


def memory_chart():
    """Paired studies have different scopes from the dashboard's whole-job samples."""
    cases = [
        ("M5", "Python evaluation", HERE.parents[1] / "atlas_temporal/m5-memory.json",
         "worker", ("original", "blocked"), "peak_rss_mib", 1, "scores", 3),
        ("Fashion-MNIST", "Python input reader", HERE / "fashion.json",
         "method", ("original", "byte"), "peak_bytes", MIB, "split", 4),
        ("HIGGS", "Rust online classifier", HERE.parents[1] / "atlas_higgs/layout.json",
         "method", ("csr", "dense"), "peak_rss_bytes", MIB, "predictions_sha256", 4),
    ]
    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 332" role="img" aria-labelledby="title">'
    yield '<title id="title">Median peak resident memory in separate paired studies, MiB</title>'
    yield '<rect width="760" height="332" rx="16" fill="#102529"/>'
    yield '<g font-family="system-ui,sans-serif" fill="#f2f5ee" font-size="18">'
    yield '<text x="24" y="37" font-size="22" font-weight="650">Median peak RAM · MiB</text>'
    yield '<text x="485" y="37" fill="#ffab72">■ Before</text><text x="620" y="37" fill="#86e2bc">■ After</text>'
    for i, (name, phase, path, key, methods, field, scale, digest, count) in enumerate(cases):
        rows = [r for r in read(path)["trials"] if r["pair"] != 0]
        check(len(rows) == 2 * count and len({r[digest] for r in rows}) == 1, f"{name}: unmatched output")
        y = 90 + 90 * i
        yield f'<text x="24" y="{y}" font-weight="650">{name}</text>'
        yield f'<text x="24" y="{y+24}" fill="#aec3c2" font-size="16">{phase}</text>'
        for j, (method, color) in enumerate(zip(methods, ("#ffab72", "#86e2bc"), strict=True)):
            trials = [r for r in rows if r[key] == method]
            check(sorted(r["pair"] for r in trials) == list(range(1, count+1)), f"{name}: pair coverage")
            peak = median(r[field] for r in trials) / scale
            check(0 < peak <= 3500, f"{name}: outside memory chart scale")
            top = y - 18 + 26 * j
            yield f'<rect x="212" y="{top}" width="{430*peak/3500:.2f}" height="16" rx="3" fill="{color}"/>'
            yield f'<text x="734" y="{top+15}" text-anchor="end" fill="{color}">{peak:,.2f}</text>'
    yield "</g></svg>"


def split_info(key, task):
    return dict(id=key, name=NAMES[key], metric=METRICS[task["primary"]],
                rows=[task["partitions"][p]["rows"] for p in ("fit", "valid", "test")],
                split=task["outer"], seeds=[r["seed"] for r in task["runs"] if r["engine"] == "native"])


def measurements(task, seeds, cpu):
    """Use exactly the centers in engines.md. Never rank costs rounded for display."""
    rows = {r["engine"]: r for r in observations(task)}
    result = {}
    for engine in ("native", "tree", "linear"):
        runs = [r for r in task["runs"] if r["engine"] == engine]
        check([r["seed"] for r in runs] == ([None] if engine == "linear" else seeds), "changed seeds")
        row = rows[engine]
        fit, train, single, batch, serve = (row["center"][i] for i in COLUMNS)
        seconds = median(sum(r["fit"]["cpu_s"].values()) for r in runs) if cpu else None
        check(min(fit, train, single, batch, serve) > 0 and (not cpu or seconds > 0),
              "nonpositive cost on a logarithmic scale")
        result[engine] = dict(score=row["center"][0], fit=fit, cpu=seconds, train=train,
                              single=single, batch=batch, serve=serve, probe=row["flagged"])
    result["seedWins"] = wins(task, rows["native"], rows["tree"])
    return result


def snapshot(label, data, base, prior, splits):
    jobs, manifest = data["processes"], data["manifest"]
    changes, other, flags = summarize(data, base, prior)
    native = sum(k[2] in ("native", "ramps") for k in flags)
    main, follow, companions, total, failed, _, _, window = attempt_times(data)
    fits = sum(len(t["runs"]) for group in ("main", "followup") for t in data[group].values())
    check(len(jobs) == 58 and fits == 227 and set(data["main"]) == set(SPLITS), "incomplete pass")
    cpu = "fit_cpu" in manifest
    memory = {k: jobs[k]["sampled_group_bytes"] / MIB if jobs[k]["samples"] else None
              for k in ("pilot", "dense", "fashion", "m5")}
    memory["worker"] = data["companions"]["pilot"]["engines"]["tabrivet"]["peak_rss_bytes"] / MIB
    return dict(id=label, revision=manifest["revision"], date=min(p["started"] for p in jobs.values())[:10],
                jobs=len(jobs), fits=fits, cpu=cpu, retries=sum(map(len, data["failures"].values())),
                changes=dict(zip(("models", "checkpoints", "predictions", "metrics"), changes, strict=True),
                             companions=other),
                flags=dict(native=native, references=len(flags) - native),
                seconds=dict(main=main, followup=follow, companions=companions, successful=total,
                             failed=failed, window=window),
                memory=memory, layout=pilot_layout(manifest),
                results={s["id"]: measurements(data["main"][s["id"]], s["seeds"], cpu) for s in splits})


def render():
    base = read(HERE.parent / "results.json")
    prior = published_tracks()
    files = sorted(HERE.glob("[0-9][0-9][0-9].json"))
    check(files and [p.stem for p in files] == [f"{i:03}" for i in range(1, len(files)+1)], "pass numbering")
    splits = [split_info(k, base["main"][k]) for k in SPLITS]
    check(len(splits) == 34 and all(s["seeds"] in (SEEDS, SEEDS[:1]) for s in splits), "main schedule")
    passes = [snapshot(label, data, base, prior, splits) for label, data in archive(files, base)]
    # One line per split, so additions and corrections are visible in a diff.
    def encode(row):
        return json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    blocks = []
    for record in passes:
        results = record.pop("results")
        lines = ",\n".join(f'{encode(k)}:{encode(v)}' for k, v in results.items())
        blocks.append(encode(record)[:-1] + ',"results":{\n' + lines + "\n}}")
    return ('{"splits":[\n' + ",\n".join(map(encode, splits)) + '\n],"passes":[\n'
            + ",\n".join(blocks) + "\n]}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the published aggregate")
    args = parser.parse_args()
    text = render()
    for path, content in ((OUTPUT, text), (MEMORY, "\n".join(memory_chart()) + "\n")):
        if args.write:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content.encode())
        check(path.read_bytes() == content.encode(), f"{path.name}: run cycles/progress.py --write")
    dashboard = json.loads(text)
    print(f'Verified {len(dashboard["passes"])} passes × {len(dashboard["splits"])} main splits × 3 engines')
