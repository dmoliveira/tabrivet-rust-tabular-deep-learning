"""Verify the paired validation collection and generate the adoption decision."""
import argparse
from pathlib import Path
import re
from statistics import median

from build import BASE, HERE, SIDES, TOOLS, check, sha
from replay import cases, read

KERNELS = {
    "generic": "4ea89f1f48c9af4dd8860506149624d38d70b61924cc4980d3c6274f09eddccf",
    "fixed": "22c7ad5158051c03d3309569f6323ceb6b8bd759a1c078a53b65b23de357b95c",
}


def validate(data):
    builds = data["builds"]
    check(builds.keys() == KERNELS.keys(), "expected two builds")
    for side, info in builds.items():
        check(info["kernel"] == KERNELS[side] and info["revision"] == BASE
              and info["protocol"] == sha(HERE / "protocol.md")
              and info["tests"] == "5fb2587ff8f8163cedb03eae959932f1952b53a0699a5d599241ce22ce9cbcd4"
              and info["guard"] == "609fdf8b3b52b61b36857b95a65b3ffa3c2a283cdd654eed5340867acffcc910"
              and info["rust"] == builds["generic"]["rust"]
              and "host: aarch64-apple-darwin" in info["rust"] and "release: 1.100.1" in info["rust"]
              and all(re.fullmatch("[0-9a-f]{64}", info["tools"][tool]) for tool in TOOLS),
              "source, worker or compiler drift")
    check(all(builds["generic"]["tools"][k] != builds["fixed"]["tools"][k] for k in TOOLS),
          "identical binaries")
    hidden = {}
    for c, expected in zip(data["cases"], cases(), strict=True):
        check(all(c[k] == v for k, v in expected.items()), "wrong model, request or output")
        check(re.fullmatch("[0-9a-f]{64}", c["hidden"]) and
              hidden.setdefault(c["task"], c["hidden"]) == c["hidden"], "hidden vector drift")
        h = c["heap"]
        check(h["allocations"] == h["frees"] > 0 and h["reallocations"] >= 0
              and h["allocated_bytes"] == h["freed_bytes"] > 0, "unbalanced allocations")
        check(len(c["outer"]) == len(c["latency"]) == 7, "expected warm-up plus six pairs")
        for n, (outer, latency) in enumerate(zip(c["outer"], c["latency"])):
            check(tuple(outer) == tuple(latency) == (SIDES if n in (0, 1, 3, 5) else SIDES[::-1]),
                  "wrong pair order")
            for side in SIDES:
                elapsed, wall, rss = outer[side]
                p50, p95, p99 = latency[side]
                check(0 < elapsed < wall and rss > 0 and 0 < p50 <= p95 <= p99, "timer or memory")


def change(case, clock, col):
    # All six pairs have the same denominator (requests per process).
    pairs = [(pair["generic"][col], pair["fixed"][col]) for pair in case[clock][1:]]
    before, after = map(median, zip(*pairs))
    delta = median(b - a for a, b in pairs)
    return before, after, delta, 100 * delta / before, sum(b < a for a, b in pairs)


def report(data):
    validate(data)
    rows = data["cases"]
    primary, qualified, blocked, tails = False, 0, [], []
    table = ["| File · input | Cap | Warm µs · Generic → Fixed | Faster / 6 | Warm Δ | p95 µs · Generic → Fixed | p95 Δ | p99 Δ | Peak Δ KiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, c in enumerate(rows):
        a, b, _, warm, wins = change(c, "outer", 0)
        p, q, _, p95, _ = change(c, "latency", 1)
        p99 = change(c, "latency", 2)[3]
        peak = change(c, "outer", 2)[2]
        fmt, cap = c["output"]["format"], c["output"]["batch"]
        label = c["task"].title() + " · " + dict(csr="CSR", dense="Dense", embeddings="Cached")[fmt]
        scale = c["calls"] * 1000
        table.append(f"| {label} | {cap} | {a/scale:.3f} → {b/scale:.3f} | {wins} | {warm:+.2f}% "
                     f"| {p/1000:.3f} → {q/1000:.3f} | {p95:+.2f}% | {p99:+.2f}% | {peak/1024:+.1f} |")
        if p99 > 5:
            tails.append(f"{label} {cap}")
        if i == 0:
            primary = warm <= -10 and p95 <= -10 and wins >= 5 and p99 <= 5
        if fmt != "embeddings":
            qualified += int(wins >= 5 and warm <= -5)
            if warm > 5 or p95 > 5 or peak > 2**20:
                blocked.append(f"{label} {cap}")
    keep = primary and qualified >= 12 and not blocked
    yield "# Width 64 · paired CPU measurements"
    yield ""
    yield f'**{"Adopt Fixed" if keep else "Keep Generic"}.** Concrete Dense 64 {"passed" if primary else "missed"}'
    yield f"the [primary rule](protocol.md). {qualified} of 16 affected cases met the warm-time rule."
    yield f'Cases exceeding the warm, p95 or peak limit: {", ".join(blocked) or "none"}.'
    yield f'Paired p99 increases above 5%, including controls: {", ".join(tails) or "none"}.'
    yield ""
    yield "Apple M5 Pro, Rust 1.100.1, one thread. Same seed-42 validation rows and model on both sides."
    yield "Lower time and peak RSS are better. Δ uses the median of six paired differences;"
    yield "percentages divide that by the Generic median. The two side medians may come from"
    yield "different pairs. The cap includes a short last batch where needed. Cached controls"
    yield "run just the output head on previously computed embeddings."
    yield ""
    yield from table
    yield ""
    calls = 12 * sum(c["calls"] for c in rows)
    predictions = 12 * sum(c["passes"] * c["output"]["rows"] for c in rows)
    yield f"Per clock: {calls:,} measured requests and {predictions:,} rows. Each process"
    yield "verified the full validation CSV digest. Across all 40 allocation probes both"
    yield "builds matched on hidden bits, predictions, heap requests and allocated bytes."
    yield "See [per-round measurements](results.json) and the [replay guide](README.md)."


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="print the table for another replay")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    text = "\n".join(report(read(args.input or HERE / "results.json"))) + "\n"
    table = HERE / "scores.md"
    if args.input:
        print(text, end="")
    elif args.write:
        table.write_text(text, encoding="utf-8")
    else:
        check(table.read_text(encoding="utf-8") == text, "stale width 64 report")
        print(text.splitlines()[2])
