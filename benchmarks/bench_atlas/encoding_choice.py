"""Replay the tuner's validation-only rule on the original numeric encoding pairs."""
import argparse
import math
from typing import NamedTuple

from evidence import BASE, HERE, RAMPS, SEEDS, check, read, sha, validate
from report import METRICS, NAMES, detail, observations, score, wins

ENCODINGS = ("native", "ramps")
LABELS = {"native": "Scalar", "ramps": "Ramps"}


class Choice(NamedTuple):
    encoding: str
    means: tuple
    ramp_wins: int
    flips: int


def choose(scalar, ramps):
    """Only validation losses reach this function. Preserve Rust's f64 sum order."""
    pairs = list(zip(scalar, ramps, strict=True))
    check(len(pairs) == 3 and all(type(x) in (float, int) and 0 <= x < math.inf
                                  for pair in pairs for x in pair), "paired validation losses")

    def compare(rows):
        a = b = 0.
        for x, y in rows:
            a += x
            b += y
        means = a / len(rows), b / len(rows)
        return ("ramps" if means[1] < means[0] else "native"), means

    winner, means = compare(pairs)
    flips = sum(compare(pairs[:i] + pairs[i+1:])[0] != winner for i in range(len(pairs)))
    return Choice(winner, means, sum(y < x for x, y in pairs), flips)


def select(task):
    loss = "log_loss" if task["classes"] else "rmse"
    losses = []
    for engine in ENCODINGS:
        runs = [r for r in task["runs"] if r["engine"] == engine]
        check([r["seed"] for r in runs] == SEEDS, "missing or reordered validation seeds")
        losses.append([r["fit"]["validation"][loss] for r in runs])
    return choose(*losses)


def gain(task, selected, other):
    count = wins(task, selected, other)
    a, b = selected["center"][0], other["center"][0]
    better = a > b if METRICS[task["primary"]].endswith("↑") else a < b
    return better and count >= 2, count


def budget(rows):
    return math.fsum(row[3] for row in rows), max(row[4] for row in rows)


def render(main):
    tasks = {k: main[k] for k in BASE if k in RAMPS}
    choices = {k: select(t) for k, t in tasks.items()}
    results = {k: {row["engine"]: row for row in observations(t)} for k, t in tasks.items()}
    selected = {k: results[k][choice.encoding] for k, choice in choices.items()}
    gains = {k: [gain(t, selected[k], results[k][e]) for e in ("native", "tree")]
             for k, t in tasks.items()}
    tree_leads = [NAMES[k] for k, pair in gains.items() if pair[1][0]]
    yield "# Choosing scalar inputs or ramps on validation"
    yield ""
    yield ("[Selection rule](encoding-choice.md) · [Original fits](results.json) · "
           "[Splits and costs](../bench-atlas-protocol.md)")
    yield ""
    yield (f"Validation picked ramps on **{sum(c.encoding == 'ramps' for c in choices.values())} "
           f"of {len(tasks)} splits**. The choice beat scalar inputs on "
           f"**{sum(pair[0][0] for pair in gains.values())}** and XGBoost on "
           f"**{len(tree_leads)}** ({', '.join(tree_leads) or 'none'}). "
           "A gain requires a better test mean and wins on at least two matched seeds.")
    yield ""
    yield ("Every split chose the same encoding, so this replay cannot show whether validation "
           "would protect against a harmful switch. The tests were already known. The two "
           "Concrete splits share rows.")
    yield ""
    yield "## What did validation pick?"
    yield ""
    yield ("Compare the mean loss at the selected checkpoints for seeds 42, 7 and 123. "
           "Lower wins; ties keep scalar inputs. A flip means dropping one seed changes the "
           "choice. These checks reuse the same validation rows.")
    yield ""
    yield "| Split | Fit / validation / test | Loss ↓ | Scalar | Ramps | Ramp wins | Choice | Flips |"
    yield "|---|---:|---|---:|---:|---:|---|---:|"
    for k, t in tasks.items():
        c = choices[k]
        counts = " / ".join(f'{t["partitions"][p]["rows"]:,}' for p in ("fit", "valid", "test"))
        loss = "Log loss" if t["classes"] else "RMSE"
        yield (f"| {NAMES[k]} | {counts} | {loss} | {score(c.means[0])} | {score(c.means[1])} | "
               f"{c.ramp_wins}/3 | {LABELS[c.encoding]} | {c.flips}/3 |")
    yield ""
    yield "## How often did that choice win on test?"
    yield ""
    yield ("Mean ± population SD over the three fits. XGBoost 3.4.1 used the same seeds. "
           "The sklearn 1.8.0 ridge control ran once. The last two columns show the "
           "selected encoding’s paired wins; **bold** counts also meet the gain rule.")
    yield ""
    yield "| Split | Metric | Scalar | Ramps | XGBoost | sklearn | vs scalar | vs XGBoost |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for k, t in tasks.items():
        cells = " | ".join(detail(results[k][e]) for e in (*ENCODINGS, "tree", "linear"))
        counts = " | ".join(f"**{n}/3**" if ok else f"{n}/3" for ok, n in gains[k])
        yield f'| {NAMES[k]} | {METRICS[t["primary"]]} | {cells} | {counts} |'
    yield ""
    yield ("On random Concrete, the lower mean RMSE hides two losses to XGBoost. "
           "On Bike the search used RMSE but the test measures MAE; on Bank it used "
           "log loss but the test measures average precision.")
    yield ""
    yield "## What did the search cost?"
    yield ""
    yield ("Sum the original single-thread fit walls, including CSV scans and checkpoint writes. "
           "RSS is the largest trainer peak, not the sum. These fits ran in separate processes; "
           "the totals do not time the `tune` command.")
    yield ""
    yield "| Split | Scalar · 3 fits (s) | Search · 6 fits (s) | Extra s | Scalar MiB | Search MiB |"
    yield "|---|---:|---:|---:|---:|---:|"
    for k, rows in results.items():
        scalar = rows["native"]["values"]
        a, x = budget(scalar)
        b, y = budget(scalar + rows["ramps"]["values"])
        yield f"| {NAMES[k]} | {a:.3f} | {b:.3f} | {b-a:.3f} | {x:.2f} | {y:.2f} |"
    yield ""
    yield "## Which model would ship?"
    yield ""
    yield ("Use seed **42**, the first listed seed, for both columns. Each pair reads "
           "**scalar → selected**. Times are warm p95 per encoded request over 512 singles "
           "and 128 batches. Lower cost is better. Each model ran in its own process on a shared host.")
    yield ""
    yield "| Split | Test score | File KiB | Serve MiB | 1 row µs | 64 rows µs |"
    yield "|---|---:|---:|---:|---:|---:|"
    for k, row in selected.items():
        a, b = results[k]["native"]["values"][0], row["values"][0]
        costs = " | ".join(f"{a[i]:.3f} → {b[i]:.3f}" for i in (6, 5, 10, 13))
        yield f"| {NAMES[k]} | {score(a[0])} → {score(b[0])} | {costs} |"
    yield ""
    yield ("Forest Cover gained accuracy at the cost of a larger model and more than "
           "twice the batch p95. All six batch p95 values rose. These are observations "
           "from the original study, not paired latency replays.")
    yield ""
    yield "Check this analysis from the repository root:"
    yield ""
    yield "```sh"
    yield "python3 -B benchmarks/bench_atlas/encoding_choice.py"
    yield "```"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    study = HERE / "results.json"
    check(sha(study) == "239d6a647a3e1db85bfdfea267a1ef3a532dbdf93fc76368d68bda803471f467"
          and sha(HERE / "encoding-choice.md") == "60e001e26f12e438c1a05f6fb79192ac955379ffe0889ad089eb544eedea17e9",
          "original study or selection protocol changed")
    data = read(study)
    validate(data)
    text = "\n".join(render(data["main"])) + "\n"
    path = HERE / "encoding-choice-scores.md"
    if args.write:
        path.write_text(text, encoding="utf-8")
    check(path.read_text(encoding="utf-8") == text, "stale encoding decisions")
    print(path.name, "verified")
