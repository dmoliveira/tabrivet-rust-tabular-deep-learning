"""Offline checks for paired errors on the expanded test tables."""
from math import isclose, isfinite
from statistics import mean

from evidence import HERE, SEEDS, VERSIONS, check, read, sha
from report import TEST_UNITS
from sensitivity_report import DRAWS

PAIRS = {ref: ("ramps", ref) for ref in ("scalar", *VERSIONS)}
PAIRS.update(upgrade=("3.4.1", "3.2.0"), control=("scalar", "3.4.1"))


def inputs():
    return {name: sha(HERE / name) for name in
            ("stability.md", "sensitivity.md", "sensitivity.json", "results.json", "combined.json")}


def validate(data, deployments):
    old = read(HERE / "sensitivity.json")
    check(data["inputs"] == inputs() and data["draws"] == old["draws"] == DRAWS
          and data["numpy"] == old["numpy"] == "2.3.5" and list(data["tasks"]) == list(deployments),
          "stability inputs or schedule")
    for name, models in deployments.items():
        result, prior = data["tasks"][name], old["tasks"][name]
        count = result["units"]
        check(count == prior["units"] > 1 and list(result["equal"]) == list(models)
              and list(result["pairs"]) == list(PAIRS), "test units or comparisons")
        scores = {}
        for key, rows in models.items():
            check([r["seed"] for r in rows] == SEEDS, "deployment order")
            scores[key] = mean(r["metrics"]["rmse"] for r in rows)
            equal = result["equal"][key]
            check(len(equal) == len(SEEDS) and all(0 < n < float("inf") for n in equal), "equal unit scores")
        for key, (candidate, ref) in PAIRS.items():
            pair = result["pairs"][key]
            diff, lost = pair["gap"], pair["lost"]
            low, high = pair["omission"]
            left, right = pair["middle"]
            check(isclose(diff, scores[ref] - scores[candidate], abs_tol=1e-10, rel_tol=0)
                  and all(map(isfinite, (left, right, low, high))) and left <= right and low <= high,
                  "paired RMSE differences")
            check(type(lost) is int and 0 <= lost <= count and diff != 0
                  and (lost == 0) == (low > 0 if diff > 0 else high < 0)
                  and (lost == count) == (high <= 0 if diff > 0 else low >= 0), "omission count")
        control = result["pairs"]["control"]
        check(all(abs(x - y) <= 1e-9 for x, y in zip(
            [control["gap"], *control["middle"]], prior["pairs"]["expanded-expanded_tree"], strict=True)),
            "draws do not reproduce the earlier scalar comparison")


def ranges(result, name):
    return dict(unit=TEST_UNITS[name], count=result["units"], draws=DRAWS,
                gaps={key: [p["gap"], *p["middle"]] for key, p in result["pairs"].items()
                      if PAIRS[key][0] == "ramps"})


def report(data, view, labels):
    yield ""
    yield "## How much does the test mix matter?"
    yield ""
    yield "[Method](stability.md) · [Aggregate checks](stability.json) · [Replay](README.md#vary-the-expanded-test-sample)"
    yield ""
    yield "**Positive favors the first model**: the second model’s mean RMSE minus the first’s."
    yield "Each pair uses the same test units and three seeds. A unit is one mixture at"
    yield "all its recorded ages, or a quarter-degree tile on Housing’s random test."
    yield "The first two checks keep each row’s weight. The last gives every unit equal"
    yield "weight, however many rows it contains."
    yield ""
    yield "* **Middle 95%**: resample whole units 2,000 times with replacement."
    yield "  A range crossing zero leaves the ordering uncertain for these saved models."
    yield "* **Omit one**: smallest and largest gaps after leaving one unit out at a time."
    yield "  The count includes ties and reversals of the full-test mean, not changes"
    yield "  to the earlier two-part seed rule. No units were removed from the main test."
    yield "* **Equal units**: average squared error within each unit, then across units,"
    yield "  take the square root, then average the three seed scores."
    yield ""
    yield "These checks vary a known test. They do not measure retraining uncertainty."
    yield "The scalar vs 3.4.1 rows reproduce the [earlier ranges](sensitivity-scores.md)."
    for name, result in data["tasks"].items():
        item = view[name]
        d = 2 if name == "housing" else 5
        yield ""
        yield f'### {item["label"]} · {result["units"]} {TEST_UNITS[name]} · {item["unit"]}'
        yield ""
        yield "Equal-unit RMSE ↓: " + " · ".join(
            f"{labels[k]} {mean(v):,.{d}f}" for k, v in result["equal"].items()) + "."
        yield ""
        yield "| First vs second | Full gap | Middle 95% | Omit one | Ties or reversals | Equal-unit gap |"
        yield "|---|---:|---:|---:|---:|---:|"
        for key, (model, ref) in PAIRS.items():
            pair = result["pairs"][key]
            equal = mean(result["equal"][ref]) - mean(result["equal"][model])
            middle, omission = (" to ".join(f"{n:+,.{d}f}" for n in pair[k]) for k in ("middle", "omission"))
            yield (f'| {labels[model]} vs {labels[ref]} | {pair["gap"]:+,.{d}f} | {middle} | {omission} '
                   f'| {pair["lost"]}/{result["units"]} | {equal:+,.{d}f} |')
