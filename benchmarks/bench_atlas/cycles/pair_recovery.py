"""Keep consecutive, back-to-back native pairs when the second fit of a pair stops."""
from math import fsum
import re

from cycle_clocks import check_requests, fingerprint, positive
from evidence import check, read, sha, valid_sha
from request_clocks import SCHEDULE, request_clocks
from stopped_fits import FIT, STATE, TABLE, completed, epochs, inventory, stage

EXPORTS = FIT | {"encoded.json", "score.json", "score.bin", "serve.json", "serve.bin"}
INPUTS = TABLE - {"native-42.yaml"}


def trial(folder, task, ref, seen):
    row, curve = completed(folder, task, ref)
    encoded, score, raw = (read(folder / (key + ".json")) for key in ("encoded", "score", "serve"))
    expected = task["ramp_input" if ref["engine"] == "ramps" else "input"]
    size = 8 * max(1, task["classes"])
    rows = task["partitions"]["test"]["rows"]
    check(encoded["rows"] == score["rows"] == rows and encoded["width"] == expected["width"]
          and encoded["hashes"] == {k: expected["hashes"][k] for k in ("test.f32", "probe.f32")},
          "recovered test encoding")
    scores = folder / "score.bin"
    with scores.open("rb") as stream:
        head = stream.read(64 * size)
    check(scores.stat().st_size == rows * size and sha(scores) == ref["answers_sha256"]
          and (folder / "serve.bin").read_bytes() == head[:size] + head * 2, "recovered export or probe")
    clocks = request_clocks(raw)
    check(clocks.pop("single_zeros") == clocks.pop("batch_zeros") == 0, "unresolved legacy request")
    check_requests([[fingerprint(raw[k]) for k, _ in SCHEDULE]], 1, seen)
    check(all(positive(v) for v in (row["wall_s"], row["loop_s"], row["cpu_s"], encoded["wall_s"],
                                    score["wall_s"], raw["wall_s"])) and row["loop_s"] <= row["wall_s"]
          and type(row["peak_bytes"]) is int and row["peak_bytes"] > 0, "recovered clocks")
    row.update(answers=ref["answers_sha256"], primary=ref["metrics"][task["primary"]],
               serving=clocks, serve_s=raw["wall_s"], clocks=fingerprint([raw["single"], raw["batch"]]))
    return row, curve, encoded["wall_s"], score["wall_s"]


def check_resume(note, pairs, plan, curves, prepared):
    check(note.keys() == {"source", "process", "pairs", "retained", "unpaired", "clocks", "unpaired_s",
                         "encode_s", "score_s", "preparation_s", "epochs", "loop_s"}
          and type(note["pairs"]) is int and 0 < note["pairs"] < len(plan)
          and note["pairs"] <= len(pairs), "invalid pair prefix")
    n = note["pairs"]
    prep = note["preparation_s"]
    check(prep.keys() == {tag.split("-")[0] for _, tag, _ in plan} - set(prepared)
          and note["retained"] == fingerprint(pairs[:n])
          and all(valid_sha(note[k]) for k in ("source", "unpaired", "clocks"))
          and all(r["clocks"] != note["clocks"] for p in pairs for r in p["pair"].values())
          and type(note["epochs"]) is int and 0 < note["epochs"] < len(curves[plan[n][1]]),
          "changed or reused trial")
    times = [*prep.values(), note["unpaired_s"], note["encode_s"], note["score_s"], note["loop_s"]]
    times.extend(r["wall_s"] + r["serve_s"] for p in pairs[:n] for r in p["pair"].values())
    check(all(map(positive, times)) and fsum(times) <= note["process"]["wall_s"], "stopped clock budget")


def recover(source, reviewed, root, refs, plan, prepared):
    files = inventory(source)
    check(fingerprint(files) == reviewed, "stopped replay changed since review")
    log = (source / "stdout").read_text().splitlines()
    n = len(log)
    check(0 < n < len(plan) and log == [f"{b} {tag} verified" for b, tag, _ in plan[:n]],
          "expected consecutive verified pairs")
    tables = {t["id"] for t, _ in refs.values()}
    keep = dict.fromkeys(tables - prepared.keys(), INPUTS)
    expected = {"process.json", "stdout", "stderr"}
    for task, ref in refs.values():
        name = task["id"]
        recipe = f'{name}/{ref["engine"]}-{ref["seed"]}.yaml'
        expected.add(recipe)
        expected.update(f"{name}/{k}" for k in INPUTS)
        check(files.get(recipe) == ref["fit"]["recipe_sha256"], "recovered recipe")
        if name in prepared:
            check(files.get(f"{name}/split.json") == prepared[name], "earlier preparation changed")
    block, tag, (first, second) = plan[n]
    partial = f"{block}-{tag}-{second}"
    for i, (b, case, order) in enumerate(plan[:n+1]):
        for build in order:
            name = f"{b}-{case}-{build}"
            expected.update(f"{name}/{k}" for k in STATE | (FIT - {"fit.json"} if name == partial else EXPORTS))
            if i < n:
                keep[name] = EXPORTS
    # The CLI may have been writing one atomic checkpoint. Never stage it.
    extra = files.keys() - expected
    check(expected <= files.keys() and (not extra or len(extra) == 1 and
          re.fullmatch(rf"{partial}/\.tmp[A-Za-z0-9]+", next(iter(extra)))), "unexpected stopped files")

    seen, curves, pairs = set(), {}, []
    encoding, scoring = [], []
    for b, case, order in plan[:n+1]:
        pair = {}
        for build in order:
            name = f"{b}-{case}-{build}"
            if name == partial:
                break
            row, curve, enc, score = trial(source / name, *refs[case], seen)
            check(curves.setdefault(case, curve) == curve, "recovered curves disagree")
            encoding.append(enc)
            scoring.append(score)
            pair[build] = row
        if len(pair) == 2:
            pairs.append(dict(block=b, tag=case, pair=pair))
    unpaired = pair[first]
    task, ref = refs[tag]
    steps, _ = epochs(source / partial, False, ref["seed"])
    metric = "log_loss" if task["classes"] else "rmse"
    check([e["validation"][metric] for e in steps] == curves[tag][:len(steps)], "interrupted losses")
    note = dict(source=reviewed, process=read(source / "process.json"), pairs=n, retained=fingerprint(pairs),
                unpaired=fingerprint(unpaired), clocks=unpaired["clocks"],
                unpaired_s=unpaired["wall_s"] + unpaired["serve_s"],
                preparation_s={k: read(source / k / "split.json")["preparation_s"] for k in sorted(tables - prepared.keys())},
                encode_s=fsum(encoding), score_s=fsum(scoring), epochs=len(steps), loop_s=steps[-1]["elapsed_seconds"])
    check_resume(note, pairs, plan, curves, prepared)
    stage(source, root, files, keep)
    return pairs, curves, note
