"""Rebuild OTTO Recall@20 from the three action counts, including partial passes."""
from evidence import check

WEIGHTS = {"clicks": .1, "carts": .3, "orders": .6}
SPLIT = ("sessions", "events", "fit_events", "equal_time_boundaries")


def popularity(record):
    rows = record["per_type"]
    check(type(record["singletons"]) is int and record["singletons"] == 0
          and type(record["suffixes"]) is int and record["suffixes"] == record["sessions"],
          "OTTO held-out events")
    score = 0.
    for action, weight in WEIGHTS.items():
        row = rows[action]
        check(type(row["hits"]) is int and 0 <= row["hits"] <= row["targets"]
              and row["recall20"] == row["hits"] / row["targets"], "OTTO popularity recall")
        score += weight * row["recall20"]
    check(record["weighted_recall20"] == score, "OTTO weighted popularity recall")


def policy(record, mode, digest):
    rows = record["per_type"]
    check(record["sha256"] == digest and type(record["peak_bytes"]) is int and record["peak_bytes"] > 0
          and type(record["blocks"]) is int and record["blocks"] == (record["sessions"] + 4095) // 4096
          and 0 < record["fit_s"] < record["wall_s"] and record[mode+"_sessions_s"] > 0
          and len(record["block_ns"]) == 3 and record["block_ns"] == sorted(record["block_ns"])
          and all(type(t) is int and t > 0 for t in record["block_ns"]), "OTTO worker or clock")
    for row in rows.values():
        new, repeat = row[mode+"_new_hits"], row[mode+"_repeat_hits"]
        # Only popularity can supply an item absent from the prefix.
        check(all(type(n) is int and n >= 0 for n in row.values())
              and row["recent_hits"] <= row["repeats"] <= row["targets"]
              and row["pop_hits"] <= row["targets"] and repeat <= row["repeats"]
              and new <= min(row["pop_hits"], row["targets"] - row["repeats"])
              and row[mode+"_hits"] == new + repeat <= row["recent_hits"] + row["pop_hits"],
              "OTTO repeat and discovery hits")
        if mode == "fill":
            check(repeat == row["recent_hits"], "OTTO fill displaced a repeat")
    for method in ("pop", "recent", mode):
        # Match Rust's multiplication before division, unlike the Python control.
        score = 0.
        for action, weight in WEIGHTS.items():
            row = rows[action]
            score += weight * row[method+"_hits"] / row["targets"]
        check(score == record["weighted_recall20"][method], "OTTO weighted recall")


def check_sessions(records, digest, baseline):
    """A different ranking can change hits, never the prefix or target population."""
    previous = None
    for key, mode in (("otto", None), ("session", "mix"), ("fill", "fill")):
        if key not in records:
            continue
        record, old = records[key], baseline[key]
        rows = record["per_type"]
        check(rows.keys() == WEIGHTS.keys()
              and all(type(record[k]) is int and record[k] == old[k] == baseline["otto"][k] for k in SPLIT)
              and 0 <= record["equal_time_boundaries"] <= record["sessions"]
              and record["sessions"] + record["fit_events"] == record["events"]
              and sum(r["targets"] for r in rows.values()) == record["sessions"], "OTTO session split")
        for action, row in rows.items():
            control = baseline["otto"]["per_type"][action]
            check(type(row["targets"]) is int and row["targets"] == control["targets"] > 0
                  and row["pop_hits" if mode else "hits"] == control["hits"],
                  "OTTO action targets or popularity control")
            if mode:
                check(row["repeats"] == old["per_type"][action]["repeats"], "OTTO repeat population")
                if previous:
                    check(all(row[k] == previous[action][k] for k in ("repeats", "recent_hits")),
                          "OTTO policy controls differ")
        if mode:
            policy(record, mode, digest)
            previous = rows
        else:
            popularity(record)
