"""Explain how OTTO repeat and discovery hits contribute to weighted Recall@20."""
from cycles.session_replay import WEIGHTS

POLICIES = {"pop": "Popularity", "recent": "Recent", "mix": "Mix", "fill": "Fill"}


def actions(records):
    mix, fill = (records[k]["per_type"] for k in ("session", "fill"))
    return {a: {**mix[a], **fill[a]} for a in WEIGHTS}


def change(row, mode):
    return row[mode + "_hits"] - row["recent_hits"]


def contributions(rows):
    for action, weight in WEIGHTS.items():
        row = rows[action]
        hits = change(row, "mix")
        yield action.title(), hits, 100 * weight * hits / row["targets"]


def costs(passes):
    yield "## Generation cost by pass"
    yield ""
    yield ("Both Rust workers produce three lists before checking the final action. Each times "
           "3,150 blocks of up to 4,096 sessions, including the final 1,475. Generation excludes "
           "reading the archive, building popularity counts and checking hits. Mix allocates lists "
           "per block. Fill copies them into a reusable buffer. These are separate shared-host jobs.")
    yield ""
    yield "| Pass | Policy | Weighted R@20 ↑ | Read + fit s | Generate s | Sessions/s | Block p50 / p95 / p99 ms | Rust peak MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        for job, mode in (("session", "mix"), ("fill", "fill")):
            rec = data["companions"][job]
            rate = rec[mode+"_sessions_s"]
            clocks = " / ".join(f"{ns / 1e6:.3f}" for ns in rec["block_ns"])
            yield (f'| [{label}]({label}.md) | {POLICIES[mode]} | {rec["weighted_recall20"][mode]:.6f} | '
                   f'{rec["fit_s"]:.2f} | {rec["sessions"]/rate:.3f} | {rate:,.0f} | {clocks} | '
                   f'{rec["peak_bytes"]/2**20:,.2f} |')


def sessions(passes):
    label = next(reversed(passes))
    records = passes[label]["companions"]
    control = records["otto"]
    rows = actions(records)
    scores = {**records["session"]["weighted_recall20"], **records["fill"]["weighted_recall20"]}
    totals = {k: sum(r[k+"_hits"] for r in rows.values()) for k in POLICIES}
    delta = totals["mix"] - totals["recent"]
    points = 100 * (scores["mix"] - scores["recent"])
    yield "# OTTO · which products get the last few slots?"
    yield ""
    if delta > 0 and points < 0:
        result = f'added **{delta:,} hits** but lowered weighted Recall@20 by **{-points:.4f} percentage points**'
    else:
        result = f'changed hits by **{delta:+,}** and weighted Recall@20 by **{points:+.4f} percentage points**'
    yield (f'In [pass {label}]({label}.md), reserving every fifth slot for a popular product '
           f'{result} compared with recency alone. Orders account for '
           f'{rows["orders"]["targets"]/control["sessions"]:.2%} of targets but carry 60% of the score.')
    yield ""
    yield "![Mix versus Recent: change in hits and contribution to weighted recall by action](sessions.svg)"
    yield ""
    yield ("**Recent** takes the last 20 distinct products, newest first. **Mix** gives popularity "
           "priority at ranks 5, 10, 15 and 20. **Fill** keeps all recent products on the list and "
           "uses popularity only for open slots. All three lists skip duplicates.")
    yield ""
    yield "| Policy | Hits | Click R@20 | Cart R@20 | Order R@20 | Weighted R@20 ↑ |"
    yield "|---|---:|---:|---:|---:|---:|"
    for key, name in POLICIES.items():
        cells = " | ".join(f'{r[key+"_hits"]/r["targets"]:.6f}' for r in rows.values())
        yield f"| {name} | {totals[key]:,} | {cells} | {scores[key]:.6f} |"
    yield ""
    yield "## Repeat and new products"
    yield ""
    yield (f'Fill kept all **{totals["recent"]:,}** recent hits and added '
           f'**{totals["fill"]-totals["recent"]:,}** hits on products new to the session. '
           'A repeat is a product that appeared anywhere before the final event. The same product '
           'can count as a hit in many sessions.')
    yield ""
    yield "| Action | Weight | Repeat targets | New targets | Recent hits | Mix repeat hits | Mix new hits | Fill new hits |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for a, r in rows.items():
        yield (f'| {a.title()} | {WEIGHTS[a]:.0%} | {r["repeats"]:,} | {r["targets"]-r["repeats"]:,} | '
               f'{r["recent_hits"]:,} | {r["mix_repeat_hits"]:,} | {r["mix_new_hits"]:,} | {r["fill_new_hits"]:,} |')
    yield ""
    yield ("For each action, divide hits by all its targets and multiply by its weight. The contributions "
           "below are the changes in that weighted term, in percentage points. Repeat changes are net "
           "counts. The saved totals cannot identify individual sessions that switched from a hit to a miss.")
    yield ""
    yield "| Mix minus Recent | Repeat hit change | New hits | Net hit change | Weighted change (pp) |"
    yield "|---|---:|---:|---:|---:|"
    for (a, hits, pp), r in zip(contributions(rows), rows.values(), strict=True):
        yield (f'| {a} | {r["mix_repeat_hits"]-r["recent_hits"]:+,} | {r["mix_new_hits"]:,} | '
               f'{hits:+,} | {pp:+.4f} |')
    new = sum(r["mix_new_hits"] for r in rows.values())
    yield f"| All | {delta-new:+,} | {new:,} | {delta:+,} | {points:+.4f} |"
    yield ""
    matched = sum(actions(d["companions"]) == rows for d in passes.values())
    yield (f'The same {control["sessions"]:,} sessions supply one target each. The last two events '
           f'share a timestamp in {control["equal_time_boundaries"]:,} sessions. File order breaks ties. '
           'Popularity comes from all session prefixes, which can include events later than another '
           f'session’s target. All action counts matched pass {label} in **{matched}/{len(passes)}** passes.')
    yield ""
    yield from costs(passes)
    yield ""
    yield ("[Protocol and replay](../../atlas_temporal/session.md) · [Full job times](durations.md#inside-the-companion-jobs) · "
           "[Separate next-product study](../../atlas_temporal/successors-scores.md) · "
           "[Rebuild](README.md#generate-and-verify-a-report)")


def chart(passes):
    label = next(reversed(passes))
    records = passes[label]["companions"]
    data = list(contributions(actions(records)))
    data.append(("All", sum(r[1] for r in data), sum(r[2] for r in data)))
    yield ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 260" '
           'role="img" aria-labelledby="title desc">')
    yield f'<title id="title">OTTO · pass {label} · Mix minus Recent</title>'
    yield ('<desc id="desc">Changes by action in hits and weighted recall. Each column has its own '
           'zero line and scale. Values to the left of zero are decreases.</desc>')
    yield '<rect width="780" height="260" fill="#f6f8fb" rx="12"/>'
    yield '<g font-family="system-ui,sans-serif" font-size="16" fill="#172e49">'
    yield f'<text x="22" y="32" font-size="20" font-weight="700">Pass {label} · Mix minus Recent</text>'
    for i, title in enumerate(("Change in hits", "Weighted change (pp)"), 1):
        x = 218 if i == 1 else 548
        scale = max(abs(r[i]) for r in data) or 1
        yield f'<text x="{x}" y="66" text-anchor="middle" font-weight="600">{title}</text>'
        yield f'<path d="M{x} 79v160" stroke="#71859b"/>'
        for j, row in enumerate(data):
            y = 99 + j*40
            if i == 1:
                yield f'<text x="22" y="{y+5}">{row[0]}</text>'
            value = row[i]
            width = 108 * abs(value) / scale
            left, color = (x-width, "#a6402f") if value < 0 else (x, "#08766d")
            text = f"{value:+,}" if i == 1 else f"{value:+.4f}"
            yield f'<rect x="{left:.2f}" y="{y-10}" width="{width:.2f}" height="20" fill="{color}"/>'
            yield f'<text x="{x+200}" y="{y+5}" text-anchor="end">{text}</text>'
    yield '<path d="M18 199h744" stroke="#c5d3df"/>'
    yield '</g></svg>'
