"""Separate cosine searches from popularity fallback on the two event streams."""

DATASETS = {"amazon": ("All Beauty", "ndcg", "NDCG@10"), "rocket": ("RetailRocket", "recall", "Recall@20")}
GROUPS = {"all": "All", "known_seed": "Search", "fallback": "Fallback", "cold_user": "Cold users",
          "contains_unseen": "Contains unseen", "transactions": "Transactions"}


def shares(record):
    perf = record["performance"]
    known, total = perf["known_seed_request_ns"], perf["native_request_ns"]
    return known["n"] / total["n"], known["sum"] / total["sum"]


def requests(passes):
    yield "## Latency by pass"
    yield ""
    yield ("Each row covers one chronological replay. Times are **µs per request**, nearest rank, "
           "including zero timer ticks. A reported 0.000 means the timer could not resolve the "
           "duration. The last two columns sum the measured request intervals in **milliseconds**.")
    yield ""
    yield "| Pass | Dataset | All p50 / p95 / p99 | Search p50 / p95 / p99 | Search ms | Fallback ms |"
    yield "|---|---|---:|---:|---:|---:|"
    for key, (name, _, _) in DATASETS.items():
        for label, data in passes.items():
            perf = data["companions"][key]["performance"]
            total, known = perf["native_request_ns"], perf["known_seed_request_ns"]
            cells = [" / ".join(f'{c[q]/1000:,.3f}' for q in ("p50", "p95", "p99")) for c in (total, known)]
            yield (f'| [{label}]({label}.md) | {name} | {cells[0]} | {cells[1]} | '
                   f'{known["sum"]/1e6:,.3f} | {(total["sum"]-known["sum"])/1e6:,.3f} |')
    yield ""
    yield ("Search includes filling any open slots with popular items. Fallback time is the difference "
           "between the two sums. The saved summaries cannot recover fallback percentiles. "
           "The separate popularity control runs on every request.")
    yield ""
    yield "## Cost of the replay"
    yield ""
    yield ("Build is the median of five runs, including popularity construction. Worker wall includes "
           "the pipe, five builds and both serving methods. Job wall also covers input preparation, "
           "independent checks and scoring. Rust and Python peaks are separate process high-water marks.")
    yield ""
    yield "| Pass | Dataset | Build ms | Worker s | Job s | Rust MiB | Python MiB |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for label, data in passes.items():
        for key, (name, _, _) in DATASETS.items():
            p = data["companions"][key]["performance"]
            yield (f'| [{label}]({label}.md) | {name} | {p["native_build_ns"]["p50"]/1e6:,.3f} | '
                   f'{p["worker_with_pipe_s"]:.3f} | {data["processes"][key]["wall_s"]:.3f} | '
                   f'{p["worker_peak_rss_bytes"]/2**20:,.2f} | {p["python_peak_rss_bytes"]/2**20:,.2f} |')


def recommendations(passes):
    latest = next(reversed(passes))
    current = passes[latest]["companions"]
    yield "# When does the recommender search?"
    yield ""
    yield (f"In [pass {latest}]({latest}.md), most requests on both datasets used popularity fallback. "
           "The overall median includes those cheap calls. For the cost of searching the index, "
           "read the Search column in [latency by pass](#latency-by-pass).")
    yield ""
    yield "![Share of requests and measured time spent on cosine search](recommendations.svg)"
    yield ""
    for key, (name, metric, title) in DATASETS.items():
        count, time = shares(current[key])
        known = current[key]["quality"]["known_seed"]
        lift = known["native_" + metric] - known["pop_" + metric]
        yield (f'* **{name}:** {count:.2%} of requests accounted for {time:.2%} of native request time. '
               f'The {title} difference against popularity was **{lift:+.6f}** on those requests '
               f'and **{count*lift:+.6f}** overall.')
    yield ""
    yield ("The recommender searches by item similarity when the shopper’s last product was in the "
           "pre-test catalogue. Otherwise it returns the same list as the popularity control. "
           "The overall gain is therefore the gain on searches times the fraction of requests that searched.")
    yield ""
    yield f"## Who benefits in pass {latest}?"
    yield ""
    yield ("Each shopper and timestamp forms one request. Score the whole group before updating "
           "its history. Average over requests, keeping unreachable products in the denominator. "
           "Higher is better. Repeat counts refer to targets previously seen by this shopper.")
    yield ""
    yield "| Dataset · metric | Group | Requests | Reachable / targets | Repeats | Popularity | Native |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for key, (name, metric, title) in DATASETS.items():
        for group, label in GROUPS.items():
            if group not in current[key]["quality"]:
                continue
            row = current[key]["quality"][group]
            yield (f'| {name} · {title} | {label} | {row["requests"]:,} | {row["reachable"]:,} / '
                   f'{row["targets"]:,} | {row["repeat_targets"]:,} | {row["pop_"+metric]:.6f} | '
                   f'{row["native_"+metric]:.6f} |')
    yield ""
    trans = current["rocket"]["quality"]["transactions"]
    yield ("Search and Fallback add up to All. The other groups overlap. Cold users first appear "
           "during the test and can later supply a known product. Contains unseen means at least "
           "one target was outside the catalogue. Transactions rescore the lists on purchases alone. Only "
           f'**{trans["targets"]-trans["repeat_targets"]:,} of {trans["targets"]:,}** purchased targets '
           "were new to the shopper. [Repeat and discovery hits](../../atlas_events/history-scores.md).")
    yield ""
    matched = sum(all(data["companions"][k]["quality"] == current[k]["quality"] for k in DATASETS)
                  for data in passes.values())
    yield (f"All slice counts and scores matched the latest pass in **{matched}/{len(passes)}** passes, "
           "including this one. These runs reuse the same holdouts. Matching scores cannot establish "
           "identical lists. See the [paired list check](../../atlas_events/#visiting-only-shared-products).")
    yield ""
    yield from requests(passes)
    yield ""
    yield ("[Event protocol](../../atlas_events/PROTOCOL.md) · [Replay](../../atlas_events/#reproduction) · "
           "[Full-pass history](trends.md) · [Rebuild](README.md#generate-and-verify-a-report)")


def chart(passes):
    latest = next(reversed(passes))
    records = passes[latest]["companions"]
    yield ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 246" '
           'role="img" aria-labelledby="title desc">')
    yield f'<title id="title">Pass {latest} · cosine search as a share of requests and time</title>'
    yield ('<desc id="desc">Each bar runs from zero to 100%. The colored part shows requests with '
           'a known last product. The remainder used popularity fallback.</desc>')
    yield '<rect width="760" height="246" rx="12" fill="#f6f8fb"/>'
    yield '<g font-family="system-ui,sans-serif" fill="#172e49">'
    yield f'<text x="22" y="33" font-size="21" font-weight="700">Pass {latest} · share using cosine search</text>'
    for i, (key, (name, _, _)) in enumerate(DATASETS.items()):
        x = 22 + 370*i
        yield f'<text x="{x}" y="75" font-size="18" font-weight="600">{name}</text>'
        for j, (label, fraction) in enumerate(zip(("Requests", "Time"), shares(records[key]), strict=True)):
            y = 97 + j*45
            color = ("#08766d", "#355ba7")[j]
            yield f'<text x="{x}" y="{y+16}" font-size="16">{label}</text>'
            yield f'<rect x="{x+86}" y="{y}" width="181" height="20" rx="3" fill="#dce5ed"/>'
            yield f'<rect x="{x+86}" y="{y}" width="{181*fraction:.2f}" height="20" rx="3" fill="{color}"/>'
            yield f'<text x="{x+344}" y="{y+16}" text-anchor="end" font-size="16">{fraction:.2%}</text>'
    yield ('<text x="22" y="211" font-size="15">Each bar represents 100% of requests or measured '
           'request time.</text>')
    yield '<text x="22" y="232" font-size="15">Gray shows popularity fallback.</text>'
    yield '</g></svg>'
