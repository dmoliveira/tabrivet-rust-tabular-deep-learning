#!/bin/sh
# Run only on explicit request. The CSV and derived data stay outside Git.
set -eu
cd "$(dirname "$0")/.."
check_bike_files() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum --check scripts/bike.sha256
    else
        shasum -a 256 --check scripts/bike.sha256
    fi
}
if [ -e data/bike ]; then
    if check_bike_files; then
        echo 'The verified Bike Sharing example is ready in data/bike.'
        exit 0
    fi
    echo 'Incomplete or modified Bike Sharing files. Move data/bike aside to prepare a fresh copy.' >&2
    exit 1
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
if [ -n "${BIKE_ARCHIVE:-}" ]; then
    file=$BIKE_ARCHIVE
else
    file="$tmp/bike.zip"
    curl --fail --location --silent --show-error --proto '=https' --proto-redir '=https' --retry 3 \
        'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip' -o "$file"
fi
if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$file")
else
    actual=$(shasum -a 256 "$file")
fi
if [ "${actual%% *}" != "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401" ]; then
    echo 'Unexpected Bike Sharing archive. Check the source before continuing.' >&2
    exit 1
fi
unzip -p "$file" hour.csv > "$tmp/hour.csv"
cargo run --locked --release --example bike -- "$tmp/hour.csv" data/bike
check_bike_files
echo 'Source and attribution in docs/evaluation.md. Fit with target/release/tabrivet train data/bike/seed-7.toml --run runs/rentals.'
