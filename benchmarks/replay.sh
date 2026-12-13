#!/bin/sh
# Keep all inputs and outputs together so the run can be inspected or resumed.
set -eu
cd "$(dirname "$0")/.."
rows=${1:-1000000}
case "$rows" in
    1000000) steps=247 ;;
    10000000) steps=2403 ;;
    100000000) steps=24413 ;;
    1000000000) steps=244141 ;;
    *) echo 'Select 1000000, 10000000, 100000000 or 1000000000 rows.' >&2; exit 2 ;;
esac
bin=target/release/tabrivet
mkdir -p runs
free_kib=$(df -Pk runs | awk 'NR == 2 {print $4}')
# Allow 32 bytes per row plus 128 MiB of headroom for reports and models.
if [ "$free_kib" -lt "$((rows / 32 + 131072))" ]; then
    echo "Insufficient space for $rows rows in runs/." >&2
    exit 1
fi
out=$(mktemp -d runs/replay.XXXXXXXX)
echo "Recording $rows training rows and two runs in $out"
target/release/examples/scale "$out/table" --rows "$rows" --threads "${2:-1}" --width "${3:-32}"
run_timed() {
    label=$1
    shift
    echo "Running $label"
    if [ -x /usr/bin/time ] && [ "$(uname -s)" = Darwin ]; then
        /usr/bin/time -l -o "$out/$label.time" "$bin" "$@" --quiet
    elif [ -x /usr/bin/time ] && [ "$(uname -s)" = Linux ]; then
        /usr/bin/time -v -o "$out/$label.time" "$bin" "$@" --quiet
    else
        "$bin" "$@" --quiet
    fi > "$out/$label.json"
}
run_timed continuous train "$out/table/config.toml" --run "$out/single"
run_timed paused train "$out/table/config.toml" --run "$out/resumed" --max-steps "$steps"
grep -q '"status": "paused"' "$out/paused.json"
"$bin" inspect "$out/resumed/latest.safetensors" > "$out/midpoint.json"
run_timed completed resume "$out/resumed"
for kind in latest best; do
    for run in single resumed; do
        "$bin" inspect "$out/$run/$kind.safetensors" > "$out/$run/$kind.json"
    done
    cmp "$out/single/$kind.json" "$out/resumed/$kind.json"
    echo "Matched $kind"
    grep '"content_sha256"' "$out/single/$kind.json"
done
"$bin" evaluate "$out/resumed/best.safetensors" "$out/table/validation.csv" --batch-size 2048 \
    > "$out/evaluation.json"
cat "$out/evaluation.json"
echo "Reports, data and models are in $out."
