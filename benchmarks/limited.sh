#!/bin/sh
# Exercise a Linux CPU build with one core, 256 MiB of memory and no swap.
# Use a fresh output path and a 10M-row fixture made by examples/scale.rs.
set -eu
if [ "$#" -ne 2 ]; then
    echo 'Usage: sh benchmarks/limited.sh INPUT_DIRECTORY NEW_OUTPUT_DIRECTORY' >&2
    exit 2
fi
input=$(cd "$1" && pwd -P)
binary=${TABRIVET_LINUX_BIN:-target/debug/tabrivet}
runtime=${LIBTORCH:-.deps/libtorch}
test -f "$input/config.toml" || { echo 'Missing scale fixture config.' >&2; exit 1; }
test -x "$binary" && test -f "$runtime/lib/libtorch_cpu.so" || {
    echo 'Provide a Linux x86-64 binary and corresponding Linux LibTorch directory.' >&2
    exit 1
}
bin_dir=$(cd "$(dirname "$binary")" && pwd -P)
library=$(cd "$runtime/lib" && pwd -P)
mkdir "$2"
output=$(cd "$2" && pwd -P)
# rust:1.100-slim-bookworm, the same environment used to compile the Linux build.
image=rust@sha256:e7e97f5b70b6b2ddad4aa07a235d2cf56863618ea254483aebf9e93fbac6f3bc
docker run --rm --platform linux/amd64 --cpus 1 --memory 256m --memory-swap 256m \
    --read-only --network none --cap-drop ALL --security-opt=no-new-privileges \
    --user "$(id -u):$(id -g)" \
    --mount "type=bind,src=$bin_dir/$(basename "$binary"),dst=/opt/tabrivet/bin/tabrivet,readonly" \
    --mount "type=bind,src=$library,dst=/opt/tabrivet/lib,readonly" \
    --mount "type=bind,src=$input,dst=/input,readonly" \
    --mount "type=bind,src=$output,dst=/output" \
    "$image" sh -ec '
        bin=/opt/tabrivet/bin/tabrivet
        test "$(cat /sys/fs/cgroup/memory.max)" = 268435456
        test "$(cat /sys/fs/cgroup/memory.swap.max)" = 0
        "$bin" train /input/config.toml --run /output/resumed --max-steps 2403 --quiet > /output/pause.json
        grep -q "\"status\": \"paused\"" /output/pause.json
        "$bin" resume /output/resumed --quiet > /output/resume.json
        "$bin" train /input/config.toml --run /output/single --quiet > /output/single.json
        for run in resumed single; do
            for file in best latest; do
                "$bin" inspect "/output/$run/$file.safetensors" > "/output/$run/$file.json"
            done
        done
        for file in best latest; do
            diff -q "/output/resumed/$file.json" "/output/single/$file.json"
        done
        cat /sys/fs/cgroup/memory.peak > /output/peak-bytes.txt
        cat /sys/fs/cgroup/memory.events > /output/memory-events.txt
        cat /output/resume.json
        echo "Both content digests and headers matched. Peak cgroup memory in bytes:"
        cat /output/peak-bytes.txt
    '
