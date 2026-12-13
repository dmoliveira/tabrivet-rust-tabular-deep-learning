#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
if [ -n "${MDBOOK:-}" ]; then
    "$MDBOOK" build
    exec sh scripts/metadata.sh
fi

version=v0.5.4
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        platform=aarch64-apple-darwin
        sha=03e8a6d8b13a2971e0b3280affd03b388373c1485e26f73407c3a76b0b1838df ;;
    Linux-x86_64)
        platform=x86_64-unknown-linux-gnu
        sha=3f28de05dafca9d0f2eab99c662116b0e37b89b1d96a08f8f430b9eeae958cd7 ;;
    *)
        echo 'Install mdBook and set MDBOOK to the executable path.' >&2
        exit 1 ;;
esac
bin=".deps/bin/mdbook-$version-$platform"
if [ ! -x "$bin" ]; then
    mkdir -p .deps/bin
    tmp=$(mktemp -d .deps/mdbook.XXXXXXXX)
    trap 'rm -rf "$tmp"' EXIT
    trap 'exit 1' HUP INT TERM
    url="https://github.com/rust-lang/mdBook/releases/download/$version/mdbook-$version-$platform.tar.gz"
    curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 "$url" -o "$tmp/mdbook.tar.gz"
    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$tmp/mdbook.tar.gz")
    else
        actual=$(shasum -a 256 "$tmp/mdbook.tar.gz")
    fi
    if [ "${actual%% *}" != "$sha" ]; then echo 'mdBook checksum mismatch' >&2; exit 1; fi
    tar -xzf "$tmp/mdbook.tar.gz" -C "$tmp" mdbook
    mv "$tmp/mdbook" "$bin"
fi
"$bin" build
sh scripts/metadata.sh
