#!/bin/sh
# Install the standalone C++ distribution locally. No system changes or Python.
set -eu
cd "$(dirname "$0")/.."
version=2.15.0
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        archive="libtorch-macos-arm64-$version.zip"
        sha=9fb883c4defb251733a068c6776bc9937e5a20543ed9d5d9c88a395c287a6b70 ;;
    Linux-x86_64)
        archive="libtorch-shared-with-deps-$version%2Bcpu.zip"
        sha=f26d7550019005bac238fec4ae316b220b006cfcca29b40d7313c50f26875f60 ;;
    *)
        echo "Set LIBTORCH to a compatible standalone LibTorch $version directory. Windows users can run scripts/libtorch.ps1." >&2
        exit 1 ;;
esac

if [ -e .deps/libtorch ]; then
    if [ -f .deps/libtorch/.archive-sha256 ] && [ "$(cat .deps/libtorch/.archive-sha256)" = "$sha" ]; then
        echo "LibTorch $version already installed."
        exit 0
    fi
    echo ".deps/libtorch already exists with a different or unknown version. Move it aside before installing." >&2
    exit 1
fi

mkdir -p .deps
tmp=$(mktemp -d .deps/download.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
if [ -n "${LIBTORCH_ARCHIVE:-}" ]; then
    file=$LIBTORCH_ARCHIVE
else
    file="$tmp/libtorch.zip"
    curl --fail --location --silent --show-error --proto '=https' --proto-redir '=https' --retry 3 \
        "https://download.pytorch.org/libtorch/cpu/$archive" -o "$file"
fi
if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$file")
else
    actual=$(shasum -a 256 "$file")
fi
if [ "${actual%% *}" != "$sha" ]; then
    echo 'LibTorch SHA-256 mismatch. Refusing to extract.' >&2
    exit 1
fi
unzip -q "$file" -d "$tmp"
printf '%s\n' "$sha" > "$tmp/libtorch/.archive-sha256"
mv "$tmp/libtorch" .deps/libtorch
echo "Installed LibTorch $version in .deps/libtorch."
