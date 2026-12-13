#!/bin/sh
# Optional local toolchain. CLI builds and ordinary tests do not use it.
set -eu
cd "$(dirname "$0")/.."
version=4.36.0
if [ "$(cat proofs/lean-toolchain)" != "leanprover/lean4:v$version" ]; then
    echo 'Update the Lean installer version and verified digests together.' >&2
    exit 1
fi
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        platform=darwin_aarch64
        sha=49acada8749ad1343eff1224a3d2510ac61ed53363d37b5e738e8c587e7deabd ;;
    Linux-x86_64)
        platform=linux
        sha=2b7ab1ed8b92d2e6abfaf41344823b510064dbc9c0260cac73eb496ab2dea6eb ;;
    *)
        echo 'Install the toolchain in proofs/lean-toolchain and put lean on PATH.' >&2
        exit 1 ;;
esac
if [ -e .deps/lean ]; then
    if [ -x .deps/lean/bin/lean ] && [ "$(cat .deps/lean/.archive-sha256)" = "$sha" ]; then
        echo "Lean $version already installed."
        exit 0
    fi
    echo 'Unknown .deps/lean installation. Move it aside before installing.' >&2
    exit 1
fi
command -v zstd >/dev/null 2>&1 || { echo 'Install zstd before fetching Lean.' >&2; exit 1; }
mkdir -p .deps
tmp=$(mktemp -d .deps/lean-install.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
folder=lean-$version-$platform
if [ -n "${LEAN_ARCHIVE:-}" ]; then
    file=$LEAN_ARCHIVE
else
    file="$tmp/lean.tar.zst"
    curl -fsSL --retry 3 --proto '=https' --proto-redir '=https' \
        "https://github.com/leanprover/lean4/releases/download/v$version/$folder.tar.zst" -o "$file"
fi
if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$file")
else
    actual=$(shasum -a 256 "$file")
fi
if [ "${actual%% *}" != "$sha" ]; then
    echo 'Lean archive checksum mismatch.' >&2
    exit 1
fi
zstd -dc "$file" | tar -xf - -C "$tmp"
"$tmp/$folder/bin/lean" --version
printf '%s\n' "$sha" > "$tmp/$folder/.archive-sha256"
mv "$tmp/$folder" .deps/lean
echo "Installed Lean $version in .deps/lean."
