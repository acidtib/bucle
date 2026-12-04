#!/bin/sh
set -eu

repo="acidtib/bucle"
install_dir="${BUCLE_INSTALL_DIR:-$HOME/.local/bin}"
version="${BUCLE_VERSION:-}"

say() {
    printf '%s\n' "$*"
}

fail() {
    printf 'bucle install: %s\n' "$*" >&2
    exit 1
}

need() {
    command -v "$1" > /dev/null 2>&1 || fail "$1 is required"
}

fetch() {
    if command -v curl > /dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -fsSL "$1" -o "$2"
    elif command -v wget > /dev/null 2>&1; then
        wget -q --https-only "$1" -O "$2"
    else
        fail "curl or wget is required"
    fi
}

latest_version() {
    if command -v curl > /dev/null 2>&1; then
        url=$(curl --proto '=https' --tlsv1.2 -fsSLI -o /dev/null -w '%{url_effective}' "https://github.com/$repo/releases/latest")
    else
        url=$(wget -q --https-only -S --spider "https://github.com/$repo/releases/latest" 2>&1 | sed -n 's/^ *[Ll]ocation: *//p' | tail -n 1 | tr -d '\r')
    fi
    tag=${url##*/}
    case "$tag" in
        v[0-9]*) printf '%s\n' "$tag" ;;
        *) fail "could not find the latest release of $repo" ;;
    esac
}

[ "$(uname -s)" = Linux ] || fail "prebuilt binaries are Linux only; build from source: https://github.com/$repo#build"
case "$(uname -m)" in
    x86_64 | amd64) ;;
    *) fail "prebuilt binaries are x86_64 only; build from source: https://github.com/$repo#build" ;;
esac

need tar
need uname
need mktemp

glibc=$(getconf GNU_LIBC_VERSION 2> /dev/null | awk '{print $2}')
if [ -n "$glibc" ]; then
    major=${glibc%%.*}
    minor=${glibc#*.}
    minor=${minor%%.*}
    if [ "$major" -lt 2 ] || { [ "$major" -eq 2 ] && [ "$minor" -lt 31 ]; }; then
        fail "glibc $glibc found; Bucle needs 2.31 or newer"
    fi
fi

if command -v nvidia-smi > /dev/null 2>&1; then
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | head -n 1)
    if [ -n "$driver" ] && [ "${driver%%.*}" -lt 525 ]; then
        say "warning: NVIDIA driver $driver found; Bucle needs 525 or newer"
    fi
else
    say "warning: nvidia-smi not found; Bucle needs an NVIDIA GPU and driver 525 or newer"
fi

[ -n "$version" ] || version=$(latest_version)
case "$version" in
    v*) ;;
    *) version="v$version" ;;
esac

name="bucle-$version-x86_64-linux"
base="https://github.com/$repo/releases/download/$version"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT INT TERM

say "Downloading Bucle $version"
fetch "$base/$name.tar.gz" "$work/$name.tar.gz"
fetch "$base/$name.tar.gz.sha256" "$work/$name.tar.gz.sha256"

expected=$(awk '{print $1}' "$work/$name.tar.gz.sha256")
if command -v sha256sum > /dev/null 2>&1; then
    actual=$(sha256sum "$work/$name.tar.gz" | awk '{print $1}')
elif command -v shasum > /dev/null 2>&1; then
    actual=$(shasum -a 256 "$work/$name.tar.gz" | awk '{print $1}')
else
    fail "sha256sum or shasum is required to verify the download"
fi
[ "$expected" = "$actual" ] || fail "checksum mismatch for $name.tar.gz"

tar -xzf "$work/$name.tar.gz" -C "$work"
mkdir -p "$install_dir"
cp "$work/$name/bucle" "$install_dir/bucle.tmp"
chmod 755 "$install_dir/bucle.tmp"
mv "$install_dir/bucle.tmp" "$install_dir/bucle"

say "Installed bucle $version to $install_dir/bucle"
case ":$PATH:" in
    *":$install_dir:"*) ;;
    *) say "Add $install_dir to your PATH: export PATH=\"$install_dir:\$PATH\"" ;;
esac
