#!/usr/bin/env sh
set -eu

VERSION="${SWIZZLE_VERSION:-v0.2.1}"
VER_NUM="${VERSION#v}"
REPO="Swizzle-AI/swizzle-runtime"
INSTALL_DIR="${SWIZZLE_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "${OS}:${ARCH}" in
    Linux:x86_64)
        TARGET="linux-x86_64"
        if [ -n "${SWIZZLE_VARIANT:-}" ]; then
            VARIANT="$SWIZZLE_VARIANT"
        elif command -v nvidia-smi >/dev/null 2>&1 || [ -e /dev/nvidia0 ]; then
            VARIANT="cuda"
        else
            VARIANT="cpu"
        fi
        ;;
    Darwin:arm64)
        TARGET="macos-arm64"
        VARIANT="${SWIZZLE_VARIANT:-cpu}"
        ;;
    *)
        echo "No prebuilt binary for ${OS} ${ARCH}."
        echo "Build from source with:"
        echo "  git clone https://github.com/${REPO}.git && cd swizzle-runtime && cargo build --release --locked -p swizzle-cli"
        exit 1
        ;;
esac

ARCHIVE="swizzle-rt-${VER_NUM}-${TARGET}-${VARIANT}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading Swizzle Runtime ${VERSION} (${ARCHIVE})..."
curl -fsSL "${BASE_URL}/${ARCHIVE}" -o "${TMP_DIR}/${ARCHIVE}"

if command -v sha256sum >/dev/null 2>&1; then
    echo "Verifying SHA256 checksum..."
    if curl -fsSL "${BASE_URL}/SHA256SUMS" -o "${TMP_DIR}/SHA256SUMS" 2>/dev/null; then
        (cd "$TMP_DIR" && sha256sum -c SHA256SUMS --ignore-missing)
    fi
elif command -v shasum >/dev/null 2>&1; then
    echo "Verifying SHA256 checksum..."
    if curl -fsSL "${BASE_URL}/SHA256SUMS" -o "${TMP_DIR}/SHA256SUMS" 2>/dev/null; then
        (cd "$TMP_DIR" && grep " ${ARCHIVE}\$" SHA256SUMS | shasum -a 256 -c -)
    fi
fi

mkdir -p "$INSTALL_DIR"
tar -xzf "${TMP_DIR}/${ARCHIVE}" -C "$TMP_DIR"

BIN_PATH="$(find "$TMP_DIR" -type f -name 'swizzle-rt' | head -n 1)"
if [ -z "$BIN_PATH" ]; then
    echo "Error: swizzle-rt binary not found in archive."
    exit 1
fi

install -m 0755 "$BIN_PATH" "${INSTALL_DIR}/swizzle-rt"
echo "Installed swizzle-rt (${TARGET}-${VARIANT}) to ${INSTALL_DIR}/swizzle-rt"

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo "Add ${INSTALL_DIR} to your PATH:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac

echo "Run 'swizzle-rt --help' to get started."
