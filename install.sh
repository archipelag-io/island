#!/bin/sh
# Archipelag.io Island Installer
# Usage: curl -fsSL https://archipelag.io/install.sh | sh
#
# Environment variables:
#   ARCHIPELAG_VERSION  - Version to install (default: latest)
#   ISLAND_DIR          - Install directory (default: ~/.island)
#   SKIP_DOCKER         - Set to 1 to skip Docker setup

set -e

REPO="archipelag-io/island"
INSTALL_DIR="${ISLAND_DIR:-$HOME/.island}"
BIN_DIR="$INSTALL_DIR/bin"
CONFIG_DIR="$INSTALL_DIR"
BINARY_NAME="island"

# Colors (disabled if not a terminal)
if [ -t 1 ]; then
    BOLD="\033[1m"
    GREEN="\033[32m"
    YELLOW="\033[33m"
    RED="\033[31m"
    RESET="\033[0m"
else
    BOLD="" GREEN="" YELLOW="" RED="" RESET=""
fi

info()  { printf "${GREEN}>${RESET} %s\n" "$1"; }
warn()  { printf "${YELLOW}!${RESET} %s\n" "$1"; }
error() { printf "${RED}x${RESET} %s\n" "$1" >&2; exit 1; }

# Detect OS and architecture
detect_platform() {
    OS=$(uname -s | tr '[:upper:]' '[:lower:]')
    ARCH=$(uname -m)

    case "$OS" in
        linux)  OS_NAME="linux" ;;
        darwin) OS_NAME="darwin" ;;
        *)      error "Unsupported operating system: $OS" ;;
    esac

    case "$ARCH" in
        x86_64|amd64)   ARCH_NAME="x86_64" ;;
        aarch64|arm64)  ARCH_NAME="aarch64" ;;
        *)              error "Unsupported architecture: $ARCH" ;;
    esac

    PLATFORM="${OS_NAME}-${ARCH_NAME}"
}

# Get latest version from GitHub releases
get_latest_version() {
    if [ -n "$ARCHIPELAG_VERSION" ]; then
        VERSION="$ARCHIPELAG_VERSION"
        return
    fi

    info "Checking latest version..."
    VERSION=$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
        | grep '"tag_name"' | head -1 | sed 's/.*"v\(.*\)".*/\1/')

    if [ -z "$VERSION" ]; then
        error "Could not determine latest version. Set ARCHIPELAG_VERSION manually."
    fi
}

# Compare a download with the release's published SHA-256 checksum
verify_checksum() {
    FILE="$1"
    NAME="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL=$(sha256sum "$FILE" | awk '{print $1}')
    elif command -v shasum >/dev/null 2>&1; then
        ACTUAL=$(shasum -a 256 "$FILE" | awk '{print $1}')
    else
        rm -f "$FILE"
        error "sha256sum or shasum is needed to verify the download."
    fi

    if [ -z "$CHECKSUMS" ]; then
        CHECKSUMS=$(curl -fsSL "$DOWNLOAD_BASE/checksums-${VERSION}.sha256") || CHECKSUMS=""
    fi
    EXPECTED=$(printf '%s\n' "$CHECKSUMS" | awk -v n="$NAME" '$2 == n {print $1}')

    if [ -z "$EXPECTED" ]; then
        rm -f "$FILE"
        error "No published checksum found for $NAME. Nothing was installed."
    fi
    if [ "$ACTUAL" != "$EXPECTED" ]; then
        rm -f "$FILE"
        error "Checksum mismatch for $NAME. Nothing was installed."
    fi
    info "Checksum verified for $NAME"
}

# Best guess of the placement region from the system time zone. Prints nothing
# when unsure; the operator can set host.region later.
guess_region() {
    ZONE="${TZ:-}"
    if [ -z "$ZONE" ] && [ -L /etc/localtime ]; then
        ZONE=$(readlink /etc/localtime | sed 's#.*zoneinfo/##')
    fi
    if [ -z "$ZONE" ] && [ -f /etc/timezone ]; then
        ZONE=$(cat /etc/timezone)
    fi
    case "$ZONE" in
        Europe/Stockholm|Europe/Oslo|Europe/Copenhagen|Europe/Helsinki|Europe/Tallinn|Europe/Riga|Europe/Vilnius) echo "eu-north" ;;
        Europe/London|Europe/Dublin|Europe/Paris|Europe/Lisbon|Europe/Madrid|Europe/Brussels) echo "eu-west" ;;
        Europe/Zurich|Europe/Berlin|Europe/Vienna|Europe/Amsterdam|Europe/Prague|Europe/Warsaw|Europe/Rome|Europe/Budapest|Europe/Luxembourg|Europe/Vaduz) echo "eu-central" ;;
        America/New_York|America/Toronto|America/Detroit) echo "us-east" ;;
        America/Chicago|America/Winnipeg) echo "us-central" ;;
        America/Los_Angeles|America/Vancouver) echo "us-west" ;;
        Asia/Tokyo|Asia/Seoul) echo "ap-northeast" ;;
        Asia/Singapore|Asia/Kuala_Lumpur|Australia/Sydney|Australia/Melbourne) echo "ap-southeast" ;;
    esac
}

# The NVIDIA build links the CUDA libraries and does not start without them,
# so pick it only when the GPU and those libraries are both present.
# ARCHIPELAG_CUDA=0 always installs the regular build.
want_cuda() {
    [ "$PLATFORM" = "linux-x86_64" ] || return 1
    [ "${ARCHIPELAG_CUDA:-}" != "0" ] || return 1
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    nvidia-smi -L 2>/dev/null | grep -q GPU || return 1

    # The CUDA build needs compute capability 8.0 (RTX 30 series, A100 or newer).
    CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    case "$CAP" in
        [1-7].*)
            warn "NVIDIA GPU found with compute capability $CAP; image generation needs 8.0 or newer. Installing the regular build."
            return 1 ;;
    esac

    LIBS=$( (ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null) | awk '{print $1}')
    MISSING=""
    for lib in libcuda.so.1 libcublas.so.12 libcublasLt.so.12 libcurand.so.10 libnvrtc.so.12; do
        printf '%s\n' "$LIBS" | grep -qx "$lib" || MISSING="$MISSING $lib"
    done
    if [ -n "$MISSING" ]; then
        warn "NVIDIA GPU found, but the CUDA 12 libraries are missing:$MISSING"
        warn "Installing the regular build, which does not take image Jobs. Install the CUDA 12 runtime libraries and run this installer again to use the GPU."
        return 1
    fi
    return 0
}

# Download and install the binary
download_binary() {
    DOWNLOAD_BASE="https://github.com/${REPO}/releases/download/v${VERSION}"
    mkdir -p "$BIN_DIR"

    if want_cuda; then
        ASSET_NAME="${BINARY_NAME}-${VERSION}-${PLATFORM}-cuda"
        info "NVIDIA GPU and CUDA libraries found. Downloading the CUDA build of ${BINARY_NAME} v${VERSION}..."
        HTTP_CODE=$(curl -fsSL -w '%{http_code}' -o "$BIN_DIR/$BINARY_NAME" "$DOWNLOAD_BASE/${ASSET_NAME}") || true
        if [ "$HTTP_CODE" = "200" ]; then
            verify_checksum "$BIN_DIR/$BINARY_NAME" "$ASSET_NAME"
            chmod +x "$BIN_DIR/$BINARY_NAME"
            info "Installed to $BIN_DIR/$BINARY_NAME"
            return
        fi
        rm -f "$BIN_DIR/$BINARY_NAME"
        warn "v${VERSION} has no CUDA build. Installing the regular build."
    fi

    ASSET_NAME="${BINARY_NAME}-${VERSION}-${PLATFORM}"
    URL="$DOWNLOAD_BASE/${ASSET_NAME}"

    info "Downloading ${BINARY_NAME} v${VERSION} for ${PLATFORM}..."

    HTTP_CODE=$(curl -fsSL -w '%{http_code}' -o "$BIN_DIR/$BINARY_NAME" "$URL")
    if [ "$HTTP_CODE" != "200" ]; then
        rm -f "$BIN_DIR/$BINARY_NAME"
        error "Download failed (HTTP $HTTP_CODE). Check that v${VERSION} has a release for ${PLATFORM}."
    fi

    verify_checksum "$BIN_DIR/$BINARY_NAME" "$ASSET_NAME"
    chmod +x "$BIN_DIR/$BINARY_NAME"
    info "Installed to $BIN_DIR/$BINARY_NAME"
}

# Verify the binary runs
verify_binary() {
    if "$BIN_DIR/$BINARY_NAME" --help >/dev/null 2>&1; then
        info "Binary verified OK"
    else
        # macOS Gatekeeper may block it
        if [ "$OS_NAME" = "darwin" ]; then
            warn "macOS blocked the binary. Removing quarantine flag..."
            xattr -d com.apple.quarantine "$BIN_DIR/$BINARY_NAME" 2>/dev/null || true
            if "$BIN_DIR/$BINARY_NAME" --help >/dev/null 2>&1; then
                info "Binary verified OK (quarantine removed)"
            else
                warn "Binary may still be blocked. Open System Settings > Privacy & Security to allow it."
            fi
        else
            error "Binary failed to run. Try downloading manually from: https://github.com/${REPO}/releases"
        fi
    fi
}

# Check for and install Docker if needed
setup_docker() {
    if [ "$SKIP_DOCKER" = "1" ]; then
        warn "Skipping Docker setup (SKIP_DOCKER=1)"
        DOCKER_AVAILABLE=false
        return
    fi

    # Check if Docker is already available
    if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        info "Docker is already running"
        DOCKER_AVAILABLE=true
        return
    fi

    if [ "$OS_NAME" = "darwin" ]; then
        setup_docker_macos
    elif [ "$OS_NAME" = "linux" ]; then
        setup_docker_linux
    fi
}

setup_docker_macos() {
    # Docker is optional: chat models and WASM Cargos run without it.
    # Start Colima if it is already installed; never install anything unasked.
    if command -v colima >/dev/null 2>&1; then
        info "Starting Colima (this may take a minute)..."
        if colima start --cpu 2 --memory 4 >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
            info "Docker is ready (via Colima)"
            DOCKER_AVAILABLE=true
            return
        fi
        warn "Colima did not start, so container Cargos are skipped. Chat models still run."
        warn "To try again later: colima start"
    else
        info "Docker isn't running, so container Cargos are skipped. Chat models still run."
        info "To add Docker later: brew install colima docker && colima start"
    fi
    DOCKER_AVAILABLE=false
}

setup_docker_linux() {
    # On Linux, we bundle crun (lightweight OCI runtime) — no Docker needed
    info "Setting up bundled container runtime (crun)..."

    # Map architecture for crun binary name
    case "$ARCH_NAME" in
        x86_64)   CRUN_PLATFORM="linux-x86_64" ;;
        aarch64)  CRUN_PLATFORM="linux-aarch64" ;;
        *)        warn "No bundled crun for $ARCH_NAME"; DOCKER_AVAILABLE=false; return ;;
    esac

    CRUN_URL="https://github.com/${REPO}/releases/download/v${VERSION}/crun-${CRUN_PLATFORM}"
    CRUN_PATH="$BIN_DIR/crun"

    if [ -f "$CRUN_PATH" ]; then
        info "crun already installed"
        DOCKER_AVAILABLE=true
        return
    fi

    info "Downloading crun for ${CRUN_PLATFORM}..."
    if curl -fsSL -o "$CRUN_PATH" "$CRUN_URL"; then
        verify_checksum "$CRUN_PATH" "crun-${CRUN_PLATFORM}"
        chmod +x "$CRUN_PATH"
        info "crun installed to $CRUN_PATH"
        DOCKER_AVAILABLE=true
    else
        warn "Failed to download crun. Container workloads won't be available."
        warn "The Island will still run WASM workloads."
        DOCKER_AVAILABLE=false
    fi
}

# Create default config if none exists
create_config() {
    CONFIG_FILE="$CONFIG_DIR/config.toml"

    if [ -f "$CONFIG_FILE" ]; then
        info "Config already exists at $CONFIG_FILE"
        return
    fi

    REGION=$(guess_region)
    if [ -n "$REGION" ]; then
        REGION_LINE="region = \"$REGION\""
        info "Region from your time zone: $REGION (change it in the config if wrong)"
    else
        REGION_LINE="# region = \"eu-central\"   # not detected; see the setup guide for region names"
    fi

    HOSTNAME=$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo "my-host")

    info "Creating default config at $CONFIG_FILE"
    cat > "$CONFIG_FILE" << EOF
# Archipelag.io Island Configuration
# Docs: https://docs.archipelag.io/getting-started/for-hosts/

[host]
name = "${HOSTNAME}"
${REGION_LINE}

[coordinator]
nats_url = "tls://island:f925ab35cc3c46e51af6bb9fb900ed47e16c940e4e196bc4@sail.archipelag.io:4222"
api_url = "https://app.archipelag.io"

[workload]
llm_chat_image = "ghcr.io/archipelag-io/llm-chat:latest"
gpu_devices = []

[workload.resource_limits]
memory_mb = 4096
read_only_rootfs = true
tmpfs_size_mb = 256
network_disabled = true

[cache]
enable_preload = false
max_cached_images = 10

[model_cache]
max_cache_gb = 20

# Downloads starter models that fit this machine (several GB). Set to false to skip.
[preload]
enabled = true

[signing]
enabled = true
require_signature = false

[registry]
enabled = true
require_digest = false
EOF
    # The config holds a credential
    chmod 600 "$CONFIG_FILE"
}

# Add to PATH
setup_path() {
    SHELL_NAME=$(basename "$SHELL" 2>/dev/null || echo "sh")
    EXPORT_LINE="export PATH=\"$BIN_DIR:\$PATH\""

    # Check if already in PATH
    case ":$PATH:" in
        *":$BIN_DIR:"*) return ;;
    esac

    case "$SHELL_NAME" in
        zsh)  RC_FILE="$HOME/.zshrc" ;;
        bash) RC_FILE="$HOME/.bashrc" ;;
        fish)
            EXPORT_LINE="fish_add_path $BIN_DIR"
            RC_FILE="$HOME/.config/fish/config.fish"
            ;;
        *)    RC_FILE="$HOME/.profile" ;;
    esac

    if [ -f "$RC_FILE" ] && grep -q "$BIN_DIR" "$RC_FILE" 2>/dev/null; then
        return
    fi

    # Create parent directory if needed (e.g. ~/.config/fish/)
    mkdir -p "$(dirname "$RC_FILE")"

    info "Adding $BIN_DIR to PATH in $RC_FILE"
    echo "" >> "$RC_FILE"
    echo "# Archipelag.io Island" >> "$RC_FILE"
    echo "$EXPORT_LINE" >> "$RC_FILE"
}

# Print next steps
print_success() {
    printf "\n"
    printf "${BOLD}${GREEN}Archipelag.io Island v${VERSION} installed!${RESET}\n"
    printf "\n"
    printf "  Binary:  %s\n" "$BIN_DIR/$BINARY_NAME"
    printf "  Config:  %s\n" "$CONFIG_DIR/config.toml"

    if [ "$DOCKER_AVAILABLE" = "true" ]; then
        printf "  Docker:  ready\n"
    else
        printf "  Docker:  not available (Cargos that need containers are skipped)\n"
    fi

    printf "\n"
    printf "${BOLD}To start the Island:${RESET}\n"
    printf "\n"

    case ":$PATH:" in
        *":$BIN_DIR:"*)
            printf "  island --agent --config %s\n" "$CONFIG_DIR/config.toml"
            ;;
        *)
            printf "  source %s\n" "$RC_FILE"
            printf "  island --agent --config %s\n" "$CONFIG_DIR/config.toml"
            ;;
    esac

    printf "\n"
    printf "${BOLD}Then:${RESET}\n"
    printf "\n"
    printf "  1. The Island prints a pairing code (valid for 10 minutes).\n"
    printf "     Enter it at https://app.archipelag.io/pair\n"
    printf "  2. The team approves new Islands by hand. Jobs arrive after that.\n"
    printf "\n"
    printf "  Guide: https://docs.archipelag.io/getting-started/for-hosts/\n"
    printf "\n"
}

# Main
main() {
    printf "\n${BOLD}Archipelag.io Island Installer${RESET}\n\n"

    detect_platform
    info "Detected platform: $PLATFORM"

    get_latest_version
    download_binary
    verify_binary
    setup_docker
    create_config
    setup_path
    print_success
}

main
