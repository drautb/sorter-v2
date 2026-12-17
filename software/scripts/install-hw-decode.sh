#!/usr/bin/env bash
# install-hw-decode.sh — what the experimental hardware JPEG decode needs, on an
# RK3588 board (Orange Pi 5) running Rockchip's vendor kernel.
#
# Opt-in: nothing else installs these. Then turn the decode on in Settings >
# Tuning > Camera decoding (or [camera_decode] hardware = true).
#
#   - Rockchip's MPP and RGA libraries and their GStreamer plugin (mppjpegdec):
#     from the apt sources the machine already has if they carry them, else
#     from the liujianfeng1994/rockchip-multimedia PPA, a third-party archive
#     that packages Rockchip's sources. The PPA is pinned so that only those
#     packages can come from it. When the PPA has no build for this Ubuntu
#     release, --ppa-suite takes another release's (noble, say): those
#     packages need only libc and GStreamer, so a newer Ubuntu runs them, but
#     it is a mix of releases, so it is asked for, not assumed;
#   - GStreamer's GObject bindings, and PyGObject built for the backend's
#     Python into software/sorter/backend/.hw_decode_site. It lives there and
#     not in .venv, which the backend keeps exactly to uv.lock.
#
# Usage:
#   software/scripts/install-hw-decode.sh                     # install, then check
#   software/scripts/install-hw-decode.sh --ppa-suite noble   # PPA from another release
#   software/scripts/install-hw-decode.sh --check             # only check
#   software/scripts/install-hw-decode.sh --remove            # undo (packages stay)

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd "$HERE/../sorter/backend" && pwd)"
SITE_DIR="$BACKEND_DIR/.hw_decode_site"
PY="$BACKEND_DIR/.venv/bin/python"

PPA_OWNER="liujianfeng1994"
PPA_NAME="rockchip-multimedia"
PPA_URL="https://ppa.launchpadcontent.net/$PPA_OWNER/$PPA_NAME/ubuntu"
PPA_ORIGIN="LP-PPA-$PPA_OWNER-$PPA_NAME"
SOURCES_FILE="/etc/apt/sources.list.d/sorter-rockchip-multimedia.sources"
PIN_FILE="/etc/apt/preferences.d/sorter-rockchip-multimedia"
KEYRING="/etc/apt/keyrings/sorter-rockchip-multimedia.gpg"
ROCKCHIP_PACKAGES=(librockchip-mpp1 librga2 gstreamer1.0-rockchip1)

BLUE='\033[0;34m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; RED='\033[0;31m'; RESET='\033[0m'
log()  { echo -e "${BLUE}[hw-decode]${RESET} $*"; }
ok()   { echo -e "${GREEN}[hw-decode]${RESET} $*"; }
warn() { echo -e "${YELLOW}[hw-decode]${RESET} $*"; }
err()  { echo -e "${RED}[hw-decode]${RESET} $*" >&2; }

check() {
    log "Checking from the backend's Python..."
    if [[ ! -x "$PY" ]]; then
        err "no backend environment at $PY (run software/install.sh first)"
        return 1
    fi
    "$PY" - <<EOF
import sys
sys.path.insert(0, "$BACKEND_DIR")
from vision import hw_jpeg
ok = hw_jpeg.available()
s = hw_jpeg.status()
print(("ready: " + str(s["mode"])) if ok else ("not available: " + s["reason"]))
sys.exit(0 if ok else 1)
EOF
}

remove_ppa() {
    sudo rm -f "$SOURCES_FILE" "$PIN_FILE" "$KEYRING"
}

PPA_SUITE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            check; exit $?;;
        --remove)
            rm -rf "$SITE_DIR"
            remove_ppa
            sudo apt-get update -qq || true
            ok "Removed PyGObject and the PPA source. Installed packages stay; the backend decodes in software."
            exit 0;;
        --ppa-suite)
            PPA_SUITE="${2:-}"; shift 2;;
        --help|-h)
            sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
            exit 0;;
        *)
            err "unknown arg: $1"; exit 1;;
    esac
done

# --- The board and kernel ----------------------------------------------------
if [[ "$(uname -m)" != "aarch64" ]] || ! grep -qa rockchip /proc/device-tree/compatible 2>/dev/null; then
    err "This is for Rockchip boards (the Orange Pi 5); nothing to do here."
    exit 1
fi
if [[ ! -e /dev/mpp_service ]]; then
    err "No /dev/mpp_service: this kernel ($(uname -r)) has no Rockchip MPP driver."
    err "MPP needs Rockchip's vendor kernel (…-rk35xx); a mainline kernel cannot use it."
    exit 1
fi
for dev in /dev/mpp_service /dev/rga; do
    if [[ -e "$dev" && ! ( -r "$dev" && -w "$dev" ) ]]; then
        group="$(stat -c %G "$dev")"
        err "$USER cannot use $dev (it belongs to the $group group). Run:"
        err "  sudo usermod -aG $group $USER    # then log out and in, and restart the backend"
        exit 1
    fi
done
ok "Kernel $(uname -r) has MPP and RGA, and $USER can use them"

CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-}")"

# --- MPP, RGA and the GStreamer plugin -----------------------------------------
in_sources() { apt-cache show "$1" >/dev/null 2>&1; }

# An earlier version of this script added the PPA with add-apt-repository,
# which breaks apt-get update on a release the PPA does not build for.
if grep -rlqs "$PPA_OWNER/$PPA_NAME" /etc/apt/sources.list.d/ --exclude="$(basename "$SOURCES_FILE")"; then
    warn "Taking out the PPA entry an earlier run of this script added"
    sudo add-apt-repository --remove -y "ppa:$PPA_OWNER/$PPA_NAME" >/dev/null 2>&1 || true
fi

sudo apt-get update -qq
if in_sources gstreamer1.0-rockchip1; then
    ok "This machine's apt sources carry the Rockchip packages"
else
    suite="${PPA_SUITE:-$CODENAME}"
    if ! curl -fsI "$PPA_URL/dists/$suite/Release" >/dev/null; then
        err "The $PPA_NAME PPA has no build for '$suite'."
        if [[ -z "$PPA_SUITE" ]]; then
            err "Its builds for an older Ubuntu should run here. To use them, run again with:"
            err "  $0 --ppa-suite noble"
        fi
        exit 1
    fi
    [[ "$suite" != "$CODENAME" ]] && warn "Using the PPA's '$suite' build on '$CODENAME' (asked for with --ppa-suite)"

    log "Fetching the PPA's signing key from Launchpad..."
    fingerprint="$(curl -fsS "https://api.launchpad.net/1.0/~$PPA_OWNER/+archive/ubuntu/$PPA_NAME" \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["signing_key_fingerprint"])')"
    sudo install -d -m 0755 /etc/apt/keyrings
    curl -fsS "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0x$fingerprint" \
        | gpg --dearmor | sudo tee "$KEYRING" >/dev/null

    # Nothing from the PPA but the packages named here: everything else it
    # carries (ffmpeg, mesa, ...) is pinned below the machine's own sources.
    sudo tee "$PIN_FILE" >/dev/null <<EOF
Package: *
Pin: release o=$PPA_ORIGIN
Pin-Priority: -1

Package: ${ROCKCHIP_PACKAGES[*]}
Pin: release o=$PPA_ORIGIN
Pin-Priority: 500
EOF
    sudo tee "$SOURCES_FILE" >/dev/null <<EOF
Types: deb
URIs: $PPA_URL
Suites: $suite
Components: main
Signed-By: $KEYRING
EOF
    if ! sudo apt-get update -qq; then
        err "apt could not read the PPA; taking it out again"
        remove_ppa
        sudo apt-get update -qq || true
        exit 1
    fi
    ok "PPA added, pinned to ${ROCKCHIP_PACKAGES[*]}"
fi

# PyGObject 3.50+ builds against girepository-2.0 (GLib 2.80+); older Ubuntu
# (Jammy) has only girepository-1.0 and needs PyGObject below 3.50.
if in_sources libgirepository-2.0-dev; then
    GIREPO_DEV=libgirepository-2.0-dev
    PYGOBJECT='pygobject>=3.50'
else
    GIREPO_DEV=libgirepository1.0-dev
    PYGOBJECT='pygobject>=3.48,<3.50'
fi

log "Installing MPP, RGA, the GStreamer plugin and the build tools for PyGObject..."
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    "${ROCKCHIP_PACKAGES[@]}" \
    gstreamer1.0-tools gstreamer1.0-plugins-base \
    gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
    "$GIREPO_DEV" libcairo2-dev pkg-config build-essential
ok "System packages installed"

if gst-inspect-1.0 mppjpegdec >/dev/null 2>&1; then
    ok "GStreamer has mppjpegdec"
else
    err "gst-inspect-1.0 does not list mppjpegdec; the plugin did not install or does not load:"
    gst-inspect-1.0 mppjpegdec 2>&1 | tail -5 >&2 || true
    exit 1
fi

# --- PyGObject for the backend's Python --------------------------------------
UV="$(command -v uv || true)"
[[ -z "$UV" && -x "$HOME/.local/bin/uv" ]] && UV="$HOME/.local/bin/uv"
[[ -z "$UV" && -x /usr/local/bin/uv ]] && UV=/usr/local/bin/uv
if [[ -z "$UV" ]]; then
    err "uv not found"; exit 1
fi

log "Building $PYGOBJECT for the backend's Python into $SITE_DIR (a few minutes)..."
"$UV" pip install --python "$PY" --target "$SITE_DIR" "$PYGOBJECT" "pycairo>=1.29"
ok "PyGObject installed"

check && ok "Done. Turn it on in Settings > Tuning > Camera decoding."
