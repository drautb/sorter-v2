#!/usr/bin/env bash
# install-hw-decode.sh — what the experimental hardware JPEG decode needs, on an
# Orange Pi 5 (RK3588) running Ubuntu Jammy, the base SorterOS uses.
#
# Opt-in: nothing else installs these. Then turn the decode on in Settings >
# Tuning > Camera decoding (or [camera_decode] hardware = true).
#
#   - the Rockchip MPP and RGA libraries and their GStreamer plugin
#     (mppjpegdec), from the liujianfeng1994/rockchip-multimedia PPA, a
#     third-party archive that packages Rockchip's own sources;
#   - GStreamer's GObject bindings, and PyGObject built for the backend's
#     Python into software/sorter/backend/.hw_decode_site. It lives there and
#     not in the backend's .venv because the backend keeps .venv exactly to
#     uv.lock and would remove it on the next update.
#
# Usage:
#   software/scripts/install-hw-decode.sh            # install, then check
#   software/scripts/install-hw-decode.sh --check    # only check
#   software/scripts/install-hw-decode.sh --remove   # take PyGObject out again

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$(cd "$HERE/../sorter/backend" && pwd)"
SITE_DIR="$BACKEND_DIR/.hw_decode_site"
PY="$BACKEND_DIR/.venv/bin/python"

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

case "${1:-}" in
    --check)
        check; exit $?;;
    --remove)
        rm -rf "$SITE_DIR"
        ok "Removed $SITE_DIR. The apt packages stay; the backend decodes in software."
        exit 0;;
    --help|-h)
        sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
        exit 0;;
    "") ;;
    *)
        err "unknown arg: $1"; exit 1;;
esac

if [[ "$(uname -m)" != "aarch64" ]] || ! grep -qa rockchip /proc/device-tree/compatible 2>/dev/null; then
    err "This is for Rockchip boards (the Orange Pi 5); nothing to do here."
    exit 1
fi
if [[ "$(. /etc/os-release && echo "${VERSION_CODENAME:-}")" != "jammy" ]]; then
    warn "The PPA builds for Ubuntu Jammy; this is $(. /etc/os-release && echo "$PRETTY_NAME"). Trying anyway."
fi

log "Adding the Rockchip multimedia PPA and installing MPP, RGA and the GStreamer plugin..."
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq software-properties-common
sudo add-apt-repository -y ppa:liujianfeng1994/rockchip-multimedia
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    librockchip-mpp1 librga2 gstreamer1.0-rockchip1 rockchip-multimedia-config \
    gstreamer1.0-tools gstreamer1.0-plugins-base \
    gir1.2-gstreamer-1.0 gir1.2-gst-plugins-base-1.0 \
    libgirepository1.0-dev libcairo2-dev pkg-config
ok "System packages installed"

if gst-inspect-1.0 mppjpegdec >/dev/null 2>&1; then
    ok "GStreamer has mppjpegdec"
else
    err "gst-inspect-1.0 does not list mppjpegdec; the plugin did not install"
    exit 1
fi

for dev in /dev/mpp_service /dev/rga; do
    if [[ -e "$dev" && ! -r "$dev" ]]; then
        warn "$dev is not readable by $USER ($(stat -c '%U:%G %a' "$dev")); add $USER to its group and log in again"
    fi
done

UV="$(command -v uv || true)"
[[ -z "$UV" && -x "$HOME/.local/bin/uv" ]] && UV="$HOME/.local/bin/uv"
[[ -z "$UV" && -x /usr/local/bin/uv ]] && UV=/usr/local/bin/uv
if [[ -z "$UV" ]]; then
    err "uv not found"; exit 1
fi

# PyGObject 3.50+ needs girepository-2.0 (GLib 2.80+), which Jammy lacks.
log "Building PyGObject for the backend's Python into $SITE_DIR (a few minutes)..."
"$UV" pip install --python "$PY" --target "$SITE_DIR" "pygobject>=3.48,<3.50" "pycairo>=1.29"
ok "PyGObject installed"

check && ok "Done. Turn it on in Settings > Tuning > Camera decoding."
