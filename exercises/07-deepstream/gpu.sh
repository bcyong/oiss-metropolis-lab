#!/usr/bin/env bash
# Runs inside the DeepStream container, from the repo root. The README's docker command calls it:
#   bash exercises/07-deepstream/gpu.sh all        (or check, run, bench; more options: gpu.py --help)
#
# DeepStream's containers leave out some GStreamer plugins, among them the one that reads MP4
# files (qtdemux, in gstreamer1.0-plugins-good). If it's missing, this installs them with the
# script DeepStream ships for that. It also installs python3 if the image has none. Both go
# into the container only and are gone when it exits. Files written to the mounted repo are
# then given back to your user (HOST_UID), so they aren't left owned by root.
set -uo pipefail
cd "$(dirname "$0")/../.."
if ! gst-inspect-1.0 qtdemux >/dev/null 2>&1; then
  echo "installing the GStreamer plugins DeepStream leaves out (qtdemux reads MP4)"
  /opt/nvidia/deepstream/deepstream/user_additional_install.sh
fi
if ! command -v python3 >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y -qq python3
fi
python3 exercises/07-deepstream/deepstream_oiss/gpu.py "$@"
status=$?
if [ -n "${HOST_UID:-}" ]; then
  chown -R "${HOST_UID}:${HOST_GID:-$HOST_UID}" out/07-deepstream models 2>/dev/null || true
fi
exit $status
