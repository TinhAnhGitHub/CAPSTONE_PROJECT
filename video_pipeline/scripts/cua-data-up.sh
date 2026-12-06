#!/usr/bin/env bash
# Bring up the CUA data stack: local inference (Inkling captions, Qwen3-ASR on CPU, CPU autoshot) and the
# trimmed Prefect pipeline. State lives in its own folder on the sub disk, apart from the search stack's data.
#   scripts/cua-data-up.sh          start everything
#   scripts/cua-data-up.sh down     stop everything
set -euo pipefail

here="$(cd "$(dirname "$0")/.." && pwd)"
export DOCKER_LOCAL_VOLUME="${DOCKER_LOCAL_VOLUME_CUA:-/media/tinhanhnguyen/sub/system/capstone_cua_data}"
export CUA_EXPORT_DIR="${CUA_EXPORT_DIR:-/media/tinhanhnguyen/main/cua_data/export}"
export CUA_VIDEO_DIR="${CUA_VIDEO_DIR:-/media/tinhanhnguyen/main/cua_data/videos}"
mkdir -p "$DOCKER_LOCAL_VOLUME" "$CUA_EXPORT_DIR" "$CUA_VIDEO_DIR"

docker network inspect video_shared_net >/dev/null 2>&1 || docker network create video_shared_net

inference=(docker compose -f "$here/../inference/docker-compose.cua-data.yaml")
pipeline=(docker compose -p cua-data-pipeline -f "$here/docker/docker-compose.yaml"
          -f "$here/docker/docker-compose.cua-data.yaml")

case "${1:-up}" in
  up)
    "${inference[@]}" up -d
    "${pipeline[@]}" up -d --build
    ;;
  down)
    "${pipeline[@]}" down
    "${inference[@]}" down
    ;;
  *)
    echo "usage: $0 [up|down]" >&2
    exit 2
    ;;
esac
