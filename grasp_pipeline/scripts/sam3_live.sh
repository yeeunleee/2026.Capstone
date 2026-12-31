#!/usr/bin/env bash
# Authenticate only for the scoped sysfs clock writes; the app runs as this user.
set -euo pipefail
SAM3_LIVE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SAM3_LIVE_ROOT"
source activate.sh
sudo -v
exec python -m capstone_curobo.app sam3-live \
  --token-file "$SAM3_LIVE_ROOT/.cache/sam3-live-token" "$@"
