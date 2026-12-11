#!/usr/bin/env bash
# Install the Jasper conversation-agent custom component onto the HA host.
#
#   usage: ./scripts/install.sh
#
# Copies custom_components/jasper -> /config/custom_components/jasper on the
# HA VM (homeassistant.local) over SSH, then you restart HA from the UI and add the
# integration (Settings > Devices & Services > Add Integration > "Jasper").
#
# This script only *copies files*. It does not restart HA and does not create
# the config entry — those are deliberate manual steps so you control when HA
# bounces and you enter the Radiance API key yourself.
set -euo pipefail

HA_HOST="${HA_HOST:-root@homeassistant.local}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SRC="$(cd "$(dirname "$0")/.." && pwd)/custom_components/jasper"
DEST_DIR="/config/custom_components"

if [[ ! -d "$SRC" ]]; then
  echo "ERROR: source dir not found: $SRC" >&2
  exit 1
fi

echo ">> Staging jasper/ on $HA_HOST:$DEST_DIR"
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new "$HA_HOST" \
  "mkdir -p '$DEST_DIR/jasper'"

echo ">> Copying files (tar over ssh — no SFTP subsystem needed)"
# scp's default SFTP mode fails if the host has no sftp subsystem, so pipe a tar
# instead: only needs tar on both ends. Exclude stray bytecode.
tar --exclude='__pycache__' -C "$SRC" -cf - . \
  | ssh -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new "$HA_HOST" \
      "tar -xf - -C '$DEST_DIR/jasper'"

echo ">> Verifying on host"
ssh -i "$SSH_KEY" "$HA_HOST" "ls -1 '$DEST_DIR/jasper'"

echo ">> Done. Next (manual, on purpose):"
cat <<'EOF'

  1. Restart HA:  Settings > System > Restart   (or: ssh $HA_HOST 'ha core restart')
  2. Add the integration:
       Settings > Devices & Services > Add Integration > search "Jasper"
       - Endpoint : http://radiance.lan:8090
       - Model    : qwen4-35b-a3b-iq4r
       - API key  : the contents of ~/radiance/api-key on the desktop
     The flow verifies the key against /v1/models before saving.
  3. Point the Dot's Assist pipeline at the Jasper agent
     (Settings > Voice assistants > your pipeline > Conversation agent = Jasper),
     or leave conversation.home_assistant for HA control and test Jasper via
     Settings > Conversations first.

EOF