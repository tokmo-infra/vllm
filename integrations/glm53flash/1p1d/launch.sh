#!/usr/bin/env bash
# Entrypoint for the pinned live deployment. Never removes an existing container.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
role=${NODE_ROLE:?set NODE_ROLE=p on 85 or d1 on 86}
case "$role" in p|d1) ;; *) exit 2;; esac
base=/var/cache/glm-r6-kv-rust-c160-1130/python3-1130
case ${1:-} in
 dry-run) export R6_DEPLOY_ENV="$here/live/infra/deploy.env" ENGINE_IMAGE=$(cat "$here/live/launch/final-image.id"); exec bash "$here/live/launch/launch.sh" dry-run;;
 init-host) python3 "$here/live/infra/infra.py" init-host --node "$role"
   install -d -m 0755 "$base/launch"; install -d -m 0700 "$base/receipt"
   for f in "$here"/live/launch/*; do dest="$base/launch/$(basename "$f")"; if [[ -e "$dest" ]]; then cmp -- "$f" "$dest"; else install -m 0644 -- "$f" "$dest"; fi; done
   chmod 0755 "$base/launch/launch.sh" "$base/launch/validate.sh";;
 validate) for gate in pd-config gpu; do bash "$base/launch/validate.sh" "$gate" "$role" "$(cat "$here/live/launch/final-image.id")"; done;;
 models) export ENGINE_IMAGE=$(cat "$here/live/launch/final-image.id"); exec bash "$base/launch/launch.sh" models;;
 master|router) exec python3 "$here/live/infra/infra.py" start --node "$role" --service "$1";;
 store) exec python3 "$here/live/infra/infra.py" start --node "$role" --service "store-$role";;
 *) echo 'usage: NODE_ROLE=p|d1 bash launch.sh dry-run|init-host|validate|models|master|store|router' >&2; exit 2;;
esac
