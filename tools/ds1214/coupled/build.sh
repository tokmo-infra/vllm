#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $(docker image inspect d17:pd27b --format '{{.Id}}') = sha256:6e0e3e3ab905e523fcc4259a03551779a3966e071b338ba508cbdf7064484031 ]]
bash -n cfg/serve.sh
DOCKER_BUILDKIT=0 docker build --network none -t "ds1214:rebuild" .
