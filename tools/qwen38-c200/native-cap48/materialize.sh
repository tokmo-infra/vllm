#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -eu
[ "$#" = 4 ] || { echo 'usage: materialize.sh DEV06_VLLM PACKAGE DEST ARTIFACTS' >&2; exit 2; }
base=$(realpath "$1")
pkg=$(realpath "$2")
dest=$3
artifacts=$(realpath "$4")
[ ! -e "$dest" ] && [ ! -L "$dest" ] && [ ! -e "$base/r6_sharedprecision" ]
(cd "$base"; sha256sum --strict -c "$pkg/dev06.sha256" "$pkg/stock-fallback.sha256")
(cd "$pkg"; grep '  overlay/' native.sha256 | sha256sum --strict -c -)
(cd "$pkg/overlay"; find . -type f | cut -c3- | LC_ALL=C sort) > "$pkg/overlay.actual"
LC_ALL=C sort "$pkg/cap48.paths" > "$pkg/overlay.expected"
cmp "$pkg/overlay.actual" "$pkg/overlay.expected"
verifier=${CAP48_ARTIFACT_VERIFIER:-$(dirname -- "$0")/build_native.py}
uv run --no-project --no-managed-python --offline --python /usr/bin/python3.12 -- \
    python -B "$verifier" --verify "$artifacts" "$pkg/native.sha256"
mkdir "$dest"
# Unlink overlay destinations before writing; inherited hardlinks must stay stock.
cp -al "$base" "$dest/vllm"
cp -r --remove-destination "$pkg/overlay/." "$dest/vllm/"
find "$dest/vllm" -name '*.pyc' -delete
(cd "$dest/vllm"
 sed -n 's|  overlay/|  |p' "$pkg/native.sha256" | sha256sum --strict -c -
 sha256sum --strict -c "$pkg/stock-fallback.sha256")
(cd "$base"; sha256sum --strict -c "$pkg/dev06.sha256" "$pkg/stock-fallback.sha256")
