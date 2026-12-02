# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
ARG BASE
FROM ${BASE} AS dev06-base

COPY decode/ /tmp/qwen38-dev06/decode/
COPY prefill/ /tmp/qwen38-dev06/prefill/
COPY decode.sha256 prefill.sha256 /opt/qwen38-dev06/
# The base has hardlinks between P and D. Unlink before replacing role files.
RUN set -eu; \
    dist=/usr/local/lib/python3.12/dist-packages; \
    p=/opt/qwen38-prefill; \
    test -x /usr/local/bin/qwen38-serve; \
    cp -r --remove-destination /tmp/qwen38-dev06/decode/. "$dist/"; \
    cp -r --remove-destination /tmp/qwen38-dev06/prefill/. "$p/"; \
    find "$dist/vllm" "$p/vllm" -name '*.pyc' -delete; \
    (cd "$dist" && sha256sum --quiet --strict -c /opt/qwen38-dev06/decode.sha256); \
    (cd "$p" && sha256sum --quiet --strict -c /opt/qwen38-dev06/prefill.sha256); \
    rm -rf /tmp/qwen38-dev06
