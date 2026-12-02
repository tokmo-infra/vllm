# SPDX-License-Identifier: Apache-2.0
ARG DEV06_IMAGE
ARG CAP48_BUILD_IMAGE
FROM ${CAP48_BUILD_IMAGE} AS native-build
COPY tools/qwen38-c200/native-cap48/kernel/ /opt/cap48-src/kernel/
COPY tools/qwen38-c200/native-cap48/native.sha256 tools/qwen38-c200/native-cap48/build.sh tools/qwen38-c200/native-cap48/build_native.py /opt/cap48-src/
RUN bash /opt/cap48-src/build.sh /opt/cap48-out

FROM ${DEV06_IMAGE}
ARG DEV06_D_VLLM=/usr/local/lib/python3.12/dist-packages/vllm
COPY tools/qwen38-c200/native-cap48/overlay/ /opt/qwen38-cap48-build/overlay/
COPY tools/qwen38-c200/native-cap48/cap48.paths tools/qwen38-c200/native-cap48/dev06.sha256 tools/qwen38-c200/native-cap48/stock-fallback.sha256 tools/qwen38-c200/native-cap48/native.sha256 tools/qwen38-c200/native-cap48/materialize.sh /opt/qwen38-cap48-build/
COPY --from=native-build /opt/cap48-out/ /r6-sharedprecision/
COPY tools/qwen38-c200/native-cap48/licenses/ /usr/share/licenses/qwen38-native-cap48/
COPY tools/qwen38-c200/native-cap48/entrypoint.sh /usr/local/bin/qwen38-cap48-serve
COPY tools/qwen38-c200/native-cap48/build_native.py /usr/local/libexec/qwen38-cap48/build_native.py
RUN CAP48_ARTIFACT_VERIFIER=/usr/local/libexec/qwen38-cap48/build_native.py \
    /bin/sh /opt/qwen38-cap48-build/materialize.sh "$DEV06_D_VLLM" /opt/qwen38-cap48-build /opt/qwen38-cap48 /r6-sharedprecision \
    && chmod 755 /usr/local/bin/qwen38-cap48-serve \
    && rm -rf /opt/qwen38-cap48-build
ENTRYPOINT ["/usr/local/bin/qwen38-cap48-serve"]
