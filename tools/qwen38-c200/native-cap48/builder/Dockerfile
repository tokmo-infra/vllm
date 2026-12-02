FROM local/qwen38-nvfp4:bd75f7ecd-8283
LABEL org.opencontainers.image.title="Qwen3.8 CAP48 CPU-only CUDA build stage" \
      org.qwen38.cap48.builder.base-id="sha256:5c375ad856c2ce455752dc506aa9b80aeec527979eb750540cb5fd559300d5ac" \
      org.qwen38.cap48.builder.nvdisasm-sha256="3c27bded09bd877807207b62db8186a0a9a359d10311ab6e2c885f9b418c9f41"
ENV NVIDIA_VISIBLE_DEVICES=void CUDA_VISIBLE_DEVICES="" UV_OFFLINE=1
COPY nvdisasm /usr/local/cuda/bin/nvdisasm
COPY verify.sh /opt/cap48-builder/verify.sh
RUN /bin/bash /opt/cap48-builder/verify.sh
ENTRYPOINT ["/bin/false"]
