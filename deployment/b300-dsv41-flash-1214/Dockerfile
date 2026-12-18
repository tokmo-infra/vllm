FROM sha256:a86b02fd42b62d1ebc1804f96e276b3b46999addba44b615ec083548cd7ee2d9
LABEL org.opencontainers.image.revision="533127d0a5d39456a564904b51df3a365b8cab28" \
      org.opencontainers.image.version="flash-1214-533127d0-cu135"
COPY vllm/ /usr/local/lib/python3.14/dist-packages/vllm/
COPY files.sha256 /opt/flash1214/files.sha256
RUN cd /usr/local/lib/python3.14/dist-packages && \
    sha256sum -c /opt/flash1214/files.sha256 && \
    python3 -IB -c 'from pathlib import Path; import json; files = json.load(open("vllm/tokmo_github_runtime_manifest.json")); [compile(Path(p).read_bytes(), p, "exec") for p in files]'
