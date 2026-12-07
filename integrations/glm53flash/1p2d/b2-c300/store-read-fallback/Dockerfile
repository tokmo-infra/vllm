ARG BASE=local/glm53flash-k5:c300-legacybf1205a
FROM ${BASE}
LABEL org.tokmo.glm53.patch="mooncake-store-read-fallback-20261207"
COPY scheduler.py /usr/local/lib/python3.14/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py
