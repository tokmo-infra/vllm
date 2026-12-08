ARG BASE=local/glm53flash-k5:c300-legacybf1205a
FROM ${BASE}
LABEL org.tokmo.glm53.profile="b2-c300-role-source-store-fallback-20261208"
COPY store_scheduler.py /usr/local/lib/python3.14/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py
COPY release/ /opt/glm53-c300/
ENTRYPOINT ["python3", "-B", "/opt/glm53-c300/activate.py"]
