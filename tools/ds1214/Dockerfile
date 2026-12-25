ARG BASE_IMAGE=d17:nosync2
FROM ${BASE_IMAGE}
COPY ds1214/ /opt/ds1214/
COPY vllm/ /usr/local/lib/python3.14/dist-packages/vllm/
RUN bash /opt/ds1214/install.sh
ENV DS1214_KV_LAYOUT=fp4 DS1214_NO_SPLIT=1
ENTRYPOINT ["python3", "/opt/ds1214/entrypoint.py"]
