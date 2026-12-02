FROM nvcr.io/nvidia/pytorch:22.07-py3@sha256:1a88617d1c1fbe45e65cb7dfdd1480cc7d8e35bd01c6fc38dd47695cc4cf07b9

COPY requirements-region.txt /tmp/project2-requirements-region.txt
RUN /opt/conda/bin/python -m pip install --no-cache-dir --require-hashes --no-deps \
    --only-binary=:all: --target /opt/project2-region-deps -r /tmp/project2-requirements-region.txt
WORKDIR /project2
