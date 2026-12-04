# syntax=docker/dockerfile:1
FROM python:3.13-bookworm AS njoy-build
RUN apt-get update && apt-get install -y --no-install-recommends cmake gfortran \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch 2016.78 https://github.com/njoy/NJOY2016.git /tmp/njoy \
    && cmake -S /tmp/njoy -B /tmp/njoy-build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /tmp/njoy-build --parallel 2

FROM python:3.13-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends cmake g++ libgfortran5 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=njoy-build /tmp/njoy-build/njoy /usr/local/bin/njoy
COPY --from=njoy-build /tmp/njoy-build/libnjoy.so /usr/local/lib/
RUN ldconfig
ENV NJOY_EXEC=/usr/local/bin/njoy TARA_NJOY_EXEC=/usr/local/bin/njoy MPLBACKEND=Agg
COPY pyproject.toml /tmp/tara-ci-pyproject.toml
# Install the declared dependencies without installing a copy of TARA.
RUN python - <<'PY'
import subprocess
import sys
import tomllib

with open("/tmp/tara-ci-pyproject.toml", "rb") as file:
    project = tomllib.load(file)["project"]
dependencies = project["dependencies"] + project["optional-dependencies"]["test"]
subprocess.run(
    [sys.executable, "-m", "pip", "install", "--no-cache-dir", *dependencies,
     "nbclient", "nbformat", "ipykernel", "matplotlib", "seaborn"],
    check=True,
)
PY
