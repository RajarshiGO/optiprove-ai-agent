# Sandbox for compiling and running untrusted, LLM-written C.
# The container gets no network, capped memory/pids and no capabilities (see sandbox.py).
FROM debian:trixie-slim
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      gcc libc6-dev cbmc coreutils \
 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 runner
USER runner
WORKDIR /work
