ARG DEBIAN_MIRROR=http://mirrors.ustc.edu.cn

FROM oven/bun:1 AS builder
WORKDIR /app

ARG VERSION
ENV VERSION=${VERSION}

COPY package.json bun.lock ./
COPY scripts/install-runtime.mjs ./scripts/install-runtime.mjs
RUN --mount=type=cache,target=/root/.bun/install/cache \
    bun install --frozen-lockfile

COPY ui/package.json ui/bun.lock ./ui/
RUN --mount=type=cache,target=/root/.bun/install/cache \
    cd ui && bun install --frozen-lockfile

COPY . .

RUN if [ -z "$VERSION" ]; then VERSION=$(bun -p "require('./package.json').version"); fi; \
    bun run bump "$VERSION"

RUN --mount=type=cache,target=/root/.bun/install/cache \
    bun run build:node

RUN --mount=type=cache,target=/root/.bun/install/cache \
    mkdir /runtime && cp package.json bun.lock /runtime/ && \
    cd /runtime && bun install --production --frozen-lockfile --ignore-scripts

FROM node:22-bookworm AS native-builder
ARG DEBIAN_MIRROR
RUN sed -i "s|http://deb.debian.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources
WORKDIR /native
COPY --from=builder /usr/local/bin/bun /usr/local/bin/bun
COPY scripts/build-native.ts ./scripts/build-native.ts
COPY native/onnx-async ./native/onnx-async
COPY native/ssru ./native/ssru
COPY native/hy-mt3 ./native/hy-mt3
RUN bun scripts/build-native.ts && \
    node -e 'const a=require("./dist/onnx-async-linux-"+process.arch+".node"); if(a.ssruVersion!==1||a.llmVersion!==1) process.exit(1)'

FROM debian:trixie-slim AS spirv-builder
ARG DEBIAN_MIRROR
RUN sed -i "s|http://deb.debian.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    glslang-tools \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /native
COPY --from=builder /usr/local/bin/bun /usr/local/bin/bun
COPY scripts/build-hy-mt3-vulkan.ts ./scripts/build-hy-mt3-vulkan.ts
COPY native/hy-mt3/vulkan_shaders ./native/hy-mt3/vulkan_shaders
RUN HY_MT3_VULKAN_EMIT_HEADER=/native/vulkan_shaders_spv.h bun scripts/build-hy-mt3-vulkan.ts

FROM node:22-bookworm AS vulkan-builder
WORKDIR /native
COPY --from=builder /usr/local/bin/bun /usr/local/bin/bun
COPY --from=spirv-builder /native/vulkan_shaders_spv.h ./vulkan_shaders_spv.h
COPY scripts/build-hy-mt3-vulkan.ts ./scripts/build-hy-mt3-vulkan.ts
COPY native/hy-mt3 ./native/hy-mt3
RUN HY_MT3_VULKAN_PREBUILT_HEADER=/native/vulkan_shaders_spv.h HY_MT3_VULKAN_SKIP_CHECK=1 bun scripts/build-hy-mt3-vulkan.ts && test -x /native/dist/vulkan/hy-mt3-vulkan-worker

FROM node:22-bookworm-slim AS runtime
ARG DEBIAN_MIRROR

RUN sed -i "s|http://deb.debian.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libtcmalloc-minimal4 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/dist ./
COPY --from=native-builder /native/dist/*.node ./
COPY --from=builder /runtime/node_modules ./node_modules
COPY --from=builder /runtime/package.json ./package.json

RUN chmod -R a+rX /app

ENV MT_HOST=0.0.0.0 \
    MT_PORT=8989 \
    NODE_ENV=production \
    LD_PRELOAD=libtcmalloc_minimal.so.4 \
    TCMALLOC_AGGRESSIVE_DECOMMIT=1 \
    TCMALLOC_RELEASE_RATE=10

EXPOSE 8989

CMD ["node", "main.js"]

FROM runtime AS webgpu
RUN apt-get update && apt-get install -y --no-install-recommends \
    libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*
COPY --from=vulkan-builder /native/dist/vulkan ./vulkan

FROM ubuntu:22.04 AS cuda-builder
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl g++ xz-utils \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /native
COPY --from=oven/bun:1 /usr/local/bin/bun /usr/local/bin/bun
COPY scripts/prepare-cuda-toolkit.ts ./scripts/prepare-cuda-toolkit.ts
RUN if [ "$TARGETARCH" = arm64 ]; then platform=linux-sbsa; else platform=linux-x86_64; fi && \
    bun scripts/prepare-cuda-toolkit.ts "$platform" /opt/cuda
COPY scripts/build-hy-mt3-cuda.ts ./scripts/build-hy-mt3-cuda.ts
COPY native/hy-mt3 ./native/hy-mt3
RUN HY_MT3_CUDA_SKIP_CHECK=1 bun scripts/build-hy-mt3-cuda.ts

FROM scratch AS cuda-worker
COPY --from=cuda-builder /native/dist/cuda/ /

FROM scratch AS cuda-workers
ARG TARGETARCH
COPY --from=cuda-worker / /cuda-worker-${TARGETARCH}/

FROM runtime AS cuda
ARG TARGETARCH
COPY --from=cuda-workers --chmod=755 /cuda-worker-${TARGETARCH}/hy-mt3-cuda-worker ./cuda/hy-mt3-cuda-worker

FROM runtime AS cpu
