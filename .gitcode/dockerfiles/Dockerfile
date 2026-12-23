FROM swr.cn-north-4.myhuaweicloud.com/cloud_boostkit/openeuler-22.03-lts-sp4:latest

RUN rm -rf /etc/yum.repos.d/* && touch /etc/yum.repos.d/openEuler.repo \
&& echo "[openEuler-everything]                                                                                            " >> /etc/yum.repos.d/openEuler.repo \
&& echo "name=openEuler-everything                                                                                         " >> /etc/yum.repos.d/openEuler.repo \
&& echo "baseurl=http://repo.openeuler.org/openEuler-24.03-LTS-SP4/everything/aarch64/                                     " >> /etc/yum.repos.d/openEuler.repo \
&& echo "enabled=1                                                                                                         " >> /etc/yum.repos.d/openEuler.repo \
&& echo "gpgcheck=0                                                                                                        " >> /etc/yum.repos.d/openEuler.repo \
&& echo "gpgkey=http://repo.openeuler.org/openEuler-24.03-LTS-SP4/everything/aarch64/RPM-GPG-KEY-openEuler                 " >> /etc/yum.repos.d/openEuler.repo \
&& echo "                                                                                                                  " >> /etc/yum.repos.d/openEuler.repo \
&& echo "[openEuler-EPOL]                                                                                                  " >> /etc/yum.repos.d/openEuler.repo \
&& echo "name=openEuler-epol                                                                                               " >> /etc/yum.repos.d/openEuler.repo \
&& echo "baseurl=http://repo.openeuler.org/openEuler-24.03-LTS-SP4/EPOL/main/aarch64/                                      " >> /etc/yum.repos.d/openEuler.repo \
&& echo "enabled=1                                                                                                         " >> /etc/yum.repos.d/openEuler.repo \
&& echo "gpgcheck=0                                                                                                        " >> /etc/yum.repos.d/openEuler.repo \
&& echo "                                                                                                                  " >> /etc/yum.repos.d/openEuler.repo \
&& echo "[openEuler-update]                                                                                                " >> /etc/yum.repos.d/openEuler.repo \
&& echo "name=openEuler-update                                                                                             " >> /etc/yum.repos.d/openEuler.repo \
&& echo "baseurl=http://repo.openeuler.org/openEuler-24.03-LTS-SP4/update/aarch64/                                         " >> /etc/yum.repos.d/openEuler.repo \
&& echo "enabled=1                                                                                                         " >> /etc/yum.repos.d/openEuler.repo \
&& echo "gpgcheck=0                                                                                                        " >> /etc/yum.repos.d/openEuler.repo \
&& dnf clean all && dnf makecache

ARG UV_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple
ARG RUST_TOOLCHAIN=
ARG DAFT_REPO=https://github.com/Eventual-Inc/Daft.git
ARG DAFT_BRANCH=v0.7.2
ARG GITHUB_PROXY=
ARG PREWARM_CARGO_TARGET=1
ARG INSTALL_BUN=0
ARG CRATES_MIRROR=
ARG EXCLUDE_GPU=1

ENV PYTHON_VERSION=python3 \
    UV_INDEX_URL=${UV_INDEX_URL} \
    UV_DEFAULT_INDEX=${UV_INDEX_URL} \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_HTTP_TIMEOUT=600 \
    UV_HTTP_RETRIES=5 \
    UV_PYTHON_DOWNLOADS=never \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    CARGO_TARGET_DIR=/opt/daft-target-cache \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_NET_RETRY=5 \
    CARGO_HTTP_TIMEOUT=120 \
    CARGO_HTTP_LOW_SPEED_LIMIT=1 \
    CARGO_NET_GIT_FETCH_WITH_CLI=true \
    DAFT_VENV=/opt/daft-venv \
    PYO3_PYTHON=/opt/daft-venv/bin/python \
    LANG=C.UTF-8 \
    PATH=/usr/local/cargo/bin:/root/.local/bin:/root/.bun/bin:${PATH}

RUN dnf install -y --setopt=install_weak_deps=False \
        git curl ca-certificates tar gzip which findutils \
        gcc gcc-c++ make cmake perl pkgconf-pkg-config protobuf-compiler \
        python3 python3-devel python3-pip zip wget unzip \
    && dnf clean all \
    && rm -rf /var/cache/dnf \
    && python3 --version && protoc --version

RUN git clone --depth 1 --single-branch --branch ${DAFT_BRANCH} ${DAFT_REPO} /tmp/daft-src

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain none --profile minimal \
    && TC="${RUST_TOOLCHAIN:-$(awk -F'"' '/^channel/ {print $2}' /tmp/daft-src/rust-toolchain.toml)}" \
    && COMPS="$(awk -F'"' '/^components/ {for(i=2;i<=NF;i+=2) printf "--component %s ", $i}' /tmp/daft-src/rust-toolchain.toml)" \
    && rustup toolchain install "${TC}" --profile minimal ${COMPS} \
    && rustup default "${TC}"

RUN python3 -m pip install --no-cache-dir -i ${UV_INDEX_URL} uv \
    && uv --version

RUN if [ "${INSTALL_BUN}" = "1" ]; then curl -fsSL https://bun.com/install | bash && bun --version; fi

RUN printf '* soft nofile 65535\n* hard nofile 65535\nroot soft nofile 65535\nroot hard nofile 65535\n' >> /etc/security/limits.conf \
    && printf 'ulimit -n 65535 2>/dev/null || true\n' > /etc/profile.d/99-daft-ulimit.sh \
    && printf 'ulimit -n 65535 2>/dev/null || true\n' >> /etc/bashrc \
    && git config --system --add safe.directory '*' \
    && if [ -n "${GITHUB_PROXY}" ]; then git config --system --add url."${GITHUB_PROXY}/".insteadOf "https://github.com/"; fi \
    && if [ -n "${CRATES_MIRROR}" ]; then \
         printf '[source.crates-io]\nreplace-with = "mirror"\n[source.mirror]\nregistry = "%s"\n' "${CRATES_MIRROR}" > ${CARGO_HOME}/config.toml; \
       else \
         for m in https://mirrors.aliyun.com/crates.io-index/ https://rsproxy.cn/index/ https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/ https://mirrors.ustc.edu.cn/crates.io-index/ https://mirrors.zju.edu.cn/crates.io-index/; do \
           if curl -fsSL --connect-timeout 5 -m 10 "${m}config.json" 2>/dev/null | grep -q '"dl"'; then \
             printf '[source.crates-io]\nreplace-with = "mirror"\n[source.mirror]\nregistry = "sparse+%s"\n' "${m}" > ${CARGO_HOME}/config.toml; \
             echo "CRATES_MIRROR=sparse+${m}"; \
             break; \
           fi; \
         done; \
       fi \
    && test -s ${CARGO_HOME}/config.toml || { echo "no reachable crates mirror"; exit 1; }

RUN cd /tmp/daft-src \
    && uv venv ${DAFT_VENV} --python python3 \
    && EXCLUDES="" \
    && if [ "${EXCLUDE_GPU}" = "1" ]; then \
         EXCLUDES=$(awk -F'"' '/^name = "/ {print $2}' uv.lock | sort -u | grep -E '^(nvidia-|cuda-|nccl|tilelang$|flashinfer-python$|apache-tvm-ffi$|tokenspeed-triton$|triton$|pynvvideocodec$)' | sed 's/^/--no-install-package /' | tr '\n' ' ' || true); \
       fi \
    && UV_CACHE_DIR=/tmp/uv-cache UV_PROJECT_ENVIRONMENT=${DAFT_VENV} uv sync --frozen --no-install-project --all-extras --all-groups ${EXCLUDES} \
    && rm -rf /tmp/uv-cache \
    && ${DAFT_VENV}/bin/python --version && ${DAFT_VENV}/bin/maturin --version

RUN cd /tmp/daft-src \
    && cargo fetch --locked \
    && if [ "${PREWARM_CARGO_TARGET}" = "1" ]; then \
         DAFT_DASHBOARD_SKIP_BUILD=1 CARGO_INCREMENTAL=0 cargo build --offline --locked --package daft --features python; \
         rm -rf ${CARGO_TARGET_DIR}/debug/incremental; \
       fi \
    && rm -rf /tmp/daft-src

RUN rustc --version && cargo --version && rustup show active-toolchain \
    && uv --version && protoc --version && make --version \
    && python3 --version \
    && ${DAFT_VENV}/bin/python --version && ${DAFT_VENV}/bin/maturin --version \
    && ${DAFT_VENV}/bin/pytest --version \
    && ls -d ${CARGO_HOME}/registry

WORKDIR /workspace
CMD ["/bin/bash"]
