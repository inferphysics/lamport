# Lamport development environment (issue #121).
#
# Everything needed to build and test Lamport from source: Python 3.12, uv, Rust, and the
# CMake + libclang toolchain the HiGHS bindings need. The image also holds a built copy of
# the repository at /workspaces/lamport, so the Python environment, the Cargo target dir and
# the Cargo registry are warm; the dev container mounts your checkout over that path and
# keeps those caches in named volumes (see devcontainer.json).
#
# Build from the repository root:  docker build -f .devcontainer/Dockerfile -t lamport-dev .

# python:3.12-slim-trixie, pinned by digest (multi-arch index) for reproducible builds.
FROM python:3.12-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ARG RUST_VERSION=1.100.1
ARG UV_VERSION=0.13.15
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates clang cmake curl git libclang-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

# A non-root user whose uid matches the usual host uid, so files written to a bind-mounted
# checkout on Linux are owned by you.
RUN groupadd --gid "${USER_GID}" "${USERNAME}" \
    && useradd --uid "${USER_UID}" --gid "${USER_GID}" --create-home --shell /bin/bash "${USERNAME}" \
    && mkdir -p /workspaces/lamport \
    && chown "${USERNAME}:${USERNAME}" /workspaces /workspaces/lamport

USER ${USERNAME}
ENV HOME=/home/${USERNAME} \
    CARGO_HOME=/home/${USERNAME}/.cargo \
    RUSTUP_HOME=/home/${USERNAME}/.rustup \
    CARGO_TARGET_DIR=/home/${USERNAME}/target \
    UV_PROJECT_ENVIRONMENT=/home/${USERNAME}/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/home/${USERNAME}/.cache/uv
ENV PATH=${CARGO_HOME}/bin:${UV_PROJECT_ENVIRONMENT}/bin:/home/${USERNAME}/.local/bin:${PATH}

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal \
            --default-toolchain "${RUST_VERSION}" --component clippy,rustfmt \
    && rustc --version

RUN curl --proto '=https' --tlsv1.2 -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" \
        | env UV_NO_MODIFY_PATH=1 sh \
    && uv --version

# Build the repository once so every cache is warm. Building in the same path the dev
# container mounts keeps Cargo's fingerprints valid after the mount.
WORKDIR /workspaces/lamport
COPY --chown=${USERNAME}:${USERNAME} . .
RUN uv sync --locked \
    && uv run --no-sync maturin develop --uv --release \
    && rm -rf "${UV_CACHE_DIR}"

# Validate the installation.
RUN lamport --version \
    && lamport check machines/*.yaml \
    && lamport plan --model models/llama-3.1-8b --machine machines/h100x8-nvlink.yaml \
        --concurrency 8 --context 4096 -o /tmp/plan.json \
    && rm -f /tmp/plan.json

CMD ["bash"]
