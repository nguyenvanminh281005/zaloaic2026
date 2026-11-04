#!/usr/bin/env bash
set -euo pipefail
# Install native bwrap in the selected virtualenv; no sudo or system replacement.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$(uname -s)" == Linux ]] || { echo 'This installer requires Linux.' >&2; exit 1; }
BWRAP_ENV="${DATAMATE_VENV:-${VIRTUAL_ENV:-${ROOT}/.venv-inference-cu128-clean}}"
[[ -x "${BWRAP_ENV}/bin/python" ]] || { echo "Missing Python env: ${BWRAP_ENV}" >&2; exit 1; }
BWRAP_ENV="$(cd "${BWRAP_ENV}" && pwd)"
export PATH="${BWRAP_ENV}/bin:${PATH}"
for program in cc pkg-config curl tar xz sha256sum; do
    command -v "${program}" >/dev/null || { echo "Missing build tool: ${program}; ask the host administrator to provide it." >&2; exit 1; }
done
if [[ ! -x "${BWRAP_ENV}/bin/meson" || ! -x "${BWRAP_ENV}/bin/ninja" ]]; then
    PYTHONNOUSERSITE=1 "${BWRAP_ENV}/bin/python" -m pip install meson ninja
fi
VERSION=0.13.1
SHA256=0e85c8702248b8dd64144f594147553650cdd0e4c951690345faace79c217c4d
BUILD="$(mktemp -d)"
if ! pkg-config --exists libcap; then
    for program in apt-get dpkg-deb; do
        command -v "${program}" >/dev/null || { echo "Missing ${program}; provide libcap development files for this host." >&2; exit 1; }
    done
    mkdir -p "${BUILD}/packages" "${BUILD}/libcap"
    (
        cd "${BUILD}/packages"
        apt-get download libcap-dev libcap2
    )
    for package in "${BUILD}/packages/"*.deb; do
        dpkg-deb -x "${package}" "${BUILD}/libcap"
    done
    export PKG_CONFIG_PATH="${BUILD}/libcap/usr/lib/$(cc -dumpmachine)/pkgconfig${PKG_CONFIG_PATH:+:${PKG_CONFIG_PATH}}"
    export PKG_CONFIG_SYSROOT_DIR="${BUILD}/libcap"
    # libcap.pc can omit /usr/include as a system directory; sysroot alone
    # therefore does not necessarily emit a compiler -I for extracted headers.
    [[ -f "${BUILD}/libcap/usr/include/sys/capability.h" ]] || { echo 'Extracted libcap headers are missing.' >&2; exit 1; }
    export C_INCLUDE_PATH="${BUILD}/libcap/usr/include${C_INCLUDE_PATH:+:${C_INCLUDE_PATH}}"
    export LIBRARY_PATH="${BUILD}/libcap/usr/lib/$(cc -dumpmachine):${BUILD}/libcap/lib/$(cc -dumpmachine)${LIBRARY_PATH:+:${LIBRARY_PATH}}"
    pkg-config --modversion libcap
fi
ARCHIVE="${BUILD}/bubblewrap-${VERSION}.tar.xz"
curl --fail --location --retry 3 \
    "https://github.com/containers/bubblewrap/releases/download/v${VERSION}/bubblewrap-${VERSION}.tar.xz" \
    --output "${ARCHIVE}"
echo "${SHA256}  ${ARCHIVE}" | sha256sum --check -
tar -xf "${ARCHIVE}" -C "${BUILD}"
"${BWRAP_ENV}/bin/meson" setup "${BUILD}/build" "${BUILD}/bubblewrap-${VERSION}" \
    --prefix="${BWRAP_ENV}" --buildtype=release \
    -Dman=disabled -Dtests=false -Dselinux=disabled \
    -Dbash_completion=disabled -Dzsh_completion=disabled
"${BWRAP_ENV}/bin/meson" compile -C "${BUILD}/build" -j 2
"${BWRAP_ENV}/bin/meson" install -C "${BUILD}/build"
"${BWRAP_ENV}/bin/bwrap" --version
"${BWRAP_ENV}/bin/bwrap" --help | grep -q -- '--size'
echo "Installed: ${BWRAP_ENV}/bin/bwrap"
echo "Next: ${BWRAP_ENV}/bin/python scripts/check_code_runtime.py"
