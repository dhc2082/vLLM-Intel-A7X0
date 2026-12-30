#!/usr/bin/env bash
# Run in an Intel oneAPI 2026.2 shell with CMake and Ninja. The full profile also needs oneTBB.
# Set BUILD_REFERENCE=0 to skip the single-patch and pristine comparison builds.
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ -z ${1:-} ]]; then
    echo "Usage: $0 OUTPUT_DIR [ONEDNN_SOURCE_TAR_GZ]" >&2
    exit 2
fi

case ${ONEDNN_BUILD_PROFILE:-a750} in
    a750)
        profile=(-DONEDNN_CPU_RUNTIME=NONE -DONEDNN_ENABLE_WORKLOAD=INFERENCE
                 -DONEDNN_ENABLE_PRIMITIVE_GPU_ISA=XEHPG)
        ;;
    full)
        profile=(-DONEDNN_CPU_RUNTIME=SYCL -DONEDNN_ENABLE_WORKLOAD=TRAINING
                 -DONEDNN_ENABLE_PRIMITIVE_GPU_ISA=ALL)
        ;;
    *)
        echo "ONEDNN_BUILD_PROFILE must be a750 or full" >&2
        exit 2
        ;;
esac
if [[ ${BUILD_REFERENCE:-1} != 0 && ${BUILD_REFERENCE:-1} != 1 ]]; then
    echo "BUILD_REFERENCE must be 0 or 1" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
commit=c852e73ef73b861f95d3b96fbe7518b330bc24d5
digest=ff708a3af91fb70a21395499a09e4b753265de0e2c15256fbfac56398a458968
patches=(
    "$root/patches/oneDNN-3.13.2/0001-sycl-reuse-usm-metadata.patch"
    "$root/patches/oneDNN-3.13.2/0002-intel-gemm-skip-unused-args.patch"
)

mkdir -p -- "$1"
prefix=$(cd -- "$1" && pwd -P)
work=$(mktemp -d -- "$prefix/.onednn-3.13.2-XXXXXXXX")
echo "Build directory: $work/build"
unset DESTDIR
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$work/src"
archive=${2:-"$work/oneDNN-$commit.tar.gz"}
if (( $# == 1 )); then
    curl --fail --location --retry 3 --proto '=https' --output "$archive" \
        "https://codeload.github.com/uxlfoundation/oneDNN/tar.gz/$commit"
fi
actual=$(sha256sum < "$archive")
if [[ ${actual%% *} != "$digest" ]]; then
    echo "oneDNN 3.13.2 source SHA-256 mismatch" >&2
    exit 1
fi
tar -xzf "$archive" --strip-components=1 -C "$work/src"
for file in "${patches[@]}"; do
    patch --batch --forward -F0 -d "$work/src" -p1 < "$file"
done

# Use the same oneAPI toolchain and CMake configuration for all variants.
CC=icx CXX=icpx cmake -G Ninja -S "$work/src" -B "$work/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_INSTALL_PREFIX="$prefix/optimized" -DCMAKE_INSTALL_LIBDIR=lib \
    "${profile[@]}" -DONEDNN_GPU_RUNTIME=SYCL -DONEDNN_GPU_VENDOR=INTEL \
    -DONEDNN_BUILD_GRAPH=ON -DONEDNN_ENABLE_PRIMITIVE=ALL -DONEDNN_LIBRARY_TYPE=SHARED \
    -DONEDNN_BUILD_TESTS=OFF -DONEDNN_BUILD_EXAMPLES=OFF

build_onednn_variant() {
    local target="$prefix/$1"
    cmake --build "$work/build" --target dnnl --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
    cmake --install "$work/build" --prefix "$target"
    sha256sum "$target/lib/libdnnl.so.3.13"
}

# Reuse unchanged objects when isolating the cost of each patch.
build_onednn_variant optimized
if [[ ${BUILD_REFERENCE:-1} == 1 ]]; then
    patch --batch --reverse -F0 -d "$work/src" -p1 < "${patches[1]}"
    build_onednn_variant usm
    patch --batch --reverse -F0 -d "$work/src" -p1 < "${patches[0]}"
    build_onednn_variant reference
fi
