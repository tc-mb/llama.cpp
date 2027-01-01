#!/bin/bash
set -euo pipefail
out=$1
arm=${2:-les}
case "$arm" in
official)
    base=2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5
    tree=57c761972ea58a3ee2615279b35c7c562191e121
    patch_name=official-decode.patch
    measured=llama-moe-cache.cpp
    ;;
les)
    patch_name=decode-ablation.patch
    measured=llama-moe-slot.cpp
    base=93c99f1601307ee9ea5c2bb5a8139d90a37e8da6
    tree=410566f1220240fa71ed4d0fd58a0a77e229fef3
    ;;
*) exit 2 ;;
esac
test "$(pwd -P)" = /Users/c/experiments/mc3-bench
test "$(git branch --show-current)" = tmp/moe-cache-3pr-bench
test -z "$(git status --porcelain)"
test "$(git rev-parse "$base^{tree}")" = "$tree"
patch="$PWD/tools/bench-m5-3pr/$patch_name"
export PATH="/Applications/CMake.app/Contents/bin:$PATH"
export CMAKE_PREFIX_PATH="$HOME/.local/libomp"
d="$out/$arm"
mkdir "$d" "$d/src"
git rev-parse HEAD >"$out/build-revision"
git rev-parse "$base" >"$d/revision"
git rev-parse "$base^{tree}" >"$d/tree"
git hash-object "$patch" >"$d/patch"
git archive "$base" | tar -xf - -C "$d/src"
(cd "$d/src" && git apply --check "$patch" && git apply "$patch")
git hash-object "$d/src/src/$measured" >"$d/slot"
date
cmake -S "$d/src" -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=ON -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH" -DGGML_CCACHE=OFF -DLLAMA_BUILD_MTMD=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_OSX_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)" >"$d/configure.log" 2>&1 || { tail -35 "$d/configure.log"; exit 1; }
cmake --build "$d/build" --target llama-server -j 6 >"$d/compile.log" 2>&1 || { tail -35 "$d/compile.log"; exit 1; }
grep -F 'GGML_OPENMP_ENABLED:INTERNAL=ON' "$d/build/CMakeCache.txt"
otool -L "$d/build/bin/libggml-cpu.dylib" | grep -F 'libomp.dylib'
date
