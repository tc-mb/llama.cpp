#!/bin/bash
set -euo pipefail
out=$1
base="$HOME/experiments/lesgemma.lRrQ4TRx"
test "$PWD" = "$HOME/experiments/mc3-bench"
test -z "$(git status --porcelain)"
test "$(git -C "$base/official" rev-parse HEAD)" = 2a9fb59e7bac6e5c4d24c21bd2919214801cc7c5
test "$(git -C "$base/src" rev-parse HEAD)" = c7bd0c36eb2ba2d3abebbd725683b5a41d5fa085
patch="$PWD/tools/bench-m5-3pr/metal32.patch"
export PATH="/Applications/CMake.app/Contents/bin:$PATH"
export CMAKE_PREFIX_PATH="$HOME/.local/libomp"
mkdir "$out"
git rev-parse HEAD >"$out/runner"
for arm in official les; do
    src="$base/official"
    if test "$arm" = les; then src="$base/src"; fi
    test -z "$(git -C "$src" status --porcelain)"
    d="$out/$arm"
    mkdir "$d" "$d/src"
    git -C "$src" rev-parse HEAD >"$d/revision"
    git -C "$src" archive HEAD | tar -xf - -C "$d/src"
    (cd "$d/src" && git apply "$patch")
    date
    echo "$arm"
    cmake -S "$d/src" -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
        -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=ON -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH" \
        -DGGML_CCACHE=OFF -DLLAMA_BUILD_MTMD=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DCMAKE_OSX_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)" >"$d/configure.log" 2>&1
    cmake --build "$d/build" --target llama-server -j 6 >"$d/compile.log" 2>&1
    grep -F 'GGML_OPENMP_ENABLED:INTERNAL=ON' "$d/build/CMakeCache.txt"
    otool -L "$d/build/bin/libggml-cpu.dylib" | grep -F 'libomp.dylib'
done
date
