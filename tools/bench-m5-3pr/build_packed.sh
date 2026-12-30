#!/bin/bash
set -euo pipefail
out=$1
revision=$2
tree=$3
repo="$HOME/experiments/les-stable23-1229"
test "$(pwd -P)" = /Users/c/experiments/mc3-bench
test "$(git -C "$repo" rev-parse HEAD)" = "$revision"
test -z "$(git -C "$repo" status --porcelain)"
test -z "$(git status --porcelain)"
export PATH="/Applications/CMake.app/Contents/bin:$PATH"
export CMAKE_PREFIX_PATH="$HOME/.local/libomp"
export PYTHONDONTWRITEBYTECODE=1
d="$out/packed"
git rev-parse HEAD >"$out/harness"
/usr/bin/python3 -B tools/bench-m5-3pr/packed_source.py "$repo" "$revision" "$d" --expected "$tree"
date
cmake -S "$d/src" -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=ON -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH" -DGGML_CCACHE=OFF -DLLAMA_BUILD_MTMD=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_OSX_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)" >"$d/configure.log" 2>&1 || { tail -40 "$d/configure.log"; exit 1; }
cmake --build "$d/build" --target llama-completion llama-mtmd-cli -j 6 >"$d/compile.log" 2>&1 || { tail -40 "$d/compile.log"; exit 1; }
(cd "$d"; shasum -a 256 build/bin/{llama-completion,llama-mtmd-cli,libmtmd.dylib,libllama.dylib,libggml-cpu.dylib,libggml-metal.dylib,libllama-completion-impl.dylib} >binaries.sha256; otool -L build/bin/libggml-cpu.dylib >cpu-link.log)
grep -F 'GGML_OPENMP_ENABLED:INTERNAL=ON' "$d/build/CMakeCache.txt"
grep -F 'libomp.dylib' "$d/cpu-link.log"
test -z "$(git -C "$repo" status --porcelain)"
test -z "$(git status --porcelain)"
date
