#!/bin/bash
# Run from a clean checkout. Pass a new build directory and the model directory.
set -euo pipefail
test "$#" -eq 2
out=$1
models=$2
here=$(cd "$(dirname "$0")" && pwd -P)
test "$(git rev-parse --show-toplevel)" = "$PWD"
test -z "$(git status --porcelain)"
test "$(sysctl -n machdep.cpu.brand_string)" = "Apple M5"
test "$(sysctl -n hw.memsize)" = 34359738368
test -d "$models"
test ! -e "$out"
mkdir "$out"
out=$(cd "$out" && pwd -P)
export PATH="/Applications/CMake.app/Contents/bin:$PATH"
export CMAKE_PREFIX_PATH="$HOME/.local/libomp"
export PYTHONDONTWRITEBYTECODE=1
git rev-parse HEAD | tee "$out/revision"
for f in src/llama-moe-slot.cpp src/llama-moe-slot.h src/models/qwen35moe.cpp; do
    git rev-parse "HEAD:$f"
done > "$out/source-objects"
date
sw_vers
cmake --version
clang --version
xcrun --sdk macosx --show-sdk-version
test -f "$CMAKE_PREFIX_PATH/include/omp.h"
test -f "$CMAKE_PREFIX_PATH/lib/libomp.dylib"
cmake -S . -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=ON -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
    -DCMAKE_PREFIX_PATH="$CMAKE_PREFIX_PATH" -DCMAKE_OSX_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)" \
    > "$out/configure.log" 2>&1 || { tail -40 "$out/configure.log"; exit 1; }
grep '^GGML_OPENMP_ENABLED:INTERNAL=ON' "$out/build/CMakeCache.txt"
grep '^GGML_METAL:BOOL=ON' "$out/build/CMakeCache.txt"
grep '^GGML_METAL_EMBED_LIBRARY:BOOL=ON' "$out/build/CMakeCache.txt"
cmake --build "$out/build" --target llama-completion -j 6 > "$out/compile.log" 2>&1 || { tail -40 "$out/compile.log"; exit 1; }
bin="$out/build/bin"
otool -L "$bin/libggml-cpu.dylib" | grep libomp
c++ -O3 -std=c++17 -Iinclude -Iggml/include "$here/phases.cpp" -L"$bin" -lllama \
    -Wl,-rpath,@executable_path/build/bin -o "$out/phases"
(cd "$out" && shasum -a 256 phases build/bin/llama-completion build/bin/libllama.dylib \
    build/bin/libggml-{cpu,metal}.dylib build/bin/libllama-completion-impl.dylib > binaries.sha256)
echo 'BUILD_OK'
date
original="$models/MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf"
packed="$models/LCO-MiniCPM-V-4_7-35B-A3B-Q4_K_M_les.gguf"
test -f "$original"
test ! -L "$original"
test ! -L "$packed"
shasum -a 256 "$original" | tee "$out/original.sha256"
grep -q '^9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e ' "$out/original.sha256"
if test ! -e "$packed"; then
    mkdir "$out/pack-tmp"
    TMPDIR="$out/pack-tmp" python3 -B tools/moe/convert_les_gguf.py pack --model "$original" --out "$out/pack-tmp/packed.gguf"
    python3 -B tools/moe/convert_les_gguf.py verify --model "$original" --packed "$out/pack-tmp/packed.gguf" | tee "$out/verify.log"
    grep -q 'OK: 653 byte-identical' "$out/verify.log"
    mv -n "$out/pack-tmp/packed.gguf" "$packed"
else
    python3 -B tools/moe/convert_les_gguf.py verify --model "$original" --packed "$packed" | tee "$out/verify.log"
    grep -q 'OK: 653 byte-identical' "$out/verify.log"
fi
shasum -a 256 "$packed" | tee "$out/packed.sha256"
grep -q '^6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598 ' "$out/packed.sha256"
date
echo 'MODELS_OK'
