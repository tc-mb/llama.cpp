"""Build a separate copy of the port with the original pending-graph barrier."""
import subprocess
import sys
from pathlib import Path

BASE = '886cca23c23a099074ba3b1d699bd477bfead1ae'
ROOT = Path.home()/'experiments'
SRC = ROOT/'qwen4-pr44.flFvIPrg/src'


def insert(path, key, replacement):
    text = path.read_text()
    if text.count(key) != 1:
        raise RuntimeError('unexpected source: ' + key)
    path.write_text(text.replace(key, replacement))


def main(dest):
    def git(*args):
        return subprocess.check_output(['git','-C',str(SRC),*args], text=True).strip()

    if dest.resolve().parent != ROOT or dest.is_symlink() or (dest/'src').exists():
        raise RuntimeError('need a new build directory')
    if git('rev-parse','HEAD') != BASE or git('status','--porcelain') or Path.cwd() != ROOT/'mc3-bench':
        raise RuntimeError('wrong checkout')
    src = dest/'src'
    src.mkdir()
    with subprocess.Popen(['git','-C',str(SRC),'archive',BASE], stdout=subprocess.PIPE) as archive:
        subprocess.run(['tar','xf','-','-C',str(src)], stdin=archive.stdout, check=True)
        if archive.wait():
            raise RuntimeError('git archive failed')

    header = src/'src/llama-context.h'
    cpp = src/'src/llama-context.cpp'
    insert(header, '    llama_moe_cache_ptr moe_cache;', '''    llama_moe_cache_ptr moe_cache;
    bool les_pending = false;
    int64_t les_barriers = 0;
    int64_t les_wait_us = 0;''')
    insert(cpp, '    // Stop the installer and read cache counters', '''    if (moe_cache && moe_cache->slot_runtime()) {
        LLAMA_LOG_INFO("les_barriers=%lld wait_us=%lld\\n", (long long) les_barriers, (long long) les_wait_us);
    }
    // Stop the installer and read cache counters''')
    insert(cpp, '    // FIXME: if multiple single tokens are evaluated', '''    les_pending = false;

    // FIXME: if multiple single tokens are evaluated''')
    key = 'llm_graph_result * llama_context::process_ubatch('
    signature = next(line for line in cpp.read_text().splitlines() if line.startswith(key))
    insert(cpp, signature, signature + '''
    if (les_pending) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_sched_synchronize(sched.get());
        les_pending = false;
        les_wait_us += ggml_time_us() - t0;
        ++les_barriers;
    }
''')
    key = '    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);'
    insert(cpp, key, key + '\n    les_pending = moe_cache && moe_cache->slot_runtime();')
    import difflib
    with (dest/'sync.diff').open('w') as patch:
        for path in (header, cpp):
            rel = str(path.relative_to(src))
            patch.writelines(difflib.unified_diff((SRC/rel).read_text().splitlines(True), path.read_text().splitlines(True),
                                                 'a/'+rel, 'b/'+rel))
    (dest/'revision').write_text(BASE+'\n')
    (dest/'harness').write_text(subprocess.check_output(['git','rev-parse','HEAD'],text=True))
    cmake = '/Applications/CMake.app/Contents/bin/cmake'
    build = dest/'build'
    subprocess.run([cmake, '-S', str(src), '-B', str(build), '-DCMAKE_BUILD_TYPE=Release',
                    '-DCMAKE_PREFIX_PATH='+str(Path.home()/'.local/libomp'), '-DGGML_OPENMP=ON',
                    '-DGGML_OPENMP_FETCH=OFF', '-DGGML_METAL=ON', '-DGGML_METAL_EMBED_LIBRARY=ON',
                    '-DLLAMA_BUILD_MTMD=OFF', '-DLLAMA_BUILD_UI=OFF',
                    '-DCMAKE_OSX_SYSROOT='+subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip()],
                   check=True)
    if 'GGML_OPENMP_ENABLED:INTERNAL=ON' not in (build/'CMakeCache.txt').read_text():
        raise RuntimeError('OpenMP missing')
    subprocess.run([cmake, '--build', str(build), '--target','llama-completion','-j','6'],check=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
