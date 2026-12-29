"""Run the same-model isolation check under the regular M5 pressure guard."""
import argparse
import fcntl
import json
import re
import subprocess
from pathlib import Path

from compare import ROOT, MANIFEST, OLD, bench, check, now, read, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = ROOT/"les-stable23-1229"
    d = args.build/"les"
    binary = d/"build/bin"
    exe = args.output/"context-check"
    inputs = ROOT/"les-inputs-20261228"
    args.models = ROOT/"models"
    check(Path.cwd() == ROOT/"mc3-bench" and not read("git", "status", "--porcelain"), "benchmark checkout")
    check(read("sysctl", "-n", "machdep.cpu.brand_string") == "Apple M5", "wrong hardware")
    check(read("sysctl", "-n", "hw.memsize") == "34359738368", "unexpected memory")
    check((args.build/"exit-code").read_text().strip() == "0", "incomplete build")
    check(not read("git", "-C", str(repo), "status", "--porcelain"), "dirty checkout")
    for ref, name in [("HEAD", "revision"), ("HEAD^{tree}", "tree")]:
        check(read("git", "-C", str(repo), "rev-parse", ref) == (d/name).read_text().strip(), name)
    subprocess.run(["shasum", "-a", "256", "-c", "binaries.sha256"], cwd=d, check=True)
    check("OK: 653 byte-identical" in (d/"verify.log").read_text(), "unverified weights")
    check((d/"packed.sha256").read_text().split()[0] ==
          "6eccf1164f72df2f0cc57fc5e794d5c459baeecac7dd6cbcda12637800d65598", "model checksum")
    check(sha(inputs/"manifest.json") == MANIFEST, "reference manifest")
    prompts = [inputs/"t8.txt", inputs/"t7.txt"]
    expected = json.loads((inputs/"manifest.json").read_text())["input"]
    check(all(sha(p) == expected[p.name] for p in prompts), "inputs changed")
    fixture = args.output/"expert-adapter.gguf"
    check(not fixture.exists(), "use a fresh directory")
    cmd = [f"DYLD_LIBRARY_PATH={binary}:{Path.home()}/.local/libomp/lib", "DYLD_PRINT_LIBRARIES=1",
           "GGML_METAL_SHARED_BUFFERS_ENABLE=1", "LLAMA_MOE_F_NOCACHE=1", "LLAMA_MOE_IO_PRIORITY=1",
           "LLAMA_MOE_ADAPT_READ=1", "LLAMA_MOE_RETAIN_REUSE=1",
           str(exe), str(args.models/bench.PACKED), *map(str, prompts), str(fixture)]
    with (args.build/"active.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        initial = bench.stable()
        check(subprocess.run(["pgrep", "-x", "context-check"]).returncode == 1, "duplicate run")
        meta = dict(revision=(d/"revision").read_text().strip(), harness=read("git", "rev-parse", "HEAD"),
                    support=OLD, inputs={p.name: sha(p) for p in prompts}, binary=sha(exe),
                    library=sha(binary/"libllama.dylib"), files=bench.file_ids(args))
        result = bench.measure(args.output, "contexts", cmd, initial, meta, limit=8192)
        bench.guard(bench.memory(), initial)
        check(bench.file_ids(args) == meta["files"], "model changed")
        log = (args.output/"contexts.log").read_text(errors="replace")
        output = (args.output/"contexts.out").read_text()
        check("tokens=40 matched=40" in output and "after_free=4" in output, "validation incomplete")
        check(all(f"adapter_phase={phase} expert_count=256" in output for phase in ("prefill", "decode")), "adapter")
        result["fixture"] = sha(fixture)
        check(not re.search("F_NOCACHE .*failed|failed to set F_NOCACHE|fallback to shared bank|"
                            "out of memory|MTL0_Private", log, re.I), "runtime fallback")
        for marker in ("offloaded 41/41", "MTL0 (Apple M5)", "bypass (F_NOCACHE=1)",
                       "40 layers bound decode tensors", "on cache=12 + prefetch=8 slots/layer",
                       "lookahead-prefetch: on depth=8", "/.local/libomp/lib/libomp.dylib",
                       str(binary/"libllama."), str(binary/"libggml-metal."), str(binary/"libggml-cpu.")):
            check(marker in log, "missing " + marker)
        result["used"] = sorted({int(n) for n in re.findall(r"pf_used=(\d+)", log) if int(n)})
        check(result["used"], "missing prefetch hits")
        (args.output/"result.json").write_text(json.dumps(result, indent=2)+"\n")
        print(output, result, now(), "COMPLETE", flush=True)


if __name__ == "__main__":
    main()
