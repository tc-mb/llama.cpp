# LES direct I/O on a 32 GiB M5

The opt2.3 branch starts at the pure opt2.2 runtime. The historical experiments below that require Metal early commit need the separate opt2.2 M5 branch at 340d94957.

The direct group compares A48 against the built-in 4711 MiB MoE cache on all nine text inputs. Use --cold and the same opt2.3 build for both arms. Each case has one warmup per arm and five measured pairs with alternating order. Both arms keep Metal early commit and decode profiling off.

Use the trial group for t8, t7 and t2, trial-extra for t1, t3, t4, t5, t6 and long_4k, and trial-dialogue for four turns. All require --cold. Run C48 (default) paired with S48 (LLAMA_MOE_SPLIT_SINGLE=1) and A48 (LLAMA_MOE_ADAPT_READ=1) paired with F48 (LLAMA_MOE_PREFETCH_READ=4). All use the same binary without profiling. A48 versus C48 is a same-round comparison across pairs.

Use `run.py timing --cold BUILD MODELS INPUTS OUTPUT` to collect per-layer diagnostics on t2, t7 and t8 with read limits 8 and 4. Keep these six profiled processes out of speed comparisons. The install counter measures the foreground waves, including bank copies. The wait counter measures time in the pending-read condition variable. First use is the first successful slot lookup after publication, recorded separately for the intended step and later steps.

This branch measures a 16 GiB deployment budget. It does not limit the operating system to 16 GiB. Use the same Metal executable for LES and the built-in MoE cache. Keep the model, benchmark prompts and output references outside the checkout.

From a clean repository root, run `bash Comni/bench/les-m5-direct/prepare.sh NEW_BUILD_DIRECTORY MODEL_DIRECTORY`. This builds Release with Metal and OpenMP and checks the standard and packed MiniCPM-V 4.7 35B-A3B Q4_K_M files. It can create a missing packed model from the standard file. It never replaces an existing model.

The runtime source is the combination on top of PR #43, without the experimental LRU change. Use four decode windows (32, 48, 64 and 80) with eight lookahead slots per layer and a shared prefill bank of 256 slots. Enable direct I/O for both cache implementations. Enforce an 8192 MiB lifetime peak footprint limit per text process, stop on elevated pressure or new swapouts and keep failed attempts separate.

Use one group per fresh output directory. Pass the same build to every group.

```sh
D=Comni/bench/les-m5-direct
python3 -B -u "$D/run.py" core BUILD MODELS INPUTS OUTPUT
```

The core group uses t1, t5, t7 and long_4k. The extra group uses t2, t3, t4, t6 and t8. The dialogue group checks four prefill/decode transitions at each LES window. The private inputs directory contains the text files named after the cases, turn1.txt through turn4.txt, and manifest.json with input filenames and expected output cases under the input and expected keys, respectively. All values are SHA-256 digests. Keep the private files and raw results out of Git.

Each text case gets one warmup per configuration and five measured rounds. Rotate the order of the three pairs. Alternate order inside each pair. Compare C=48 against 4711 MiB for the matched expert budget and C=80 against 4800 MiB under the same process footprint cap. C=32 and C=64 provide additional points for the window sweep. The official cache always uses zero CPU share. Report per-case medians of within-round ratios and the equally weighted geometric mean across cases. Retain slow runs. A partially completed attempt cannot fill gaps in another attempt.

## Metal small-graph experiment

This optional experiment keeps the LES window and expert I/O path fixed within each pair. Use a new build directory for this revision. Run the metal group (t1, t5, t7, t8 and long_4k), metal-extra (t2, t3, t4 and t6) or metal-dialogue with the same positional arguments as the core group. Use separate output directories.

Each of C=48 and C=80 has a control and treatment using the same binary. The e48 and e80 runs opt into GGML_METAL_EARLY_COMMIT=1. Single-command-buffer graphs with 49 to 160 nodes use a 48-node chunk target in that mode. Preserve fusion boundaries, capture and abort paths. At teardown, count only commits that actually leave another chunk in the same graph. Reject a treatment with no early commits. The switch is off by default and can affect non-LES graphs when enabled.

Keep the four warmups out of the five measured rounds. Within each window alternate control and treatment order. Over four rounds each arm occupies every position once. Evaluate paired decode, prefill, wall time and memory separately for each window. Keep all slow rounds. This measures the effect of earlier submission without changing the window size or prefetch strategy.

## Storage validation

The storage group is a diagnostic, excluded from timing summaries. It uses t1, begins with LES, switches to the standard model and repeats LES in the same two modes as the Metal experiment. The flags and output checks are unchanged. Record the internal SSD driver's cumulative read bytes before and after each process, and compare the difference with that process's logged expert requests. The driver counters cover the whole system and can include unrelated reads, page alignment and non-expert weights. These numbers can detect a large shortfall but do not prove the source of every byte. Keep the read flags, activity checks and device counters separate. Flag any measured process with fewer device bytes than logged requests for investigation.

## Model file residency

Use the pilot group to compare natural file residency with explicit file invalidation, both in C48, MC4711, MC4711, C48 order on t1. Keep this diagnostic separate from all performance comparisons. The --cold flag enables the same invalidation protocol for the main window and Metal groups. The runner builds the probe in a temporary directory under the build artifacts.

Only the two GGUF files are opened, read-only. For each group, first verify that a new process sees zero resident pages after msync with MS_INVALIDATE and MS_SYNC, detects eight known pages per file after buffered single-byte reads, then sees zero after a second invalidation. For each cold process, including warmups, inspect the files, invalidate them and check zero residency again with fresh mappings before starting the executable. Stop if a check fails. Preserve file identity, size and modification times. Global caches are left alone.

The process timers and internal SSD samples exclude cache preparation. A zero mincore count describes file residency at the last check before startup. Reads during model loading or inference may populate pages again. The SSD ratio is diagnostic only. The output, direct-read, prefetch-consumption and memory checks apply to every process, regardless of that ratio.

## Per-layer window experiment

The routes group runs only t1 and t5 with --cold and MC4711. It enables the existing LLAMA_MOE_CACHE_TRACE hook for these two diagnostic runs. This can change the lookup implementation. Exclude their speeds from every comparison. Keep the raw traces only in a temporary build directory. Output per-layer histograms of demand reuse distances, tensor sizes and two proposed window allocations. No prompt, expert sequence or output goes into Git.

For each calibration case verify 127 consecutive decode steps, each containing exactly one lookup per layer in order and eight distinct expert demands. Check that total unique demands per small lookup add up to the runtime hit and miss counters, including warmup. Large prefill batches bypass the slot lookup, apart from a possible cropped final layer. Exclude those initial records.

Count an expert's rank in a stack of recent demands before updating it with the eight demands at that step. Count first accesses as compulsory misses. Estimate misses at width C+8. Layer zero already uses the shared bank, so count it at width 256. This estimate excludes speculative reads and prefill history. It proposes a configuration only. Use actual LES measurements to assess it.

Choose integer widths in steps of eight by minimizing estimated misses for t1 and t5 together with dynamic programming. Conserve the total slot count within each equal-layout expert group. The allowed base width is 32 to 64 at C48 and 48 to 112 at C80. For layer zero use 24 to the original width so that every layer retains at least 32 physical slots including the eight lookahead slots. Prefer smaller squared deviations from uniform widths on ties. Require matching resident bank sizes of 4710.75 and 7035.75 MiB and the same prefill budget of 32.

Use --cold --profile /path/to/completed/routes-1 with the layer groups. Control arms c48 and c80 are uniform. Arms w48 and w80 set only LLAMA_MOE_LAYER_WINDOWS. Keep Metal early submission off for all four. Pair and rotate the runs as in the Metal comparison. Reserve layer (t7, t8, long_4k) and layer-extra (t2, t3, t4, t6) for the seven unseen cases. Report layer-fit (t1 and t5) separately. Run layer-dialogue for the four-turn output checks. Never use any evaluation case to change the proposed widths.

## Isolating the prefetch parameters

Use --cold in the read4 and depth10 groups. Each uses the same case sets, four-arm pairing and separate -extra and -dialogue groups as the Metal study. Compare only against the uniform controls in the same experiment. No routing calibration or early Metal submission is used here.

- read4 sets LLAMA_MOE_PREFETCH_READ=4 in the F arms. The router still predicts eight experts. The cap applies to outstanding uncached candidates after filtering. The two physical window sizes stay at 48+8 and 80+8.
- depth10 sets LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=10 in the K arms. Override every base layer width to 46 or 78 with LLAMA_MOE_LAYER_WINDOWS. This preserves 56 or 88 physical slots in the shared LRU and the same expert byte budgets. The nominal command-line value still labels the budget tier. Verify the logged effective per-layer widths, the sum, the active depth and the measured allocation. Model routing still uses the original eight experts.

Measure both missed predictions and unpredicted reads, waiting on active reads, published and consumed prefetch, requested bytes and actual decode time. Do not infer a speedup from changes to a counter alone.

## Combined C80 trial

Use the original t1 and t5 route profile without any refitting. The combo groups require --cold, --profile, --profile-sha and --profile-head. Check the profile digest and commit, the allocation code and computed widths, hardware, model identities, prompts and runtime binaries. Use the same three plus four held-out cases, separate calibration cases and four-turn validation as the layer study.

All four arms share the C80 expert budget of 7035.75 MiB and 3520 physical decode slots. C80 is the control. E80 changes only early Metal submission. W80 changes only the layer widths. X80 enables both. Within each round keep C80 and X80 adjacent and keep E80 and W80 adjacent. Rotate both pairs and their internal orders. Use X80 relative to C80 as the primary comparison. Compare X80 to E80 and W80 within each complete round to assess incremental benefit. Use X80*C80/(E80*W80) for a multiplicative interaction diagnostic. Do not construct the combined result by multiplying prior runs.

## Matched Metal controls

Run the aligned, aligned-extra and aligned-fit groups with the same frozen profile and --cold as the C80 combination. This is a separate direct comparison with GGML_METAL_EARLY_COMMIT=1 on both LES and the official cache. No earlier percentages are multiplied together. Keep the original cache algorithms and direct-read settings. Record the logged early command count on both sides, including a possible zero on the official cache if its graphs do not qualify. A zero count verifies the setting but cannot be called an early submission.

Pair E48 against MC4711 at approximately equal expert memory (4710.75 and 4708.12 MiB). Pair X80 against MC4800 at the common 8192 MiB process peak limit (7035.75 and 4798.95 MiB of expert memory). The second comparison is not matched for expert bytes. Report the seven held-out cases independently from the two calibration prompts. This last comparison covers text only. The E48 and X80 four-turn checks belong to the previous single and combined trials.

## Incremental read cap on the optimized arms

The capped groups use the same frozen profile, case split and cold protocol as combo. Keep early Metal submission on for every arm. R48 adds only the read cap of four to E48. Z80 adds only the same cap to X80, retaining exactly the same layer widths. Compare R48/E48 and Z80/X80 within rounds and recheck all four dialogue outputs. This study measures the incremental effect of the cap. Keep it separate from the aligned comparisons to the official cache.
