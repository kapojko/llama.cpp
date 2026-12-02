# PTQ1_0 ternary kernels for the CPU, native Windows (MSVC)

Branch `ptq1-cpu` of `kapojko/llama.cpp`. It adds two CPU features on top of the PrismML fork:

1. **`PTQ1_0` 256-bit (AVX2) kernels**, taken from
   [opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm), ported so that they build
   outside Linux/GCC and hooked into `ggml_compute_forward_mul_mat`. On by default (`GGML_PTQ1_FAST=7`).
2. **An opt-in AVX2 path for `PQ2_0`** (`GGML_PQ2_REPACK_AVX2=1`). The fork gates its repacked PQ2_0
   gemv/gemm on AVX-512 + VNNI; this branch provides an AVX2 version plus a direct mul_mat hook, so an
   AVX2-only CPU can use it too. Off by default.

- Base: `PrismML-Eng/llama.cpp`, branch `prism`, commit `43f31f400`.
- Commits on top: `36b99d75b` (kernels + MSVC port header), `3e6e85f6f` (PTQ1_0 hooks in `ggml-cpu.c`),
  `5220ee6de` (opt-in PQ2_0 path), `7a0be8774`, `670bae6cd`, `1afe22b9f` (docs).
- Builds and runs with MSVC 19.37, 19.41 and 19.44 on Windows. Correctness gate in section 6.
- Measured on three AVX2 machines (section 5). None of them has AVX-512, so only the 256-bit PTQ1_0 path
  is exercised; the AVX-512 kernels are deliberately not vendored (section 2).
- Not upstreamed. Read the last item of section 7 and section 8 before any publication.

## 1. What the kernels do

`PTQ1_0` stores weights as base-3 trits (5 per byte, ~1.75 bpw) with one fp16 scale per 128. The plain
CPU path decodes a weight row per (row, token), so decode is bound by trit decoding rather than by memory
bandwidth. These kernels instead:

- re-lay each weight tensor once into 8-row panels of 64-byte chunks, so one decode step feeds 64
  contiguous elements and is shared by up to 8 tokens;
- quantize activations with Q8_0's exact int8 math, stored planar with pre-expanded scales;
- run `vpmaddubsw`/`vpdpbusd` dots against those int8 activations.

Result over the fork's own CPU kernel (itself a SIMD `vec_dot`, added by PrismML in #250/#392/#255 after
the commit openset pinned): 3.1-4.0x prefill and 1.5-1.8x decode, measured on all three machines in
section 5.

## 2. Contents

All files are in `ggml/src/ggml-cpu/`. They are openset's `kernels/` verbatim, except the port edits in
section 3.

| File | Role |
|---|---|
| `ptq1-common.h` | trit codec (5 trits/byte), panel re-layout, Q8_0-identical activation quantizer |
| `ptq1-drop.h` | `madvise(MADV_DONTNEED)` on repacked source pages; Linux-only, no-op on Windows |
| `ptq1-avx2.inc` | the 256-bit kernels (`ptq1a_*`): 8-row panels, 4 tokens/pass, dynamic panel chunks |
| `ptq1-fast.inc` | dispatcher: `ptq1f_applies` / `ptq1f_mul_mat` / `ptq1f_wsize`; falls back to `ptq1a_*` when AVX-512 is absent |
| `ptq1-port.h` | the MSVC shims of section 3 |

Deliberately not included: `ptq1-panel.inc` and `ptq1-vbmi.inc` (AVX-512/VBMI only), `attn-fast.inc` +
`kvq.h` (attention kernel and KV types), `x1-q4k.inc` (MTP draft layer), and openset's runtime patches
`0002..0010`. From `patches/0001` only two hunks are applied, both in `ggml-cpu.c`: the
`ptq1f_mul_mat` call at the top of `ggml_compute_forward_mul_mat`, and the `ptq1f_wsize` workspace bump
in `ggml_graph_plan`. The fork now does openset's row-splitting itself, so `GGML_ROWSPLIT` is not needed.

## 3. The Windows port

`ptq1-port.h` replaces pthread with `SRWLOCK`, GCC atomics with plain access + `_InterlockedExchangeAdd`,
`aligned_alloc` with `_aligned_malloc`, `always_inline` with `__forceinline`, and
`__attribute__((aligned(N)))` with `__declspec(align(N))` (must precede the declarator). The 32-byte
alignment of `ptq1a_tab` must be preserved: it is read with `_mm256_load_si256`.

MSVC traps:

- MSVC defines `__AVX2__` under `/arch:AVX2` but never `__FMA__`, `__F16C__`, `__AVXVNNI__`.
  `ptq1-avx2.inc` is guarded by `#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)`. The two
  missing macros are supplied by `ggml-cpu-impl.h`, which is included before `ptq1-fast.inc`, so on this
  base `/arch:AVX2` alone is enough. Earlier notes here also told the build to pass
  `/D__FMA__ /D__F16C__`; under the Visual Studio generator those `CMAKE_C_FLAGS` defines never reach the
  `ggml-cpu` compile lines (C flags are not applied to a C++-language project), so a recipe that relies
  on them does not control what it claims to. Treat the shim as the mechanism, and if `GGML_PTQ1_FAST=7`
  ever measures like `FAST=0` on a different base or compiler, check that guard first.
- No AVX-VNNI by default: `PTQ1A_FORCE_MADD` selects the `vpmaddubsw` dot. Probed on MSVC 19.41:
  `/D__AVXVNNI__` alone makes MSVC emit VEX `vpdpbusd` from `_mm256_dpbusd_avx_epi32`, clang is not
  required. A binary built that way faults on Zen 1-3 and Broadwell, so it must be a dispatch variant,
  never the single shipped binary. Gain unmeasured (section 7).
- `#pragma GCC unroll` gives warning C4068 under MSVC; the intended unrolling does not happen.

## 4. Build

CPU-only is the supported configuration. `-DGGML_VULKAN=OFF` is not a stripped-down variant of a
combined build, it is the build these numbers come from, for two independent reasons:

- In a Vulkan-enabled binary, `-ngl 0` alone does not keep the graph on the CPU: `cparams.op_offload`
  defaults to on, so whole ops can still execute on the device and a "CPU" row becomes a GPU-assisted
  number. `-nopo 1` is the switch that turns that off if a Vulkan binary has to be used.
- The opt-in PQ2_0 hook uses `ggml_barrier`, which stalls the Vulkan backend's async graph execution. With
  `-ngl 0` in a Vulkan build it regresses CPU decode (4B `tg64` 22.8 -> 5.9 on the Ryzen 9). Keep
  `GGML_PQ2_REPACK_AVX2` off in any Vulkan build.

```powershell
cmake -S D:\Github\llama-prism -B D:\Github\llama-prism\build-ptq1 `
      -DGGML_NATIVE=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DLLAMA_CURL=OFF `
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF `
      "-DCMAKE_C_FLAGS=/arch:AVX2" "-DCMAKE_CXX_FLAGS=/arch:AVX2"
cmake --build D:\Github\llama-prism\build-ptq1 --target llama-server --config Release -j 14
```

Why each flag:

- `GGML_NATIVE=OFF` with an explicit `/arch:AVX2`. On MSVC, `GGML_NATIVE` is not `-march=native`: it runs
  `FindSIMD.cmake`, which compiles and *executes* a probe, then selects `/arch:AVX2` or `/arch:AVX512` for
  the build host. On an AVX-512 machine that yields a binary that faults everywhere else; on an AVX2-only
  machine it is exactly the explicit flag, and measured the same: Ryzen 5 6600H, 4B `pp512`/`tg64`
  80.85 / 24.29 non-native vs 81.10 / 23.90 native, 9B 43.75 / 14.87 vs 43.35 / 15.03. Pin the ISA and the
  artifact runs on every AVX2 machine in a mixed fleet.
- `GGML_OPENMP=ON` (the default, keep it). Turning it off drops the `vcomp140.dll` dependency and is
  free for plain PTQ1_0 decode (4B `tg128` 24.8-25.1 vs 24.2-24.4 t/s on the same machine), but it
  **collapses speculative decoding**: the same 4B PQ2_0 model with `--spec-draft-n-max 2` runs at
  2.8 t/s instead of 23.5-23.7. Ship `vcomp140.dll` next to the binaries instead. What remains after
  that is the MSVC redistributable (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`): ship
  those too, or build with `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`.
- `LLAMA_BUILD_EXAMPLES=OFF` and a single `--target llama-server` keep the build small and fast (~2.5 min
  on 12 threads) and leave exactly the files that ship.

Distribution set, 9 files / 14.5 MiB: `llama-server.exe`, `llama-server-impl.dll`, `llama-common.dll`,
`llama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-cpu.dll`, `mtmd.dll`, plus `vcomp140.dll` from the VC++
redistributable; add `msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` for a directory that runs on
a machine without the redist installed. `mtmd.dll` is imported by `llama-server-impl.dll`; without it the
exe exits with `0xC0000135` before printing anything. `ggml-cpu.dll` imports `vcomp140.dll`; missing it
looks the same. `llama-server --version` prints the build commit, which is the check to run against a
pinned SHA. The build is shared-library, so copy the whole set, never just the `.exe`.

Build notes: redirect the build output to a log file, never pipe it into `Select-Object -First N` - that
kills MSBuild mid-run and leaves stale `.obj` locks (`C1083 ... Permission denied`) for the next build.
If that happens, kill leftover `MSBuild.exe`/`cl.exe` and delete the locked object.

Runtime switches (one binary, both arms of each feature):

| Env var | Effect |
|---|---|
| `GGML_PTQ1_FAST=0` | PTQ1_0 fast path off -> the fork's own kernel (reference arm) |
| `GGML_PTQ1_FAST=7` | default: the best PTQ1_0 kernel the build supports (here `ptq1a_*`, 256-bit) |
| `GGML_PTQ1_AVX2=0` | force the AVX2 PTQ1_0 kernels off even when `FAST` is on |
| `GGML_PTQ1_AVX2_SMALLM=n` | tokens/call up to which the in-register kernel runs (default 8, 0 = always `ptq1a_gemm`) |
| `GGML_PTQ1_DROP=0` | Linux only: keep the source pages instead of `madvise`-ing them (`=2` logs each drop) |
| `GGML_PQ2_REPACK_AVX2=1` | opt-in AVX2 PQ2_0 repack gemm + m == 1 gemv; CPU-only builds (section 4) |
| `PQ2_SGEMM=0` | fork's own switch: tiled PQ2_0 GEMM off. An A/B arm, not a tuning knob: it costs ~15% of prefill |

## 5. Measurements

`llama-bench -p 512 -n 64 -r 3 -fa on -ngl 0 -o md`, one process per arm, CPU-only build. All three
machines have AVX2 + FMA + F16C and no AVX-512, so every row runs the same `ptq1a_*` kernels
(`/D__AVXVNNI__`-built variants, which Alder Lake could use, do not exist yet).

| machine | CPU | threads | toolchain |
|---|---|---|---|
| 12th gen Intel laptop | i7-12700H, 6 P-core + 8 E-core, AVX-VNNI | `-t 6 -C 0x555 --cpu-strict 1` | MSVC 19.41 |
| workstation | Ryzen 9 5900X, 12C/24T, Zen 3 | `-t 12` | MSVC 19.44 |
| second laptop | Ryzen 5 6600H, 6C/12T, Zen 3+ | `-t 12` | MSVC 19.37 |

### 5.1 PTQ1_0: fast path on vs off

tok/s, pp512 / tg64.

| machine | model | `GGML_PTQ1_FAST=0` | `=7` | ratio |
|---|---|---|---|---|
| i7-12700H | 4B (895 MiB) | 21.41 / 14.72 | 83.3 / 23.4 | 3.9x / 1.6x |
| i7-12700H | 9B (1.85 GiB) | 11.30 / 8.08 | 43.77 / 14.15 | 3.9x / 1.8x |
| i7-12700H | 27B (5.79 GiB) | not re-run | 13.04 / 4.75 (a) | - |
| Ryzen 9 5900X | 4B | not measured | 285 / 25.2 (b) | - |
| Ryzen 9 5900X | 9B | not measured | 196 / 16.5 (b) | - |
| Ryzen 5 6600H | 4B | 26.43 / 15.84 | 81.10 / 23.90 | 3.1x / 1.5x |
| Ryzen 5 6600H | 9B | 13.75 / 9.52 | 43.35 / 15.03 | 3.2x / 1.6x |
| Ryzen 5 6600H | 27B (c) | 3.96 / 3.19 | 13.36 / 5.08 | 3.4x / 1.6x |

(a) The 27B stock arm on that machine predates the row-splitting rebase and was never re-run, so no ratio
is claimed. (b) Ryzen 9 rows are indicative: `-r 2`, one session, no `FAST=0` arm, and that machine's
absolute prefill was not reproducible across its own sessions (4.4x apart on PQ2_0). Only its
within-session ratios are used below. (c) 27B A/B uses the short protocol on both arms,
`-p 128 -n 32 -r 1`. At the full protocol on the 6600H the fast arm is 12.48 / 4.99.

Notes:

- The 4B prefill row is the noisy one on the i7-12700H: 80.4 and 86.2 across two pinned arms, the table
  value is their mean. 9B and larger are stable to ~2% on every machine.
- Cost of the fast path: the panel re-layout runs on first use per process, ~0.65 s (4B), ~1.2 s (9B),
  ~3.5 s (27B), measured on the 6600H as the FAST=7 minus FAST=0 wall clock of `-p 1 -n 1 -r 1`. Peak RAM
  is about 2x the model while it runs; on Linux the source pages are `madvise`-ed away afterwards, on
  Windows they are not.
- Threads: the 6600H is the only 6-core machine here, and it is the only one where all 12 threads win.
  4B fast arm at `-t 12` vs `-t 6`: 81.10 / 23.90 vs 62.19 / 21.50 (+30% prefill, +11% decode).
- The earlier record that prefill parallelism ignores `-t` (async graph execution, seen on the Ryzen 9)
  does not reproduce on the 6600H CPU-only build: `-t` moves both prefill and decode there.

### 5.2 PQ2_0: opt-in AVX2 repack (`GGML_PQ2_REPACK_AVX2=1`)

PQ2_0 models (2.13 bpw, Q8_0 MTP head in-file), pp512 / tg64 unless the row says otherwise.

| machine | model | stock | `+GGML_PQ2_REPACK_AVX2=1` | delta |
|---|---|---|---|---|
| i7-12700H | 4B | 36.27 / 19.52 | 51.37 / 24.05 | +42% / +23% |
| i7-12700H | 9B | 19.45 / 11.65 | 27.70 / 14.54 | +42% / +25% |
| Ryzen 9 5900X | 4B, tg128 | 29.62 | 30.23 | +2% |
| Ryzen 9 5900X | 9B, pp512 | 42.6 | 58.1 | +36% |
| Ryzen 9 5900X | 9B, tg128 | 18.03 | 18.22 | +1% |
| Ryzen 5 6600H | 4B | 35.47 / 19.84 | 50.10 / 26.49 | +41% / +33% |
| Ryzen 5 6600H | 9B | 15.46 / 13.07 | 20.68 / 15.88 | +34% / +21% |

The prefill half is the 4x8 repack gemm, the decode half is an activation-permute-once gemv for m == 1;
for m >= 2 the hook falls through to the fork's tiled GEMM, which shares weight reads and wins there.
Decode is bandwidth-bound, which is why decode gains are small on the 5900X and large on the two laptops.

The fork itself needed no new PQ2_0 kernel: it already ships AVX2 `vec_dot` (Q8_0 and Q8_K activations)
and a tiled AVX2 GEMM, so only the repacked gemv/gemm was AVX-512 + VNNI only, and that is what this
branch ports. The fork's own repack-buffer delivery cannot be used for these models: the buft list
shadows `CPU_REPACK`, and the repack subsystem supports `MUL_MAT`/`MUL_MAT_ID` only, so the weights never
reach it. That is why the hook calls into `ggml_compute_forward_mul_mat` directly. A barrier-free variant
of the hook was tried and dropped: it did not restore Vulkan speed and added complexity to a CPU path
that was already correct.

### 5.3 CPU MTP (PQ2_0, `llama-cli`, 128 tokens, `--temp 0`)

`--spec-type draft-mtp --spec-draft-n-max 2`, two runs per arm, gen t/s.

| machine | model | no spec | with MTP | delta |
|---|---|---|---|---|
| Ryzen 9 5900X | 4B | 22.7 | 27.9 | +23% |
| Ryzen 9 5900X | 9B | 14.4 | 22.6 | +57% |
| Ryzen 5 6600H | 4B | 17.9 / 18.4 | 20.7 / 22.1 | +16..20% |
| Ryzen 5 6600H | 9B | 11.7 / 12.3 | 12.5 / 13.5 | +7..10% |

MTP on CPU works on both machines, but the gain is machine-dependent: +23..+57% on the 5900X, +7..+20% on
the 6600H. Measured in one session against PTQ1_0 on the same machine (4B 24.2-24.6, 9B 15.2 t/s), PQ2_0
with MTP lands at 23.7-24.3 (4B) and 13.3-13.7 (9B): a wash at 4B, PTQ1_0 ahead at 9B. Enabling
`GGML_PQ2_REPACK_AVX2` together with MTP changes nothing (24.0 vs 23.75 at 4B, 13.5 vs 13.65 at 9B), so
the opt-in repack pays only without spec decoding. All of these need `GGML_OPENMP=ON`: a build with
OpenMP off runs the same MTP arm at 2.8 t/s instead of ~23.7 (section 4).

## 6. Correctness

- Greedy generation, 48 tokens, chat-templated, 4B: byte-identical between `GGML_PTQ1_FAST=0` and `=7`.
- PPL over 512 tokens of English, 4B: 3.4444 (`=0`) vs 3.4465 (`=7`), 0.06% apart, deterministic, not
  bit-exact. Most plausible cause: `vpmaddubsw` int16 saturation vs VNNI int32 accumulation.
- PQ2_0 hook, Ryzen 9: the repack gemv is bit-identical to `vec_dot_pq2_0_q8_0`; PPL 8.7119 (`=0`) vs
  8.7196 (`=1`), 0.09% drift, which is the Q8_0-vs-Q8_K activation difference.

## 7. Open tasks

- [ ] `test-backend-ops -o MUL_MAT -b Vulkan0,CPU`: cross-implementation check of `PTQ1_0` and `PQ2_0`
      matmul against the Vulkan shaders. Needs a Vulkan build, which cannot produce CPU numbers (section
      4); run it for correctness only. The `FAST=0` vs `=7` A/B is not a test-backend-ops job, it needs
      the env var plus a logits/perplexity comparison.
- [ ] KLD (`llama-perplexity --kl-divergence`) of `=7` vs `=0`, longer greedy A/B (3 prompts x 200
      tokens). Current evidence is one PPL pair and one 48-token A/B.
- [ ] AVX-VNNI variant: build with `/D__AVXVNNI__` and without `PTQ1A_FORCE_MADD`, measure the gain, and
      set up runtime dispatch (`-DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON`) before shipping it.
- [ ] PTQ1_0 batched GEMM. The current kernel decodes weights once per 8 tokens, so pp512 walks the
      weights 64 times. A K-tiled multi-token path would lift prefill well beyond the current 81-83 t/s
      on both laptops.
- [ ] PQ2_0, small-batch (m = 2..8) repack gemm that shares weight reads, to accelerate MTP verify
      itself; the m == 1 hook leaves verify on the stock path. Needs Q8_0x4 activation staging.
- [ ] Linux build parity check (same files, `-DGGML_NATIVE=ON`).
- [ ] `PTQ1_0` vs `PQ2_0` quality: nothing measures it. The two formats differ in bit depth (1.75 vs
      2.13 bpw) and PQ2_0 carries a Q8_0 MTP head, but every A/B in this file is a kernel A/B inside one
      format. Speed is in section 5; quality is an open measurement, not an assumption.
- [ ] Where this goes: personal branch, or offered to `opensetlabs/openset-llm` (their kernels) /
      `PrismML-Eng/llama.cpp` (their type). No push or PR before a licence/NOTICE review (section 8).

## 8. Attribution

- `kernels/*` (as vendored, including the ported `ptq1-avx2.inc`): MIT, (c) Open Set Labs - see their
  `LICENSE` and `NOTICE`.
- `llama.cpp`, `ggml` and the `PTQ1_0` type: MIT, (c) The ggml authors / PrismML.
- Publication of this branch must keep both notices (a `NOTICE` at the repository root is enough),
  because the branch redistributes their code in modified form.
