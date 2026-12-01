# PTQ1_0 ternary kernels for the CPU, native Windows (MSVC)

Branch `ptq1-cpu` of `kapojko/llama.cpp`. It adds
[opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm)'s 256-bit (AVX2) kernels for the
`PTQ1_0` ternary weights, ported so they build outside Linux/GCC, and hooks them into
`ggml_compute_forward_mul_mat`.

- Base: `PrismML-Eng/llama.cpp`, branch `prism`, commit `43f31f400` (2026-11-27).
- Commits on top: `36b99d75b` (kernels + MSVC port header), `3e6e85f6f` (the two hooks in
  `ggml-cpu.c`), `7a0be8774` (docs). Worktree clean, branch in sync with the fork.
- Builds and runs on Windows with MSVC 19.41; passes the correctness gate (section 6).
- Only the 256-bit path is exercised on the dev laptop (i7-12700H: AVX2 + AVX-VNNI, no AVX-512).
- All measurements below were taken on the dev laptop (i7-12700H + Arc A550M), not on any other
  machine of the fleet. Full measurement record: `D:\Home\psw\REPORT_model_bench.md`.
- Not upstreamed. See section 8 for attribution before any publication.

## 1. What the kernels do

`PTQ1_0` stores weights as base-3 trits (5 per byte, ~1.75 bpw) with one fp16 scale per 128. The plain
CPU path decodes a weight row per (row, token), so decode is bound by trit decoding rather than by memory
bandwidth. These kernels instead:

- re-lay each weight tensor once into 8-row panels of 64-byte chunks, so one decode step feeds 64
  contiguous elements and is shared by up to 8 tokens;
- quantize activations with Q8_0's exact int8 math, stored planar with pre-expanded scales;
- run `vpmaddubsw`/`vpdpbusd` dots against those int8 activations.

Result on the dev laptop: 1.66-1.75x decode and ~3.9-4.1x prefill over the fork's own CPU kernel
(itself already a SIMD `vec_dot`, added by PrismML in #250/#392/#255 after the commit openset pinned).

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
  `ptq1-avx2.inc` is guarded by `#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)`, so the
  build must pass `/arch:AVX2 /D__FMA__ /D__F16C__`. Without them the fast path compiles out silently.
- No AVX-VNNI by default: `PTQ1A_FORCE_MADD` selects the `vpmaddubsw` dot. Probed on MSVC 19.41:
  `/D__AVXVNNI__` alone makes MSVC emit VEX `vpdpbusd` from `_mm256_dpbusd_avx_epi32` - clang is not
  required. A binary built that way requires AVX-VNNI at runtime (illegal instruction on Zen 1-3,
  Broadwell), so it must be a dispatch variant, never the single shipped binary. Gain unmeasured.
- `#pragma GCC unroll` gives warning C4068 under MSVC; the intended unrolling does not happen.

## 4. Build

```powershell
cmake -S D:\Github\llama-prism -B D:\Github\llama-prism\build-ptq1-vk `
      -DGGML_VULKAN=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF `
      "-DCMAKE_C_FLAGS=/arch:AVX2 /D__FMA__ /D__F16C__ /DPTQ1A_FORCE_MADD" `
      "-DCMAKE_CXX_FLAGS=/arch:AVX2"
cmake --build D:\Github\llama-prism\build-ptq1-vk --config Release -j 14
```

`-DGGML_VULKAN=OFF` gives the CPU-only build (`build-ptq1`) for flag isolation; one binary with both
backends is the default since `7a0be8774`. `GGML_NATIVE=ON` (the default) overrides the arch flags for
ggml-cpu objects; for a portable binary drop it and keep `/arch:AVX2`. Shared-library build: copy the
whole `bin/Release` directory, never just the `.exe`.

Build gotcha: piping the build into `Select-Object -First N` kills MSBuild mid-run and leaves stale
`.obj` locks (`C1083 ... Permission denied` on the next build). Kill leftover `MSBuild.exe`/`cl.exe`,
delete the stale object, and redirect build output to a log file instead of filtering it.

Runtime switches (one binary, both arms):

| Env var | Effect |
|---|---|
| `GGML_PTQ1_FAST=0` | fast path off -> the fork's own kernel (reference arm) |
| `GGML_PTQ1_FAST=7` | default: the best kernel the build supports (here `ptq1a_*`, 256-bit) |
| `GGML_PTQ1_AVX2=0` | force the AVX2 kernels off even when `FAST` is on |
| `GGML_PTQ1_AVX2_SMALLM=n` | tokens/call up to which the in-register kernel runs (default 8) |
| `GGML_PTQ1_DROP=0` | Linux only: keep the source pages instead of `madvise`-ing them |
| `PQ2_SGEMM=0` | fork's own switch: disable the PQ2_0 tiled GEMM (not part of this branch) |

## 5. Measurements (dev laptop, i7-12700H, -t 6, -fa 1, MSVC 19.41)

CPU arms `-ngl 0`; Vulkan arm `-ngl 99 -dev Vulkan1` (Arc A550M). tok/s, `-r 2`:

| Model (PTQ1_0) | stock CPU prompt | patched prompt | Arc prompt | stock CPU gen | patched gen | Arc gen |
|---|---|---|---|---|---|---|
| 2-4B (895 MiB) | 21.11 | 82.81-115.53 | 217.0 | 14.51 | 24.03-29.03 | 60.2 |
| 2-9B (1.85 GiB) | 11.46 | 44.70-47.18 | 113.8 | 8.28 | 14.39-14.50 | 43.9 |
| 2.5-27B-mtp (5.79 GiB) | 1.76 | 13.04-13.90 | 32.3 | 1.51 | 4.75-4.81 | 13.9 |

Ranges span the two recorded runs (TODO-era and REPORT-era); the 4B CPU prefill difference (82.8 vs
115.5) is attributed to the base rebase gaining row-splitting, see REPORT section 2. The GPU still wins
on decode by 2.5-3.0x; these kernels do not close that gap. Repack cost per process start: ~1 s (4B),
~2 s (9B), ~20-40 s (27B), with ~2x peak RAM while it runs (source pages are not dropped on Windows).

## 6. Correctness

- Greedy generation, 48 tokens, chat-templated, 4B: byte-identical between `GGML_PTQ1_FAST=0` and `=7`.
- PPL over 512 tokens of English, 4B: 3.4444 (`=0`) vs 3.4465 (`=7`), 0.06% apart, deterministic, not
  bit-exact. Most plausible cause: `vpmaddubsw` int16 saturation vs VNNI int32 accumulation. KLD and a
  longer A/B are still open (section 7).

## 7. Unfinished tasks

- [ ] `test-backend-ops -o MUL_MAT -b Vulkan0,CPU`: cross-implementation check of `PTQ1_0` (and
      `PQ2_0`) matmul against the Vulkan shaders. The `FAST=0` vs `=7` A/B needs the env var plus a
      logits/perplexity comparison, not test-backend-ops.
- [ ] KLD (`llama-perplexity --kl-divergence`) of `=7` vs `=0`, and vs the Vulkan arm, on a fixed text;
      longer greedy A/B (3 prompts x 200 tokens).
- [ ] AVX-VNNI variant: build with `/D__AVXVNNI__` (drop `PTQ1A_FORCE_MADD`), measure the gain, and set
      up runtime dispatch (`-DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON`) before shipping it.
- [ ] Final numbers at `-r 3` on a quiet machine (current record is `-r 2`).
- [ ] 27B with `--spec-type draft-mtp --spec-draft-n-max 2` on CPU (measured on Arc only: +57%).
- [x] PQ2_0 fast CPU path investigation (2026-12-05, Ryzen 9 5900X, `-t 12`, `-ngl 0`, MSVC 19.44).
      RESULT: no new kernel needed on this machine. The fork already ships AVX2 `vec_dot` for PQ2_0
      (Q8_0 and Q8_K) plus a tiled AVX2 GEMM (`tinyBLAS_PQ2K_AVX`). Measured here, PQ2_0 is already at
      PTQ1_0 parity (the laptop's 3.2x prefill penalty does NOT reproduce): 4B pp512 279 vs 285, tg64
      22.6 vs 25.2; 9B pp512 188 vs 196, tg64 14.8 vs 16.5. Decode is bandwidth-saturated (PQ2 is even
      slightly better than per-byte parity). MTP on CPU works and makes PQ2_0 the best CPU choice:
      9B 14.4 -> 22.6 t/s (+57%), 4B 22.7 -> 27.9 (+23%) with `--spec-type draft-mtp --spec-draft-n-max 2`;
      both beat PTQ1_0 (which has no head). The only missing x86 piece is the repacked gemv/gemm (AVX-512
      VNNI only), but it buys nothing here since decode is already at the bandwidth wall. Re-open only
      for a machine that reproduces the laptop gap. Raw logs: `bench-logs/p0-*`.
      Fork quirk found: prefill parallelism ignores `-t` (async graph execution); decode respects it,
      so `llama-bench -t` is effectively a no-op for pp numbers on this build.
      The laptop "3.2x PQ2 penalty" is explained: it compared PTQ1 WITH openset (115 t/s) against PQ2
      WITHOUT openset (35.9, fork path). The fork's OWN PTQ1 was 21 t/s (TODO section 5), so PQ2 (35.9)
      was actually FASTER than fork-PTQ1. The gap was the openset boost applied to PTQ1 only, not PQ2
      being intrinsically slow. There is no openset PQ2 kernel to vendor.
      Remaining genuine gap (openset-style, NOT in prism main on AVX2 x86): the repacked PQ2_0 4x8
      gemv/gemm is AVX-512-VNNI-only (`arch/x86/repack.cpp:6864/6996`); Q1_0 already has an AVX2 port
      (`:6601`) usable as a template. Porting it would bring activation-permute-once + weight repack +
      share-8-tokens to AVX2 decode/spec-verify, plus openset's M=1 two-stream prefetch (absent for PQ2).
      Worth it only where decode is compute/latency-bound, not bandwidth-bound (the 5900X is the latter).
      Implementation attempt (2026-12-05): AVX2 `gemv`/`gemm_pq2_0_4x8_q8_0` ported in `arch/x86/repack.cpp`
      (bit-identical to `vec_dot_pq2_0_q8_0`), opt-in via `GGML_PQ2_REPACK_AVX2=1` in
      `ggml_repack_get_optimal_repack_type`. Compiles clean on MSVC. BLOCKER: the repack-buffer delivery
      never engages for the Bonsai models - on a Vulkan build `Vulkan_Host`/`CPU_Mapped` shadow `CPU_REPACK`
      in the buft list; on a CPU-only build these Hadamard-folded weights are classified via `OUT_PROD`
      for buffer selection, and the repack subsystem only supports `MUL_MAT`/`MUL_MAT_ID`, so weights stay
      in `CPU_Mapped` (verified with temporary loader diagnostics, since removed). The kernels are correct
      but unreachable this way. PIVOTED to a direct `ggml_compute_forward_mul_mat` hook (like `ptq1f`):
      `ggml_pq2_fast_mul_mat` in `repack.cpp` repacks weights to `block_pq2_0x4` once (cached by source
      pointer), quantizes activations with Q8_0's exact math and calls the AVX2 gemv. Wired in `ggml-cpu.c`
      (call + `ggml_graph_plan` wsize). Opt-in `GGML_PQ2_REPACK_AVX2=1`, capped at m == 1 (for m >= 2 the
      stock tiled GEMM shares weight reads and wins; gemv-per-token regressed MTP verify, so it falls
      through). Skips tensors with `extra != nullptr` (already repack-buffered). MSVC-clean.
      Correctness: PPL 8.7119 (off) vs 8.7196 (on), 0.09% drift = the Q8_0-vs-Q8_K activation difference.
      Measured (CPU-only `build-ptq1`, `-t 12`, pure CPU - the Vulkan build's "CPU" numbers are GPU-assisted
      via op_offload): 4B tg128 29.62 -> 30.23 (+2%), 9B tg128 18.03 -> 18.22 (+1%), 9B pp512 42.6 -> 58.1
      (+36%, the hybrid graph has m=1 PQ2 matmuls in prefill too). Decode gain is small because the 5900X
      is bandwidth-bound; the prefill gain is the m=1 recurrent projections. Raw logs: `bench-logs/p2-*`,
      `p3-*`. The AVX2 gemm + repack-buffer gate are kept for plain (non-Hadamard) PQ2_0 models.
      LIMITATION: the fast path is for CPU-ONLY builds (`-DGGML_VULKAN=OFF`). In a Vulkan build it
      REGRESSES decode (4B tg64 22.8 -> 5.9 with `-ngl 0`): the hook's `ggml_barrier` calls stall the
      Vulkan backend's async graph execution. Keep `GGML_PQ2_REPACK_AVX2` off in any Vulkan build. A
      barrier-free rewrite was tried and dropped (commit reset): it did not restore Vulkan speed and
      added complexity/side effects to the CPU path that was already fine. Smaller patch wins; the
      CPU-only hook stays as-is pending the cross-machine check below.
- [ ] Verify the PQ2_0 opt-in hook on the laptop (12700H) and other fleet machines: is decode there
      compute-bound (bigger gain) or bandwidth-bound (small, like the 5900X)? Re-run the p2/p3 A/B.
- [ ] Optional: a small-batch (m=2..8) PQ2_0 gemm that shares weight reads, to accelerate MTP verify
      itself (the m=1 hook leaves verify on the stock path). Needs Q8_0x4 activation staging.
- [ ] Linux build parity check (same files, `-DGGML_NATIVE=ON`).
- [ ] Decide where this goes: personal branch, or offer to `opensetlabs/openset-llm` (their kernels) /
      `PrismML-Eng/llama.cpp` (their type). No push or PR before a licence/NOTICE review.

Done since the original TODO: one binary carrying both backends (`7a0be8774`, `build-ptq1-vk`); 27B
re-run on the current base; AVX-VNNI compiler probe (MSVC emits `vpdpbusd`, see section 3).

## 8. Attribution

- `kernels/*` (as vendored, including the ported `ptq1-avx2.inc`): MIT, (c) Open Set Labs - see their
  `LICENSE` and `NOTICE`.
- `llama.cpp`, `ggml` and the `PTQ1_0` type: MIT, (c) The ggml authors / PrismML.
- Publication of this branch must keep both notices (a `NOTICE` at the repository root is enough),
  because the branch redistributes their code in modified form.
