# PTQ1_0 ternary kernels for the CPU, native Windows (MSVC)

Branch `ptq1-cpu` of `kapojko/llama.cpp`. It adds
[opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm)'s 256-bit (AVX2) kernels for the
`PTQ1_0` ternary weights, ported so they build outside Linux/GCC, and hooks them into
`ggml_compute_forward_mul_mat`.

- Base: `PrismML-Eng/llama.cpp`, branch `prism`, commit `43f31f400` (2026-11-27).
- Commits on top: `36b99d75b` (kernels + MSVC port header), `3e6e85f6f` (the two hooks in
  `ggml-cpu.c`), plus documentation commits. Worktree clean, branch in sync with the fork.
- Builds and runs on Windows with MSVC 19.41; passes the correctness gate (§6); measured (§5).
- Only the 256-bit path is exercised — the machine has no AVX-512 (i7-12700H: AVX2 + AVX-VNNI).
- Not upstreamed. See §8 for attribution before any publication.

## 1. What the kernels do, and why

`PTQ1_0` stores weights as base-3 trits (5 per byte, ~1.75 bpw) with one fp16 scale per 128. The plain
CPU path decodes a weight row per (row, token), so decode is bound by trit decoding rather than by memory
bandwidth. These kernels instead:

- re-lay each weight tensor once into 8-row panels of 64-byte chunks (320 trits per chunk), so one decode
  step feeds 64 contiguous elements and is shared by up to 8 tokens;
- quantize activations with Q8_0's exact int8 math, stored planar with pre-expanded scales;
- run `vpmaddubsw`/`vpdpbusd` dots against those int8 activations.

Result on this machine: **1.66–1.75× decode and ~3.9–4.1× prefill** over the fork's own current CPU
kernel, which is itself already a SIMD `vec_dot` (PrismML added AVX-512 VNNI and AVX2 `vec_dot` for
`PTQ1_0` in `#250`/`#392`, and a PQ1_0 NEON/AVX2/AVX/SSSE3 set in `#255`, both after the commit that
openset pinned).

## 2. Contents

All files are in `ggml/src/ggml-cpu/`. They are openset's `kernels/` verbatim, except the port edits in
§3.

| File | Role |
|---|---|
| `ptq1-common.h` | trit codec (5 trits/byte), panel re-layout, Q8_0-identical activation quantizer |
| `ptq1-drop.h` | `madvise(MADV_DONTNEED)` on repacked source pages; already `#if defined(__linux__)`, so a no-op on Windows |
| `ptq1-avx2.inc` | the 256-bit kernels (`ptq1a_*`): 8-row panels, 4 tokens/pass, dynamic panel chunks |
| `ptq1-fast.inc` | dispatcher: `ptq1f_applies` / `ptq1f_mul_mat` / `ptq1f_wsize`; falls back to `ptq1a_*` when AVX-512 is absent |
| `ptq1-port.h` | **new**: the MSVC shims of §3 |

Deliberately not included: `ptq1-panel.inc` and `ptq1-vbmi.inc` (AVX-512/VBMI only), `attn-fast.inc` +
`kvq.h` (openset's attention kernel and q8_K/kv4/kv5/kv6 KV types), `x1-q4k.inc` (their MTP draft layer),
and all of their runtime patches (`0002..0010`: graph fusions, speculation, multistream, resume).

From openset's `patches/0001` only **two hunks** are applied, both in `ggml/src/ggml-cpu/ggml-cpu.c`:
`#include "ptq1-fast.inc"` plus the `if (ptq1f_mul_mat(params, dst)) return;` call at the top of
`ggml_compute_forward_mul_mat`, and the `ptq1f_wsize` workspace bump in `ggml_graph_plan`. Their
`ops.cpp` row-splitting hunks are **not** applied: the fork now has the same behaviour itself (concat
"split over flattened rows", `get_rows` "fewer rows than threads → split each row into column blocks"),
so `GGML_ROWSPLIT` does not exist in this branch.

## 3. The Windows port

`ptq1-port.h` supplies what the kernels needed from POSIX/GCC:

| Original | Replacement |
|---|---|
| `#include <pthread.h>`, `pthread_mutex_t`, `PTHREAD_MUTEX_INITIALIZER`, lock/unlock | `<windows.h>`, `SRWLOCK`, `AcquireSRWLockExclusive` / `ReleaseSRWLockExclusive` |
| `__atomic_load_n` / `__atomic_store_n` / `__atomic_add_fetch` | plain access for load/store (aligned x86-64, and the store is under the mutex), `_InterlockedExchangeAdd` for the add |
| `aligned_alloc(64, n)` | `_aligned_malloc(n, 64)`; no `_aligned_free` needed, the panels live as long as the model |
| `__attribute__((always_inline))` | `PTQ1_INLINE` = `static __forceinline` |
| `__attribute__((aligned(N)))` | `PTQ1_ALIGN(N)` = `__declspec(align(N))`, which must precede the declarator (the 2 sites were re-ordered) |

Mechanical edits to the vendored `ptq1-avx2.inc` (4 replacements; `grep -c __attribute__` must print 0):
the include swap, the 4 `static inline __attribute__((always_inline))` occurrences, and the alignment of
`ptq1a_tab` and of the `codes[]` stack buffer. `ptq1a_tab` is read with `_mm256_load_si256`, so its
32-byte alignment must be preserved, not dropped.

MSVC traps, in order of how much time they cost:

- MSVC defines **none** of `__AVX2__`, `__FMA__`, `__F16C__`, `__AVXVNNI__`, `__AVX512VBMI__`.
  `ptq1-avx2.inc` is guarded by `#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)`, so a
  plain MSVC build compiles the whole fast path out and silently measures the stock fork. The build must
  pass `/arch:AVX2 /D__FMA__ /D__F16C__ /DPTQ1A_FORCE_MADD`.
- No AVX-VNNI path: `__AVXVNNI__` is undefined under MSVC, so `PTQ1A_FORCE_MADD` selects the kernel's own
  `vpmaddubsw` dot instead of `vpdpbusd`. Estimated cost 10–25% of decode. Options later: define
  `__AVXVNNI__` and see whether MSVC declares `_mm256_dpbusd_avx_epi32`, or build this one TU with
  clang-cl `-mavxvnni` (LLVM is not installed on this machine).
- `#pragma GCC unroll` in the kernels produces `warning C4068: unknown pragma "GCC"`. Harmless, but the
  unrolling the author intended is not happening; clang-cl would honour it.

## 4. Build

CPU-only, in its own build directory. `-DGGML_NATIVE=ON` would not help here: the flags above are what
enable the code.

```powershell
cmake -S D:\Github\llama-prism -B D:\Github\llama-prism\build-ptq1 `
      -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF `
      "-DCMAKE_C_FLAGS=/arch:AVX2 /D__FMA__ /D__F16C__ /DPTQ1A_FORCE_MADD" `
      "-DCMAKE_CXX_FLAGS=/arch:AVX2"
cmake --build D:\Github\llama-prism\build-ptq1 --config Release -j 14 `
      --target llama-bench llama-cli llama-server llama-perplexity
```

Linux is expected to need nothing beyond the four kernel files, `ptq1-port.h` and the two hooks, built
with `-DGGML_NATIVE=ON`; **untested** (the port header is a thin wrapper there).

Build gotcha: piping the build into `Select-Object -First N` **kills MSBuild** mid-run, which leaves
`MSBuild.exe`/`cl.exe` holding `.obj` files, and the next build fails with
`error C1083 ... unicode-data.obj: Permission denied`. Kill the leftovers, delete the stale object,
rebuild, and always redirect the build output to a log file instead of filtering it.

Runtime switches (one binary, both arms):

| Env var | Effect |
|---|---|
| `GGML_PTQ1_FAST=0` | fast path off → the fork's own kernel (reference arm) |
| `GGML_PTQ1_FAST=7` | default: the best kernel the build supports (here `ptq1a_*`, 256-bit) |
| `GGML_PTQ1_AVX2=0` | force the AVX2 kernels off even when `FAST` is on |
| `GGML_PTQ1_AVX2_SMALLM=n` | tokens/call up to which the in-register kernel runs (default 8) |
| `GGML_PTQ1_DROP=0` | Linux only: keep the source pages instead of `madvise`-ing them |

## 5. Measurements

i7-12700H, 6 P-cores (`-t 6`), `-fa 1`, Windows 11, MSVC 19.41, `-r 1..2`. CPU arms use this branch's
`build-ptq1` with `-ngl 0`; the Vulkan arm is an unpatched build of the same base with
`-ngl 99 -dev Vulkan1` (the Vulkan backend is untouched by this branch). Prompt = prefill, Gen = decode,
in tok/s.

| Model (PTQ1_0) | stock CPU prompt | **patched prompt** | Arc prompt | stock CPU gen | **patched gen** | Arc gen |
|---|---|---|---|---|---|---|
| 2-4B (895 MiB) | 21.11 | **82.81** | 217.28 | 14.51 | **24.03** | 60.34 |
| 2-9B (1.85 GiB) | 11.46 | **47.18** | 114.12 | 8.28 | **14.50** | 43.38 |
| 2.5-27B-PTQ1_0-mtp (5.79 GiB)¹ | 1.76 | **13.90** | 29.04 | 1.51 | **4.81** | 9.31 |

¹ measured before this branch was rebased onto `43f31f400`; the kernel code has not changed since, and
the 27B file has not been re-run on the current base.

- Patched ÷ stock: prompt **3.92× / 4.12×**, gen **1.66× / 1.75×** (4B / 9B).
- Arc ÷ patched: **2.5× / 3.0×** on gen — the GPU still wins, these kernels do not close that gap.
- Caveats: single runs, thermal state varies (the same 4B `tg128` gave 30.13 at `-r 1` and 24.03 at
  `-r 2`), synthetic `llama-bench` tests only. Repack cost per process start: ~1 s (4B), ~2 s (9B),
  ~20–40 s (27B), with ~2× peak RAM while it runs (the source pages are not dropped on Windows).

## 6. Correctness

- Greedy generation, 48 tokens, chat-templated, 4B: **byte-identical** between `GGML_PTQ1_FAST=0` and
  `=7` (the output files differ only in their own perf line).
- PPL over 512 tokens of English, 4B: **3.4444** (`=0`) vs **3.4465** (`=7`), both ±0.5 CI — 0.06%
  apart, deterministic, **not** bit-exact. Most plausible cause: `vpmaddubsw` accumulates in int16 and
  saturates before widening to int32, where VNNI accumulates straight into int32; summation order is the
  other candidate. See §7 for the measurements that would settle it.

## 7. Open work

- [ ] `test-backend-ops -o MUL_MAT -b Vulkan0,CPU`: cross-implementation check of the `PTQ1_0` matmul
      against the Vulkan shaders. It cannot distinguish `GGML_PTQ1_FAST=0` from `=7` (both are the CPU
      backend) — that A/B needs the env var and a logits/perplexity comparison.
- [ ] KLD (`llama-perplexity --kl-divergence`) of `=7` vs `=0`, and vs the Vulkan arm, on a fixed text.
      This is what decides whether the 0.06% drift matters.
- [ ] Longer greedy A/B (3 prompts × 200 tokens) to complement the 48-token check.
- [ ] AVX-VNNI dot: try `__AVXVNNI__` under MSVC, or build this TU with clang-cl `-mavxvnni`. Expected
      +10–25% gen and probably an exact PPL match.
- [ ] One binary carrying both backends (`-DGGML_VULKAN=ON` plus the flags above) so `-ngl 99` vs
      `-ngl 0` is an in-process comparison; keep the CPU-only build for flag isolation.
- [ ] Final numbers at `-r 3` on a quiet machine, and a 27B re-run on the current base.
- [ ] Optional: 27B with `--spec-type draft-mtp` (the `-mtp` file) to see what speculation buys on CPU.
- [ ] Linux build parity check (same files, `-DGGML_NATIVE=ON`).
- [ ] Decide where this goes: keep it as a personal branch, or offer it to
      `opensetlabs/openset-llm` (their kernels) / `PrismML-Eng/llama.cpp` (their type). No push or PR
      before a licence/NOTICE review.

## 8. Attribution

- `kernels/*` (as vendored, including the ported `ptq1-avx2.inc`): MIT, © Open Set Labs — see their
  `LICENSE` and `NOTICE`.
- `llama.cpp`, `ggml` and the `PTQ1_0` type: MIT, © The ggml authors / PrismML.
- Publication of this branch must keep both notices (a `NOTICE` at the repository root is enough),
  because the branch redistributes their code in modified form.
