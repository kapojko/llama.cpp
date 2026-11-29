# TODO: PTQ1_0 ternary kernels on native Windows (AVX2/256-bit)

Branch of `PrismML-Eng/llama.cpp` that carries [opensetlabs/openset-llm](https://github.com/opensetlabs/openset-llm)'s
CPU kernels for `PTQ1_0` ternary weights, ported to build with **MSVC** on native Windows.

- Base: `PrismML-Eng/llama.cpp` @ `e3de715222b2667c54a267441159a5729f11155e` (the SHA the openset patch set
  is written against).
- Branch `ptq1-cpu`, two commits (`638c4bde9` kernels + port header, `0d8eb844d` the `mul_mat` hook), based
  directly on `e3de715` (verified: `git rev-parse ptq1-cpu~2`). Worktree clean.
- Pushed to `kapojko/llama.cpp`, branch `ptq1-cpu`. Note the fork's `parent` is **`ggml-org/llama.cpp`**, not
  PrismML: `PrismML-Eng/llama.cpp` is itself a fork of `ggml-org/llama.cpp`, so both live in one fork network
  and an account can only hold one fork of that network. The branch's base commit is a PrismML commit, which
  is fine — commits are network-wide — but a PR *to `ggml-org`* would show PrismML's commits in the diff.
  A PR to `PrismML-Eng/llama.cpp` is still possible (same root, compare across forks).
- Status: builds, runs, **passes the correctness gate**, measured. Not upstreamed.
- Context: this branch exists to answer one question — how much CPU inference speed do these kernels buy on a
  machine without AVX-512 (i7-12700H: AVX2 + AVX-VNNI). Results in §5.

Attribution: `kernels/*` are MIT, © Open Set Labs (see their `LICENSE` + `NOTICE`); the fork and ggml are MIT,
© The ggml authors. Any publication of this branch must keep both.

---

## 1. What the stock path costs (why this branch exists)

`PTQ1_0` weights decoded by the fork's own CPU kernel touch the model file per (row, token) and re-decode the
base-3 trits every time. Measured effective bandwidth on this machine: **~8 GB/s** at both 4B and 9B — 6× below
what the memory bus can do. Decode is therefore trit-decode-bound, not bandwidth-bound, and the whole model is
unusable in an interactive shell helper (4B: 8.75 tok/s, 27B: 1.51 tok/s).

## 2. What is in this branch

Added to `ggml/src/ggml-cpu/` (verbatim from openset's `kernels/`, except the 4 port edits in §3):

| File | Role |
|---|---|
| `ptq1-common.h` | trit codec (5 trits/byte), panel re-layout, Q8_0-identical activation quantizer |
| `ptq1-drop.h` | `madvise(MADV_DONTNEED)` on repacked source pages. Already `#if defined(__linux__)` → no-op on Windows, no edit needed |
| `ptq1-avx2.inc` | **the 256-bit kernels** (`ptq1a_*`): 8-row panels, 4 tokens/pass, dynamic panel chunks |
| `ptq1-fast.inc` | dispatcher: `ptq1f_applies` / `ptq1f_mul_mat` / `ptq1f_wsize`; delegates to `ptq1a_*` when AVX-512 is absent |
| `ptq1-port.h` (**new**) | MSVC shims, see §3 |

Not included, deliberately: `ptq1-panel.inc` + `ptq1-vbmi.inc` (AVX-512/VBMI only), `attn-fast.inc` +
`kvq.h` (own attention kernel, q8_K/kv4/5/6 KV types), `x1-q4k.inc` (MTP draft layer), and patches
`0002..0010` (graph fusions, speculation, multistream, resume — llama.cpp runtime features, irrelevant to
a CPU-only speed measurement).

Patch applied: **`0001-ptq1-fast-path-and-rowsplit.patch` only** (applies cleanly with `git apply` at
`e3de715`): include of `ptq1-fast.inc`, the `if (ptq1f_mul_mat(params, dst)) return;` hook at the top of
`ggml_compute_forward_mul_mat`, the `ptq1f_wsize` workspace bump in `ggml_graph_plan`, and the
single-row `GET_ROWS`/`CONCAT` row-splitting in `ops.cpp`.

## 3. The Windows port (the only real work, ~15 lines of edits)

`ptq1-port.h` supplies what `ptq1a_*` needed from POSIX/GCC:

| Original | Windows replacement |
|---|---|
| `#include <pthread.h>`, `pthread_mutex_t`, `PTHREAD_MUTEX_INITIALIZER`, lock/unlock | `<windows.h>`, `SRWLOCK`, `AcquireSRWLockExclusive` / `ReleaseSRWLockExclusive` |
| `__atomic_load_n` / `__atomic_store_n` / `__atomic_add_fetch` | plain access for load/store (x86-64 is acquire/release for aligned access, and the store is under the mutex), `_InterlockedExchangeAdd` for the add |
| `aligned_alloc(64, n)` | `_aligned_malloc(n, 64)` — no `_aligned_free` needed, the panels live as long as the model |
| `__attribute__((always_inline))` | `PTQ1_INLINE` = `static __forceinline` |
| `__attribute__((aligned(N)))` | `PTQ1_ALIGN(N)` = `__declspec(align(N))` (must precede the declarator, so the 2 sites were re-ordered) |

Mechanical edits to the vendored `ptq1-avx2.inc` (4 replacements, verify with `grep -c __attribute__` = 0):
include swap, 4× `static inline __attribute__((always_inline))` → `PTQ1_INLINE`, alignment of `ptq1a_tab`
and of the `codes[]` stack buffer. `ptq1-avx2.inc` still needs `_mm256_load_si256` on `ptq1a_tab`, so the
32-byte alignment must be preserved, not dropped.

Things MSVC gets *wrong* silently — remember these:

- MSVC defines **no** `__AVX2__` / `__FMA__` / `__F16C__` / `__AVXVNNI__` / `__AVX512VBMI__`).
  `ptq1-avx2.inc`'s body is `#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)`, so under plain
  MSVC the entire fast path compiles out and the binary silently measures the stock fork. The build must pass
  `/arch:AVX2 /D__FMA__ /D__F16C__`.
- No AVX-VNNI intrinsic path: `__AVXVNNI__` is not defined, so `PTQ1A_FORCE_MADD` is used — `vpmaddubsw` dot
  instead of `vpdpbusd`. Costs an estimated 10-25% on decode. Fix later by building this one TU with clang-cl
  `-mavxvnni` (LLVM is *not* installed on this machine) or by defining `__AVXVNNI__` and checking that MSVC
  declares `_mm256_dpbusd_avx_epi32`.
- `#pragma GCC unroll` in the kernels → `warning C4068: unknown pragma "GCC"`. Harmless, but it means the
  unrolling the author intended is not happening; clang-cl would honour it.

## 4. Build

Windows (verified on this machine), CPU-only, separate build dir so the stock Vulkan build stays intact:

```powershell
git -C D:\Github\llama-prism switch -c ptq1-cpu
# ... copy kernels, add ptq1-port.h, apply patches/0001 ...

cmake -S D:\Github\llama-prism -B D:\Github\llama-prism\build-ptq1 `
      -DGGML_VULKAN=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF `
      "-DCMAKE_C_FLAGS=/arch:AVX2 /D__FMA__ /D__F16C__ /DPTQ1A_FORCE_MADD" `
      "-DCMAKE_CXX_FLAGS=/arch:AVX2"
cmake --build D:\Github\llama-prism\build-ptq1 --config Release -j 12 `
      --target llama-bench llama-cli llama-server llama-perplexity
```

Linux (untested in this session, expected to need nothing but `apply.sh`): copy the same 4 kernel files +
`ptq1-port.h` into `ggml/src/ggml-cpu/`, apply `0001`, build with `-DGGML_NATIVE=ON`.

Gotcha that cost 20 minutes: piping the build into `Select-Object -First N` **kills the build** (the pipeline
terminates MSBuild), which leaves `MSBuild.exe`/`cl.exe` zombies holding `.obj` files → next build fails with
`error C1083 ... Permission denied` on `unicode-data.obj`. Fix: kill the leftover processes, delete the stale
`.obj`, rebuild. Always redirect the build to a log file instead of filtering the pipeline.

Runtime switches (same binary, both A/B arms):

| Env var | Effect |
|---|---|
| `GGML_PTQ1_FAST=0` | fast path off → the fork's own kernel (the reference arm) |
| `GGML_PTQ1_FAST=7` | default: best kernel the build supports (here: `ptq1a_*`, 256-bit) |
| `GGML_PTQ1_AVX2=0` | force the AVX2 kernels off even when `FAST` is on |
| `GGML_PTQ1_AVX2_SMALLM=n` | tokens/call up to which the in-register kernel runs (default 8) |
| `GGML_ROWSPLIT=0` | disable the `GET_ROWS`/`CONCAT` thread split from patch 0001 |
| `GGML_PTQ1_DROP=0` | Linux only: keep the source pages instead of `madvise`-ing them |

## 5. Measurements (i7-12700H, 6 P-cores, `-t 6`, `-fa 1`, `-r 1..2`, Windows 11, 2026-11-29)

CPU = this branch's `build-ptq1` (`-ngl 0`). Arc = stock `build` (`-ngl 99 -dev Vulkan1`, Vulkan backend
unaffected by these patches). Prompt t/s = prefill, Gen t/s = decode.

| Model (PTQ1_0) | stock CPU pp | **patched CPU pp** | Arc pp | stock CPU tg | **patched CPU tg** | Arc tg |
|---|---|---|---|---|---|---|
| 2-4B (895 MiB) | 11.87 | **80.41** | 203.50 | 8.75 | **24.45** | 40.21 |
| 2-9B (1.85 GiB) | 6.23 | **47.27** | 109.16 | 4.83 | **14.74** | 28.32 |
| 2.5-27B-PTQ1_0-mtp (5.79 GiB) | 1.76 | **13.90** | 29.04 | 1.51 | **4.81** | 9.31 |

Multipliers (patched ÷ stock): prefill **6.8× / 7.6× / 7.9×**, decode **2.8× / 3.1× / 3.2×**.
Patched CPU as a fraction of the Arc A550M: prefill 40-48%, **decode 52-61%**.

Caveats: single-run arms, thermal state varies (the same 4B `tg128` measured 30.13 at `-r 1` and 24.45 at
`-r 2`), and these are `llama-bench` synthetic tests, not real prompts. Final numbers want `-r 3` on a quiet
box. Repack cost per process start: ~1 s (4B) / ~2 s (9B) / ~20-40 s (27B), and ~2× peak RAM during it.

## 6. Correctness status

- **Greedy generation, byte-identical**: 48 tokens with the chat template, 4B, `GGML_PTQ1_FAST=0` vs `=7`
  (the two output files differ only in their own perf line).
- **PPL, 512 tokens of English, 4B**: 3.4445 (`=0`) vs 3.4465 (`=7`) — **0.06% apart**, both ±0.5 CI. Not
  bit-exact. Most plausible cause: `vpmaddubsw` accumulates in int16 and saturates before widening to int32,
  where VNNI accumulates straight into int32 — i.e. an artefact of the no-VNNI fallback, not of the panel
  layout. Summation order is the other candidate.

## 7. Open work

- [ ] **`test-backend-ops`**: compare this CPU branch against the Vulkan branch for `-o MUL_MAT`
      (`-b Vulkan0,CPU`) — a real cross-implementation check of the `PTQ1_0` matmul. Note it cannot
      distinguish `GGML_PTQ1_FAST=0` from `=7` (both are the CPU backend); that A/B needs the env var.
- [ ] **KLD** (`llama-perplexity --kl-divergence`) of `=7` vs `=0` (and vs the Vulkan arm) on a fixed text.
      This is the measurement that decides whether the 0.06% PPL drift matters at all.
- [ ] Longer greedy A/B (3 prompts × 200 tokens) to complement the 48-token check.
- [ ] Try the AVX-VNNI dot: define `__AVXVNNI__` under MSVC, or build this TU with clang-cl `-mavxvnni`.
      Expect +10-25% decode and probably an exact PPL match.
- [ ] One binary with both backends (`-DGGML_VULKAN=ON` + the flags above) so `-ngl 99` vs `-ngl 0` is an
      in-process comparison; keep the CPU-only build for flag isolation.
- [ ] Final numbers at `-r 3`, plus `psw`-style prompt measurements (TTFT, tok/s, time to `</command>`),
      with `enable_thinking:false` — Bonsai reasons by default, which otherwise dominates latency.
- [ ] Optional: 27B with `--spec-type draft-mtp` (the `-mtp` file) to see whether speculation rescues the
      27B on CPU. Not a `psw` requirement.
- [ ] Decide the destination: the branch is parked on `kapojko/llama.cpp` as `ptq1-cpu`. An offer upstream is
      open: to `opensetlabs/openset-llm` (their kernels) or `PrismML-Eng/llama.cpp` (their type). Do not push
      or open anything without a licence/NOTICE review.
- [ ] Linux build parity check (same 4 files + `0001`, `-DGGML_NATIVE=ON`).
- [x] Commit hygiene: two commits, reviewable separately (vendored kernels, then the patch + hook).

## 8. The fork moved under us (2026-11-29, late)

Our base `e3de715` is **1,485 commits behind** `PrismML-Eng/llama.cpp` branch `prism` HEAD (`43f31f4`,
2026-11-27). Between the two, PrismML shipped their own SIMD kernels for this type:

```
30bc02218  ggml-cpu: AVX-512 VNNI and AVX2 vec_dot for PTQ1_0 x Q8_0 on x86 (#250, #392)
29cddbe02  ggml-cpu: add NEON, AVX2, AVX and SSSE3 vec_dot for PQ1_0 (#255)
```

Measured on the same box, same models, same flags (`/arch:AVX2`, `-t 6`), worktree at `D:\Github\llama-head`:

| Model | e3de715 stock CPU | e3de715 + these kernels | `prism` HEAD stock CPU |
|---|---|---|---|
| 4B prefill (`pp512`) | 11.87 | 80.41 | **20.68** |
| 4B decode (`tg128`) | 8.75 | 24.45 | **14.50** |
| 9B prefill (`pp256`) | 6.23 | 47.27 | **11.08** |
| 9B decode (`tg64`) | 4.83 | 14.74 | **8.15** |

So the multipliers in §5 are historical: against today's fork kernel the gain is **1.69× decode /
3.9× prefill** (4B) and **1.81× / 4.3×** (9B), not 2.8-3.2×. Vulkan improved as well (4B `tg128`
40.21 → 60.34, 9B 28.32 → 43.38), which puts the Arc at 2.5-2.9× the patched CPU.

Consequence: rebase this branch onto `43f31f4` before drawing conclusions or offering anything upstream.
The kernels themselves do not change; only the hook has to be re-ported (21 commits touched
`ggml-cpu.c`, 24 touched `ops.cpp`, against 3+2 hunks of ours).
