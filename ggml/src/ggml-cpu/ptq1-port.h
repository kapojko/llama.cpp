// ptq1-port.h: the little the PTQ1 CPU kernels need from the platform and the compiler.
// Provided for the Windows/MSVC port of opensetlabs/openset-llm's kernels/ (MIT).
// On POSIX/GCC/Clang this header is a thin wrapper: the kernels build unmodified there.
//
// Included first by ptq1-avx2.inc (which used to #include <pthread.h>) and by ptq1-fast.inc.
#pragma once

#if defined(_WIN32)

  #ifndef NOMINMAX
  #define NOMINMAX 1
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN 1
  #endif
  #include <windows.h>
  #include <malloc.h>
  #include <stdlib.h>
  #include <string.h>

  // --- the mutex the kernels use around the repack registry: pthread_mutex_t -> SRWLOCK.
  // Only lock/unlock/static-init are used, and only on cold paths (first-use repack).
  typedef SRWLOCK pthread_mutex_t;
  #define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT
  #define pthread_mutex_lock(m)     AcquireSRWLockExclusive((m))
  #define pthread_mutex_unlock(m)   ReleaseSRWLockExclusive((m))

  // --- __atomic_* builtins. x86-64 has acquire/release semantics for plain aligned loads and
  // stores, so the load/store forms are a plain access; the add is a full barrier (it drives the
  // "last thread finished the repack" check). The order argument is deliberately dropped.
  #define __atomic_load_n(p, o)        (*(p))
  #define __atomic_store_n(p, v, o)    (*(p) = (v))
  #define __atomic_add_fetch(p, v, o)  ((long) _InterlockedExchangeAdd((volatile long *) (p), (long) (v)) + (long) (v))

  // --- aligned_alloc: the repacked weight panels are never freed (they live as long as the model),
  // so _aligned_malloc needs no _aligned_free counterpart here.
  #define aligned_alloc(a, n) _aligned_malloc((size_t) (n), (size_t) (a))

  #define PTQ1_INLINE   static __forceinline
  #define PTQ1_ALIGN(n) __declspec(align(n))

#else  // POSIX

  #include <pthread.h>

  #define PTQ1_INLINE   static inline __attribute__((always_inline))
  #define PTQ1_ALIGN(n) __attribute__((aligned(n)))

#endif
