# eigen-hhlo: Design Document

> *A unified dense linear algebra decomposition library for HHLO — SVD, QR, eigenvalue, Cholesky, and LU on both CPU and GPU, with no host-side fallback.*

**Date:** 2026-04-27  
**Status:** Draft — awaiting approval  
**Prerequisites:** HHLO >= 0.10.0.0  
**Inspiration:** `cpt-bp-hhlo` custom-call integration pattern

---

## 1. Executive Summary

`eigen-hhlo` provides singular value decomposition (SVD), QR decomposition, symmetric eigenvalue decomposition, Cholesky factorization, and LU decomposition as first-class operations within the HHLO ecosystem. The library targets **both CPU and GPU** through PJRT, with **no host-side numerical fallback**.

Key design decisions:
- **HHLO is the only backend.** Every computation — contraction, reduction, and decomposition — compiles to StableHLO and executes via PJRT. There is no `hmatrix`, no host LAPACK, no CPU-side Haskell numerical code.
- **Custom calls bridge the gap.** StableHLO lacks native decomposition ops. We fill this gap by emitting `stablehlo.custom_call` operations that dispatch to optimized libraries: **cuSOLVER** on GPU and **LAPACK/BLAS** on CPU.
- **Unified API.** The same Haskell code runs on CPU (`withCPU`) or GPU (`withGPU`) without modification. Backend selection happens at session setup time.
- **No HHLO fork.** We are a downstream library, consuming HHLO's `customCallRaw`, `registerGpuCustomCall`, and `loadCustomCallLibrary` exactly as `cpt-bp-hhlo` does.

---

## 2. Philosophy: Why No Host-Side Fallback?

The `tn-hhlo` design document proposed a hybrid architecture:

```
Device (HHLO)  ←→  Host (hmatrix LAPACK)
```

We reject this architecture for `eigen-hhlo` for three reasons:

1. **Conceptual purity.** If HHLO is our backend, then HHLO should be our *only* backend. Crossing the host-device boundary for every decomposition is a leaky abstraction. It forces users to reason about transfer overhead, memory pools, and synchronization.

2. **Composability.** In a hybrid model, a function like `dmrgStep :: Session -> MPS -> IO MPS` lives in `IO` because it calls host LAPACK. This prevents the decomposition from appearing inside a larger compiled graph. With custom calls, the SVD is just another op in the StableHLO module.

3. **CPU parity.** The hybrid model gave GPU users cuSOLVER (eventually) but left CPU users with host LAPACK. By wrapping LAPACK in CPU custom calls, we give CPU users the same "compiled graph" experience as GPU users.

**The new model:**

```
┌─────────────────────────────────────────┐
│  User Haskell code (pure Builder)       │
│  svd, qr, eigh, chol, lu                │
├─────────────────────────────────────────┤
│  eigen-hhlo library                     │
│  Backend-aware module builder           │
├─────────────────────────────────────────┤
│  HHLO v0.10.0.0                         │
│  emitCustomCall → stablehlo.custom_call │
├─────────────────────────────────────────┤
│  PJRT Plugin (CPU or GPU)               │
│  XLA compiles & resolves symbols        │
├─────────────────────────────────────────┤
│  eigen-hhlo custom-call library         │
│  GPU: libcusolver.so wrappers           │
│  CPU: liblapack.so wrappers             │
├─────────────────────────────────────────┤
│  Hardware                               │
│  GPU → NVIDIA SASS kernels              │
│  CPU → x86-64 BLAS/LAPACK routines      │
└─────────────────────────────────────────┘
```

---

## 3. Architecture Overview

### 3.1 Component Diagram

```
eigen-hhlo/
├── cbits/
│   ├── gpu/
│   │   ├── eigenhhlo_cusolver.cu    # cuSOLVER wrappers (API version 3)
│   │   └── build.sh                 # nvcc → lib/libeigenhhlo_gpu.so
│   ├── cpu/
│   │   ├── eigenhhlo_lapack.c       # LAPACK wrappers (API version 2)
│   │   └── build.sh                 # gcc → lib/libeigenhhlo_cpu.so
│   └── common/
│       └── backend_config_parser.c  # Shared opaque string parsing
├── src/EigenHHLO/
│   ├── Core/
│   │   ├── Types.hs                 # BackendType, EigenSession, DecompositionConfig
│   │   └── BackendConfig.hs         # Opaque string encoding
│   ├── IR/
│   │   ├── SVD.hs                   # Module builders for SVD (GPU + CPU)
│   │   ├── QR.hs                    # Module builders for QR
│   │   ├── Eigenvalue.hs            # Module builders for symmetric eig
│   │   ├── Cholesky.hs              # Module builders for Cholesky
│   │   └── LU.hs                    # Module builders for LU
│   ├── EDSL/
│   │   └── Decomposition.hs         # Typed user-facing API: svd, qr, eigh, chol, lu
│   └── Runtime/
│       └── Session.hs               # withEigenCPU, withEigenGPU
├── test/
│   ├── Test/EigenHHLO/
│   │   ├── SVD.hs                   # Numerical parity: GPU vs reference
│   │   ├── QR.hs
│   │   ├── Eigenvalue.hs
│   │   ├── Cholesky.hs
│   │   └── CPUFallback.hs           # Verify CPU custom calls work
│   └── Main.hs
├── lib/
│   ├── libeigenhhlo_gpu.so          # Built by cbits/gpu/build.sh
│   └── libeigenhhlo_cpu.so          # Built by cbits/cpu/build.sh
└── eigen-hhlo.cabal
```

### 3.2 Data Flow

**GPU path:**
1. User calls `withEigenGPU $ \esess -> do ...`.
2. `withEigenGPU` calls `withGPU` (HHLO), then `registerGpuCustomCall` with `libeigenhhlo_gpu.so`.
3. User builds a module using `svd esess input`.
4. The `svd` function inspects `eigenBackend esess` (== `GPU`) and emits:
   ```mlir
   %u, %s, %vt = stablehlo.custom_call @eigenhhlo_dgesvd(%a) {
       call_target_name = "eigenhhlo_dgesvd",
       has_side_effect = false,
       backend_config = "m=128,n=64,jobu=A,jobvt=A",
       api_version = 3 : i32
   } : (tensor<128x64xf64>) -> (tensor<128x128xf64>, tensor<128xf64>, tensor<128x64xf64>)
   ```
5. `compile` hands MLIR to PJRT CUDA plugin.
6. Xla GPU resolves `@eigenhhlo_dgesvd` via `registerGpuCustomCall` and links to `cusolverDnDgesvd`.

**CPU path:**
1. User calls `withEigenCPU $ \esess -> do ...`.
2. `withEigenCPU` calls `withCPU` (HHLO), then `loadCustomCallLibrary` with `libeigenhhlo_cpu.so` (RTLD_GLOBAL).
3. User builds a module using the same `svd esess input`.
4. The `svd` function inspects `eigenBackend esess` (== `CPU`) and emits the same MLIR but with `api_version = 2 : i32`.
5. `compile` hands MLIR to PJRT CPU plugin.
6. Xla CPU resolves `@eigenhhlo_dgesvd` via `dlsym(RTLD_DEFAULT, ...)` and links to `dgesvd_` (LAPACK).

---

## 4. The Custom-Call Bridge

### 4.1 Why Two Libraries?

XLA uses **different ABIs** for CPU and GPU custom calls. A single `.so` cannot satisfy both.

| Aspect | GPU Custom Call | CPU Custom Call |
|--------|-----------------|-----------------|
| **Registration** | `registerGpuCustomCall` (PJRT extension) | `loadCustomCallLibrary` (`dlopen` + RTLD_GLOBAL) |
| **API version** | `3` (STATUS_RETURNING_UNIFIED) | `2` (STATUS_RETURNING) |
| **C signature** | `void fn(CUstream, void** buffers, const char* opaque, size_t opaque_len, XlaCustomCallStatus*)` | `void fn(void* out, void** in, const char* opaque, size_t opaque_len, XlaCustomCallStatus*)` |
| **Buffer layout** | `[in0, in1, ..., out0, out1, ...]` in single `buffers` array | `in[0..n-1]` = inputs; `out` = output buffer (or tuple pointer for multi-result) |
| **Stream/context** | Must launch on provided `CUstream` | Synchronous w.r.t. caller thread |
| **Linked library** | `libcusolver.so` | `liblapack.so` / `libblas.so` |

### 4.2 Symbol Naming Convention

All wrappers export the **same symbol name** regardless of backend, so the StableHLO `call_target_name` is identical:

```
eigenhhlo_dgesvd     → dgesvd  (SVD of general matrix)
eigenhhlo_dgeqrf     → dgeqrf  (QR factorization)
eigenhhlo_dorgqr     → dorgqr  (Generate Q from QR)
eigenhhlo_dsyevd     → dsyevd  (Symmetric eigenvalue, divide & conquer)
eigenhhlo_dpotrf     → dpotrf  (Cholesky factorization)
eigenhhlo_dgetrf     → dgetrf  (LU factorization)
eigenhhlo_dgesvdj    → dgesvdj (SVD via Jacobi — GPU only)
```

CPU and GPU libraries export the same names but with different implementations.

---

## 5. GPU Backend: cuSOLVER Wrappers

### 5.1 File: `cbits/gpu/eigenhhlo_cusolver.cu`

Uses XLA GPU custom-call ABI (API version 3):

```cpp
#include <cuda_runtime.h>
#include <cusolverDn.h>

struct XlaCustomCallStatus;

// ---------------------------------------------------------------------------
// Handle cache: one cuSOLVER handle per CUDA stream
// ---------------------------------------------------------------------------
static thread_local std::unordered_map<CUstream, cusolverDnHandle_t> g_handleCache;

static cusolverDnHandle_t getHandle(CUstream stream) {
    auto it = g_handleCache.find(stream);
    if (it != g_handleCache.end()) return it->second;
    cusolverDnHandle_t h;
    cusolverDnCreate(&h);
    cusolverDnSetStream(h, stream);
    g_handleCache[stream] = h;
    return h;
}

// ---------------------------------------------------------------------------
// SVD: eigenhhlo_dgesvd
// ---------------------------------------------------------------------------
extern "C" __attribute__((visibility("default")))
void eigenhhlo_dgesvd(CUstream stream, void** buffers,
                      const char* opaque, size_t opaque_len,
                      XlaCustomCallStatus* status)
{
    // Parse backend_config
    int m = parse_int_kv(opaque, "m", 1);
    int n = parse_int_kv(opaque, "n", 1);
    char jobu  = parse_char_kv(opaque, "jobu",  'A');
    char jobvt = parse_char_kv(opaque, "jobvt", 'A');

    // Buffer layout: [A(m×n), U(?), S(min), Vt(?)]
    const double* A = (const double*)buffers[0];
    double*       U = (double*)      buffers[1];
    double*       S = (double*)      buffers[2];
    double*     Vt  = (double*)      buffers[3];

    cusolverDnHandle_t handle = getHandle(stream);

    int lwork;
    cusolverDnDgesvd_bufferSize(handle, m, n, &lwork);

    double* work;
    cudaMallocAsync(&work, lwork * sizeof(double), stream);
    int* devInfo;
    cudaMallocAsync(&devInfo, sizeof(int), stream);

    cusolverDnDgesvd(handle, jobu, jobvt, m, n, A, m, S, U, m, Vt, n,
                     work, lwork, NULL, devInfo);

    cudaFreeAsync(work, stream);
    cudaFreeAsync(devInfo, stream);
}
```

### 5.2 Workspace Strategy

cuSOLVER routines require scratch workspace. We use **per-call allocation** with `cudaMallocAsync` / `cudaFreeAsync` on the provided stream. This is simple and correct. If profiling reveals allocation overhead, we upgrade to a **workspace cache** keyed by `(routine_name, m, n)`.

### 5.3 Handle Strategy

`cusolverDnHandle_t` is cached per-`CUstream` in a thread-local `unordered_map`. Creation is lazy. Handles are never destroyed (they live for the process lifetime, which is acceptable for a library).

### 5.4 Supported Routines (GPU)

| Routine | cuSOLVER Function | Outputs | Notes |
|---------|-------------------|---------|-------|
| SVD (QR/D&C) | `cusolverDnDgesvd` | U, S, Vt | Default, robust |
| SVD (Jacobi) | `cusolverDnDgesvdj` | U, S, Vt | Better accuracy for small matrices; GPU-parallel |
| QR factorization | `cusolverDnDgeqrf` | A overwritten with R+reflectors, tau | Householder |
| Generate Q | `cusolverDnDorgqr` | Q | From reflectors |
| Symmetric eigenvalue | `cusolverDnDsyevd` | eigenvalues, eigenvectors | Divide & conquer |
| Cholesky | `cusolverDnDpotrf` | L or U | Direct, no workspace |
| LU | `cusolverDnDgetrf` | LU, pivots | Partial pivoting |

---

## 6. CPU Backend: LAPACK Wrappers

### 6.1 File: `cbits/cpu/eigenhhlo_lapack.c`

Uses XLA CPU custom-call ABI (API version 2):

```c
#include <stdlib.h>
#include <string.h>

// XlaCustomCallStatus for API version 2
typedef struct XlaCustomCallStatus_ XlaCustomCallStatus;

// ---------------------------------------------------------------------------
// Opaque parser (same format as GPU side)
// ---------------------------------------------------------------------------
static int parse_int_kv(const char* opaque, const char* key, int default_val);

// ---------------------------------------------------------------------------
// LAPACK declarations (assumes linked with -llapack -lblas)
// ---------------------------------------------------------------------------
extern void dgesvd_(char* jobu, char* jobvt, int* m, int* n,
                    double* a, int* lda, double* s,
                    double* u, int* ldu, double* vt, int* ldvt,
                    double* work, int* lwork, int* info);

// ---------------------------------------------------------------------------
// SVD: eigenhhlo_dgesvd
// ---------------------------------------------------------------------------
void eigenhhlo_dgesvd(void* out, void** in,
                      const char* opaque, size_t opaque_len,
                      XlaCustomCallStatus* status)
{
    int m = parse_int_kv(opaque, "m", 1);
    int n = parse_int_kv(opaque, "n", 1);
    char jobu  = parse_char_kv(opaque, "jobu",  'A');
    char jobvt = parse_char_kv(opaque, "jobvt", 'A');

    // in[0] = A
    double* A = (double*)in[0];

    // out is a tuple pointer for multi-result custom calls
    void** outputs = (void**)out;
    double* U  = (double*)outputs[0];
    double* S  = (double*)outputs[1];
    double* Vt = (double*)outputs[2];

    int min_mn = (m < n) ? m : n;
    int lda = m, ldu = m, ldvt = n;
    int info;

    // Query workspace
    int lwork = -1;
    double work_query;
    dgesvd_(&jobu, &jobvt, &m, &n, A, &lda, S, U, &ldu, Vt, &ldvt,
            &work_query, &lwork, &info);
    lwork = (int)work_query;

    double* work = (double*)malloc(lwork * sizeof(double));
    dgesvd_(&jobu, &jobvt, &m, &n, A, &lda, S, U, &ldu, Vt, &ldvt,
            work, &lwork, &info);
    free(work);
}
```

### 6.2 Multi-Result CPU Custom Calls

For CPU custom calls returning multiple tensors, XLA passes `out` as a pointer to an array of buffer pointers. This is XLA's tuple representation. The wrapper casts `out` to `void**` and indexes into it.

**Important:** This tuple layout is an XLA implementation detail. We verify it against PJRT CPU v1.16.0 during Phase 0.

### 6.3 Workspace Strategy (CPU)

CPU LAPACK also requires workspace. We use `malloc` / `free` per call (simple and correct). LAPACK workspace overhead is negligible compared to the O(n³) computation.

### 6.4 Supported Routines (CPU)

We wrap the standard LAPACK routines with the same symbol names as the GPU side:

| Routine | LAPACK Function | Outputs |
|---------|-----------------|---------|
| SVD | `dgesvd_` | U, S, Vt |
| QR factorization | `dgeqrf_` | A overwritten with R+reflectors, tau |
| Generate Q | `dorgqr_` | Q |
| Symmetric eigenvalue | `dsyevd_` | eigenvalues, eigenvectors |
| Cholesky | `dpotrf_` | L or U |
| LU | `dgetrf_` | LU, pivots |

---

## 7. Haskell API Design

### 7.1 Session Type

```haskell
{-# LANGUAGE GADTs #-}

module EigenHHLO.Core.Types where

import HHLO.Session (Session)

data BackendType = CPU | GPU
    deriving (Eq, Show)

data EigenSession = EigenSession
    { eigenSession   :: !Session
    , eigenBackend   :: !BackendType
    , eigenLibPath   :: !FilePath
    }
```

### 7.2 Session Constructors

```haskell
module EigenHHLO.Runtime.Session where

import HHLO.Session (withCPU, withGPU)
import HHLO.Runtime.CustomCall (loadCustomCallLibrary, registerGpuCustomCall)
import EigenHHLO.Core.Types

withEigenCPU :: (EigenSession -> IO a) -> IO a
withEigenCPU action = withCPU $ \sess -> do
    let path = "lib/libeigenhhlo_cpu.so"
    loadCustomCallLibrary path
    action (EigenSession sess CPU path)

withEigenGPU :: (EigenSession -> IO a) -> IO a
withEigenGPU action = withGPU $ \sess -> do
    let path = "lib/libeigenhhlo_gpu.so"
    registerGpuCustomCall (sessionApi sess) path "eigenhhlo_dgesvd"
    registerGpuCustomCall (sessionApi sess) path "eigenhhlo_dgeqrf"
    registerGpuCustomCall (sessionApi sess) path "eigenhhlo_dorgqr"
    registerGpuCustomCall (sessionApi sess) path "eigenhhlo_dsyevd"
    registerGpuCustomCall (sessionApi sess) path "eigenhhlo_dpotrf"
    registerGpuCustomCall (sessionApi sess) path "eigenhhlo_dgetrf"
    -- ... register all symbols
    action (EigenSession sess GPU path)
```

**Note:** GPU requires registering each symbol individually with the PJRT plugin. CPU uses `RTLD_GLOBAL` which makes all exported symbols available automatically.

### 7.3 Typed Decomposition API

```haskell
{-# LANGUAGE DataKinds, TypeApplications, AllowAmbiguousTypes #-}

module EigenHHLO.EDSL.Decomposition where

import EigenHHLO.Core.Types
import EigenHHLO.Core.BackendConfig
import HHLO.EDSL.Ops
import HHLO.IR.Builder

-- | Singular value decomposition.
-- Returns (U, S, Vt) where A = U · diag(S) · Vt.
svd :: forall m n k. (KnownNat m, KnownNat n, KnownNat k)
    => EigenSession
    -> Tensor '[m, n] 'F64
    -> Builder ( Tensor '[m, k] 'F64    -- U
               , Tensor '[k] 'F64       -- S
               , Tensor '[k, n] 'F64    -- Vt
               )
svd esess a = case eigenBackend esess of
    GPU -> svdGPU a
    CPU -> svdCPU a

svdGPU :: ...  -- emits api_version = 3
svdCPU :: ...  -- emits api_version = 2

-- | QR decomposition: A = Q · R.
qr :: forall m n. (KnownNat m, KnownNat n)
   => EigenSession
   -> Tensor '[m, n] 'F64
   -> Builder (Tensor '[m, m] 'F64, Tensor '[m, n] 'F64)

-- | Symmetric eigenvalue decomposition: A = V · Λ · V^T.
eigh :: forall n. (KnownNat n)
     => EigenSession
     -> Tensor '[n, n] 'F64
     -> Builder (Tensor '[n] 'F64, Tensor '[n, n] 'F64)

-- | Cholesky factorization: A = L · L^T.
chol :: forall n. (KnownNat n)
     => EigenSession
     -> Tensor '[n, n] 'F64
     -> Builder (Tensor '[n, n] 'F64)

-- | LU factorization with partial pivoting.
lu :: forall m n. (KnownNat m, KnownNat n)
   => EigenSession
   -> Tensor '[m, n] 'F64
   -> Builder (Tensor '[m, n] 'F64, Tensor '[min m n] 'S32)  -- LU + pivots
```

### 7.4 Backend-Aware Module Builders

The implementation of `svdGPU` vs `svdCPU` differs only in the `api_version` attribute. We centralize this in the IR layer:

```haskell
module EigenHHLO.IR.SVD where

import HHLO.IR.AST
import EigenHHLO.Core.BackendConfig

buildSvdModule :: BackendType -> Integer -> Integer -> Integer -> Module
buildSvdModule backend m n k =
    let apiVer = case backend of GPU -> 3; CPU -> 2
        attrs  = [ AttrString "call_target_name" "eigenhhlo_dgesvd"
                 , AttrBool   "has_side_effect"  False
                 , AttrString "backend_config"   (svdConfig m n k "A" "A")
                 , AttrRaw    ("api_version = " ++ show apiVer ++ " : i32")
                 ]
    in  ... -- construct Operation, Function, Module
```

---

## 8. StableHLO Generation

### 8.1 GPU Example (api_version = 3)

```mlir
func.func @main(%arg0: tensor<128x64xf64>) -> (tensor<128x128xf64>, tensor<128xf64>, tensor<128x64xf64>) {
  %0, %1, %2 = stablehlo.custom_call @eigenhhlo_dgesvd(%arg0) {
    call_target_name = "eigenhhlo_dgesvd",
    has_side_effect = false,
    backend_config = "m=128,n=64,jobu=A,jobvt=A",
    api_version = 3 : i32
  } : (tensor<128x64xf64>) -> (tensor<128x128xf64>, tensor<128xf64>, tensor<128x64xf64>)
  return %0, %1, %2 : tensor<128x128xf64>, tensor<128xf64>, tensor<128x64xf64>
}
```

### 8.2 CPU Example (api_version = 2)

```mlir
func.func @main(%arg0: tensor<128x64xf64>) -> (tensor<128x128xf64>, tensor<128xf64>, tensor<128x64xf64>) {
  %0, %1, %2 = stablehlo.custom_call @eigenhhlo_dgesvd(%arg0) {
    call_target_name = "eigenhhlo_dgesvd",
    has_side_effect = false,
    backend_config = "m=128,n=64,jobu=A,jobvt=A",
    api_version = 2 : i32
  } : (tensor<128x64xf64>) -> (tensor<128x128xf64>, tensor<128xf64>, tensor<128x64xf64>)
  return %0, %1, %2 : tensor<128x128xf64>, tensor<128xf64>, tensor<128x64xf64>
}
```

The MLIR is identical except for `api_version`.

---

## 9. Build System

### 9.1 GPU Library Build

```bash
#!/bin/bash
# cbits/gpu/build.sh

set -e
NVCC=${NVCC:-nvcc}
ARCH=${ARCH:-sm_80}
OUTDIR="${1:-../../lib}"

mkdir -p "$OUTDIR"

$NVCC -shared -o "$OUTDIR/libeigenhhlo_gpu.so" \
    -Xcompiler -fPIC \
    -gencode "arch=compute_${ARCH#sm_},code=$ARCH" \
    eigenhhlo_cusolver.cu \
    -lcusolver -lcudart -O3
```

### 9.2 CPU Library Build

```bash
#!/bin/bash
# cbits/cpu/build.sh

set -e
CC=${CC:-gcc}
OUTDIR="${1:-../../lib}"

mkdir -p "$OUTDIR"

$CC -shared -o "$OUTDIR/libeigenhhlo_cpu.so" \
    -fPIC \
    eigenhhlo_lapack.c \
    -llapack -lblas -O3
```

### 9.3 Cabal Configuration

```cabal
library
  hs-source-dirs:    src
  exposed-modules:
      EigenHHLO.Core.Types
      EigenHHLO.Core.BackendConfig
      EigenHHLO.IR.SVD
      EigenHHLO.IR.QR
      EigenHHLO.IR.Eigenvalue
      EigenHHLO.IR.Cholesky
      EigenHHLO.IR.LU
      EigenHHLO.EDSL.Decomposition
      EigenHHLO.Runtime.Session
  build-depends:
      base       >= 4.18.2 && < 5
    , hhlo       >= 0.10.0.0
    , text       >= 2.0   && < 2.2
    , vector     >= 0.13  && < 0.14
  default-language:  GHC2021
  ghc-options:       -Wall

test-suite eigen-hhlo-test
  type:              exitcode-stdio-1.0
  main-is:           Main.hs
  build-depends:
      base, eigen-hhlo, hhlo
  default-language:  GHC2021
```

**Note:** Cabal does not compile `.cu` or `.c` files natively. The custom call libraries are built via the external shell scripts above. The user runs:

```bash
bash cbits/gpu/build.sh   # or cbits/cpu/build.sh
bash cbits/cpu/build.sh
cabal build
cabal test
```

---

## 10. Testing Strategy

### 10.1 Tier 1: Custom-Call Smoke Tests

For each decomposition, test that the custom call executes without crashing:

```haskell
testSvdSmoke :: IO ()
testSvdSmoke = withEigenGPU $ \esess -> do
    let a = hostFromList @'[4,3] @'F64 [1..12]
        modu = buildModule $ \inp -> do
            (u, s, vt) <- svd esess inp
            -- Reconstruct A = U · diag(S) · Vt using HHLO matmul
            recon <- matmul u =<< matmul (diag s) vt
            return recon
    compiled <- compile (eigenSession esess) modu
    result <- run (eigenSession esess) compiled a
    -- Assert shape and non-NaN
```

### 10.2 Tier 2: Numerical Correctness

Compare eigen-hhlo outputs against a reference implementation (e.g., NumPy or Octave) on identical random matrices:

| Property | Test |
|----------|------|
| SVD orthogonality | `||U^T·U - I||_F < 1e-10` |
| SVD reconstruction | `||A - U·diag(S)·Vt||_F / ||A||_F < 1e-10` |
| QR reconstruction | `||A - Q·R||_F / ||A||_F < 1e-10` |
| Eigenvalue residual | `||A·V - V·diag(Λ)||_F < 1e-10` |
| Cholesky SPD | `||A - L·L^T||_F / ||A||_F < 1e-10` |
| LU reconstruction | `||P·A - L·U||_F / ||A||_F < 1e-10` |

### 10.3 Tier 3: CPU/GPU Parity

Run the same random matrices through `withEigenCPU` and `withEigenGPU`. Assert that outputs match within floating-point tolerance.

### 10.4 Tier 4: Integration with HHLO Graphs

Verify that decomposition ops compose with standard HHLO ops in the same module:

```haskell
-- SVD → truncate → reconstruct → matmul with another tensor
model = do
    (u, s, vt) <- svd esess a
    sTrunc <- slice s ...           -- HHLO shape op
    b <- matmul u =<< matmul (diag sTrunc) vt
    c <- matmul b d                 -- another HHLO matmul
    return c
```

---

## 11. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| **CPU multi-result tuple layout undocumented** | Medium | High | Phase 0: verify `void**` cast for multi-result CPU custom calls with a trivial 2-output test. |
| **PJRT CPU plugin lacks custom call support** | Low | Critical | If unsupported, we evaluate using a CPU-side PJRT plugin that does support them, or we revisit the design. cpt-bp-hhlo docs indicate CPU custom calls work. |
| **LAPACK linkage varies by distro** | Medium | Medium | Build script auto-detects `liblapack.so` location. Document dependencies: `liblapack-dev`, `libblas-dev`. |
| **cuSOLVER workspace allocation overhead** | Medium | Medium | Profile first. If problematic, implement workspace cache in C++. |
| **Float32 vs Float64 precision** | Low | Medium | Provide `svdF32` and `svdF64` variants, or use type families. Default to F64 for decompositions. |
| **Symbol name collisions** | Low | High | Prefix all symbols with `eigenhhlo_`. No other library should use this prefix. |
| **No autograd for custom calls** | High | Medium | Document limitation. Custom calls are opaque to XLA; HHLO Autograd cannot differentiate through them. Users who need gradients must wrap decompositions in `gradModule` with manual VJP rules. |

---

## 12. Implementation Phases

### Phase 0: Infrastructure Verification (1 day)
- [ ] Compile and run HHLO's `CustomCallPlugin` example on both CPU and GPU.
- [ ] Write a trivial multi-result CPU custom call (`split2`) to verify tuple layout.
- [ ] Verify `registerGpuCustomCall` and `loadCustomCallLibrary` behave as documented.

### Phase 1: Cholesky MVP (1–2 days)
- [ ] Write `cbits/cpu/eigenhhlo_lapack.c` with `eigenhhlo_dpotrf` (simplest routine, no workspace).
- [ ] Write `cbits/gpu/eigenhhlo_cusolver.cu` with `eigenhhlo_dpotrf`.
- [ ] Build both `.so` libraries.
- [ ] Write `EigenHHLO.IR.Cholesky` and `EigenHHLO.EDSL.Decomposition.chol`.
- [ ] Write `EigenHHLO.Runtime.Session`.
- [ ] End-to-end smoke test on CPU and GPU.

### Phase 2: Core Decompositions (3–5 days)
- [ ] SVD (`dgesvd`): GPU + CPU, 3-output custom call.
- [ ] QR (`dgeqrf` + `dorgqr`): GPU + CPU.
- [ ] Symmetric eigenvalue (`dsyevd`): GPU + CPU.
- [ ] LU (`dgetrf`): GPU + CPU.
- [ ] Numerical parity tests against reference.

### Phase 3: Typed API & Polish (2–3 days)
- [ ] Type-safe EDSL wrappers with phantom shapes.
- [ ] `backend_config` JSON encoding/decoding.
- [ ] Error handling: propagate `info` from LAPACK/cuSOLVER to Haskell exceptions.
- [ ] Documentation and Haddock.

### Phase 4: Advanced Features (Future)
- [ ] Batched SVD (`gesvdjBatched` on GPU, loop on CPU).
- [ ] Thin SVD (`jobu='S'`) for rectangular matrices.
- [ ] Generalized eigenvalue (`dsygvd`).
- [ ] Single-precision (`S` prefix) variants.

---

## 13. Appendix A: Custom-Call ABI Quick Reference

### GPU (API version 3)

```cpp
void target(CUstream stream, void** buffers,
            const char* opaque, size_t opaque_len,
            XlaCustomCallStatus* status);
```

- `buffers[0 .. numOperands-1]` = input device pointers
- `buffers[numOperands .. numOperands+numResults-1]` = output device pointers
- Launch all CUDA work on `stream`.

### CPU (API version 2)

```cpp
void target(void* out, void** in,
            const char* opaque, size_t opaque_len,
            XlaCustomCallStatus* status);
```

- `in[0 .. numOperands-1]` = input host pointers
- For single result: `out` = output buffer pointer
- For multi-result (tuple): `out` = `void**` array of output buffer pointers

### backend_config Format

Simple key=value comma-separated string:

```
m=128,n=64,jobu=A,jobvt=A
```

Parsed by shared C helper functions in `cbits/common/backend_config_parser.c`.

---

## 14. Appendix B: Comparison with Prior Designs

| Aspect | tn-hhlo (001-design) | eigen-hhlo (this doc) |
|--------|----------------------|----------------------|
| Backend | HHLO + host hmatrix | **HHLO only** |
| CPU decompositions | Host LAPACK via hmatrix | **CPU custom calls via LAPACK** |
| GPU decompositions | Host LAPACK (transfer!) | **GPU custom calls via cuSOLVER** |
| Session model | `withCPU` + manual host SVD | `withEigenCPU` / `withEigenGPU` (unified) |
| IR representation | Host `IO` calls interleaved | Pure `Builder` monad, everything compiled |
| Custom calls | Not available | **First-class via HHLO v0.10.0.0** |
| Code modification | Requires HHLO changes | **Zero HHLO changes** |

---

## 15. Decision Required

Please confirm:

1. **Proceed with Phase 0 (verify CPU multi-result custom-call tuple layout)?**
2. **Should we start with Cholesky (simplest) or SVD (most important)?**
3. **Single precision (F32) support in Phase 1 or deferred to Phase 4?**
4. **Should the custom call libraries be built automatically by Cabal (via custom Setup.hs) or remain external shell scripts?**

Awaiting your decision.
