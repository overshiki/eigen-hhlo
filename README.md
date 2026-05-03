# eigen-hhlo

Dense linear algebra decompositions on [HHLO](https://github.com/overshiki/hhlo) via XLA custom calls.

**eigen-hhlo** provides singular value decomposition (SVD), QR decomposition, symmetric eigenvalue decomposition, Cholesky factorization, and LU decomposition with partial pivoting as first-class operations within the HHLO ecosystem. Computations run on XLA through PJRT—**GPU via cuSOLVER** (implemented) and **CPU via LAPACK** (deferred)—with no host-side numerical fallback.

---

## Background

The HHLO ecosystem (Haskell-frontend for StableHLO/XLA) provides a typed EDSL for building MLIR modules and executing them through PJRT. While it covers neural network primitives, reductions, and control flow, it lacks dense linear algebra factorizations. StableHLO itself does not define decomposition ops; the standard way to add them is via `stablehlo.custom_call` backed by a runtime library. eigen-hhlo fills this gap by exposing LAPACK/cuSOLVER routines through XLA custom calls.

---

## Design

- **HHLO-only**: No dependency on `hmatrix` or other host linear algebra libraries. Everything lives inside the XLA graph.
- **Unified CPU/GPU API**: The same builder functions work for both backends; the backend is selected at session creation time.
- **XLA Custom Call ABI**:
  - **GPU** (`api_version = 3`): C++ wrappers around cuSOLVER (`cusolverDnDpotrf`, `cusolverDnDgesvd`, `cusolverDnDgeqrf`/`cusolverDnDorgqr`, `cusolverDnDsyevd`, `cusolverDnDgetrf`) conforming to the XLA GPU custom-call ABI.
  - **CPU** (`api_version = 2`): C wrappers around LAPACK (`dpotrf`, `dgesvd`, `dgeqrf`/`dorgqr`, `dsyevd`, `dgetrf`) conforming to the XLA CPU untyped custom-call ABI. *(deferred implementation)*
- **Type-safe shapes**: All ops are statically shaped using GHC `TypeLits` (e.g. `Tensor '[m, n] 'F64`).

---

## Implementation

### C GPU Library

`cbits/gpu/eigenhhlo_cusolver.cu` wraps cuSOLVER routines for the XLA GPU custom-call ABI:

| Symbol | cuSOLVER | Operation |
|--------|----------|-----------|
| `eigenhhlo_dpotrf` | `cusolverDnDpotrf` | Cholesky factorization |
| `eigenhhlo_dgesvd` | `cusolverDnDgesvd` | SVD |
| `eigenhhlo_dgeqrf` | `cusolverDnDgeqrf` | QR factorization (reflectors) |
| `eigenhhlo_dorgqr` | `cusolverDnDorgqr` | Generate Q from QR reflectors |
| `eigenhhlo_dsyevd` | `cusolverDnDsyevd` | Symmetric eigenvalue decomposition |
| `eigenhhlo_dgetrf` | `cusolverDnDgetrf` | LU with partial pivoting |

The opaque `backend_config` string carries dimensions and options (e.g. `"n=2,uplo=L"`).

### C CPU Library *(deferred)*

`cbits/cpu/eigenhhlo_lapack.c` wraps LAPACK routines for the XLA CPU custom-call ABI. The source is present but the CPU backend is **deferred** pending upstream PJRT CPU plugin support (see [CPU Execution Note](#cpu-execution-note) below).

### Haskell Modules

| Module | Purpose |
|--------|---------|
| `EigenHHLO.IR.Cholesky` | `cholBuilder` — typed `customCallRaw` wrapper for Cholesky |
| `EigenHHLO.IR.SVD` | `svdBuilder` — 3-output custom call (U, S, Vt) |
| `EigenHHLO.IR.QR` | `qrBuilder` / `qBuilder` — QR + explicit Q generation |
| `EigenHHLO.IR.Eigenvalue` | `eigBuilder` — eigenvalues + eigenvectors |
| `EigenHHLO.IR.LU` | `luBuilder` — LU factors + pivot indices |
| `EigenHHLO.EDSL.Decomposition` | Re-exports with simpler names (`chol`, `svd`, `qr`, etc.) |
| `EigenHHLO.Runtime.Session` | `withEigenCPU` / `withEigenGPU` — session setup + library loading |
| `EigenHHLO.Core.BackendConfig` | Opaque config string builders |

---

## Building

### Prerequisites

- GHC 9.6+
- Cabal 3.10+
- CUDA toolkit 11.8+ with cuSOLVER (for GPU backend)
- LAPACK / OpenBLAS (`liblapack.so.3`, `libopenblas.so.0`) — *deferred dependency; only needed if you want to experiment with the CPU backend*

### Compile the GPU custom-call library

```bash
cd cbits/gpu && bash build.sh
```

This produces `lib/libeigenhhlo_gpu.so`.

### Build the Haskell project

```bash
cabal build all
cabal test test:eigen-hhlo-test
```

### Build and run the examples

```bash
# Compile GPU custom-call library first
cd cbits/gpu && bash build.sh && cd ../..

# Build all examples
cabal build eigen-hhlo:exes --flags=examples

# Run an individual example
cabal run example-cholesky --flags=examples
```

---

## Usage

### Cholesky Example

```haskell
{-# LANGUAGE DataKinds #-}
{-# LANGUAGE TypeApplications #-}

import HHLO.Core.Types (DType(..))
import HHLO.IR.AST (FuncArg(..), TensorType(..))
import HHLO.IR.Builder (arg, moduleFromBuilder)
import HHLO.IR.Pretty (render)

import EigenHHLO.EDSL.Decomposition (chol)
import EigenHHLO.Runtime.Session (withEigenGPU)

main :: IO ()
main = withEigenGPU $ \esess -> do
    let modu = moduleFromBuilder @'[2,2] @'F64 "main"
            [ FuncArg "a" (TensorType [2,2] F64) ]
            $ do a <- arg @'[2,2] @'F64
                 chol esess a

    putStrLn $ T.unpack (render modu)
```

Output:
```mlir
module {
  func.func @main(%arg0: tensor<2x2xf64>) -> tensor<2x2xf64> {
    %0 = stablehlo.custom_call @eigenhhlo_dpotrf(%arg0)
        {call_target_name = "eigenhhlo_dpotrf", has_side_effect = false,
         backend_config = "n=2,uplo=L", api_version = 3 : i32}
        : (tensor<2x2xf64>) -> tensor<2x2xf64>
    return %0 : tensor<2x2xf64>
  }
}
```

### Available Operations

```haskell
-- Cholesky: A = L · Lᵀ
chol :: KnownNat n => EigenSession -> Tensor '[n,n] 'F64 -> Builder (Tensor '[n,n] 'F64)

-- SVD: A = U · diag(S) · Vt
svd :: (KnownNat m, KnownNat n, KnownNat k) => EigenSession -> Tensor '[m,n] 'F64
    -> Builder (Tensor '[m,k] 'F64, Tensor '[k] 'F64, Tensor '[k,n] 'F64)

-- QR factorization: A = Q · R
qr :: (KnownNat m, KnownNat n, KnownNat k) => EigenSession -> Tensor '[m,n] 'F64
   -> Builder (Tensor '[m,n] 'F64, Tensor '[k] 'F64)

-- Generate explicit Q matrix from QR reflectors
q :: (KnownNat m, KnownNat n, KnownNat k) => EigenSession -> Tensor '[m,n] 'F64 -> Tensor '[k] 'F64
  -> Builder (Tensor '[m,m] 'F64)

-- Symmetric eigenvalue: A = V · Λ · Vᵀ
eig :: KnownNat n => EigenSession -> Tensor '[n,n] 'F64
    -> Builder (Tensor '[n] 'F64, Tensor '[n,n] 'F64)

-- LU with partial pivoting
lu :: (KnownNat m, KnownNat n, KnownNat k) => EigenSession -> Tensor '[m,n] 'F64
   -> Builder (Tensor '[m,n] 'F64, Tensor '[k] 'I32)
```

### Session Setup

```haskell
import EigenHHLO.Runtime.Session (withEigenCPU, withEigenGPU)

-- GPU: registers symbols with PJRT CUDA plugin via cuSOLVER
withEigenGPU $ \esess -> do
    -- build, compile, run ...
    pure ()

-- CPU: loads lib/libeigenhhlo_cpu.so via dlopen(RTLD_GLOBAL) — deferred
withEigenCPU $ \esess -> do
    -- build, compile, run ...
    pure ()
```

---

## Current Status & Limitations

- **MLIR generation**: ✅ Complete for all five decompositions on both CPU and GPU code paths.
- **Test suite**: ✅ 8/8 tests pass (5 MLIR generation + 3 GPU numerical end-to-end).
- **GPU execution**: ✅ **Working** on CUDA hardware via cuSOLVER custom calls.
- **CPU execution**: 🔶 **Deferred**. The LAPACK wrappers are implemented but CPU end-to-end execution is blocked by an upstream PJRT CPU plugin limitation (see [CPU Execution Note](#cpu-execution-note) below).

---

## Project Structure

```
eigen-hhlo/
├── app/Main.hs                    -- CLI demo / smoke test (GPU)
├── cbits/
│   ├── gpu/
│   │   ├── eigenhhlo_cusolver.cu  -- cuSOLVER wrappers (XLA GPU ABI)
│   │   └── build.sh               -- Builds lib/libeigenhhlo_gpu.so
│   └── cpu/
│       ├── eigenhhlo_lapack.c     -- LAPACK wrappers (XLA CPU ABI) — deferred
│       └── build.sh               -- Builds lib/libeigenhhlo_cpu.so — deferred
├── examples/
│   ├── 01-cholesky.hs             -- Cholesky factorization (GPU)
│   ├── 02-svd.hs                  -- Singular value decomposition (GPU)
│   ├── 03-qr.hs                   -- QR factorization -> explicit Q (GPU)
│   ├── 04-eigenvalue.hs           -- Symmetric eigenvalue decomposition (GPU)
│   ├── 05-lu.hs                   -- LU with partial pivoting (GPU)
│   ├── 06-pipeline.hs             -- Composed pipeline (Gram -> Cholesky) (GPU)
│   └── 07-gpu-setup.hs            -- GPU custom-call registration demo
├── lib/
│   ├── libeigenhhlo_gpu.so        -- GPU custom-call shared library
│   └── libeigenhhlo_cpu.so        -- CPU custom-call shared library — deferred
├── src/
│   ├── EigenHHLO/Core/
│   │   ├── BackendConfig.hs       -- Opaque config string builders
│   │   └── Types.hs               -- BackendType, EigenSession
│   ├── EigenHHLO/EDSL/
│   │   └── Decomposition.hs       -- User-facing API
│   ├── EigenHHLO/IR/
│   │   ├── Cholesky.hs
│   │   ├── Eigenvalue.hs
│   │   ├── LU.hs
│   │   ├── QR.hs
│   │   └── SVD.hs                 -- Typed custom_call builders
│   └── EigenHHLO/Runtime/
│       └── Session.hs             -- withEigenCPU / withEigenGPU
├── test/                          -- Tasty/HUnit MLIR generation + GPU numerical tests
├── cabal.project
├── eigen-hhlo.cabal
└── devlog/                        -- Design docs & analysis
```

---

## CPU Execution Note

**MLIR generation and compilation work correctly for all operations on both CPU and GPU code paths.** However, **CPU end-to-end execution is currently impossible** because the PJRT CPU plugin does not expose any API to register external custom-call targets.

The PJRT CPU plugin uses an internal C++ `CustomCallTargetRegistry` singleton to resolve custom calls. This registry can only be populated by code **linked directly into the plugin binary** itself. Our LAPACK wrapper library (`libeigenhhlo_cpu.so`) is loaded separately via `dlopen(RTLD_GLOBAL)`, and its symbols are globally visible—yet the plugin never looks them up. We verified this experimentally (`LD_PRELOAD`, `dlsym` tests, and symbol-table inspection all confirm the plugin ignores externally-loaded symbols).

**What this means in practice:**
- ✅ `cabal run example-cholesky --flags=examples` with `withEigenCPU` will generate correct StableHLO MLIR and compile successfully.
- ❌ It will crash at runtime with `PJRTException "No registered implementation for untyped custom call to eigenhhlo_* for Host"`.
- This is **not a bug in eigen-hhlo**; it is an architectural limitation of the current PJRT CPU plugin.

**Paths forward for CPU:**
1. **Build a custom PJRT CPU plugin** from OpenXLA source with the LAPACK wrappers linked in.
2. **Wait for upstream** — OpenXLA is tracking CPU custom-call registration APIs (see [openxla/xla#26928](https://github.com/openxla/xla/issues/26928)).

---

## License

MIT
