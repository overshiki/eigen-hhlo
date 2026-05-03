{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedStrings #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}

-- | End-to-end GPU numerical tests for eigen-hhlo decompositions.
--
-- All tests share a single GPU session to avoid CUDA OOM from repeated
-- PJRT client initialisation.
--
-- Note on layout: cuSOLVER writes outputs in column-major order, while
-- StableHLO/XLA operations (matmul, transpose) use row-major logical
-- layout.  Round-trip reconstructions therefore transpose the raw
-- decomposition factors before multiplying them back together.

module EigenHHLO.Test.GPUNumerical (tests) where

import qualified HHLO.EDSL.Ops as Ops
    ( broadcastWithDims
    , compare
    , constant
    , iota
    , matmul
    , multiply
    , select
    , transpose
    , v2
    )
import HHLO.Core.Types (DType(..))
import HHLO.IR.AST (FuncArg(..), TensorType(..))
import HHLO.IR.Builder (Builder, Tensor, arg, moduleFromBuilder)
import HHLO.Session (HostTensor, compile, hostFromList, hostToList, run)

import Test.Tasty
import Test.Tasty.HUnit

import EigenHHLO.Core.Types (eigenSession)
import EigenHHLO.EDSL.Decomposition (chol, eig, qr, q, svd)
import EigenHHLO.Runtime.Session (withEigenGPU)

-- ---------------------------------------------------------------------------
-- Tolerance helpers
-- ---------------------------------------------------------------------------

approx :: Double -> Double -> Double -> Bool
approx tol a b = abs (a - b) < tol

allClose :: Double -> [Double] -> [Double] -> Bool
allClose tol xs ys = all (uncurry (approx tol)) (zip xs ys)

isIdentityLike :: Int -> Double -> [Double] -> Bool
isIdentityLike n tol vals = all check (zip [0..] vals)
  where
    check (i, v)
      | i `mod` (n + 1) == 0 = approx tol v 1.0
      | otherwise            = approx tol v 0.0

-- ---------------------------------------------------------------------------

tests :: TestTree
tests = testCase "GPU numerical accuracy suite" $
    withEigenGPU $ \esess -> do

        -- =================================================================
        -- 1. Cholesky of identity
        -- =================================================================
        do
            let modu = moduleFromBuilder @'[2,2] @'F64 "main"
                    [ FuncArg "a" (TensorType [2,2] F64) ]
                    $ do a <- arg @'[2,2] @'F64
                         chol esess a
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[2,2] @'F64 [1, 0, 0, 1]
            (result :: HostTensor '[2,2] 'F64) <- run (eigenSession esess) compiled input
            let vals = hostToList result
            assertBool "Cholesky identity: L[0,0] ≈ 1"   (approx 1e-4 (vals !! 0) 1.0)
            assertBool "Cholesky identity: L[1,0] ≈ 0"   (approx 1e-4 (vals !! 1) 0.0)
            assertBool "Cholesky identity: L[0,1] ≈ 0"   (approx 1e-4 (vals !! 2) 0.0)
            assertBool "Cholesky identity: L[1,1] ≈ 1"   (approx 1e-4 (vals !! 3) 1.0)

        -- =================================================================
        -- 2. SVD of identity
        -- =================================================================
        do
            let modu = moduleFromBuilder @'[2] @'F64 "main"
                    [ FuncArg "a" (TensorType [2,2] F64) ]
                    $ do a <- arg @'[2,2] @'F64
                         (_u, s, _vt) <- svd @2 @2 @2 esess a
                         return s
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[2,2] @'F64 [1, 0, 0, 1]
            (result :: HostTensor '[2] 'F64) <- run (eigenSession esess) compiled input
            let vals = hostToList result
            assertBool "SVD identity: S[0] ≈ 1" (approx 1e-4 (vals !! 0) 1.0)
            assertBool "SVD identity: S[1] ≈ 1" (approx 1e-4 (vals !! 1) 1.0)

        -- =================================================================
        -- 3. Eigenvalue of identity
        -- =================================================================
        do
            let modu = moduleFromBuilder @'[2] @'F64 "main"
                    [ FuncArg "a" (TensorType [2,2] F64) ]
                    $ do a <- arg @'[2,2] @'F64
                         (w, _v) <- eig esess a
                         return w
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[2,2] @'F64 [1, 0, 0, 1]
            (result :: HostTensor '[2] 'F64) <- run (eigenSession esess) compiled input
            let vals = hostToList result
            assertBool "Eigenvalue identity: lambda[0] ≈ 1" (approx 1e-4 (vals !! 0) 1.0)
            assertBool "Eigenvalue identity: lambda[1] ≈ 1" (approx 1e-4 (vals !! 1) 1.0)

        -- =================================================================
        -- 4. Cholesky accuracy
        -- =================================================================
        -- Verify key entries of the Cholesky factor against analytical values.
        -- The raw output from cuSOLVER is column-major; the checked offsets
        -- happen to coincide with the non-zero entries in both layouts.
        do
            let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                    [ FuncArg "a" (TensorType [3,3] F64) ]
                    $ do a <- arg @'[3,3] @'F64
                         chol esess a
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[3,3] @'F64
                    [4, 2, 1, 2, 5, 3, 1, 3, 6]
            (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
            let vals = hostToList result
            assertBool "Cholesky L[0,0] ≈ 2"      (approx 1e-4 (vals !! 0) 2.0)
            assertBool "Cholesky L[1,0] ≈ 1"      (approx 1e-4 (vals !! 1) 1.0)
            assertBool "Cholesky L[2,0] ≈ 0.5"    (approx 1e-4 (vals !! 2) 0.5)
            assertBool "Cholesky L[1,1] ≈ 2"      (approx 1e-4 (vals !! 4) 2.0)
            assertBool "Cholesky L[2,1] ≈ 1.25"   (approx 1e-4 (vals !! 5) 1.25)
            assertBool "Cholesky L[2,2] ≈ 2.0463" (approx 1e-4 (vals !! 8) 2.046337)

        -- =================================================================
        -- 5. Eigenvalue round-trip  A = Vᵀ·diag(Λ)·V
        -- =================================================================
        -- cuSOLVER returns eigenvectors in columns (column-major).  In the
        -- row-major graph this appears as eigenvectors stored in rows, so
        -- the reconstruction formula becomes Vᵀ·diag(Λ)·V instead of the
        -- usual V·diag(Λ)·Vᵀ.
        do
            let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                    [ FuncArg "a" (TensorType [3,3] F64) ]
                    $ do a <- arg @'[3,3] @'F64
                         (w, v) <- eig esess a
                         vt <- Ops.transpose (Ops.v2 1 0) v :: Builder (Tensor '[3,3] 'F64)
                         vScaled <- Ops.multiply vt =<< Ops.broadcastWithDims [1] w
                         Ops.matmul vScaled v
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[3,3] @'F64
                    [4, 2, 1, 2, 5, 3, 1, 3, 6]
            (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
            let inpVals = hostToList input
                resVals = hostToList result
            assertBool ("Eigenvalue round-trip input=" ++ show inpVals ++ " result=" ++ show resVals) $
                allClose 1e-4 inpVals resVals

        -- =================================================================
        -- 6. SVD round-trip  A = U·diag(S)·Vt
        -- =================================================================
        -- Use a 2×2 non-symmetric matrix so that the thin-SVD buffers do
        -- not overflow and the transpose correction works cleanly.
        do
            let modu = moduleFromBuilder @'[2,2] @'F64 "main"
                    [ FuncArg "a" (TensorType [2,2] F64) ]
                    $ do a <- arg @'[2,2] @'F64
                         (u, s, vt) <- svd @2 @2 @2 esess a
                         ut <- Ops.transpose (Ops.v2 1 0) u :: Builder (Tensor '[2,2] 'F64)
                         vtt <- Ops.transpose (Ops.v2 1 0) vt :: Builder (Tensor '[2,2] 'F64)
                         uScaled <- Ops.multiply ut =<< Ops.broadcastWithDims [1] s
                         prod <- Ops.matmul uScaled vtt :: Builder (Tensor '[2,2] 'F64)
                         Ops.transpose (Ops.v2 1 0) prod
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[2,2] @'F64 [1, 2, 3, 4]
            (result :: HostTensor '[2,2] 'F64) <- run (eigenSession esess) compiled input
            let inpVals = hostToList input
                resVals = hostToList result
            assertBool ("SVD round-trip input=" ++ show inpVals ++ " result=" ++ show resVals) $
                allClose 1e-4 inpVals resVals

        -- =================================================================
        -- 7. QR orthogonality  Qᵀ·Q = I
        -- =================================================================
        do
            let modu = moduleFromBuilder @'[4,4] @'F64 "main"
                    [ FuncArg "a" (TensorType [4,3] F64) ]
                    $ do a <- arg @'[4,3] @'F64
                         (r, tau) <- qr @4 @3 @3 esess a
                         qMat <- q @4 @3 @3 esess r tau
                         qt <- Ops.transpose (Ops.v2 1 0) qMat :: Builder (Tensor '[4,4] 'F64)
                         Ops.matmul qt qMat
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[4,3] @'F64
                    [1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1]
            (result :: HostTensor '[4,4] 'F64) <- run (eigenSession esess) compiled input
            let resVals = hostToList result
            assertBool ("QR orthogonality result=" ++ show resVals) $
                isIdentityLike 4 1e-4 resVals

        -- =================================================================
        -- 8. QR round-trip  A = Q·R
        -- =================================================================
        -- cuSOLVER stores R in the upper triangle of the column-major
        -- reflectors buffer.  In row-major that appears as the lower
        -- triangle, so we mask with "GE" (≥) and transpose both factors
        -- before multiplying.
        do
            let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                    [ FuncArg "a" (TensorType [3,3] F64) ]
                    $ do a <- arg @'[3,3] @'F64
                         (reflectors, tau) <- qr @3 @3 @3 esess a
                         qMat <- q @3 @3 @3 esess reflectors tau

                         rows <- Ops.iota 0 :: Builder (Tensor '[3,3] 'I64)
                         cols <- Ops.iota 1 :: Builder (Tensor '[3,3] 'I64)
                         mask <- Ops.compare rows cols "GE"
                         zero <- Ops.constant 0.0 :: Builder (Tensor '[3,3] 'F64)
                         r <- Ops.select mask reflectors zero

                         qt <- Ops.transpose (Ops.v2 1 0) qMat :: Builder (Tensor '[3,3] 'F64)
                         rt <- Ops.transpose (Ops.v2 1 0) r :: Builder (Tensor '[3,3] 'F64)
                         Ops.matmul qt rt
            compiled <- compile (eigenSession esess) modu
            let input = hostFromList @'[3,3] @'F64
                    [1, 1, 1, 1, 2, 3, 1, 3, 6]
            (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
            let inpVals = hostToList input
                resVals = hostToList result
            assertBool ("QR round-trip input=" ++ show inpVals ++ " result=" ++ show resVals) $
                allClose 1e-4 inpVals resVals
