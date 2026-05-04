{-# LANGUAGE DataKinds #-}
{-# LANGUAGE OverloadedStrings #-}
{-# LANGUAGE ScopedTypeVariables #-}
{-# LANGUAGE TypeApplications #-}

-- | End-to-end GPU numerical tests for eigen-hhlo decompositions.
--
-- All sub-tests share a single GPU session (background thread) to avoid
-- CUDA OOM from repeated PJRT client initialisation.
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

import Control.Concurrent (MVar, forkIO, newEmptyMVar, putMVar, readMVar, threadDelay)
import Control.Monad (forM, forever)
import System.IO.Unsafe (unsafePerformIO)

import Test.Tasty
import Test.Tasty.HUnit

import EigenHHLO.Core.Types (EigenSession, eigenSession)
import EigenHHLO.EDSL.Decomposition (chol, eig, qr, q, svd, lu)
import EigenHHLO.Runtime.Session (withEigenGPU)

-- ---------------------------------------------------------------------------
-- Shared GPU session (background thread keeps PJRT client alive)
-- ---------------------------------------------------------------------------

{-# NOINLINE globalEigenGPU #-}
globalEigenGPU :: MVar EigenSession
globalEigenGPU = unsafePerformIO $ do
    mv <- newEmptyMVar
    _ <- forkIO $ withEigenGPU $ \esess -> do
        putMVar mv esess
        forever $ threadDelay 1000000000  -- block forever, keeping session alive
    return mv

withGlobalEigenGPU :: (EigenSession -> IO ()) -> IO ()
withGlobalEigenGPU action = readMVar globalEigenGPU >>= action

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
tests = testGroup "GPU numerical accuracy suite"
    [ -- =============================================================
      -- P0: Critical dimension / layout coverage
      -- =============================================================
      testCase "SVD tall 4x2 singular values" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[2] @'F64 "main"
                  [ FuncArg "a" (TensorType [4,2] F64) ]
                  $ do a <- arg @'[4,2] @'F64
                       (_u, s, _vt) <- svd @4 @2 @2 esess a
                       return s
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[4,2] @'F64 [3, 0, 0, 0, 0, 2, 0, 0]
          (result :: HostTensor '[2] 'F64) <- run (eigenSession esess) compiled input
          let vals = hostToList result
          assertBool ("SVD tall S=" ++ show vals)
                     (allClose 1e-4 vals [3.0, 2.0])

    , testCase "SVD wide 2x4 singular values" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[2] @'F64 "main"
                  [ FuncArg "a" (TensorType [2,4] F64) ]
                  $ do a <- arg @'[2,4] @'F64
                       (_u, s, _vt) <- svd @2 @4 @2 esess a
                       return s
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[2,4] @'F64 [3, 0, 0, 0, 0, 2, 0, 0]
          (result :: HostTensor '[2] 'F64) <- run (eigenSession esess) compiled input
          let vals = hostToList result
          assertBool ("SVD wide S=" ++ show vals)
                     (allClose 1e-4 vals [3.0, 2.0])

    , testCase "SVD square 2x2 round-trip" $ withGlobalEigenGPU $ \esess -> do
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
          assertBool ("SVD round-trip input=" ++ show inpVals ++ " result=" ++ show resVals)
                     (allClose 1e-4 inpVals resVals)

      -- =============================================================
      -- P1: Coverage for other routines & non-square shapes
      -- =============================================================
    , testCase "Eigenvalue 3x3 round-trip" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                  [ FuncArg "a" (TensorType [3,3] F64) ]
                  $ do a <- arg @'[3,3] @'F64
                       (w, v) <- eig esess a
                       vt <- Ops.transpose (Ops.v2 1 0) v :: Builder (Tensor '[3,3] 'F64)
                       vScaled <- Ops.multiply vt =<< Ops.broadcastWithDims [1] w
                       Ops.matmul vScaled v
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[3,3] @'F64 [4, 2, 1, 2, 5, 3, 1, 3, 6]
          (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("Eigenvalue round-trip result=" ++ show (hostToList result))
                     (allClose 1e-4 (hostToList result) (hostToList input))

    , testCase "Eigenvalue 3x3 orthonormality" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                  [ FuncArg "a" (TensorType [3,3] F64) ]
                  $ do a <- arg @'[3,3] @'F64
                       (_w, v) <- eig esess a
                       vt <- Ops.transpose (Ops.v2 1 0) v :: Builder (Tensor '[3,3] 'F64)
                       Ops.matmul vt v
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[3,3] @'F64 [4, 2, 1, 2, 5, 3, 1, 3, 6]
          (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("Eigenvalue orthonormality result=" ++ show (hostToList result))
                     (isIdentityLike 3 1e-4 (hostToList result))

    , testCase "QR tall 4x3 orthogonality" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[4,4] @'F64 "main"
                  [ FuncArg "a" (TensorType [4,3] F64) ]
                  $ do a <- arg @'[4,3] @'F64
                       (r, tau) <- qr @4 @3 @3 esess a
                       qMat <- q @4 @3 @3 esess r tau
                       qt <- Ops.transpose (Ops.v2 1 0) qMat :: Builder (Tensor '[4,4] 'F64)
                       Ops.matmul qt qMat
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[4,3] @'F64 [1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1]
          (result :: HostTensor '[4,4] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("QR tall ortho result=" ++ show (hostToList result))
                     (isIdentityLike 4 1e-4 (hostToList result))

    , testCase "QR wide 3x4 orthogonality" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                  [ FuncArg "a" (TensorType [3,4] F64) ]
                  $ do a <- arg @'[3,4] @'F64
                       (r, tau) <- qr @3 @4 @3 esess a
                       qMat <- q @3 @4 @3 esess r tau
                       qt <- Ops.transpose (Ops.v2 1 0) qMat :: Builder (Tensor '[3,3] 'F64)
                       Ops.matmul qt qMat
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[3,4] @'F64 [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]
          (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("QR wide ortho result=" ++ show (hostToList result))
                     (isIdentityLike 3 1e-4 (hostToList result))

    , testCase "QR square 3x3 round-trip" $ withGlobalEigenGPU $ \esess -> do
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
          let input = hostFromList @'[3,3] @'F64 [1, 1, 1, 1, 2, 3, 1, 3, 6]
          (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("QR round-trip result=" ++ show (hostToList result))
                     (allClose 1e-4 (hostToList result) (hostToList input))

    , testCase "LU identity 2x2" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[2,2] @'F64 "main"
                  [ FuncArg "a" (TensorType [2,2] F64) ]
                  $ do a <- arg @'[2,2] @'F64
                       (luMat, _pivots) <- lu @2 @2 @2 esess a
                       return luMat
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[2,2] @'F64 [1, 0, 0, 1]
          (result :: HostTensor '[2,2] 'F64) <- run (eigenSession esess) compiled input
          let vals = hostToList result
          assertBool ("LU identity result=" ++ show vals)
                     (approx 1e-4 (vals !! 0) 1.0 && approx 1e-4 (vals !! 3) 1.0)

    , testCase "LU general 3x3" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                  [ FuncArg "a" (TensorType [3,3] F64) ]
                  $ do a <- arg @'[3,3] @'F64
                       (luMat, _pivots) <- lu @3 @3 @3 esess a
                       return luMat
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[3,3] @'F64 [2, 1, 1, 4, 3, 3, 8, 7, 9]
          (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
          let vals = hostToList result
          assertBool ("LU general result=" ++ show vals)
                     (all (\v -> abs v > 1e-6) [vals !! 0, vals !! 4, vals !! 8])

    , testCase "Cholesky identity 2x2" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[2,2] @'F64 "main"
                  [ FuncArg "a" (TensorType [2,2] F64) ]
                  $ do a <- arg @'[2,2] @'F64
                       chol esess a
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[2,2] @'F64 [1, 0, 0, 1]
          (result :: HostTensor '[2,2] 'F64) <- run (eigenSession esess) compiled input
          let vals = hostToList result
          assertBool ("Cholesky identity result=" ++ show vals)
                     (approx 1e-4 (vals !! 0) 1.0 &&
                      approx 1e-4 (vals !! 1) 0.0 &&
                      approx 1e-4 (vals !! 2) 0.0 &&
                      approx 1e-4 (vals !! 3) 1.0)

    , testCase "Cholesky accuracy 3x3" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[3,3] @'F64 "main"
                  [ FuncArg "a" (TensorType [3,3] F64) ]
                  $ do a <- arg @'[3,3] @'F64
                       chol esess a
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[3,3] @'F64 [4, 2, 1, 2, 5, 3, 1, 3, 6]
          (result :: HostTensor '[3,3] 'F64) <- run (eigenSession esess) compiled input
          let vals = hostToList result
          assertBool ("Cholesky accuracy result=" ++ show vals)
                     (approx 1e-4 (vals !! 0) 2.0 &&
                      approx 1e-4 (vals !! 1) 1.0 &&
                      approx 1e-4 (vals !! 2) 0.5 &&
                      approx 1e-4 (vals !! 4) 2.0 &&
                      approx 1e-4 (vals !! 5) 1.25 &&
                      approx 1e-4 (vals !! 8) 2.046337)

      -- =============================================================
      -- P2: Edge cases
      -- =============================================================
    , testCase "Cholesky 1x1" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[1,1] @'F64 "main"
                  [ FuncArg "a" (TensorType [1,1] F64) ]
                  $ do a <- arg @'[1,1] @'F64
                       chol esess a
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[1,1] @'F64 [4]
          (result :: HostTensor '[1,1] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("Cholesky 1x1 result=" ++ show (hostToList result))
                     (approx 1e-4 (head (hostToList result)) 2.0)

    , testCase "SVD 1x1" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[1] @'F64 "main"
                  [ FuncArg "a" (TensorType [1,1] F64) ]
                  $ do a <- arg @'[1,1] @'F64
                       (_u, s, _vt) <- svd @1 @1 @1 esess a
                       return s
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[1,1] @'F64 [3]
          (result :: HostTensor '[1] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("SVD 1x1 S=" ++ show (hostToList result))
                     (approx 1e-4 (head (hostToList result)) 3.0)

    , testCase "Eigenvalue 1x1" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[1] @'F64 "main"
                  [ FuncArg "a" (TensorType [1,1] F64) ]
                  $ do a <- arg @'[1,1] @'F64
                       (w, _v) <- eig esess a
                       return w
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[1,1] @'F64 [5]
          (result :: HostTensor '[1] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("Eigenvalue 1x1 lambda=" ++ show (hostToList result))
                     (approx 1e-4 (head (hostToList result)) 5.0)

    , testCase "QR 1x1" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[1,1] @'F64 "main"
                  [ FuncArg "a" (TensorType [1,1] F64) ]
                  $ do a <- arg @'[1,1] @'F64
                       (r, _tau) <- qr @1 @1 @1 esess a
                       return r
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[1,1] @'F64 [2]
          (result :: HostTensor '[1,1] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("QR 1x1 result=" ++ show (hostToList result))
                     (approx 1e-4 (head (hostToList result)) 2.0)

    , testCase "LU 1x1" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[1,1] @'F64 "main"
                  [ FuncArg "a" (TensorType [1,1] F64) ]
                  $ do a <- arg @'[1,1] @'F64
                       (luMat, _pivots) <- lu @1 @1 @1 esess a
                       return luMat
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[1,1] @'F64 [2]
          (result :: HostTensor '[1,1] 'F64) <- run (eigenSession esess) compiled input
          assertBool ("LU 1x1 result=" ++ show (hostToList result))
                     (approx 1e-4 (head (hostToList result)) 2.0)

    , testCase "SVD near-singular 2x2" $ withGlobalEigenGPU $ \esess -> do
          let modu = moduleFromBuilder @'[2] @'F64 "main"
                  [ FuncArg "a" (TensorType [2,2] F64) ]
                  $ do a <- arg @'[2,2] @'F64
                       (_u, s, _vt) <- svd @2 @2 @2 esess a
                       return s
          compiled <- compile (eigenSession esess) modu
          let input = hostFromList @'[2,2] @'F64 [1, 1, 1, 1 + 1e-12]
          (result :: HostTensor '[2] 'F64) <- run (eigenSession esess) compiled input
          let vals = hostToList result
          assertBool ("SVD near-singular S=" ++ show vals)
                     (approx 1e-4 (vals !! 0) 2.0 &&
                      vals !! 1 < 1e-10)
    ]
