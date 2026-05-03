{-# LANGUAGE OverloadedStrings #-}

module EigenHHLO.Runtime.Session
    ( withEigenCPU
    , withEigenGPU
    ) where

import HHLO.Runtime.CustomCall (loadCustomCallLibrary, registerGpuCustomCall)
import HHLO.Session (Session(..), withCPU, withGPU)

import EigenHHLO.Core.Types (BackendType(..), EigenSession(..))

-- | Create an eigen-hhlo session on the CPU backend.
-- Loads the CPU custom-call library via RTLD_GLOBAL.
withEigenCPU :: (EigenSession -> IO a) -> IO a
withEigenCPU action = withCPU $ \sess -> do
    loadCustomCallLibrary "lib/libeigenhhlo_cpu.so"
    action (EigenSession sess CPU)

-- | Create an eigen-hhlo session on the GPU backend.
-- Registers all decomposition symbols with the PJRT CUDA plugin.
--
-- /Note:/ GPU backend is not yet fully implemented (no cuSOLVER wrappers).
-- This function sets up the registration infrastructure for future use.
withEigenGPU :: (EigenSession -> IO a) -> IO a
withEigenGPU action = withGPU $ \sess -> do
    let libPath = "lib/libeigenhhlo_gpu.so"
    -- Register all symbols with the PJRT GPU plugin
    registerGpuCustomCall (sessionApi sess) libPath "eigenhhlo_dgesvd"
    registerGpuCustomCall (sessionApi sess) libPath "eigenhhlo_dgeqrf"
    registerGpuCustomCall (sessionApi sess) libPath "eigenhhlo_dorgqr"
    registerGpuCustomCall (sessionApi sess) libPath "eigenhhlo_dsyevd"
    registerGpuCustomCall (sessionApi sess) libPath "eigenhhlo_dpotrf"
    registerGpuCustomCall (sessionApi sess) libPath "eigenhhlo_dgetrf"
    action (EigenSession sess GPU)
