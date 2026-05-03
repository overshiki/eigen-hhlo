{-# LANGUAGE DerivingStrategies #-}
{-# LANGUAGE GeneralizedNewtypeDeriving #-}

module EigenHHLO.Core.Types
    ( BackendType(..)
    , EigenSession(..)
    ) where

import HHLO.Session (Session)

-- | Which PJRT backend is in use.
data BackendType = CPU | GPU
    deriving stock (Eq, Show)

-- | A session extended with backend metadata.
--
-- Use 'withEigenCPU' or 'withEigenGPU' (future) from
-- 'EigenHHLO.Runtime.Session' to construct.
data EigenSession = EigenSession
    { eigenSession :: !Session
    , eigenBackend :: !BackendType
    }
