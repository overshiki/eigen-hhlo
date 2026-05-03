{-# LANGUAGE OverloadedStrings #-}

module Main (main) where

import Test.Tasty

import qualified EigenHHLO.Test.Cholesky
import qualified EigenHHLO.Test.Eigenvalue
import qualified EigenHHLO.Test.GPUNumerical
import qualified EigenHHLO.Test.LU
import qualified EigenHHLO.Test.QR
import qualified EigenHHLO.Test.SVD

main :: IO ()
main = defaultMain $ testGroup "eigen-hhlo"
    [ EigenHHLO.Test.Cholesky.tests
    , EigenHHLO.Test.Eigenvalue.tests
    , EigenHHLO.Test.GPUNumerical.tests
    , EigenHHLO.Test.LU.tests
    , EigenHHLO.Test.QR.tests
    , EigenHHLO.Test.SVD.tests
    ]
