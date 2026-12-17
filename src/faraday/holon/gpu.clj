(ns faraday.holon.gpu
  "GPU path for the distillation pipeline via jolt-rocm: device-resident float32
  matmul/add/reduce used by the GLA backward's heavy projections."
  (:require [jolt.rocm :as r]))

(defn matmul!
  "C = A*B on device (row-major float32 pointers), m x k * k x n."
  [c a b m n k] (r/gemm! c a b m n k))

(defn vadd! [out a b n] (r/vadd! out a b n))
(defn rsum! [out a n] (r/rsum! out a n))
