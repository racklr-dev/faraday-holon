(require '[holon.memory.gla :as gla])
(def m (gla/init-model {:seed 1 :vocab 256 :d-in 12 :d-k 12 :d-v 12}))
(try
  (let [bs [1 2 3] dists [[[32 -0.3]]]
        n (min (count bs) (count dists))]
    (loop [i 0 d (first dists) acc 0.0 rest (take n dists)]
      (if-not d
        acc
        (let [probs (gla/next-probs m (subvec bs 0 i))
              term-sum (loop [j 0 s 0.0 pd d]
                         (if (seq pd)
                           (let [bp (nth pd j)]
                             (recur (inc j)
                                    (+ s (* -1 (nth bp 1) (Math/log (max 1e-9 (double (aget probs (nth bp 0)))))))
                                    pd)
                           s))]
          (recur (inc i) (next rest) (+ acc (double term-sum)) rest)))))
  (catch Throwable e (prn :e (class e) (.toString (first (.getStackTrace e))))))
