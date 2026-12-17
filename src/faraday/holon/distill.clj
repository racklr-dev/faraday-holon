(ns faraday.holon.distill
  "Two distillation modes into the holon GLA student.

  :seq — train gla/train-step! on teacher-generated transcripts; the
  quality floor, sequence-level KD, no student changes.

  :kl — byte-mapped teacher KL: per position, teacher next-byte
  distribution (teacher/pos-dist) vs student next-probs over the prefix;
  soft cross-entropy over attributed bytes, an upper bound on true KL
  because top-k truncates the teacher tail. kl-train-step! wires the
  gradient into gla's backward via a per-step :dist on the cache."
  (:require [holon.memory.gla :as gla]
            [faraday.holon.teacher :as teacher]))

(defn seq-mode-step
  "One sequence-level KD step: 32-byte window of text, train-step!."
  [m text rng]
  (let [bs (vec (map #(bit-and (int %) 255) (.getBytes text "UTF-8")))
        start (rand-int (max 1 (- (count bs) 32)))]
    (:model (gla/train-step! m (subvec bs start (+ start 32)) {:lr 0.01}))))

(defn- term
  "One teacher entry's contribution: -p * log q(byte)."
  [probs b p]
  (* -1 (Math/exp p) (Math/log (max 1e-9 (double (aget probs b))))))

(defn kl-loss
  "Soft cross-entropy of teacher byte distributions against the student.
  dists aligned to bs positions."
  [m bs dists]
  (let [n (min (count bs) (count dists))]
    (loop [i 0 d (first dists) acc 0.0 rest (take n dists)]
    (if-not d
      acc
      (let [probs (gla/next-probs m (subvec bs 0 i))
            term-sum (loop [j 0 s 0.0 pd d]
                       (if (seq pd)
                         (let [bp (first pd)]
                           (recur (inc j) (+ s (term probs (nth bp 0) (nth bp 1))) (next pd)))
                         s))]
        (recur (inc i) (first (next rest)) (+ acc (double term-sum)) (next rest)))))))

(defn kl-step
  "One KL evaluation step: {:model :loss}."
  [m bs dists]
  {:model m :loss (kl-loss m bs dists)})

(defn- dist-vec
  "Teacher [byte logp] pairs -> V-sized prob vector."
  [dists i V]
  (let [d (double-array V)]
    (doseq [[b lp] (nth dists i)]
      (aset d b (Math/exp (double lp))))
    d))

(defn kl-train-step!
  "One KL gradient step. dists[i] is the teacher distribution after i
  bytes; cache step t predicts from a prefix of t+1 bytes, so step t
  takes dists[t+1]. Returns {:model :loss}."
  [m bs dists & [opts]]
  (let [fwd (gla/forward m bs)
        V (long (:vocab m))
        cache (:cache fwd)
        n (count cache)
        cache' (mapv (fn [t]
                       (let [i (inc t)]
                         (if (< i (count dists))
                           (assoc (nth cache t) :dist (dist-vec dists i V))
                           (nth cache t))))
                     (range n))
        fwd' (assoc fwd :cache cache')
        grads (gla/backward m fwd')
        model (gla/adam-step! m grads (or opts {}))]
    {:model model :loss (kl-loss m bs dists)}))

