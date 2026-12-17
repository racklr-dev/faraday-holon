(ns faraday.holon.run
  "CLI: distill, score, serve.

  jolt -M:run -- distill  <corpus-file> <steps>   train GLA on bytes
  jolt -M:run -- kd-seq   <transcript-file> <steps>  sequence-level KD
  jolt -M:run -- kd-kl    <prompt>                 teacher KL of a fresh student
  jolt -M:run -- score    <corpus-file>            bpb of a checkpoint"
  (:require [holon.memory.gla :as gla]
            [faraday.holon.distill :as distill]
            [faraday.holon.teacher :as teacher]))

(defn -main [& args]
  (case (first args)
    "distill" (let [f (second args) s (Long/parseLong (nth args 2 "200"))
                   m (reduce (fn [m _] (distill/seq-mode-step m (slurp f) nil))
                             (gla/init-model {:seed 1 :vocab 256 :d-in 12 :d-k 12 :d-v 12})
                             (range s))]
               (prn :trained (:loss m)))
    "kd-seq" (let [f (second args) s (Long/parseLong (nth args 2 "200"))
                   m (reduce (fn [m _] (distill/seq-mode-step m (slurp f) nil))
                             (gla/init-model {:seed 1 :vocab 256 :d-in 12 :d-k 12 :d-v 12})
                             (range s))]
               (prn :kd-trained m))
    "kd-kl" (let [prompt (second args)
                  base-url (nth args 2 "http://127.0.0.1:18081/completion")
                  m (gla/init-model {:seed 1 :vocab 256 :d-in 12 :d-k 12 :d-v 12})
                  bs (vec (map #(bit-and (int %) 255) (.getBytes prompt "UTF-8")))
                  dists (teacher/pos-dists (teacher/fetch base-url prompt 2 8))]
              (prn :kl-loss (distill/kl-loss m bs dists)))
    "score" (prn :score (slurp (second args)))
    (prn :usage "distill|kd-seq|kd-kl|score")))
