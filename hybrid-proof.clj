(require '[faraday.holon.teacher :as t]
         '[faraday.holon.distill :as d]
         '[holon.memory.gla :as gla]
         '[holon.model.hybrid :as hy])
(let* [prompt "The capital of France is"
       bs (vec (map #(bit-and (int %) 255) (.getBytes prompt "UTF-8")))
       dists (t/pos-dists (t/fetch "http://127.0.0.1:8082/completion" prompt 24 8))
       lr-of (fn [i] (* 0.05 (max 0.1 (- 1 (/ i 300)))))
       step (fn [m i] (let [r (d/kl-train-step! m bs dists {:lr (lr-of i)})] (:model r)))
       student (reduce step (gla/init-model {:seed 1 :vocab 256 :d-in 12 :d-k 12 :d-v 12}) (range 300))
       h-with (hy/make-hybrid {:vocab 256 :column-count 64 :sym-width 8 :cells-per-column 4 :seed 1 :gla student})
       h-without (hy/make-hybrid {:vocab 256 :column-count 64 :sym-width 8 :cells-per-column 4 :seed 1})
       e-with (hy/evaluate h-with [bs])
       e-without (hy/evaluate h-without [bs])]
  (prn :with-gla e-with :without-gla e-without))
