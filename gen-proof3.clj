(require '[faraday.holon.teacher :as t]
         '[faraday.holon.distill :as d]
         '[faraday.holon.gen :as g]
         '[holon.memory.gla :as gla])
(let* [prompt "The capital of France is"
       bs (vec (map #(bit-and (int %) 255) (.getBytes prompt "UTF-8")))
       t0 (System/nanoTime)
       dists (t/pos-dists (t/fetch "http://127.0.0.1:8082/completion" prompt 2000 8))
       fetch-ms (/ (- (System/nanoTime) t0) 1e6)
       m0 (gla/init-model {:seed 1 :vocab 256 :d-in 256 :d-k 256 :d-v 256})
       lr-of (fn [i] (* 0.05 (max 0.1 (- 1 (/ i 5000)))))
       step (fn [m i]
              (let [s (System/nanoTime)
                    r (d/kl-train-step! m bs dists {:lr (lr-of i)})
                    ms (/ (- (System/nanoTime) s) 1e6)]
                (when (zero? (mod i 250)) (prn :step i :loss (:loss r) :step-ms ms))
                (:model r)))
       m (reduce step m0 (range 5000))
       l (d/kl-loss m bs dists)
       tb-of (fn [i] (first (first (nth dists i))))
       sb-of (fn [ctx mm] (apply max-key (fn [b] (aget (gla/next-probs mm ctx) b)) (range 256)))
       agree (loop [i 0 ctx bs c 0 tot 0]
               (if (>= i (count dists))
                 (/ (double c) (double tot))
                 (recur (inc i)
                        (conj ctx (tb-of i))
                        (if (= (tb-of i) (sb-of ctx m)) (inc c) c)
                        (inc tot))))]
  (prn :fetch-ms fetch-ms :kl l :argmax-agree agree)
  (prn :greedy (g/generate m prompt 100 :temp 0.0))
  (prn :temp08 (g/generate m prompt 100 :temp 0.8 :k 10 :seed 7)))
