(require '[faraday.holon.teacher :as t]
         '[faraday.holon.distill :as d]
         '[holon.memory.gla :as gla])
(let* [prompt "The capital of France is"
       bs (vec (map #(bit-and (int %) 255) (.getBytes prompt "UTF-8")))
       dists (t/pos-dists (t/fetch "http://127.0.0.1:8082/completion" prompt 24 8))
       m0 (gla/init-model {:seed 1 :vocab 256 :d-in 12 :d-k 12 :d-v 12})
       lr-of (fn [i] (* 0.05 (max 0.1 (- 1 (/ i 2000)))))
       step (fn [m i]
              (let [r (d/kl-train-step! m bs dists {:lr (lr-of i)})]
                (when (zero? (mod i 100)) (prn :step i :loss (:loss r)))
                (:model r)))
       m1 (reduce step m0 (range 2000))
       l1 (d/kl-loss m1 bs dists)
       tb-of (fn [i] (first (first (nth dists i))))
       sb-of (fn [i m] (apply max-key (fn [b] (aget (gla/next-probs m (subvec bs 0 i)) b)) (range 256)))
       agree (loop [i 0 c 0 tot 0]
               (if (>= i (count dists))
                 (/ (double c) (double tot))
                 (recur (inc i)
                        (if (= (tb-of i) (sb-of i m1)) (inc c) c)
                        (inc tot))))]
  (prn :l2000 l1 :argmax-agree agree))
