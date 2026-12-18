(require '[faraday.holon.teacher :as t]
         '[faraday.holon.gen :as g]
         '[holon.memory.gla :as gla])

(defn dist-vec [dists i V]
  (let [d (double-array V)]
    (doseq [pr (nth dists i)]
      (aset d (first pr) (Math/exp (double (second pr)))))
    d))

(defn fetch-dists [prompt-str n tries]
  (loop [r (try (t/fetch "http://127.0.0.1:8082/completion" prompt-str n 8)
                (catch Exception e ::fail))
         tr 0]
    (let [d (if (= r ::fail) [] (t/pos-dists r))]
      (cond (>= (count d) 100) d
            (>= tr tries) d
            :else (recur (try (t/fetch "http://127.0.0.1:8082/completion" prompt-str n 8)
                              (catch Exception e ::fail))
                         (inc tr))))))

(defn rollout [m bs n]
  (loop [st (gla/init-stream-state m) out []]
    (if (>= (count out) n)
      out
      (let [probs (:probs st)
            b (apply max-key (fn [i] (aget probs i)) (range 256))]
        (recur (gla/stream-advance m st b) (conj out b))))))

(defn train-on [m seq nc dists E steps lr0]
  (let [ncc (count seq) V 256
        ntar (min E (count dists))]
    (reduce (fn [mm i]
              (when (zero? (mod i 25)) (prn :train-step i))
              (let [fwd (gla/forward mm seq)
                    cache (:cache fwd)
                    cache' (mapv (fn [t]
                                   (let [e (- (inc t) nc)]
                                     (if (and (<= 0 e) (< e ntar))
                                       (assoc (nth cache t) :dist (dist-vec dists e V))
                                       (nth cache t))))
                                 (range ncc))
                    grads (gla/backward mm (assoc fwd :cache cache'))]
                (gla/adam-step! mm grads {:lr (* lr0 (max 0.1 (- 1 (/ i steps))))})))
            m (range steps))))

(defn agree-fn [m ctx dists cap]
  (let [nb (count ctx)]
    (loop [i nb st (reduce (fn [st tok] (gla/stream-advance m st tok)) (gla/init-stream-state m) ctx) c 0 tot 0]
      (if (>= i (+ nb cap))
        (/ (double c) (double tot))
        (let [probs (:probs st)
              sb (apply max-key (fn [b] (aget probs b)) (range 256))
              tbx (first (first (nth dists (- i nb))))]
          (recur (inc i) (gla/stream-advance m st tbx)
                 (if (= tbx sb) (inc c) c) (inc tot)))))))

(defn bytes->s [bs] (String. (byte-array bs) "UTF-8"))

(defn traj-of [dists E]
  (mapv (fn [i] (first (first (nth dists i)))) (range E)))

(defn -main [& args]
  (let* [prompt "The capital of France is"
         bs (vec (map #(bit-and (int %) 255) (.getBytes prompt "UTF-8")))
         nb (count bs)
         E 128
         m0 (gla/init-model {:seed 1 :vocab 256 :d-in 256 :d-k 256 :d-v 256})
         d0 (do (prn :r0-fetching) (let [d (fetch-dists prompt 2000 5)] (prn :r0-fetched (count d)) d))
         E0 (min E (count d0))
         seq0 (vec (concat bs (traj-of d0 E0)))
         m1 (do (prn :r0-training) (let [m (train-on m0 seq0 nb d0 E0 150 0.003)] (prn :r0-trained) m))
         a0 (do (prn :r0-agreeing) (let [a (agree-fn m1 bs d0 (min 400 (count d0)))] (prn :r0-agreed) a))
         g0 (do (prn :r0-generating) (let [g (g/generate m1 prompt 100 :temp 0.0)] (prn :r0-generated) g))
         stu (rollout m1 bs 96)
         ctx1 (vec (concat bs stu))
         d1 (do (prn :r1-fetching) (let [d (fetch-dists (bytes->s ctx1) 2000 5)] (prn :r1-fetched (count d)) d))
         E1 (min E (count d1))
         seq1 (vec (concat ctx1 (traj-of d1 E1)))
         m2 (train-on m1 seq1 (count ctx1) d1 E1 150 0.001)
         a1 (agree-fn m2 ctx1 d1 (min 400 (count d1)))
         g1 (g/generate m2 prompt 100 :temp 0.0)
         stu2 (rollout m2 bs 96)
         ctx2 (vec (concat bs stu2))
         d2 (fetch-dists (bytes->s ctx2) 2000 5)
         E2 (min E (count d2))
         seq2 (vec (concat ctx2 (traj-of d2 E2)))
         m3 (train-on m2 seq2 (count ctx2) d2 E2 150 0.001)
         a2 (agree-fn m3 ctx2 d2 (min 400 (count d2)))
         g2 (g/generate m3 prompt 100 :temp 0.0)
         ss (gla/score-stream m3 seq2)]
    (prn :round0 {:agree a0 :greedy g0 :n-dists (count d0)})
    (prn :round1 {:agree a1 :greedy g1 :n-dists (count d1)})
    (prn :round2 {:agree a2 :greedy g2 :n-dists (count d2)})
    (prn :final-stream ss)))

(-main)
