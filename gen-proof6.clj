(require '[faraday.holon.teacher :as t]
         '[faraday.holon.gen :as g]
         '[holon.memory.gla :as gla])

(defn dist-vec [dists i V]
  (let [d (double-array V)]
    (doseq [pr (nth dists i)]
      (aset d (first pr) (Math/exp (double (second pr)))))
    d))

(defn traj-kl [m bs2 nb dists E]
  (loop [e 0 st (reduce (fn [st tok] (gla/stream-advance m st tok)) (gla/init-stream-state m) (subvec bs2 0 nb)) acc 0.0]
    (if (>= e E)
      acc
      (let [probs (:probs st)
            pd (nth dists e)
            term (loop [pd pd s 0.0]
                   (if (seq pd)
                     (let [b (first (first pd)) lp (second (first pd))]
                       (recur (next pd)
                              (+ s (* -1 (Math/exp (double lp))
                                      (Math/log (max 1e-9 (double (aget probs b))))))))
                     s))]
        (recur (inc e) (gla/stream-advance m st (nth bs2 (+ nb e))) (+ acc term))))))

(defn agree-fn [m bs nb dists cap]
  (loop [i nb st (reduce (fn [st tok] (gla/stream-advance m st tok)) (gla/init-stream-state m) bs) c 0 tot 0]
    (if (>= i (+ nb cap))
      (/ (double c) (double tot))
      (let [probs (:probs st)
            sb (apply max-key (fn [b] (aget probs b)) (range 256))
            tbx (first (first (nth dists (- i nb))))]
        (recur (inc i) (gla/stream-advance m st tbx)
               (if (= tbx sb) (inc c) c) (inc tot)))))) 

(defn spiking-decode [m bs n]
  (loop [pref bs out [] agree 0 tot 0 sp 0.0 re 0.0]
    (if (>= (count out) n)
      {:bytes (String. (byte-array out) "UTF-8")
       :agree (if (pos? tot) (/ (double agree) (double tot)) 0.0)
       :sparsity (if (pos? tot) (/ sp tot) 0.0)
       :rel-err (if (pos? tot) (/ re tot) 0.0)}
      (let [fwd (gla/forward m pref)
            step (peek (:cache fwd))
            probs (:probs step)
            sm (apply max-key (fn [b] (aget probs b)) (range 256))
            sr (gla/spiking-readout m (:o step))
            spk (apply max-key (fn [b] (aget (:logits sr) b)) (range 256))]
        (recur (conj pref spk) (conj out spk)
               (if (= sm spk) (inc agree) agree) (inc tot)
               (+ sp (:sparsity sr)) (+ re (:relative-error sr)))))))

(defn -main [& args]
  (let* [prompt "The capital of France is"
         nb (count (.getBytes prompt "UTF-8"))
         bs (vec (map #(bit-and (int %) 255) (.getBytes prompt "UTF-8")))
         t0 (System/nanoTime)
         dists (loop [r (try (t/fetch "http://127.0.0.1:8082/completion" prompt 2000 8)
                             (catch Exception e ::fail))
                    tries 0]
                 (let [d (if (= r ::fail) [] (t/pos-dists r))]
                   (cond (>= (count d) 200) d
                         (>= tries 5) d
                         :else (recur (try (t/fetch "http://127.0.0.1:8082/completion" prompt 2000 8)
                                           (catch Exception e ::fail))
                                      (inc tries)))))
         fetch-ms (/ (- (System/nanoTime) t0) 1e6)
         E (min 256 (count dists))
         tb (mapv (fn [i] (first (first (nth dists i)))) (range E))
         bs2 (vec (concat bs tb))
         m0 (gla/init-model {:seed 1 :vocab 256 :d-in 256 :d-k 256 :d-v 256})
         V 256
         steps 300
         lr-of (fn [i] (* 0.003 (max 0.1 (- 1 (/ i steps)))))
         step (fn [m i]
                (let [s (System/nanoTime)
                      fwd (gla/forward m bs2)
                      cache (:cache fwd)
                      cache' (mapv (fn [t]
                                     (let [e (- t (dec nb))]
                                       (if (and (<= 0 e) (< e E))
                                         (assoc (nth cache t) :dist (dist-vec dists e V))
                                         (nth cache t))))
                                   (range (count cache)))
                      grads (gla/backward m (assoc fwd :cache cache'))
                      m2 (gla/adam-step! m grads {:lr (lr-of i)})
                      ms (/ (- (System/nanoTime) s) 1e6)]
                  (when (zero? (mod i 25)) (prn :step i :step-ms ms))
                  m2))]
    (let [m (reduce step m0 (range steps))
          kl (traj-kl m bs2 nb dists E)
          agree (agree-fn m bs nb dists (min 600 (count dists)))
          ss (gla/score-stream m bs2)
          spk (spiking-decode m bs 100)]
      (prn :fetch-ms fetch-ms :kl kl :argmax-agree agree :n-dists (count dists) :E E)
      (prn :holon-regime {:bpb (:bpb ss) :loss (:loss ss) :accuracy (:accuracy ss) :n (:n ss)})
      (prn :spiking spk)
      (prn :greedy (g/generate m prompt 100 :temp 0.0))
      (prn :temp08 (g/generate m prompt 100 :temp 0.8 :k 10 :seed 7)))))

(-main)
