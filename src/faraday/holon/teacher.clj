(ns faraday.holon.teacher
  "Top-k logprob client for llama-server's /completion, mapped to a
  next-byte distribution. The teacher is BPE; the holon student is byte
  level. llama-server returns :completion_probabilities, one entry per
  predicted position, each with :token :bytes :logprob and :top_logprobs.
  For each position we take the top-k alternatives and attribute
  q(byte b) = sum of exp(logprob) over top-k tokens whose :bytes start
  with b, then log it back. The remainder mass is unattributed (top-k is
  a floor on the tail), so :kl losses are upper bounds on true KL."
  (:require [clojure.data.json :as json]
            [clojure.java.shell :as sh]))

(defn- post [base-url body]
  (let [r (sh/sh "curl" "-s" "-m" "60" base-url
                 "-H" "Content-Type: application/json" "-d" body)]
    (when (pos? (:exit r)) (throw (ex-info "teacher curl failed" (:err r))))
    (json/read-str (:out r) :key-fn keyword)))

(defn pos-dist
  "One completion_probabilities entry -> {byte -> log-prob} over the
  attributed first bytes of its top-k alternatives."
  [entry]
  (let [alts (get entry :top_logprobs [])]
    (loop [acc {} alts alts]
      (if (seq alts)
        (let [{:keys [bytes logprob]} (first alts)
              bs (vec bytes)
              b (when (seq bs) (first bs))
              p (Math/exp (double logprob))]
          (recur (if b (update acc b #(if % (+ % p) p)) acc)
                 (next alts)))
        (vec (for [[b p] acc] [b (Math/log (max p 1e-12))]))))))

(defn pos-dists
  "All positions of a /completion response, in order."
  [resp]
  (mapv pos-dist (get resp :completion_probabilities [])))

(defn fetch
  "One teacher call: prompt, n_predict, top-k. Returns the parsed response."
  ([base-url prompt] (fetch base-url prompt 8 20))
  ([base-url prompt n k]
   (post base-url
         (json/write-str {:prompt prompt :n_predict n :logprobs k}))))
