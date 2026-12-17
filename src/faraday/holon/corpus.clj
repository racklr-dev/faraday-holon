(ns faraday.holon.corpus
  "faraday-ledger thread transcripts -> byte streams for holon. The ledger
  is append-only with a per-thread monotonic seq and msg-id dedup, so the
  export is incremental: keep the last seq per thread, emit only what is
  new. Transcripts are serialized as one text per thread turn pair
  (role, content) so the student sees the same shape faraday's loop sees."
  (:require [faraday.ledger :as ledger]))

(defn- turn-text [m]
  (str (name (or (:role m) :msg)) " " (or (:content m) "")))

(defn export-since
  "New thread messages since last-seq per thread, as a byte vector.
  history is a map thread-id -> last seq seen."
  [led history]
  (let [threads (keys history)
        msgs (mapcat (fn [t] (ledger/history led t :after (get history t)))
                      threads)]
    (vec (byte-array (map #(bit-and (int %) 255)
                          (.getBytes (apply str (map turn-text msgs)) "UTF-8"))))))

(defn new-history [led]
  (into {} (for [t (ledger/threads led)] [t -1])))
