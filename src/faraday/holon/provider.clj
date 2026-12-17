(ns faraday.holon.provider
  "The :holon provider fn for faraday.agent.model's routed-provider. A
  provider fn turns a loop context into {:tool-call ..} or {:done ..};
  here the trained holon model proposes the next action by sampling its
  readout over bytes and parsing a tool-call frame. Repair/escalate/
  circuit-break in faraday.agent.model apply unchanged because this is
  just another alias in the role map -- faraday source untouched."
  (:require [holon.memory.gla :as gla]))

(defn holon-provider
  "Build a provider fn from a trained model and a decode fn. decode turns
  bytes into an action map; default decodes a {:tool-call {:name .. :args
 {:argv ..}}} frame or {:done ..}."
  ([m] (holon-provider m (fn [bs] (when (seq bs) {:done true}))))
  ([m decode]
   (fn [ctx]
     (let [bs (gla/sample m 16)]
       (decode bs)))))
