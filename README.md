# faraday-holon

Wires faraday's world state into holon's training loop and distills a teacher
(Qwen4-35B-A3B, served by llama.cpp on the halo box) into a holon student.
faraday is consumed as a pinned git dep and never edited; the :holon provider is
a plain fn handed to faraday.agent.model at runtime.

Modules: corpus (transcripts to byte streams), teacher (top-k logprob client),
distill (:seq and :kl modes), provider, run (CLI: distill, score, serve).

Run the distillation with `clojure -M:distill`; see run.clj for score and serve.
