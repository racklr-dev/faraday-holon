# faraday-holon

A separate library that wires faraday's world state into holon's training
loop and distills a teacher (Qwen4-35B-A3B, served by llama.cpp on the halo
box) into a runnable holon student. faraday's source is never edited: every
faraday module is consumed as a pinned git dep, and the :holon provider is a
plain fn handed to faraday.agent.model's routed-provider at runtime.

Modules:

- `faraday.holon.corpus` — ledger thread transcripts -> byte streams.
- `faraday.holon.teacher` — top-k logprob client for llama-server /completion;
  maps BPE token logprobs to a next-byte distribution (q(b) = sum of p(t)
  over top-k tokens starting with b).
- `faraday.holon.distill` — :seq mode (train GLA on teacher transcripts) and
  :kl mode (byte-mapped teacher KL against gla logits).
- `faraday.holon.provider` — the :holon provider fn for the agent loop.
- `faraday.holon.run` — CLI: distill, score, serve.

Teacher endpoint is loopback on the box; run with an ssh tunnel:
`ssh -L 8081:127.0.0.1:8081 halo-box`.
