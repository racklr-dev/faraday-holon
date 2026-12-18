# faraday-holon distillation — research checkpoint

Last updated: 2026-12-18 (session checkpoint after gen-proof7 DAgger run).

## Goal

Distill a llama-server teacher into the holon GLA byte-level student
(`holon.memory.gla`, d-in/d-k/d-v = 256, vocab 256) and understand what the
student can and cannot learn under the holon regime (streaming inference,
spiking readout, score-stream metrics).

## Infrastructure (halo)

- Student runs on jolt: `/home/stryx/.local/bin/jolt`, env `JOLT_SKIP_MIN_VERSION=1`.
  Run scripts as `jolt file.clj`. **jolt loads a file but never calls `-main`** —
  scripts must end with an explicit `(-main)` call or they exit 0 silently.
- Teachers:
  - `:8082` router = Qwen3.5-0.8B (`halo-router-server.service`, `User=stryx`).
    If it dies, relaunch directly as stryx (sudo over ssh has no tty):
    `nohup /opt/llama-cpp/bin/llama-server -m /var/cache/models/Qwen3.5-0.8B-Q4_K_M.gguf --alias router --ctx-size 8192 -ngl 99 --jinja --host 127.0.0.1 --port 8082 &`
  - `:8081` daily driver = Qwen4-35B-A3B Q3_K_M (`halo-llama-server.service`), ~36s/24 positions with logprobs.
- Teacher client `src/faraday/holon/teacher.clj`: `/completion` with
  `n_predict`/`logprobs`, maps each `completion_probabilities` entry's top-k
  alternatives to a byte distribution (sum of exp(logprob) over tokens whose
  `:bytes` start with b, then log). KL against the student is an **upper bound**
  (top-k truncates the tail).
- **Router truncation is real and non-deterministic**: identical fetches
  returned 1 / 86 / 108 / 173 / 195 / 458 / 2000 positions. All fetch loops
  must catch curl failures, retry (up to 5x), and accept whatever count they
  get; never assume `n_predict` is honored.
- Perf: d256 GLA on CPU ≈ 4.3 ms/byte forward+backward (linear in sequence
  length). `gla/next-probs` recomputes the whole prefix per call → O(n²) over a
  growing context; use `gla/init-stream-state` + `gla/stream-advance` (O(1)/token)
  for streaming passes. `g/generate` ≈ 26 s per 100 tokens.

## The alignment discovery (the central bug)

Teacher entry `e` of a `/completion` response covers the context
`prompt ++ generated[0..e-1]`, i.e. context length `nb + e` (nb = prompt bytes).
A student cache step `t` predicts byte `t+1` from a context of length `t+1`,
so its target is entry `e = t + 1 - nc` where `nc` is the length of the
*context prefix* the sequence was built on.

The original `distill.clj` `kl-train-step!` attached `dists[t+1]` to cache step
`t` of the 23-byte prompt — every target misaligned, and only prompt positions
ever received gradient. That is why prefix-only training plateaued at KL ≈ 9.0
(≈0.42 nats/pos) with 25% teacher-forced argmax agreement and degenerate
generations: the student never saw a continuation.

Fix (gen-proof5+): build the training sequence as `ctx ++ teacher-argmax
trajectory`, offset targets by `e = t + 1 - nc`, guard `0 <= e < min(E, count dists)`.

## Results timeline

| run | training data | teacher-forced argmax-agree | other metrics | free-run greedy |
|---|---|---|---|---|
| gen-proof3/4 (prefix-only, lr 0.05) | 23 prompt positions | oscillating loss 40–110, no convergence | — | degenerate |
| gen-proof4 (prefix-only, lr 3e-3) | 23 prompt positions | 25.2% (600 pos) | KL ≈ 9.0 plateau (0.42 nats/pos) | repetition cycle |
| gen-proof5/6 (teacher trajectory) | prompt ++ 256 teacher bytes | 80.1% (458 dists) / **92.8%** (2000 dists) | score-stream bpb 0.508, accuracy 91.8% (279 tok) | repetition cycle |
| gen-proof7 (DAgger, 3 rounds) | BC then student-rollout ctx + teacher continuation | round0 67.2% (195 dists), round1 **99.75%**, round2 **99.5%** | final score-stream **bpb 0.119, accuracy 97.6%** (247 tok) | still cycles |

Spiking readout check (gen-proof6): decoding with `gla/spiking-readout`
(adaptive-threshold spikes through Wo instead of dense softmax) agrees with the
softmax argmax **99%** of tokens, sparsity 63%, relative error 0.0038 — the
holon regime's spiking output path is effectively lossless here and does not
cause the generation collapse.

## Interpretation

1. Prefix-only KL distillation cannot produce a continuation model (alignment +
   coverage bug); trajectory training fixes both.
2. lr matters: Adam at 0.05 oscillates on deterministic full-batch gradients;
   3e-3 with linear decay to 0.1x converges to a plateau in ~250 steps.
3. Teacher-forced agreement (92.8% BC, 99.5% DAgger) shows the student tracks
   the teacher's greedy path well once trained on the right contexts.
4. Free-run generation still collapses into periodic cycles even at 97.6%
   trajectory accuracy: the collapse is **inherited teacher behavior** (the 0.8B
   router's continuations on off-prompt contexts are repetitive) plus compounding
   error, not a decoding-regime or optimization failure.
5. Therefore the next lever is teacher quality, not student hyperparameters.

## Next step (proposed, not yet run)

gen-proof8: same DAgger pipeline, teacher switched to the 35B on `:8081`
(E=64 to bound fetch cost, ~100 s/fetch; router as fallback). Hypothesis:
coherent teacher continuations → coherent distilled generation.

Also open: model serialization (every regime test currently retrains ~5–15 min),
free-running agreement eval (agreement on the student's own prefix) to quantify
compounding separately from teacher quality, DAgger round/lr schedule tuning.

## Ops lessons (this session)

- ssh heredocs do not reach a remote `cat` through this harness's sh: write
  files locally and `scp` them.
- `pkill -f <pattern>` kills the ssh shell itself when the pattern matches its
  own command line; kill by pid or use a bracketed pattern.
- `kill -QUIT` on jolt aborts it (no thread dump).
- This nodecode image (for local checks): `let` is pair-list style
  `((a 1) (b 2))`, `#{}` sets and `slurp` are unavailable; jolt's reader is the
  one that matters for shipped files.
- Balance-check shipped Clojure with `/tmp/bscan.py` (counts `()[]{}`); several
  crashes were off-by-one trailing parens / a `{:lr ...}` map closed with `)`.

## File inventory (faraday-holon/)

- `gen-proof3.clj` … `gen-proof7.clj` — experiment scripts (5/6/7 kept here).
- `src/faraday/holon/`: `teacher.clj` (top-k logprob client), `distill.clj`
  (seq-mode + kl modes; kl alignment still prefix-only — superseded by the
  trajectory math in gen-proof5+), `gen.clj` (generate), `gpu.clj`,
  `provider.clj`, `corpus.clj`, `run.clj`.
- holon lib on halo: `~/.jolt/gitlibs/https___github.com_racklr-dev_holon.git/7400aff…/src/holon/memory/gla.clj`.
