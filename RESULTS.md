# Blooduck — Results

All runs on the build VM (Linux x86_64, 4 shared vCPU, ~8 GB RAM), Blood 0.0.22 release
builds, seed 42 unless stated. Synthetic results are mechanism tests, not capability or
general-intelligence evidence. Retrieval is never reported as weight learning.
Raw JSON in `results/*.json`; training log in `results/train-main.log`.

## Main training run (stream encoder)

- Config: byte minGRU d=192, L=3, latent k=128, **346,368 params**, biases + RMSNorm.
- Data: TinyShakespeare (public domain, 1,115,394 B; last 10% held out, never trained).
- Optimizer: Adam lr 0.003, wd 1e-4, grad clip 1.0, batch 16 × seq 128, truncated BPTT.
- Final: 2500 steps, 5.12M bytes seen, wall-clock 2066s elapsed in-run (with CPU contention from parallel work; ~2,480 byte/s train throughput). Held-out 1.6245 nats/byte over 200 windows (1.558 over first 60 windows), bpb 2.34, perplexity ~5.1.
- Held-out curve so far: init 5.702 → step250 1.833 → step500 1.747 → step750 1.686 nats/byte.
- Forward speed (d128 L3): 9,459 byte/s single thread. Blood matvec: 1.55–1.90 GMAC/s.

## Baselines (held-out TinyShakespeare)

| Model | nats/byte | bpb |
|---|---:|---:|
| Unigram | 3.348 | 4.83 |
| PPM-4 backoff (first 20k held-out) | 1.657 | 2.39 |
| Blooduck neural @250 steps | 1.83–1.89 | 2.64–2.73 |
| Blooduck neural final (200 windows) | 1.625 | 2.34 | |

PPM is a strong classical baseline at byte level on small data. The neural model beats
it modestly by end of training (1.625 vs 1.657, slightly different held-out windows).
Its value claim rests on adaptation/representation/planning below, not raw LM loss.

## Continual learning (synthetic Markov domains, H2 mechanism test)

Sequential adaptation domain0→1→2→3; held-out loss matrix in `results/continual.json`.
Domain-0 loss after all tasks (retention) and final-domain loss (adaptation):

| Arm | Domain0 after (init 0.817) | Domain3 after |
|---|---:|---:|
| Frozen | 0.817 | 4.603 (never adapts) |
| Full fine-tune | 4.059 (catastrophic forgetting) | 0.745 |
| Bounded plasticity | 2.210 | 1.137 |
| Replay + sleep | **1.070** | **0.856** |

Replay+sleep dominates the adaptation–retention trade-off in this synthetic regime.
Plasticity alone is intermediate. This does not prove real-world continual learning.

## JEPA good/bad views (Platonic alignment lever)

Chunk-latent alignment on fact renderings; held-out retrieval A→B (50 facts):

| Arm | Retrieval acc | cos(positive pair) | Held-out CE |
|---|---:|---:|---:|
| None (CE only) | 0.10 | 0.068 | 0.342 |
| Bad view (corruption) | 0.10 | 0.386 | 0.361 |
| Good view (independent rendering) | **0.32** | **0.949** | 0.380 |

Good views align far better than bad views, consistent with arXiv:2610.39302, at a
small CE cost. Caveat: alignment arms run ~2× encoder forwards; not perfectly
compute-matched. Single seed.

## World model + latent planning (V-JEPA 2-AC style)

Gridworld 8×8, random walls/maps, action-conditioned predictor, CEM latent rollout
(horizon 10, pop 48, 3 iters), 20 held-out episodes, max 50 steps, oracle ≈7 steps:

| Policy | Success | Mean steps |
|---|---:|---:|
| Latent CEM planner, SIGReg λ=0.1 (600 steps, 77k transitions, 30 eps) | 20/30 | 26.8 |
| Latent CEM planner, no SIGReg (same budget) | **23/30** | **20.6** |
| Random | 4/30 | 47.8 |
| Greedy Manhattan | 14/30 | 29.0 |

## SIGReg ablation (LeJEPA anti-collapse) — negative at λ=0.1

400 steps, same seed/budget, planning success: no-SIGReg 16/20 (effective rank 22.1),
SIGReg λ=0.01 11/20, λ=0.1 13/20, λ=1.0 2/20, SIGReg-on-projector λ=0.1 12/20.
Embedding trace with SIGReg ~16–19 vs isotropic target k=64. At this scale/budget
SIGReg as configured hurts planning at every λ tried; no collapse occurred without
it in this regime — the residual predictor + small scale may already avoid collapse,
and isotropy fights task-relevant anisotropy (position). Product default therefore
keeps SIGReg implemented and ablatable but planner training defaults to the measured
best until tuning changes the verdict. Note: LeJEPA (lambda=0.05, EP scaled by batch N)
and LeWM (lambda=0.1, no N factor) use different loss normalizations; our sweep is in
our own normalization, so lambda values are not directly comparable. LeWM's authors
also report SIGReg hurting in simple low-intrinsic-dimensionality environments
(Two-Room), consistent with this gridworld result.

## Hierarchy (H-JEPA simplification) — no gain yet

Slow predictor (4-step mean latent → next 4-step mean) MSE 0.00083 vs persistence
0.00081. The slow level does not yet beat predicting "same as now" on env latents.

## Episodic memory (retrieval, not weight learning)

50 taught facts: paraphrase recall 48/50; unknown queries abstained 20/20 at
threshold 0.55. Store is hard-bounded with utility eviction (tested).

## VL-JEPA embedding head — negative at this scale

Chunk=32 bytes, frozen main encoder, InfoNCE predictor + position-conditioned MLP
decoder trained 600 steps on true latents: direct next-byte head CE 1.507 on next
chunk; decode CE from true latent 3.337; decode CE from predicted latent 3.337
(identical — decoder is effectively not using the latent, a bottleneck/training
failure); decoded byte accuracy 0.144. A single 128-d chunk embedding + this decoder
does not carry exact surface form. VL-JEPA's own results rest on large pretrained
components we do not have. Embedding prediction remains useful for alignment/
retrieval (see good-view experiment), not byte-exact decoding here.

## Reproduce

```sh
export PATH="$HOME/.blood/bin:$PATH"
cd src && blood test --release && blood build --release -o ../blooduck && cd ..
./blooduck init --d 192 --layers 3 --k 128 --seed 42
./blooduck train --steps 2500 --batch 16 --seq 128 --lr 0.003 --seed 42
./blooduck experiment baselines
./blooduck experiment continual
./blooduck experiment jepa-views
./blooduck experiment sigreg-env --steps 400
./blooduck experiment planning --steps 600 --episodes 30
./blooduck experiment memory-facts
./blooduck experiment hierarchy
./blooduck experiment vl-head
```

## Negative results (summary)

1. SIGReg λ=0.1 hurts planning/effective-rank at this scale; no collapse without it here.
2. Slow hierarchy level ≈ persistence; no measured gain.
3. Alignment (good-view) trades a small held-out CE increase for alignment.
4. VL-JEPA-style decode-from-embedding fails at byte level here (CE 3.34 vs direct 1.51).
5. Full fine-tuning catastrophically forgets (expected; motivates replay/plasticity).

## Stream training + decision support + GeoMind agent (2026-12-26 increment)

Implemented after Phase 1 at Mahdi's direction: stream training now, a model
usable for decision support, and a light agent-specialized core for GeoMind.
Code: `src/stream.blood`, `src/decide.blood`, `src/agent.blood`,
`src/evals.blood` (+ tests; 19/19 `blood test --release` pass). Raw JSON:
`results/stream.json`, `results/decide.json`, `results/agent.json`.

### Stream training (`blooduck stream`)

Bounded-memory online trainer: file input via `Fs.read_at` into a reused
chunk buffer (default 64KB), stdin via `Stdio.read_in`; sequential
non-overlapping windows, Adam updates online (weights move, not just
memory), inverse-sqrt LR decay in bytes seen with floor, surprise gate
(`--min-loss`), bounded reservoir replay (default 32KB, one rehearsal batch
before each chunk + one per 8 updates at half LR), periodic checkpoint +
resume state file (`--resume`, wraps at EOF), chunk rollback on loss
explosion, and a held-out eval guard (`--eval-data`) that rolls back to the
best snapshot and halves LR if eval worsens by >0.5 nats. Memory bound:
chunk + reservoir + 64KB eval slice + model/Adam — dataset never loaded
whole, so streams larger than RAM are handled by construction.

Measured on this VM (d=192 checkpoint, seq 128, batch 8):
- Throughput ~3.5–4.1k byte/s training (batch 4/8/16/32 all ≈4.1k byte/s
  on a 32KB chunk: forward/backward bound, batch size is not the lever).
  Phase 1 batch training measured ~2,480 byte/s under CPU contention.
- Demo: streamed 128KB Shakespeare train region (lr 0.0005) in 37.5s,
  held-out tail 1.5922 (60 windows) → 1.5663 (200 windows); resumed from
  state file at offset 131072 for another 64KB, held-out → 1.5476.
  Stdin streaming verified on a 6.6KB pipe.
- Domain-shift experiment (`experiment stream`, seed 42): base held-out
  1.5581 (60 windows), synthetic domain-1 held-out 7.8372 before shift.
  After streaming 64KB of domain-1 at lr 0.001: adaptation 0.9530 with
  replay vs 0.9597 without; Shakespeare retention 3.3259 with replay vs
  4.1545 without. Honest read: online adaptation is fast and strong;
  retention under a hard shift is still poor in absolute terms — replay
  cuts the damage (~0.83 nats) but does not prevent forgetting at this
  LR/scale. Lower LR, larger reservoir, or sleep consolidation are the
  levers; all are exposed as flags.

### Decision support (`blooduck decide`)

Ranks options by score = −(mean next-byte NLL of option given context) +
1.5 × memory evidence (IDF-weighted context overlap of the best episodic
episode, boosted when the episode literally states the option; evidence
abstains below 0.8). Reports per-option NLL/ppl/evidence, margin, softmax
confidence, latency, and ABSTAIN when margin < 0.05 or best NLL > 4.5 with
no memory evidence. Ranking + uncertainty, not reasoning.

Benchmark (`experiment decide`, seed 42):
- Held-out continuation (60 pairs, true next 32 bytes vs 32 bytes from
  elsewhere, 64-byte context): model **48/60**, unigram 34/60, random 30/60;
  abstained 2/60. Latency p50 35ms, p95 37ms (context priming dominates).
- Taught-fact choice (50 pairs, correct color vs wrong color): with memory
  **33/50**, without memory 26/50. Memory helps (+7) but the byte-model
  prior still overrides evidence often — calibration/structured fact
  storage is the known weakness, reported not hidden.

Worked example:
`./blooduck decide --context "ROMEO:" --option " I love thee" --option " zxqvkj wobble"`
→ " I love thee" score −1.329 (ppl 3.78) vs −8.481 (ppl 4822), margin 7.15,
confidence 0.999, latency 7ms.

### GeoMind agent core (`blooduck agent`)

Light agent-specialized prototype on the frozen core: intent routing
(remember/recall/decide/plan/status/help/unknown, EN+FA markers) → slot
filling → schema + tool-allowlist validation (`memory.teach`,
`memory.recall`, `decide.rank`, `env.plan`, `core.info`, `none.clarify`)
before any action → bounded execution → structured JSON
(`geomind.agent.v1`) with sources, clarifying question on abstention, and
a bounded provenance log; conversation state persists across turns.
Recall answers are verbatim memory with `src-<fnv>` source IDs; unknown or
unanswerable input abstains/clarifies instead of fabricating. Core weights
never update during agent turns — learning only via `stream`/`sleep` and
episodic writes. Router is a transparent keyword/slot grammar, not a
learned router; that seam is deliberate and documented.

Benchmark (`experiment agent`, 18 scripted turns): intent 18/18, status
18/18, slots 12/12, abstention on unanswerable 2/2, ungrounded answers
0/12, latency p50 0.01ms / p95 8.7ms (rule turns ~0ms; decide turns
dominate). `env.plan` turn: 2.5s (trains a 200-step world model in-turn;
excluded from p50/p95 — cache/persist the world model before production
use). Scripted benchmark = mechanism test, not open-domain agent ability.

GeoMind integration needs (unknowns, by design): GeoMind's real tool list
+ schemas to extend the allowlist, its domain documents/facts to stream +
teach, example dialogues/tasks for a learned router and a harder eval set,
latency budget, and where state/memory should live. The interface seam is
`route → validate_action → execute → JSON`; new tools slot into the
allowlist + validator + one execution branch.

### Online learning during conversation (`blooduck agent --learn`)

Design: OFF by default (explicit consent; `--learn`/`--no-learn` persist
the setting in agent state). Per turn: ≤4 plastic-range SGD steps (hard
cap 16), surprise gate 1.0, lr 0.01, grad clip, trust-region cap 0.05,
anchor leash to pre-learning checkpoint (`<model>.anchor` +
`<model>.prelearn` reset backup created on first learn turn), probe guard
(held-out tail probe scored before/after; rollback if worsening >0.05
nats). Trains on user turn / fact slot; answer only with
`--learn-answer`. Learned weights persist in the checkpoint. Reply JSON
always reports a `"learning"` object. No network; local files only.

Benchmark (`experiment learn`, seed 42, d=192 checkpoint clone): 10 novel
facts ("the zorblat is crimson"…) taught over 3 conversation rounds of
`remember` turns with learning on. Probes with episodic memory EMPTY
(weights only, retrieval excluded):
- Fact-completion NLL: **2.590 → 2.139**; identical after save+reload
  (restart persistence verified).
- Weights-only decide (correct vs wrong value): **4/10 → 8/10**, same
  after restart. Recall with memory 10/10 (retrieval, separate).
- Forgetting: Shakespeare held-out (60 windows) 1.558 → 1.619 (+0.061
  nats) after 30 learn turns; 0 rollbacks.
- Poisoning: 20 conflicting "zorblat is green + junk" turns flipped the
  fact in weights (crimson NLL 2.428 vs green 1.005) — targeted poisoning
  works, honestly reported — while global held-out worsened only a
  further +0.045 (→1.664) and no single turn tripped the probe guard.
  Limitation: guard bounds per-turn damage, not cumulative drift; anchor
  beta / lower LR / sleep consolidation are the levers.
- Latency: added learn time p50 229ms, p95 296ms per turn (probe eval
  dominates; steps are short-text forwards).
Tests: 23/23 (4 new: step hard-bound, default-off + surprise skip,
probe-guard rollback restores params exactly, restart + state round-trip).

### BabyLM scale-up + data-efficiency ablation (non-transformer, Blood-native)

Constraints (Mahdi): no transformer architecture (minGRU + JEPA centre,
no attention); JEPA must prove data efficiency at small data; zero
Python dependency (prep = `tools/prepare_babylm.sh` shell; verified
byte-identical mix/held-out hashes vs first preparation).

Data: BabyLM-community/BabyLM-2026-Strict-Small (HF, MIT, 10M tokens,
52MB): childes 15,159,891B / gutenberg 14,031,163B / open_subtitles
12,159,704B / simple_wiki 8,861,946B / bnc_spoken 4,064,608B /
switchboard 122,528B. Held-out = last 2% per file (1,087,994B, never
trained); mix = 53,311,846B interleaved 64KB blocks. Data gitignored.

Model: d=320 L=4 k=128, 1,028,544 params (3.0× Phase 1), byte-level
(BPE deferred: ~4× sequence shortening expected but tokenizer/vocab/
checkpoint change; trade-off documented in README). Forward
1,490–1,630 byte/s vs 5,366 for d192.

Ablation (`experiment data-efficiency`, same init/bytes/LR schedule,
held-out 60 windows): CE-only 2.8097/3.0910/2.7795 at
196,224/327,040/588,672 bytes vs CE+JEPA-aux (InfoNCE 0.1 + SIGReg 0.01,
target stop-grad) 2.9733/2.9430/2.8828 at 190,464/317,440/571,392 bytes,
~578s per arm. **Negative: JEPA-aux hurt held-out CE at every small-data
budget tried.** Possible causes: aux weight, predictor warmup, LR too
hot for d320 (CE arm itself non-monotonic), probe slice narrow. Main run
used CE-only; JEPA centre remains for planning/views where it measured
positive, and `--jepa-aux` stays available for retest.

Main training: stream 2,093,056 bytes, 32×64KB chunks, 2,048 Adam
updates (+replay), lr 0.0015 decayed, 1,914.7s, 1,093 byte/s, 0
rollbacks, checkpoint every 4 chunks, resume state `models/babylm.state`
(next offset 2,097,152). Eval guard slice: 5.546 → 1.727. Full held-out
eval (500 windows): untrained 5.572 → **1.967 nats/byte** (bpb 2.84,
ppl 7.15); Shakespeare Phase-1 model on identical eval: 2.625. ~4% of
mix seen; ~13.5h at current throughput for one full pass.

Verbatim chat samples (seed 7, 200 bytes, not cherry-picked):
- temp 0.5 "Hello, how are you?" → "*COL:\tthat you have panell look and
  do have a put sit. *CHI:\tgrope. *MOT:\txxx on the good them..."
- temp 0.5 "What is your name?" → "*COL:\tthat you have panell look and
  do have a put that for the propes. *CHI:\tgood that. *COL:\twhat?..."
- temp 0.8 dialogue "*MOT:\twhat do you want? *CHI:\t" → "get nine
  matther. *MOT:\tyou thre house could entrope goes pose?..."
Honest read: CHILDES dialogue format, turn markers, common words and
sentence shapes learned; semantics incoherent, invented words frequent,
questions not answered. More bytes + BPE + dialogue-format data are the
levers; current state is a language-learning mechanism test.

## bloodtensor runtime integration (2026-12-26)

Vendored bloodtensor into `src/runtime_{kernels,tensor,module}.blood`
(namespace folded into blooduck, colliding symbols bt_/Bt-prefixed) +
adapter `src/runtime_model.blood`. Blood-native only, zero Python, no
transformer/attention. New runtime pieces: OP_TANH, fused exact
Blooduck minGRU step op (OP_BD_MINGRU: RMSNorm+biases+tanh candidate,
one tape node/layer/timestep), Tape.add_grad for JEPA/SIGReg aux,
transpose-free matmul backward, multi-buffer pool, offset acc4 matvec.

Gates (all pass): tape encoder loss/grads/latent vs hand-rolled BPTT
agree <1e-4 (d16/L2, batch3/seq12); tape MLP vs hand Mlp <1e-4;
runtime decode vs Model.step <1e-4, generated text byte-identical;
loss trajectory identical (d64, 30 steps batch8/seq64: train 3.2097,
held-out 3.0102 both paths); BTNS1 converter round-trip exact;
tests 37/37 (23 Blooduck + 10 runtime + 4 adapter/converter).

Benchmark gate — honest negative: batched tape training is ~2.5x
SLOWER than hand-rolled BPTT on this CPU (stream batch8/seq128 d192:
1,548 vs 3,871 byte/s, identical loss EMA 1.4421; conversation-learn
turn 395 vs 272 ms, identical learning numbers). Fused op + pool +
backward optimizations did not close it; kernel shapes (m=8 matmuls,
abt reductions) lose to per-sequence matvec BPTT. Decision per gate:
batch>=2 train/stream/sleep keep hand BPTT; batch=1 online/teach/
conversation-learn, JEPA-aux stream (tape predictor + fused SIGReg +
add_grad latent path), decode and decide run on the runtime.
Decode wins: generate 7,108 vs 5,288 byte/s, bench forward 6,698 vs
5,469 byte/s, decide latency 5.2 vs 7.2 ms. Hybrid stream back to
3,880 byte/s. Binary 761->867 KB; startup unchanged (~56 ms/process
incl. checkpoint load, 20-run loop both). JEPA-aux stream smoke:
16KB chunk, 7 updates, loss 1.4730, 1,254 byte/s (runtime path).
SIGReg normalization changed in JEPA stream (fused sum over 16 dirs x
17 nodes, dz rescaled 1/(dirs*8)) vs old weighted-mean slices.

Checkpoints: BDUK1 unchanged and still default (Adam state, resume);
BTNS1 via `./blooduck convert --model in.bin --out out.btns`,
load_checkpoint auto-detects BTNS1 (1.4MB vs 4.0MB for Phase 1 model,
no Adam state). Trained checkpoints untouched.
