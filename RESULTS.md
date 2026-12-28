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

## BabyLM stream continuation (2026-12-27, daily run 1)

Continued the resumable stream from offset 2,097,152 for another
2,097,152 bytes of mix (2,093,056 counted bytes; total seen
4,186,112, ~7.9% of the 53.3MB mix). Config unchanged: d320 L4 k128
minGRU (no transformer), seq 128, batch 8, lr0 0.0015 with inverse-sqrt
decay on cumulative bytes_seen (actual lr 0.000853 → 0.000663),
32KB reservoir replay, eval guard on held-out tail slice, checkpoint
every 4 chunks. `blood check` ok, `blood test --release` 37/37 before
training. Log: `results/stream-babylm-20261227.log`; summary JSON:
`results/babylm-stream-20261227.json`.

- Held-out (last-2%-per-file tail, 500 windows, identical eval to
  2026-12-26): **1.9674 → 1.7823 nats/byte** (−0.185), bpb
  2.838 → 2.571, perplexity 7.15 → 5.94. Train loss EMA
  1.722 → 1.546. Eval-guard slice (60 windows): 1.7085 → 1.5714
  (best in-run 1.5386 at chunk 62 resume point; guard slice is noisy
  across source blocks). 0 rollbacks, 0 skipped.
- Throughput ~1,087 byte/s (main run); remaining ~49.1MB of mix
  ≈ 12.5h at this rate, ~24 more 2MiB daily runs for one full pass.
- Interruption: the main stream process received SIGTERM at chunk
  62/64 (1,855s); chunks 61–62 in-memory updates were lost, but the
  chunk-60 checkpoint + state file were intact and the last 4 chunks
  resumed from offset 3,932,160 and completed. Caveat: reservoir is
  not persisted, so the first chunk after each resume (61, 63) ran
  with replay=0. Pre-run backup kept at
  `models/blooduck-babylm-20261226.bin.bak`.
- Verbatim samples after (seed 7, 200 bytes, not cherry-picked):
  - temp 0.5 "Hello, how are you?" → "And I going to the part we were
    and we going to so a little brought what it is the George. The
    boys and the worked at he could be not a little cally…"
  - temp 0.5 "What is your name?" → "*MOT:\toh are you put it was an a
    long and a little bird could be in the other police of the
    words? *CHI:\tthey don't want some of working a part…"
  Honest read: word shapes and dialogue format keep improving with
  bytes; semantics still incoherent, questions not answered. Byte
  level + 4.2MB seen is the binding constraint; BPE and/or throughput
  work are the levers, JEPA-aux small-data benefit remains unproven
  (unchanged by this run — CE-only stream).

## BPE tokenizer increment (2026-12-27, autonomy run)

Byte-level BPE implemented entirely in Blood (`src/bpe.blood`,
`src/bpe_stream.blood`, tests `src/bpe_tests.blood`): vocab 2048
(256 raw byte ids = byte-fallback for Persian/any script + 1792
merges), merges never cross space/newline chunk boundaries,
deterministic training (word-frequency weighted, tie-break smallest
pair), tied embedding/output head, BDUK2 checkpoint (BDUK1 byte
models unchanged). CLI: `bpe-train`, `stream-bpe`, `generate-bpe`,
`decide-bpe`. `blood check` ok, `blood test --release` 40/40
(round-trip incl. Persian fallback, tied-head gradcheck, BDUK2
round-trip added). LOC 8,125, binary 964KB. Byte BabyLM checkpoint
untouched as fallback; byte-only commands (generate/decide/agent/
stream) must not be pointed at vocab!=256 models yet.

Tokenizer: merges trained on first 1MiB of BabyLM mix in 4.36s,
3.08 bytes/token on that sample; on held-out 3.415 bytes/token
(500 token-windows). Model d320 L4 k128 vocab2048 tied =
**1,521,856 params** (byte model 1,028,544).

JEPA-aux retest at lower weight (same init, 512KB, lr0 0.002,
held-out 200 windows): CE-only **1.9327** nats/byte at 2,337 B/s vs
CE+JEPA-aux 0.02/SIGReg 0.005 **1.9376** at 1,338 B/s. Still
slightly worse and 1.75x slower — negative stands; main run CE-only.
Logs: `results/bpe-jepa-retest-{ce,aux}.log`.

Main run: streamed 8,388,608 bytes from scratch (2x the byte
model's 4,186,112 seen; ~15.7% of mix), 2,830,336 tokens, 2,764
updates, seq128 batch8, lr0 0.002 inverse-sqrt decay (decay-bytes
2M), reservoir replay, checkpoint every 2 chunks, 0 rollbacks,
4,082s. Throughput **2,055 bytes/s / 693 tokens/s** vs byte model
~1,087 B/s (1.89x). Held-out (first 1MiB of held-out file, 500
token-windows ~218KB coverage; byte model's 1.7823 was 500
byte-windows of held-out tail — same file, not identical slice):
**2.2731 -> 1.4801 nats/byte** (5.0547 nats/token, bpb 2.136,
byte-ppl 4.39) vs byte model 1.7823 at half the data. Resumable:
`models/blooduck-bpe.bin` + `models/bpe.state` offset 8,388,608;
log `results/stream-bpe-20261227.log`.

Verbatim samples (seed 7, 60 tokens, not cherry-picked):
- temp 0.5 "Hello, how are you?" -> "ing Bood Slarseties, so we did
  you going to be to like the mitle out to the A send and I have to
  be a lot of the orty recouth, but we are to be a pagut to the s"
- temp 0.5 "What is your name?" -> "y Cood Sollo Goder, but we did
  you see a little little very calsag--the mour. *CHI: [coot is a
  city and the sate in the Both's evager and Mispy Mer,"
- temp 0.8 "Hello, how are you?" -> ". Did a selppitbson I've joom
  in there to get me it and you had colit, a seay, to hear the waty
  pecant inlent fulls lowings, when it had of pit? I know I did you"
Generation ~890 tok/s (~3,000 B/s). Honest read: loss much better,
samples still incoherent with invented words, questions unanswered
— not a chatbot. decide-bpe smoke: "The cat sat on the" ranked
dog > quickly > mat > purple (wrong, margin 0.26, 13.3ms) — no
memory evidence in decide-bpe yet.

## codemix: pure-code context-mixing LM vs neural (2026-12-27)

Hypothesis test (Mahdi, after Trinkle23897/beating-neural-nets heuristic
learning): maybe hard long neural training is not needed. `codemix`
(`src/codemix.blood`, CLI `blooduck codemix`) is a code-only byte LM:
counting/indexing pass only, no gradient-trained neural net. Experts:
byte n-grams orders 0..8 (0/1 dense, >=2 bounded open-addressing hash
tables of packed u64 entries: fingerprint|count|distinct), word-prefix,
(previous-word + prefix) and (prev2+prev+prefix) word experts, each
Witten-Bell-smoothed toward the previous expert in the chain; a
match/copy expert (8-byte gram index into the corpus, backward-extended
match length L, weight 0.8*L/(L+32), only L>=12). Experts are combined
by online logistic mixing (PAQ-style): 4 buckets (word-start x
long-match) x 12 experts = 48 scalar weights fitted by gradient steps
prequentially during the counting pass (predict byte, update weights,
then count it) — disclosed fitted-weight code, not a neural net.
Tables are bounded with PAQ-style eviction on probe exhaustion
(counted/reported); counts saturate per context. Deterministic.
Eval: sequential over the first 1MiB of `babylm-heldout.txt`, frozen
(counts/index fixed) and adaptive/prequential (counts+index+mixer
updated after scoring each byte = online learning, disclosed).
Caveat: neural held-out numbers below are 500 token/byte windows
(~218KB coverage, windowed context), codemix is sequential over the
full 1MiB with growing context — same file, not identical protocol.

Dev protocol for all tuning: dev = mix[8388608..8650752) (262,144 B,
unseen by the equal-data model; excluded via --skip-start/--skip-len
for full-data scale selection). Held-out was not used for tuning.
Equal-data (first 8,388,608 B, frozen dev) variants: plain
interpolation, no mixer 1.8980; global mixer 1.4676; bucketed mixer
1.4325 (abs-discount 0.9 base); Witten-Bell 1.4255; WB+mixer-lr 0.03
**1.4224** (chosen); no word experts 1.4737; sparse experts 1.4427
(hurt, dropped); order 6 1.4446 / order 7 1.4330 / order 8 chosen;
no match 1.4453 (match helps ~0.02); scale M 1.4281 vs S chosen.
Full-data-minus-dev frozen dev by table scale: S 1.4753, M 1.4109,
L 1.3521, XL 1.3286 (XL chosen for full; RAM est 0.26/0.47/0.89/1.73GB).
Bug found and fixed during tuning: bounded-table eviction can make
stored pair count > context total, inflating scalar probs above 1 and
flattering small tables; probabilities are now clamped (regression
test added) and all pre-clamp variant numbers were discarded.

| Model | Data seen | Build/train | Held-out nats/byte (frozen) | Adaptive | Eval speed | Size |
|---|---:|---:|---:|---:|---:|---:|
| BPE neural d320 L4 1.52M | 8.39MB | 4,082s | 1.4801 (500 tok-windows) | — | gen ~3,000 B/s | 18MB ckpt |
| Byte neural d320 L4 1.03M | 4.19MB | ~3,770s total | 1.7823 (500 windows) | — | — | 12MB ckpt |
| codemix equal-data (scale S) | 8.39MB | **16.9s** | **1.3647** (1MiB seq) | 1.1954 | 632k B/s frozen, 389k adapt | 207MB disk, 219MB RAM est (459MB RSS incl. buffers) |
| codemix full (scale XL) | 53.3MB | **112.4s** | **1.1928** (1MiB seq) | 1.1145 | 572–617k B/s frozen, 375k adapt | 1.16GB serialized (computed, not written), 1.73GB RAM est (1.78GB RSS) |

Generation is 2.1–5.6k B/s (full 256-way distribution per byte).
Equal model saved to `models/codemix-equal.cmix` (198MiB, load
round-trip verified; occupied 16.53M entries, 22.6M evictions).
Full XL: occupied 91.8M entries, 67.2M evictions.

Hybrid (arithmetic mixture with the byte neural checkpoint, read-only;
BPE token probs have no exact byte distribution, so the byte model is
the proper partner): dev sweep (full-minus-dev codemix, first 64KiB
dev) codemix 1.4423, neural 2.0717, best w_neural=0.10 -> 1.4187.
Held-out first 64KiB at w=0.10 (clean, frozen): hybrid 0.8957 vs
codemix-only 0.8910 — the dev gain did not transfer. Neural
complementarity is not established by this test.

Verbatim samples (equal-data model, prompt "Hello, how are you?\n",
300 bytes, seed 7): greedy -> "*CHI:\tyou do it against the dollars
and the little face, then the great many people that are you going to
be fun to have some more the the problem of what the the problem of
what ..." (loops, typical); temp 0.8 -> "*CHI:\tme official probably
high in the Lot  I must have her her, and you have lost half shun
with Ö?\nBut they are.\nJust one by only presents Whipposing the
German at once Adam.\n*CHI:\ttwo sets of that be on 5 November 2010
TV sitcom could make another game." Format/words fluent-ish,
semantics incoherent — not a chatbot, same honest read as neural.

Verdict: at BabyLM scale the hypothesis holds for LM loss — counting
+ heuristic policy + 48 fitted mixer weights beat the long neural
train on equal data (1.365 vs 1.480, protocol caveat above) in 17s
vs 4,082s, ingest the full 53.3MB in 112s, infer ~200x faster, and
adapt online for free. Code loses on size (207MB–1.16GB and corpus
retained verbatim vs 18MB checkpoint), compactness/scaling (tables
grow with data; neural compresses into parameters), abstraction,
transfer, semantics/reasoning, and generation coherence (greedy
loops). Long training is still needed for a small, generalizing,
representational model (JEPA/planning/GeoMind grounding); it is not
needed for competitive byte-level loss on this corpus.

## decide-bpe memory grounding + vocab guards (2026-12-28)

`decide-bpe` previously ranked by model NLL only (no episodic memory, no
confidence/OOD abstention). It now shares the byte path exactly:
`memory_evidence` + `rank_decision` extracted in `src/decide.blood`,
`decide_bpe` in `src/bpe_stream.blood`, CLI `--memory/--memory-weight/
--margin/--max-nll/--no-memory`, evidence text printed per option.
Vocab guards added both ways: byte commands (train/eval/generate/teach/
sleep/bench/decide/stream/agent) fail loudly on a vocab!=256 checkpoint,
BPE commands (stream-bpe/generate-bpe/decide-bpe) fail on a checkpoint
whose vocab does not match the merges — previously both silently scored
garbage. Tests 44 -> 47/47 (`blood check` ok).

Evidence-semantics fix found by a worked example: an episode matching the
context but NOT stating the option previously contributed its full
context-overlap ratio to that option, inflating every option. With the
taught episode "geomind runs on the cpu and learns by streaming",
decide-bpe ranked " moon" (memory 1.000, NLL 4.02) above " cpu"
(memory 1.500, NLL 5.32). Evidence now counts only when the episode
literally states the option (paraphrase options get no memory evidence;
decision rests on NLL/abstention). After: " cpu" wins, margin 0.946.
Regression test added.

Benchmark (`experiment decide-bpe`, seed 42, BPE checkpoint at 8.39MB
seen; same 50-fact protocol as byte `experiment decide`):
- Fact choice (taught color vs wrong color): with memory **47/50**,
  without 26/50, abstained 1/50, p50 latency ~60ms on continuation pairs.
  Before the evidence fix it was 38/50 with memory.
- Byte model same protocol after the fix: **40/50** with memory
  (was 33/50), 26/50 without — the fix helps both paths.
- Held-out continuation (true next 32 bytes vs elsewhere, 64-byte
  context, BabyLM held-out, no memory): **33/60**, abstained 2/60 —
  weak, honestly reported. Cold recurrent state (~19 context tokens),
  context/option tokenization boundary, and only 8.39MB seen are the
  likely causes; byte model scores 48/60 on Shakespeare, its training
  domain, so the protocols are not directly comparable.
- Smoke: "The cat sat on the" now ranks " mat" first (was dog first in
  the 2026-12-27 smoke) at NLL 3.25/byte — short cold-context options
  score far worse than the 1.48 held-out windowed loss, same cold-start
  effect as continuation.
Memory is retrieval grounding, reported separately from model NLL;
none of this is weight learning. Raw JSON: `results/decide_bpe.json`,
`results/decide.json` (regenerated with the evidence fix).

## BPE stream continuation to 12.06MB (2026-12-28)

Resumed `stream-bpe` from offset 8,388,608 (same config: d320 L4 vocab
2048 tied, seq128 batch8, lr0 0.002 inverse-sqrt decay-bytes 2,000,000,
reservoir replay, checkpoint every 2 chunks; pre-run backup
`models/blooduck-bpe-20261227.bin.bak` sha256 c56586c6…). Planned
+8,388,608 bytes; stopped after the chunk-46 checkpoint at offset
12,058,624 (bytes_seen 12,058,619, ~22.6% of the 53.3MB mix) because a
VM restart mid-run killed the first process at chunk 43 (checkpoint/
state at chunk 42 intact, chunk 43 redone on resume, reservoir empty
on resume) and host throughput then fell to ~767 byte/s cumulative
(vs ~2,055 before), making the remaining 4.72MB a ~1.7h tail. The
stream is resumable exactly where it stopped; log
`results/stream-bpe-20261228.log`, checkpoint sha256 1ced0569….

Held-out (identical protocol: first 256KB of held-out file, 500
token-windows): **1.4801 -> 1.4151** at 11.01MB (resume eval) ->
**1.3634 nats/byte** at 12.06MB (4.6563 nats/token, bpb 1.970,
byte-ppl 3.91). Train loss EMA 5.375 -> 4.994 nats/token, lr
0.000867 -> 0.000754, 0 rollbacks. For scale: codemix equal-data
(8.39MB) scored 1.3647 frozen sequential over 1MiB — the neural model
now matches that number at 12.06MB under its windowed protocol
(protocols differ; codemix full-data is 1.1928). Size remains the
neural win: 18MB checkpoint vs 207MB codemix tables.

Verbatim samples (seed 7, 60 tokens, not cherry-picked):
- temp 0.5 "Hello, how are you?" -> "!\nCrom the nuts of the ccrilious
  aga conternice of the sent on a camul, which the sweet of the hopor,
  so the cincent is a little trubeny of the sept "
- temp 0.5 "What is your name?" -> "y Vripe, the sent of the bad that
  be all the good in the other fevines of a cames.\n- there's the
  sundal scrifcal that the cerces of the tounth to the sace of the t"
- temp 0.8 "Hello, how are you?" -> ". \"he's not amaping a ladot. All
  which did it found a little own faones of crazs of love prins and
  that dofcriprly life ryoubenious upon the Vines and a wead, "
Honest read: loss keeps improving, samples still incoherent with
invented words, questions unanswered — not a chatbot. decide-bpe
rerun on the new checkpoint: fact choice 47/50 with memory (28/50
without), held-out continuation 31/60 (was 33/60 at 8.39MB) — the
cold-context continuation ranking did not improve with loss, so that
weakness is protocol/boundary, not just training bytes.
Next: resume stream toward 16.78MB+ when host speed recovers
(`--resume --max-bytes 4718592` finishes the planned doubling),
dialogue-format fine-tune later.

## GeoMind irrigation v2: partial observation (2026-12-28)

Side project `~/workspace/geomind-irrigation` (Blood-native, FAO-56-style
synthetic simulator; v1 oracle results reproduced exactly, timings aside).
v2 removes the v1 cheat: the policy sees only an estimated depletion —
balance model on mis-estimated TAW (x0.82-1.22) with biased ET
(x0.85-1.15), corrected daily by a soil probe (static bias +-0.12 TAW,
noise sd 0.05 TAW, gain 0.35) and optionally NDVI (5-day revisit) as
trigger and/or assimilation (deficit -> stress memory -> Ks -> implied
depletion, gain swept on train only: 0.2 chosen; gain 0 had best train
RMSE). Irrigation/rain assumed known exactly. Each arm retuned on the
48 train scenarios with the oracle's budget (220x16, seed 42); MLP-ES
retuned under mode 4. Advice cites estimate uncertainty, abstains when
uncertainty >0.25 TAW. Tests 8/8.

Held-out reward $/ha (same-dist / shifted), est. RMSE in TAW fraction:
oracle 1751/1825 (0); v1 policy in field 1727/1810 (.058/.062);
m1 probe+balance 1743/1795 (.053/.055); m2 +NDVI trigger 1741/1810;
m3 +NDVI assimilation 1752/1807 (.058/.061); m4 both 1745/1806;
m4 train-chosen gain 1745/1809; tiny MLP noisy 1497/1652;
fixed baseline noisy 1708/1772; ceiling 1756/1877.

Honest read: with a decent probe, partial observation is cheap
(~$8-30/ha after retuning) and NDVI assimilation as implemented makes
the state estimate worse (stress-memory lag biases the inversion);
reward deltas from NDVI (+-~$15/ha) are within tuning noise. NDVI's
case needs harsher sensing (dropout/drift/no probe) or stress-state
assimilation — next step. Synthetic simulator, not field evidence.

## Seed-Duck 2026-12-28 (~/workspace/seed-duck/results.txt)
Synthetic village, $/ha rankings only. Held-out home: global tuned
1808 (equal) / 1802 (auction); seed pop selfish 1742, cooperative
1743, mixed 1761; fixed+equal 1774, fixed+auction 1752. Shifted home:
tuned 1439/1438, coop pop 1403, fixed+auction 1383. Shifted NEW
village: fixed+auction 1639 (best), tuned+auction 1628, selfish pop
1628, coop pop 1603, fixed+equal 1495. Selfish breeding -> bid_k ~2.8,
thr ~0.30 (shouty ducks); diversity vs clone = wash (negative).

## Dreaming duck — counterfactual sleep (2026-12-28)
seed-duck dream/dream-low; equal budget 17,280 village-seasons/arm/
seed, 5 seeds, auction, 12yr eval sets. $/ha synthetic, ranking only.
6 experienced seasons — held/shifted/extreme/extreme+new:
fixed 1771/1272/818/1019; plain 1815/1301/817/994; dream
1803/1294/816/988; generic 1812/1307/820/999; dreams-only
1815/1308/823/999; dream+equity 1804/1296/816/1006; plain2x
1816/1303/815/990.
2 experienced seasons: plain 1794/1282/811/1033; dream
1805/1298/820/991; generic 1820/1316/825/990; dreams-only
1798/1295/821/992; dream+equity 1802/1291/820/1006.
Verdict: sleep wins only in low-experience regime at home; generic
randomization wins home mean with worse worst-field + shift
knowledge; transfer to new village under extreme weather punishes
all scarcity-tuned arms vs plain/fixed. Equity objective is the
robust add-on. Full tables: seed-duck/results-dream*.txt.

## BPE stream doubling completed: 16.78MB seen (2026-12-28)

Resumed `stream-bpe` from offset 12,058,624 for the remaining
4,718,592 bytes of the planned doubling (chunks 47-64; same config:
d320 L4 vocab 2048 tied, seq128 batch8, lr0 0.002 inverse-sqrt
decay-bytes 2,000,000, reservoir replay, checkpoint every 2 chunks;
pre-run backup `models/blooduck-bpe-20261228-pre.bin.bak` sha256
1ced0569..., new checkpoint sha256 5e051bf2...). `blood check` ok,
tests 47/47 before training. Log `results/stream-bpe-20261228b.log`.

Held-out (identical protocol: 500 token-windows): **1.3634 ->
1.3032 nats/byte** (4.4506 nats/token, bpb 1.880, byte-ppl 3.68).
Total seen 16,777,211 bytes = 31.5% of the 53.3MB mix, exactly 2x
the 8.39MB first run (1.4801 then). Train loss EMA 4.994 -> 4.644
nats/token, lr 0.000747 -> 0.000653, 1,586 updates, 0 rollbacks,
3,151s. Throughput 1,498 byte/s average under parallel-work CPU
contention (first chunk 2,262 B/s; 2,055 B/s at full host speed in
the 2026-12-27 run). Remaining mix 34.84MB (~4.7h uncontended).

Verbatim samples (seed 7, 60 tokens, not cherry-picked):
- temp 0.5 "Hello, how are you?" -> "(I think I have a sculctor
  that we will be agening it to the population to the phontedy and
  the scuts of the Alpitlin and a boy of the Drands and fute."
- temp 0.5 "What is your name?" -> "\"Then you know I can be the
  scessing, but you can see you to see you to do you see how to go
  on the money to leave you in the same skoses of the Gost..."
- temp 0.8 "Hello, how are you?" -> "(Mr. Hor, the Harkillman
  you're seen of it, and they throwing the inquessons and resident
  able and I are her upmles to the two now, stoufed it by our
  heamloud of the met of a"
Honest read: loss keeps improving steadily with bytes, samples
still incoherent with invented words, questions unanswered — not
a chatbot. decide-bpe rerun on the new checkpoint: fact choice
**44/50 with memory (was 47/50 at 12.06MB)**, 27/50 without,
held-out continuation 32/60 (was 31/60), abstained 4/60. Lower LM
loss did not improve grounded choice; as the model prior sharpens
it overrides fixed-weight memory evidence more often, so evidence
calibration (weight/margin vs model confidence) is the lever.
Memory remains retrieval grounding, not weight learning.

## decide-calib: evidence matching was the bug, not the weight (2026-12-28)

Daily increment. Motivation: taught-fact choice at fixed memory
weight 1.5 fell 47/50 -> 44/50 as the BPE stream went 12.06MB ->
16.78MB; the standing hypothesis was a sharpening model prior
overriding fixed-weight memory evidence. New experiment
`decide-calib` sweeps memory weight x evidence gate analytically
(score is linear in w; NLL + raw evidence computed once per query)
on dev facts (n=300, seed 1001, full memory taught), selects by a
pre-registered rule (smallest w, then smallest gate, within 0.5pp
of best dev taught), and evaluates once on disjoint test facts
(n=300, seed 2002), under three memory conditions: taught (correct
episode), stale (only a wrong episode for the entity), conflict
(correct + wrong episodes, no supersede).

Root cause found by a new test before the sweep could run:
`memory_evidence` matched context tokens and options by plain
substring, so entity "ada" matched episodes about "ada1" and a
wrong option stated about a prefix-sibling entity received FULL
evidence (1.5); wrong options about other entities also leaked
~0.80 raw evidence past the 0.8 gate (shared the/is tokens plus
substring-inflated document frequencies), shrinking the effective
evidence gap to ~0.7. Fix: `contains_word` word-boundary matching
for context tokens, document frequencies, and the stated option;
evidence gate is now a parameter (`--memory-gate`, default 0.8);
IDF weights hoisted out of the episode loop (O(E^2*T) -> O(E*T)
substring scans, scores bit-identical). Tests 47 -> 50, all pass;
agent experiment unchanged except timings.

Results (test split, n=300, at the unchanged defaults w=1.5,
gate=0.8): taught **300/300 at all three checkpoints** (8.39MB,
12.06MB, 16.78MB); no-memory 149/144/153 (chance); stale 0/300
(memory fully trusted when wrong — the quantified cost of
grounding); conflict 149/144/153 = no-memory level (equal evidence
cancels at any w; supersede, not weight, is the fix). Dev-selected
w* was 1.0 at 8.39/12.06MB and 1.5 at 16.78MB — the saturation
point does drift up as the prior sharpens, but the default still
saturates; gate had no effect at any w after the matching fix
(wrong-entity raw evidence now ~0.72, below the 0.8 gate). Raising
w buys nothing taught-side and only deepens stale trust, so
defaults are unchanged. Direct A/B on the original protocol, same
16.78MB checkpoint: `experiment decide-bpe` fact choice
**44/50 -> 50/50 with memory** (abstain 1 -> 0), 27/50 without and
continuation 32/60 unchanged. Decide latency with a 5,001-episode
memory: 16.4ms end to end. JSON: results/decide_calib_{8mb,12mb,
16mb}.json. Synthetic facts; memory is retrieval grounding, not
weight learning. Next levers: episode supersede/update semantics
for the conflict condition, stale-memory detection, continuation
ranking (still 32/60).
