# Blooduck 🦆🩸

> **Status: closed / archived (2026-12-28).** Blooduck was a proof of
> concept of the Blood language's power, and that proof is done. Final
> verdict and numbers: [FINAL_REPORT.md](FINAL_REPORT.md). The tensor
> runtime continues as BloodTorch; the farm advisor lives in its own
> project. No further work is planned here.

A CPU-first **JEPA world model** written entirely in the [Blood](https://github.com/anomalyco/blood)
programming language (toolchain pinned to **0.0.22**). No Python/Rust/C model code, no GPU,
no network capability in the CLI (caps: Env/Fs/Stdio only).

Blooduck is built from the recent LeCun-lineage JEPA literature, scaled honestly to CPU,
with Duckling (byte recurrent encoder ideas) and RecaMem (bounded episodic memory design)
as supporting components — not the centre.

## Architecture (LeCun 2022 module map)

| LeCun module | Blooduck component |
|---|---|
| Perception | Byte minGRU encoder (biases + RMSNorm, Duckling-derived, defects fixed) for streams; MLP encoder for environment observations |
| World model | Residual latent predictor `z' = z + MLP([z, action_emb])`, action-conditioned (V-JEPA 2-AC style, arXiv:2506.09985) |
| Anti-collapse | **SIGReg** sketched isotropic-Gaussian regularization (LeJEPA, arXiv:2511.08544) — no EMA teacher, no stop-gradient heuristics |
| Training objective | LeWorldModel two-loss recipe (arXiv:2603.19312): next-embedding prediction + Gaussian (SIGReg) regularizer |
| Hierarchy | Slow predictor over 4-step mean latents + subgoal conditioning (H-JEPA, arXiv:2610.06805 — simplification documented in STATUS.md) |
| Language | VL-JEPA-style embedding-prediction head (arXiv:2512.10942): predict next-chunk embedding with InfoNCE, decode to bytes on demand; direct next-byte head kept as baseline/interface |
| Views | Good-view vs bad-view positive pairs (Platonic Representation with JEPAs, arXiv:2610.39302) as a falsifiable A/B/C |
| Dense prediction | Prediction losses applied at every position/chunk, not only final (V-JEPA 2.1, arXiv:2603.14482) |
| Short-term / episodic memory | Bounded verbatim store, hashed n-gram keys, abstaining retrieval, utility eviction (RecaMem-inspired) |
| Actor / planner | CEM planning by latent rollout toward goal embedding; greedy/random/oracle baselines |
| Cost | Latent distance to goal embedding (+ dense intermediate cost); intrinsic costs documented, critic future work |
| Configurator | Task/query conditioning is future work; not claimed |
| Adaptation | Bounded awake plasticity (surprise gate, trust region, anchor leash) + sleep consolidation replay with rollback |

## Quickstart

```sh
# install Blood 0.0.22 (official installer, SHA-256 verified)
curl -fsSL https://github.com/anomalyco/blood/raw/HEAD/tools/install/install.sh -o /tmp/blood-install.sh
sh /tmp/blood-install.sh --version 0.0.22
export PATH="$HOME/.blood/bin:$PATH"

cd blooduck/src && blood test --release && blood build --release -o ../blooduck && cd ..
./blooduck demo
./blooduck init --d 192 --layers 3 --k 128
./blooduck train --data data/tinyshakespeare.txt --steps 2500 --batch 16 --seq 128
./blooduck generate --prompt "ROMEO:" -n 300 --temp 0.8
./blooduck teach --text "the duck is named blooduck and lives on the CPU"
./blooduck recall --query "what is the duck named"
./blooduck env-plan --steps 600 --episodes 30
./blooduck experiment planning
```

## Data

- `data/tinyshakespeare.txt` — 1,115,394 bytes, Shakespeare (public domain), via
  karpathy/char-rnn. SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
  Held-out split = last 10%, never trained on.
- Synthetic streams generated in Blood (`src/synth.blood`, `src/env.blood`): Markov
  continual-learning domains, fact renderings (good/bad views), gridworld trajectories.
  Synthetic results are mechanism tests, not capability claims.

## Honest limitations

- Small model, small data, CPU training measured in millions of bytes — not an LLM competitor.
- Retrieval is retrieval; it is never reported as weight-level learning.
- JEPA-at-CPU-scale evidence is what RESULTS.md reports, including negative results.
- Blood is pre-alpha (0.0.22); expect API churn. Checkpoint format `BDUK1` with CRC-32.
- Duckling's learning machinery was not fully audited (private repo); Blooduck reimplements
  mechanisms from the proposal, not copied code. Hybrid CLS-v2 ideas only (license), llama.blood
  patterns only (GPU code not reused).

See `RESULTS.md` for training/experiment numbers and `STATUS.md` for build state.

## Phase 1 headline results (seed 42, this VM; full detail in RESULTS.md)

- Stream model d=192 L=3, 346,368 params, trained 5.12M bytes TinyShakespeare:
  held-out **1.625 nats/byte** (PPM-4 baseline 1.657, unigram 3.348).
- Latent planning gridworld (30 held-out episodes): CEM planner **23/30** success
  (random 4/30, greedy Manhattan 14/30, oracle mean 6.87 steps vs planner 20.6).
- Good-view JEPA alignment retrieval 0.32 vs bad-view/none 0.10.
- Continual synthetic domains: replay+sleep retention 0.817→1.070 vs full-FT 0.817→4.059.
- Honest negatives: SIGReg hurt planning at every λ tried at this scale (no collapse
  without it here); VL-JEPA byte decoding from embedding failed (CE 3.34 vs direct 1.51);
  slow hierarchy level ≈ persistence. See RESULTS.md.

## Stream training, decision support, GeoMind agent (2026-12-26 increment)

```sh
# online stream training: bounded chunks, checkpoint + resume, eval guard
./blooduck stream --data big-corpus.txt --chunk 65536 --lr 0.0005 \
  --eval-data data/tinyshakespeare.txt --checkpoint-every 4
./blooduck stream --data big-corpus.txt --resume        # continue at saved offset
cat user-data.txt | ./blooduck stream --stdin --lr 0.0005

# decision support: rank options with margin/confidence/abstention
./blooduck decide --context "ROMEO:" --option " I love thee" --option " zxqvkj wobble"
./blooduck decide --context "to be or not" --options " to be| to flee| zxqvkj"

# GeoMind agent core: one turn, structured JSON, persistent state
./blooduck agent --input "remember that geomind runs on the cpu"
./blooduck agent --input "what do you know about geomind?"
./blooduck agent --input "decide: geomind should learn by | streaming | zxqvkj"
./blooduck agent --input "plan: reach the goal"
./blooduck agent --input "status"

# measured evaluations (JSON in results/)
./blooduck experiment stream    # adaptation vs retention under domain shift
./blooduck experiment decide    # continuation + taught-fact benchmarks
./blooduck experiment agent     # intent/slot/abstention/latency benchmark
```

Headline numbers (this VM, seed 42; detail + negatives in RESULTS.md):
stream training ~3.5–4.1k byte/s with resume/rollback; domain-shift
adaptation 7.84→0.95 nats with replay improving retention 4.15→3.33;
decide 48/60 held-out continuation (unigram 34/60), taught-fact 33/50 with
memory vs 26/50 without; agent 18/18 intent, 2/2 abstention, 0 ungrounded,
p95 8.7ms excluding the in-turn world-model plan (2.5s).

## Online learning during conversation (2026-12-26 increment)

Agent turns can online-train weights on the conversation itself, in
addition to episodic-memory writes. **Off by default** — conversation data
is user data, so training on it is explicit consent, never silent:

```sh
./blooduck agent --input "remember that the zorblat is crimson" --learn
./blooduck agent --input "what do you know about zorblat?"   # setting persisted
./blooduck agent --input "status" --no-learn                 # turn off (persisted)
./blooduck agent --reset-learn                               # restore pre-learn checkpoint
```

Mechanics: at most 4 plastic-range SGD steps/turn (hard cap 16,
`--learn-steps`), surprise gate (`--learn-surprise`), small LR
(`--learn-lr`, default 0.01), gradient clip, trust-region cap, anchor
leash to the pre-learning checkpoint (`<model>.anchor`, created on the
first learn turn together with a `<model>.prelearn` reset backup), and a
probe guard: held-out probe loss (`--probe-data` tail) is scored
before/after each turn and the turn's update is rolled back if it worsens
beyond `--learn-probe-max-worsen` (default 0.05 nats). What trains is the
user's turn (fact slot for `remember` turns); the grounded answer trains
only with explicit `--learn-answer` (self-reinforcement risk). Learned
weights are saved to the model checkpoint, so learning survives restart.
Every reply JSON carries a `"learning"` object (updated/rolled_back/
steps/losses/probe/delta/ms). Local only: the CLI has no network
capability; conversation text trains the local checkpoint and lives in
local memory/state files. To erase: `--reset-learn` restores weights;
delete the memory/state files to erase episodic records.

Measured (`experiment learn`, 10 novel facts × 3 conversation rounds,
probes with episodic memory EMPTY = weights only): fact-completion NLL
2.590 → 2.139, weights-only decide 4/10 → 8/10, identical after
checkpoint save+reload; recall with memory 10/10 (retrieval, reported
separately). Forgetting: Shakespeare held-out 1.558 → 1.619 (+0.061).
Poisoning sanity: 20 conflicting turns flipped the targeted fact
(crimson NLL 2.43 vs green 1.00 — poisoning works on the fact) but global
held-out only worsened a further +0.045 and no turn rolled back: the
per-turn probe guard bounds single-turn damage, cumulative drift is the
known limitation. Added latency p50 229ms / p95 296ms per learn turn
(d=192; probe eval dominates).

## BabyLM bigger model + architecture constraints (2026-12-26 increment)

Constraints from Mahdi, binding for future work: **not transformer-based**
(minGRU/recurrent core + JEPA latent centre, no attention blocks); JEPA
must earn its place at small data; **Blood-native only, zero Python
dependency** (data prep is `tools/prepare_babylm.sh`, POSIX shell; model,
training, evaluation all Blood).

Dataset: `BabyLM-community/BabyLM-2026-Strict-Small` from Hugging Face
(license **MIT** per dataset card; "Detoxified 10M Strict-Small", cite
Choshen et al. 2026, arXiv:2602.20092). Downloaded files (52MB total, kept
out of git via `.gitignore` `data/babylm/`): childes 15.2MB,
gutenberg 14.0MB, open_subtitles 12.2MB, simple_wiki 8.9MB,
bnc_spoken 4.1MB, switchboard 0.12MB. Prep (shell): last 2% of each file
→ `babylm-heldout.txt` (1.09MB, never trained), rest interleaved in 64KB
blocks → `babylm-mix.txt` (53.3MB).

Bigger model: d=320, L=4, k=128 = **1,028,544 params** (3.0× Phase 1),
`models/blooduck-babylm.bin` (Phase 1 checkpoint untouched). Byte-level
retained this increment: a 4k BPE would cut sequence length ~4× and
likely help language quality per byte, but needs tokenizer + vocab/config
+ checkpoint changes — documented trade-off, next increment candidate.
Forward 1,490–1,630 byte/s; stream training ~1,093 byte/s.

Data-efficiency ablation (`experiment data-efficiency`, same init/bytes/
LR, d320): CE-only held-out 2.810 / 3.091 / 2.780 at 196KB / 327KB /
589KB seen vs CE+JEPA-aux (next-chunk InfoNCE 0.1 + SIGReg 0.01)
2.973 / 2.943 / 2.883. **JEPA-aux did not help at small data here** —
worse at every budget; reported honestly, main run therefore CE-only.
`stream --jepa-aux F --sigreg F` remains available for retest at other
weights/scales.

Main run: streamed 2,093,056 bytes (32 chunks, 2,048 updates, lr
0.0015→0.00106, reservoir replay, eval guard, checkpoint every 4 chunks)
in 1,915s. BabyLM held-out: untrained 5.572 → **1.967 nats/byte**
(500 windows; Shakespeare model on same eval: 2.625). Only ~4% of the
mix seen so far. Continue/resume:

```sh
./blooduck stream --model models/blooduck-babylm.bin --state models/babylm.state \
  --data data/babylm/babylm-mix.txt --resume --max-bytes 4194304 \
  --chunk 65536 --lr 0.0012 --eval-data data/babylm/babylm-heldout.txt \
  --eval-tail-frac 0.5 --checkpoint-every 4
./blooduck generate --model models/blooduck-babylm.bin --prompt "Hello, how are you?" -n 200 --temp 0.5
```

Chat quality, honestly: dialogue format and English-like words learned,
semantics incoherent, invented words remain (verbatim samples in
RESULTS.md). This is a 2MB-seen byte model, not a chatbot yet.

## bloodtensor runtime (2026-12-26 integration)

Blooduck runs on the vendored bloodtensor runtime
(`src/runtime_*.blood`, Blood-native, zero Python, no
transformer/attention): persistent Module + tape autograd, fused exact
minGRU step op, fused SIGReg, JEPA predictor on tape, decode/decide on
runtime kernels, BTNS1 checkpoint interchange
(`./blooduck convert --model in.bin --out out.btns`; BDUK1 remains the
resumable default). Benchmark gate: batched tape training measured
~2.5x slower than hand-rolled BPTT here, so batch>=2 train/stream/
sleep keep the hand path while batch=1 online/conversation learning,
JEPA-aux stream, decode and decide use the runtime (decode ~35%
faster). Numbers and gates in RESULTS.md.

## BPE model (2026-12-27)

Byte-level BPE vocab 2048 (byte-fallback: Persian/any script
round-trips), tied embedding/head, d320 L4 = 1,521,856 params,
`models/blooduck-bpe.bin` + merges `models/bpe2048.txt`, streamed
16.78MB of BabyLM mix (31.5%), held-out 1.3032 nats/byte (500
token-windows; 1.4801 at 8.39MB, 1.3634 at 12.06MB), ~2,055 B/s
train at full host speed.
Byte model kept as fallback. Continue/resume:

```sh
./blooduck stream-bpe --data data/babylm/babylm-mix.txt \
  --model models/blooduck-bpe.bin --bpe models/bpe2048.txt \
  --state models/bpe.state --resume --max-bytes 8388608 \
  --chunk 262144 --seq 128 --batch 8 --lr 0.002 --decay-bytes 2000000 \
  --eval-data data/babylm/babylm-heldout.txt --eval-windows 500
./blooduck generate-bpe --model models/blooduck-bpe.bin \
  --bpe models/bpe2048.txt --prompt "Hello, how are you?" -n 60 --temp 0.5
./blooduck decide-bpe --context "geomind runs on the" \
  --option " cpu" --option " moon"   # episodic-memory grounded, abstains
./blooduck experiment decide-bpe     # fact-choice + continuation JSON
```

Use `*-bpe` commands for vocab!=256 models; byte and BPE commands
now guard vocab both ways and fail loudly on a mismatch.
decide-bpe shares byte decide's memory evidence/abstention
(fact choice 50/50 with memory vs 27/50 without at 16.78MB after
the 2026-12-28 word-boundary evidence fix; `experiment
decide-calib` sweeps memory weight x gate on dev/test fact sets —
defaults w=1.5, gate=0.8 saturate at 300/300 taught, stale memory
is fully trusted, conflicted memory cancels to chance).
Samples/limits in RESULTS.md — not a chatbot yet.

## codemix pure-code LM (2026-12-27)

Heuristic-learning test: a code-only context-mixing byte model
(n-gram + word experts in bounded hash tables, match/copy expert,
online logistic mixing — no neural net, build = one counting pass).
Equal-data build 16.9s, held-out 1.3647 nats/byte frozen sequential
(BPE neural 1.4801 windowed, 4,082s train); full 53.3MB build 112s,
held-out 1.1928. Size is the trade-off (207MB–1.16GB vs 18MB
checkpoint, corpus retained). Details/verdict in RESULTS.md.

```sh
./blooduck codemix --train-bytes 8388608 --save models/codemix-equal.cmix \
  --eval-data data/babylm/babylm-heldout.txt --eval-bytes 1048576
./blooduck codemix --scale XL \
  --eval-data data/babylm/babylm-heldout.txt --eval-bytes 1048576
./blooduck codemix --load models/codemix-equal.cmix \
  --generate 300 --prompt "Hello, how are you?" --temp 0.8
```
