# Blooduck — Status

Updated: 2026-12-26 (Phase 1 complete)

## Direction
Mahdi: build Blooduck from the NEW LeCun models/papers, not only old projects.
Centre = JEPA world model (SIGReg/LeJEPA, LeWorldModel two-loss, V-JEPA 2-AC latent
planning, H-JEPA hierarchy simplification, VL-JEPA embedding head, Platonic good views,
V-JEPA 2.1 dense prediction, LeCun 2022 module map). Duckling/RecaMem = supporting
components. Entirely in Blood 0.0.22. No GitHub push from builder; no Eva/Aram contact.

## Milestones
- [x] Blood 0.0.22 installed (official installer, SHA-256 verified), hello test/run pass
- [x] Core byte minGRU encoder (biases+RMSNorm, no W_out), manual BPTT, Adam, clip
- [x] Gradient checks: core CE, chunk-latent path, MLP, SIGReg — all pass (`blood test --release`, 9 tests)
- [x] Checkpoint BDUK1 + CRC-32, round-trip test; Adam state persisted
- [x] Episodic memory: bounded, abstaining, utility eviction, persistence; bound/abstention test
- [x] Online plasticity: surprise gate, plastic range, trust region, anchor leash
- [x] Sleep consolidation: replay + leash + rollback on held-out worsening
- [x] SIGReg (Epps-Pulley sketched) + collapse metrics (trace/effective rank/pair cos)
- [x] Gridworld env + action-conditioned world model + CEM latent planner
- [x] CLI: init/train/eval/generate/teach/recall/sleep/bench/info/env-train/env-plan/experiment/demo
- [x] Data: TinyShakespeare 1,115,394 B (public domain; sha256 in README), last 10% held out
- [x] Main training run: d=192 L=3 k=128, 346,368 params, batch16 seq128 lr0.003, 2500 steps
      (5.12M bytes, 2066s). Held-out 5.702 -> 1.625 nats/byte (200 windows), beats PPM-4 1.657.
- [x] Experiments: baselines, continual, jepa-views, sigreg-env (lambda sweep running),
      planning, memory-facts, hierarchy, vl-head (negative: decode CE 3.34 vs direct 1.51)
- [x] RESULTS.md final, clean-state verification: blood check ok, 9/9 tests, release build, demo reaches goal in 8 (oracle 8)

## Measured so far (seed 42)
- Blood matvec single-thread: 1.55–1.90 GMAC/s. Forward d128L3: 9,459 byte/s.
- Baselines held-out: unigram 3.348, PPM-4 1.657 nats/byte (first 20k), neural@250 steps 1.83–1.89.
- Continual (synthetic Markov domains, loss matrix in results/continual.json):
  full FT forgetting 0.817→4.059 on domain0; plasticity 0.817→2.210 with adaptation;
  replay+sleep 0.817→1.070 retention and 0.856 final-domain adaptation. Frozen never adapts.
- JEPA views: good-view retrieval 0.32 / cos 0.949 vs bad-view 0.10 / 0.386 vs none 0.10 / 0.068;
  held-out CE slightly worse with alignment (0.380 vs 0.342). Alignment arms ~2x encoder compute.
- Planning (600 steps, 30 eps): latent CEM no-SIGReg 23/30 mean20.6, SIGReg 20/30, random 4/30, greedy 14/30, oracle 6.87.
- SIGReg hurt planning at every lambda (0.01/0.1/1.0/projector) vs no-SIGReg 16/20 at 400 steps;
  no collapse without it here. Implemented + ablatable; planner default = measured best.
- Hierarchy slow predictor MSE 0.00083 ≈ persistence 0.00081 — no gain yet (negative).
- Memory facts: recall 48/50, abstention 20/20 on unknown queries (retrieval, not weight learning).

## Deviations / simplifications (documented)
- Blood instead of proposal's Python+NumPy (Mahdi directive); same architecture intent.
- Episodic store custom Blood store, not SQLite/FTS5; hashed n-gram keys + lexical overlap.
- H-JEPA: 2-level simplification (slow mean-latent predictor + subgoal cost), not joint
  hierarchical training. Slow level shows no gain yet.
- VL-JEPA decoder design is ours (paper does not specify Y-decoder); InfoNCE per paper ablation.
- Env observation: wall/agent/goal one-hot grids (192-d). Planner cost: dense latent distance.
- SIGReg quadrature nodes/weights: Epps-Pulley with Gaussian weight; exact LeJEPA weighting
  verified Epps-Pulley form; normalization convention differs from both papers (see below).

## Paper verification
- All verified from primary sources: LeJEPA arXiv:2511.08544, LeWM arXiv:2603.19312,
  V-JEPA 2 arXiv:2506.09985, V-JEPA 2.1 arXiv:2603.14482, H-JEPA arXiv:2610.06805
  (full technical paper, Oct 2026, AMI affiliation), VL-JEPA arXiv:2512.10942,
  Platonic arXiv:2610.39302, LeCun 2022 position paper.
- SIGReg caveat from verification: loss normalization conventions differ between LeJEPA
  (EP x batch N, (1-lambda)Lpred + lambda SIGReg, lambda=0.05) and LeWM (no N factor,
  Lpred + lambda SIGReg, lambda=0.1); our lambda sweep is in our own normalization.
  LeWM authors themselves report SIGReg can hurt in simple/low-intrinsic-dim envs
  (Two-Room) — consistent with our gridworld negative result.

## GitHub
- Phase 1 pushed 2026-12-26 to Mahdikalantari555/Blooduck main, commit 04a236c0ddcc8eb8ff8cdf802b8566a249a7797e (37 files: source, docs, results, data; checkpoint binary and build cache excluded). Future pushes need Mahdi's approval unless he grants standing permission.

## Increment 2026-12-26: stream + decide + GeoMind agent
- [x] `stream`: bounded-chunk online training (file read_at / stdin), LR decay,
      surprise gate, reservoir replay (1 batch pre-chunk + 1/8 updates),
      checkpoint+resume state, explosion rollback, held-out eval guard.
      ~3.5–4.1k byte/s; shift adaptation 7.84→0.95, retention 3.33 w/ replay
      vs 4.15 without (still poor absolute retention — honest negative).
- [x] `decide`: option ranking = −NLL/byte + 1.5×IDF memory evidence,
      margin/confidence/abstention. Continuation 48/60 (unigram 34/60),
      taught-fact 33/50 with memory vs 26/50 without; p50 35ms.
- [x] `agent` (GeoMind prototype): intent routing EN+FA, slot filling,
      allowlist+schema validation before action, grounded recall w/ source
      IDs, abstain/clarify, provenance log, persistent state, frozen core.
      18/18 intent, 12/12 slots, 2/2 abstention, 0 ungrounded, p95 8.7ms;
      env.plan turn 2.5s (world model trained in-turn; persist before prod).
- [x] Tests 19/19 (`blood test --release`), `blood check` ok. LOC 4,108 total.
- Next decisions for Mahdi: GeoMind real tools/schemas + domain data for
  streaming/teaching; learned router vs grammar; retention lever priority
  (lower stream LR vs bigger reservoir vs sleep cadence); fact-evidence
  calibration; persist world model for plan latency; GitHub push approval.

## Increment 2026-12-26: online learning during conversation
- [x] `agent --learn/--no-learn/--reset-learn`: OFF by default (consent),
      persisted setting + counters in agent state; ≤4 plastic steps/turn
      (hard cap 16), surprise gate, lr 0.01, trust cap, anchor leash to
      `<model>.anchor`, `<model>.prelearn` reset backup, probe-guard
      rollback (>0.05 nats), weights persist in checkpoint, `"learning"`
      object in every reply JSON. Local only, no network.
- [x] Measured (`experiment learn`): weights-only fact NLL 2.590→2.139,
      decide 4/10→8/10, restart-identical; held-out forgetting +0.061;
      poisoning flips targeted fact, global damage bounded (+0.045 more,
      0 rollbacks — cumulative drift is the limitation); +229ms p50/turn.
- [x] Tests 23/23. Architecture constraint (Mahdi): **NOT transformer-
      based** — minGRU/recurrent core + JEPA latent centre, no attention;
      JEPA must train well with little/small-web data (data-efficiency
      ablation in BabyLM increment). Future daily runs must respect this.

## Increment 2026-12-26: BabyLM bigger model (non-transformer, Blood-native)
- [x] Constraints recorded: NOT transformer-based (minGRU + JEPA, no
      attention); JEPA must prove small-data efficiency; zero Python
      dependency (shell prep `tools/prepare_babylm.sh`, hashes verified).
- [x] BabyLM-2026-Strict-Small downloaded (HF, MIT, 52MB, gitignored):
      childes/gutenberg/open_subtitles/simple_wiki/bnc_spoken/switchboard;
      held-out last-2% per file; 53.3MB interleaved mix.
- [x] Bigger model d320 L4 k128 = 1,028,544 params,
      `models/blooduck-babylm.bin` (Phase 1 checkpoint untouched);
      byte-level retained, BPE trade-off documented.
- [x] Data-efficiency ablation: CE+JEPA-aux WORSE than CE-only at
      196K/327K/589K bytes (2.97/2.94/2.88 vs 2.81/3.09/2.78) — honest
      negative; main run CE-only, `--jepa-aux` available for retest.
- [x] Main stream: 2,093,056 bytes, 2,048 updates, 1,915s, 1,093 B/s;
      held-out 5.572→1.967 (Shakespeare model same eval 2.625);
      resume via `models/babylm.state` offset 2,097,152.
- [x] Chat samples verbatim in RESULTS: format/words learned, semantics
      incoherent — not a chatbot yet. Tests 23/23, LOC 4,724.
- Next: continue BabyLM stream (daily), BPE tokenizer increment,
      JEPA-aux retest at lower weight/LR, dialogue-format fine-tune.

## Increment 2026-12-26: bloodtensor runtime integration
- [x] Vendored bloodtensor (kernels/tensor/module + tests) into
      src/runtime_*.blood; adapter runtime_model.blood (RtTrainer,
      rt_mlp, rt_decode_step). Blood-native, zero Python, no
      transformer/attention. Added OP_TANH, fused OP_BD_MINGRU (exact
      Blooduck layer math), Tape.add_grad, transpose-free matmul
      backward, multi-buffer pool, offset acc4 matvec.
- [x] Gates: tape vs hand loss/grads/latent/MLP/decode <1e-4;
      trajectory identical (3.2097/3.0102); BTNS1 round-trip exact;
      tests 37/37.
- [x] Benchmark gate negative: batched tape ~2.5x slower (stream
      1,548 vs 3,871 B/s). Hybrid shipped: batch>=2 train/stream/
      sleep = hand BPTT; batch=1 online/teach/learn, JEPA-aux stream
      (tape predictor + fused SIGReg), decode/decide = runtime.
      Decode generate 7,108 vs 5,288 B/s; decide 5.2 vs 7.2 ms;
      hybrid stream 3,880 B/s; binary 761->867KB.
- [x] BTNS1 convert CLI + load auto-detect; BDUK1 default unchanged;
      trained checkpoints untouched. No GitHub push (needs Mahdi).
- Next: parallel backward / batched-kernel work if tape training is
  to replace hand BPTT; BPE increment; continue BabyLM stream.
