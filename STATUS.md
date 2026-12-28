# Blooduck — Status

> **CLOSED / ARCHIVED 2026-12-28 by Mahdi's direction.** Blooduck was a
> proof of concept of Blood's power; the proof is complete. See
> FINAL_REPORT.md for the final verdict. Continuous/daily work stopped.
> Last GitHub push `b78b5c8`; this banner and the final report are not
> pushed unless Mahdi approves. Nothing sent to Eva.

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

## Increment 2026-12-27: BabyLM stream doubled (daily run 1)
- [x] Continued resumable BabyLM stream +2,093,056 bytes (total seen
      4,186,112 = ~7.9% of 53.3MB mix; offset 4,194,304, chunk 64/64
      planned). Same config/schedule: d320 L4 k128, seq128 batch8,
      lr0 0.0015 inverse-sqrt decay on cumulative bytes_seen (actual
      lr 0.000853→0.000663), reservoir replay, eval guard, checkpoint
      every 4 chunks. No code change; `blood check` ok, tests 37/37
      before training.
- [x] Held-out (BabyLM tail, 500 windows, same eval as 2026-12-26):
      **1.9674 → 1.7823 nats/byte** (bpb 2.838→2.571, ppl 7.15→5.94).
      Eval-guard slice (60 windows): 1.7085 → 1.5714. 0 rollbacks.
- [x] Interruption handled: main stream process was SIGTERM-killed at
      chunk 62/64 after 1,855s; checkpoint+state at chunk 60 were
      intact and the remaining 4 chunks resumed cleanly (reservoir
      empty on each resume, so chunks 61/63 had replay=0 — minor,
      logged). Pre-run checkpoint backup:
      models/blooduck-babylm-20261226.bin.bak (sha256 6c82adc2…).
      New checkpoint sha256 21f30c1c…; log
      results/stream-babylm-20261227.log.
- [x] Chat samples still incoherent (verbatim in RESULTS.md): more
      real words/shapes, semantics not there — not a chatbot yet.
- Throughput ~1,087 byte/s ⇒ remaining ~49.1MB ≈ 12.5h; at 2MiB/day
  ~24 more daily runs for one pass. Next levers unchanged: BPE
  tokenizer increment, JEPA-aux retest at lower weight, dialogue
  fine-tune; throughput (parallel/batched kernels) is the multiplier.
- No GitHub push, nothing sent to Eva (Mahdi hold still in force).

## Increment 2026-12-27 evening: BPE vocab 2048 (autonomy run)
- [x] Byte-level BPE in Blood (byte-fallback, deterministic merges,
      tied embedding/head, BDUK2 checkpoint; BDUK1 unchanged).
      CLI bpe-train/stream-bpe/generate-bpe/decide-bpe. Tests 40/40.
- [x] JEPA-aux retest 0.02 at 512KB: 1.9376 vs CE 1.9327 nats/byte,
      1.75x slower — negative stands, main run CE-only.
- [x] Main BPE stream from scratch: 8,388,608 bytes (2x byte model
      seen), 1,521,856 params, 2,055 B/s (1.89x byte), held-out
      **1.4801 nats/byte** (500 token-windows; slice not identical
      to byte eval) vs byte 1.7823. Resumable offset 8,388,608.
- [x] Samples still incoherent — not a chatbot (verbatim RESULTS.md).
- Next: continue BPE stream toward full mix pass (~45MB left
  ~6.1h at 2,055 B/s), vocab guards for byte-only commands,
  memory evidence in decide-bpe, dialogue fine-tune later.
- No GitHub push, nothing to Eva (holds still in force).

## Increment 2026-12-27: codemix pure-code LM (heuristic-learning test)
- [x] `src/codemix.blood` + `blooduck codemix` CLI + 4 tests (44/44):
      n-gram orders 0..8 + word/word2 experts in bounded packed hash
      tables, Witten-Bell chain, match/copy expert, online logistic
      mixing (48 bucketed weights, fitted prequentially, disclosed).
      No neural net; build = one counting pass. Save/load CMIX1.
- [x] Dev-tuned only (dev = mix[8.39MB..8.65MB]); prob-clamp bug from
      eviction-inconsistent counts found/fixed, pre-clamp numbers
      discarded. Equal-data (8,388,608 B) build 16.9s vs BPE neural
      4,082s; held-out first 1MiB sequential frozen **1.3647**,
      adaptive 1.1954 nats/byte (BPE neural 1.4801 windowed protocol).
- [x] Full 53.3MB scale XL build 112.4s; held-out frozen **1.1928**,
      adaptive 1.1145; eval ~0.57–0.63M B/s. Size is the loss:
      207MB disk equal / 1.16GB serialized full, corpus retained,
      vs 18MB neural checkpoint. Hybrid w/ byte neural: dev gain
      (w=0.10) did not transfer to held-out slice.
- [x] Checkpoints untouched (md5 verified), no GitHub push, nothing
      to Eva. Details + samples + verdict in RESULTS.md codemix.

## Increment 2026-12-28: decide-bpe grounding + BPE stream to 12.06MB
- [x] decide-bpe shares byte decide exactly (memory_evidence +
      rank_decision extracted): episodic-memory evidence, margin/
      confidence/OOD abstention, --memory/--no-memory flags.
      Evidence-semantics fix: topical episode not stating the option
      no longer inflates it (" moon" beat taught " cpu" before).
      Fact choice: BPE 38->47/50 with memory (26-28/50 without),
      byte 33->40/50. Continuation ranking weak 31-33/60 (cold
      context/boundary; did not improve with lower loss).
- [x] Vocab guards both ways (byte cmds reject vocab!=256, BPE cmds
      reject merges mismatch) — previously silent garbage.
      experiment decide-bpe added; tests 47/47, blood check ok.
- [x] BPE stream resumed 8.39MB -> 12.06MB seen (chunk 46/64 of the
      planned doubling; VM restart killed chunk 43, resumed from
      chunk-42 checkpoint; host slowed to ~767 B/s so stopped at a
      checkpoint, resumable with --max-bytes 4718592).
      Held-out **1.4801 -> 1.3634 nats/byte** (500 token-windows,
      same protocol). Samples still incoherent — not a chatbot.
- Next: finish stream doubling when host speed recovers, dialogue
  fine-tune, codemix-size work. No GitHub push, nothing to Eva.

## Increment 2026-12-28: GeoMind irrigation v2 partial observation
- [x] Side project ~/workspace/geomind-irrigation: policy no longer sees
      true depletion — FAO balance model (TAW est x0.82-1.22, ET bias
      x0.85-1.15) + biased/noisy soil probe (bias +-0.12 TAW, sd 0.05)
      + optional NDVI trigger/assimilation (Ks inversion, 5d revisit).
      Arms m1-m4 each retuned on train, same budget/seed; NDVI gain
      swept on train (0.2). Advice cites uncertainty, abstains >0.25 TAW.
      Tests 8/8, blood check ok, v1 oracle numbers reproduced exactly.
- [x] Held-out $/ha same/shifted: oracle 1751/1825; m1 probe+balance
      1743/1795 (est RMSE .053/.055); m2 +trigger 1741/1810; m3 +assim
      1752/1807 but RMSE worse (.058/.061 — stress-lag inversion biased);
      m4 1745/1806; MLP noisy 1497/1652; fixed noisy 1708/1772.
      Honest: NDVI still has not earned its place at this probe quality;
      partial obs costs only ~$8-30/ha after retuning.
- Next: harsher sensing (probe dropout/drift/none) + stress-state
  assimilation; BPE stream resume when host speed recovers.
  No GitHub push, nothing to Eva.

## Increment 2026-12-28: Seed-Duck (policy genome population + canal auction)
- [x] New side prototype ~/workspace/seed-duck (Blood, tests 4/4):
      12 fields share a canal cap; each duck = 9-param genome bidding
      urgency^2 x Ky x value; population of 24 bred over 240 gens
      (2,880 village-seasons) under selfish / cooperative / mixed
      fitness vs global hill-climbed genome (11,526 seasons/alloc).
- [x] Findings: selfish selection evolves shouty ducks (bid_k->2.8,
      thr->0.30, tragedy of commons); cooperative/mixed fitness
      repairs worst-field; diversity itself did NOT beat best-genome
      clone (clean negative); population does not beat tuned genome
      at home (held-out 1743-1761 vs 1802-1808 $/ha synthetic).
- [x] Surprise: fixed genome + AUCTION transfers best to new village
      under shifted weather ($1639, +144 over equal-share, beats all
      tuned arms); auction hurts slightly at home normal years.
      Negotiation pays under scarcity + unfamiliarity.
- No GitHub push, nothing to Eva.

## Increment 2026-12-28: Dreaming duck (counterfactual sleep)
- [x] seed-duck `dream` / `dream-low` modes (Blood, tests 5/5):
      tune genome inside counterfactual edits of experienced
      seasons (drought/heatwave/late-rain/deluge) vs plain tuning
      vs generic domain randomization, equal 17,280 village-seasons
      per arm per seed, 5 seeds, eval held/shifted/extreme/
      extreme+new-village (12yr each). Toy world, duck side only.
- [x] 6 experienced seasons: dream does NOT beat plain (held 1803
      vs 1815, shifted 1294 vs 1301); budget saturated. Dreams-only
      matches/beats real at home (1815/1308/823).
- [x] 2 experienced seasons: dream beats plain at home everywhere
      (1805 vs 1794 held, 1298 vs 1282 shifted, 820 vs 811 extreme)
      — sleep is a low-experience multiplier. Generic randomization
      higher at home but worse worst-field and uses shift knowledge.
- [x] Negative: extreme+new village dream/generic (~990) lose to
      plain (1033 low) and fixed genome (1019 at 6-season tuning):
      village-scarcity overfit. Equity objective (reward+0.35*worst)
      keeps gains, lifts worst-field. Details seed-duck README.
- No GitHub push, nothing to Eva.

## Increment 2026-12-28: BPE stream doubling completed to 16.78MB
- [x] Resumed stream-bpe chunk 47-64 (+4,718,592 B, total seen
      16,777,211 = 31.5% of 53.3MB mix, offset 16,777,216), same
      config (d320 L4 vocab2048 tied, seq128 batch8, lr0 0.002
      inverse-sqrt decay-bytes 2M, reservoir replay). Tests 47/47 +
      blood check ok before training; pre-run backup
      models/blooduck-bpe-20261228-pre.bin.bak (sha256 1ced0569...),
      new checkpoint sha256 5e051bf2... Log
      results/stream-bpe-20261228b.log.
- [x] Held-out (identical 500 token-window protocol):
      **1.3634 -> 1.3032 nats/byte** (4.4506 nats/token, bpb 1.880,
      byte-ppl 3.68); train EMA 4.994 -> 4.644 nats/token, lr
      0.000747 -> 0.000653, 0 rollbacks, 1,586 updates, 3,151s.
      Throughput 1,498 B/s avg (2,262 first chunk, ~1,070-1,500
      under parallel-work contention; 2,055 at full host speed).
- [x] Honest negatives: samples still incoherent/invented words,
      questions unanswered — not a chatbot (verbatim RESULTS.md).
      decide-bpe did NOT improve with lower loss: fact choice
      47 -> 44/50 with memory, 28 -> 27/50 without, continuation
      31 -> 32/60. Memory-evidence calibration vs a sharpening
      model prior is the open lever, not more bytes alone.
- Next: continue stream toward full pass (34.84MB left; ~4.7h at
      2,055 B/s, ~6.5h at contended 1,498 B/s), decide evidence
      calibration, dialogue fine-tune later, codemix-size work.
  No GitHub push, nothing to Eva.

## Increment 2026-12-28: decide-calib (evidence matching fix)
- [x] New `experiment decide-calib`: analytic w x gate sweep, dev
      n=300 seed1001 / test n=300 seed2002, taught/stale/conflict
      conditions, pre-registered selection rule. Root cause of the
      47->44/50 fact-choice drop was NOT prior sharpening: substring
      evidence matching let "ada" match "ada1" episodes (wrong option
      got full 1.5 evidence; other-entity leak ~0.80 past the gate).
- [x] Fix: `contains_word` boundary matching (tokens, df, option),
      `--memory-gate` parameter (default 0.8), IDF hoist
      O(E^2*T)->O(E*T). Tests 50/50, blood check ok, agent exp
      unchanged except timings. Defaults w=1.5/gate=0.8 kept:
      calibration shows they saturate.
- [x] Test taught 300/300 at 8.39/12.06/16.78MB checkpoints;
      stale 0/300 (full-trust cost), conflict = chance level
      (supersede is the fix, not w); dev w* 1.0/1.0/1.5 (saturation
      point drifts up as prior sharpens). decide-bpe A/B same
      checkpoint: fact 44/50 -> 50/50, without-memory and
      continuation unchanged. 5,001-episode decide latency 16.4ms.
- Next: supersede semantics, stale detection, continuation ranking,
  BPE stream continuation. No GitHub push, nothing to Eva.
