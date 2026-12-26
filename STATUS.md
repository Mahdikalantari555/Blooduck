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
