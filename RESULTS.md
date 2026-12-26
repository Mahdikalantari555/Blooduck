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
