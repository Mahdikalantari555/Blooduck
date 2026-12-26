# Blooduck 🦆🩸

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
