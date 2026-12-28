# Blooduck vs Duckling — same-level comparison (2026-12-28)

Scope per Mahdi: bring Blooduck only to Duckling's level for comparison, not beyond.
Duckling numbers are from the partial audit
(`~/workspace/goals/blooduck-research-architecture-proposal/hidden_files/audit-duckling.md`);
its core `model.py` was read and smoke-tested, learning machinery
(plasticity/sleep/storage) was NOT retrieved (private repo, GitHub 429) and is
labelled UNVERIFIED. No Duckling training/loss result exists in the audited
material, so no loss head-to-head against the original is possible.
A NumPy replica of the audited Duckling core equations was re-measured today
for forward speed only; it is not the original code and was not trained.

## Matched Blooduck run (today, this VM, shared/contended CPU)

Config chosen to match Duckling's parameter count: byte minGRU d=300, L=4,
k=128, vocab 256, seed 42 → **916,284 params** vs Duckling d=256 L=4
**917,504** (−0.13%). TinyShakespeare (1,115,394 B, last 10% held out),
Adam lr 0.003, batch 16 × seq 128, 500 steps = 1,024,000 bytes seen (~1 epoch).

- Held-out: 5.8876 → **1.7515 nats/byte** (500 windows, eval_after);
  in-run step-500 held-out 1.7028 (narrower window set); step 250: 1.8398.
- Train throughput: 748 byte/s wall (1,369 s in-run) under heavy parallel
  load (BPE stream + other agents on a 1.5-CPU shared cell); 1,356 byte/s by
  CPU time; step 250→500 segment 912 byte/s wall. Uncontended Phase-1
  reference (d192, 346k): ~2,480 byte/s wall.
- Forward bench: 1,762–1,850 byte/s; generation 1,765 byte/s (500 B, temp 0.8).
- Duckling-core replica (NumPy, 1 thread, same conditions, minutes apart):
  1,831–1,972 byte/s forward. Audit-era measurement: 0.386 ms/byte ≈ 2,590
  byte/s. Parity within noise; replica does ~7% more MAC/byte
  (852k vs ~797k: Duckling has an extra W_out matvec/layer, Blooduck has
  biases+RMSNorm and no W_out), so NumPy BLAS matvec is ~10% more
  MAC-efficient than Blood's hand-rolled matvec at this shape. Blood does
  NOT win on raw forward speed.
- Sample (seed 7, temp 0.8): Shakespeare-shaped, invented words, incoherent
  semantics — same honest read as before; 1 epoch at this scale is not a
  chatbot. Reference: smaller d192 model at 2,500 steps reached 1.625
  (200 windows); PPM-4 baseline 1.657. The matched model needs more steps,
  which is beyond the agreed same-level scope.

## Table

| | Duckling (audit) | Blooduck matched (today) |
|---|---|---|
| Core | byte minGRU d256 L4, +W_out/layer, no bias, no norm | byte minGRU d300 L4, biases+RMSNorm, no W_out, latent k128 |
| Params | 917,504 verified (README 2.17M refuted) | 916,284 |
| MAC/byte fwd | ~852k | ~797k |
| Held-out loss | none documented (UNVERIFIED) | 1.7515 nats/B @1.02MB seen, TinyShakespeare |
| Train throughput | unknown (sleep BPTT UNVERIFIED, sequential Python loop) | 748 B/s wall contended / 1,356 B/s CPU-time |
| Forward/generate | 2,590 B/s audit; replica 1,831–1,972 today | bench 1,762–1,850; gen 1,765 B/s today |
| Decoding | 75% PPM expert when attached (alpha=0.75, verified); UTF-8 mask, top-k/p, rep. penalty (verified) | pure neural; temp only — no UTF-8 mask/top-k/p/rep. penalty (Duckling ahead here) |
| Weights size | 3.67 MB f32 (heart.npz total UNVERIFIED) | 3.67 MB BTNS1; 11.0 MB BDUK1 with Adam state |
| Binary/deps | Python 3.11+ + NumPy (+textual/safetensors), TS web UI, Rust skeleton | single 1.09 MB Blood binary, caps Env/Fs/Stdio, no network |
| Startup | UNVERIFIED (python+numpy import alone ~136 ms wall today) | binary ~1 ms; +checkpoint load 82 ms (d192) / 198 ms (11 MB matched) wall contended |
| LOC | ~7,500 src + ~3,000 tests (estimate, enumerated part only) + TS/Rust | 9,644 total Blood (8,407 non-test incl. codemix/BPE/runtime; core+memory+stream+decide+agent+learn ≈ 2,900) + 1,237 tests, 47/47 passing (documented) |
| Episodic memory | SQLite/FTS5 (UNVERIFIED) | bounded hashed store, abstention; recall 48/50, abstain 20/20 (measured) |
| Plasticity | online RTRL top-layer + dopamine (interface verified, algorithm/results UNVERIFIED) | surprise gate + trust region + anchor leash; online learn measured (fact NLL 2.59→2.14, forgetting +0.061) |
| Sleep | BPTT + KL leash + AWR (UNVERIFIED) | replay+leash+rollback; continual retention 1.070 vs full-FT 4.059 (measured, synthetic) |
| Planning | tiny_world/SNN (UNVERIFIED), no latent planner documented | JEPA latent CEM planner 23/30 gridworld (measured); SIGReg/hierarchy/VL-decode negatives documented |
| Decide/agent | none documented (preference head-only update, verified) | decide 48/60 continuation, agent 18/18 intent, abstention, provenance (measured, scripted) |
| Stream/resume | state persistence claimed (UNVERIFIED) | bounded stream + checkpoint/resume + eval guard (measured, incl. real interruptions) |

## Verdict

At the same level, Blood gives parity, not speed: forward/generation speed
is a wash against Python+NumPy (BLAS matvec slightly more MAC-efficient),
and parameter/weight size is identical by construction. What Blood actually
buys is deployment shape — one 1.09 MB dependency-free binary with no
network capability, ~1 ms process start, and a checkpoint format with CRC —
plus, in Blooduck's case, mechanisms that are measured rather than claimed:
memory with abstention, bounded plasticity, sleep replay, latent planning,
decide/agent, resumable streaming, each with numbers and documented
negatives. Duckling's distinctive machinery (RTRL, sleep, dopamine) remains
unverified and it has no documented held-out loss, so "Blooduck is better
than Duckling" cannot be claimed on language quality; it can be claimed on
evidence and packaging. Duckling is ahead on generation safeguards
(UTF-8 masking, top-k/p, repetition penalty) and its PPM-blended decoding
is a pragmatic strength Blooduck's neural path does not replicate
(codemix is the separate code-model answer, 1.365 nats/B equal-data BabyLM
at 207 MB tables). Costs of Blood: pre-alpha toolchain (0.0.22 pinned),
hand-rolled gradients, slower iteration than Python, and training
throughput that is the binding constraint at this scale (~0.75–1.4k B/s
contended for 0.92M params).

Not done, per scope: no training beyond the matched 500-step run, no
Duckling replica training (its training algorithm is unverified, so a
replica loss would measure our guess, not Duckling), no GitHub push,
nothing to Eva. Checkpoint kept at /tmp/bd-match.bin (ephemeral).
