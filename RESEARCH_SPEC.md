# Research Spec: Prefix-Stable, Constraint-Safe Context Compaction for Long-Horizon Agents

## 1. Project Overview & Core Thesis

- **Target Venues:** NeurIPS, ACL, EMNLP, or MLSys (3–6 month timeline)
- **Hardware Target:** Local setup (Apple Silicon / MLX) or 1x consumer/cloud GPU (up to 24GB VRAM, vLLM / SGLang)

**Core Thesis:**
Waiting until 80–90% context capacity to summarize (e.g., Copilot-style) causes context rot, while naive frequent summarization causes KV cache thrashing by mutating the prompt prefix. By structuring agent memory as frozen, append-only epoch checkpoints paired with a verifiable Active Constraint Ledger, we can compact earlier (preventing context rot) while preserving high KV cache hit rates—without requiring extra background GPUs or model retraining.

## 2. Problem Statement

Long-horizon agents (30–100+ turns) face two coupled failures when using standard rolling summarization:

1. **Systems Failure (Prefix Cache Invalidation):**
   - Serving engines (vLLM PagedAttention, SGLang RadixAttention, MLX, commercial prompt-caching APIs) index KV caches via chained prefix hashes.
   - Rewriting turns $1 \dots k$ into a new summary alters the prefix hash and shifts RoPE positions for all subsequent tokens.
   - **Impact:** A single prefix mutation invalidates 100% of downstream cached blocks, triggering full prefill recomputation, spiking Time-to-First-Token (TTFT), and erasing token cost savings.
2. **Semantic Failure (Silent Constraint Loss & Contradictions):**
   - Free-form LLM summarization is unpredictably lossy. Hard invariants (file paths, variable names, user rules, and negative results like "Approach A failed because of X") quietly vanish.
   - **Impact:** Agents fall into repetitive failure loops or violate earlier constraints.

## 3. Related Work & Novelty Wedge (2026 Landscape)

| Baseline / Paper (2026) | Mechanism | Limitation / Our Differentiation |
| --- | --- | --- |
| SmoothAgent (arXiv:2607.00151) | Async lookahead pre-computes summarized KV cache in background. | Hides latency by burning extra GPU compute; ignores constraint loss. We eliminate redundant prefill with zero extra GPUs. |
| CARTA (arXiv:2612.14381) | Multi-session admission + prefix-aware tool-result masking. | Serving-throughput focus; does not solve single-trajectory semantic summarization or constraint fidelity. |
| CWL / Structured Eviction (arXiv:2606.11213) | Episode dependency graph + deterministic eviction of closed episodes. | Evicting raw episodes forces re-exploration; we use verified, compact semantic checkpoints. |
| KV-Streams / Online KV Compaction | Compacts directly in KV-tensor space. | Requires engine/model-internal modifications; ours works on unmodified black-box/open serving engines. |

## 4. Proposed Methodology

### A. Systems Layer: Frozen Append-Only Epoch Checkpoints

Never mutate an earlier checkpoint once written. Partition the prompt into an immutable cached prefix and an append-only working tail:

- **Epoch 1 (Turns 1–10):** `[System] + [Turns 1–10]`
- **Compact Epoch 1:** Summarize only Turns 1–10 into `[Checkpoint 1]`. Freeze it.
- **Epoch 2 (Turns 11–20):** `[System] + [Checkpoint 1] + [Turns 11–20]`
- **Compact Epoch 2:** Summarize only Turns 11–20 into `[Checkpoint 2]`. Do not touch `[Checkpoint 1]`.
- **Epoch 3 (Turns 21–30):** `[System] + [Checkpoint 1] + [Checkpoint 2] + [Turns 21–30]`

**Result:** `[System] + [Checkpoint 1]` remains 100% cached for the rest of the session. Only the newest checkpoint incurs a one-time prefill cost.

### B. Semantic Layer: Active Constraint Ledger & Verifier

- Maintain a lightweight, structured ledger of active invariants: `hard_constraints`, `verified_facts`, `symbol_table`, and `failed_paths`.
- **Contradiction Resolution:** Because earlier checkpoints are frozen, if Turn 15 overrides a decision in `[Checkpoint 1]`, `[Checkpoint 2]` records an explicit `OVERRIDE` delta, and the Active Constraint Ledger (appended at the tail) resolves the current ground truth.
- **Verification Gate:** Before committing a checkpoint, run a fast diff/verifier pass (rule-based extraction + lightweight LLM check) to confirm zero active constraints were dropped.

### C. Compaction Triggers (Ablation Axis)

Compare **Fixed-Turn Epochs** (every $N \in \{5, 10, 20\}$ turns) against **Semantic-Boundary Epochs** (compacting only when a sub-task or debugging loop closes).

## 5. Success Metrics (Pareto Frontier)

Every experiment must log and compare four metrics:

1. **KV Cache Hit Rate (%):** `cached_tokens / total_prompt_tokens` (Target: 80%+ vs. ~20–40% for naive rolling summary).
2. **Prefill Latency (TTFT in ms):** Cumulative and p95 Time-to-First-Token (Target: 2x–4x reduction vs. naive rolling summary).
3. **Task Success Rate (%):** End-to-end pass rate on multi-turn agent benchmarks (Target: match/beat full-history; +5–15% over rolling summary).
4. **Constraint Retention Rate (%):** Automated audit of active constraints preserved and dead-end loops avoided (Target: >50% reduction in constraint violations).

## 6. Repository Architecture

```text
prefix-stable-compaction/
├── RESEARCH_SPEC.md          # This file (master context for human + agent)
├── LAB_NOTES.md              # Chronological experiment log (date, commit, flags, observations)
├── requirements.txt
├── src/
│   ├── engine.py             # OpenAI-compatible client for local vLLM / SGLang / MLX
│   ├── strategies/
│   │   ├── append_only.py    # Baseline 1: Uncompacted full history
│   │   ├── rolling_sum.py    # Baseline 2: Naive rolling summarization
│   │   ├── sliding_win.py    # Baseline 3: Fixed sliding window truncation
│   │   └── epoch_frozen.py   # Proposed: Frozen append-only checkpoints
│   ├── ledger.py             # Active Constraint Ledger + contradiction resolver + verifier
│   └── logger.py             # Logs per-turn telemetry to SQLite / JSONL
├── benchmarks/
│   └── synthetic_20turn.json # Controlled 20-turn trace with injected constraints & dead-ends
├── scripts/
│   ├── run_experiment.py     # Main CLI runner
│   └── plot_results.py       # Generates Pareto plots (TTFT vs. Accuracy, Cache Hit vs. Turn)
└── results/                  # Raw JSONL/SQLite logs and generated figures
```

## 7. Execution Roadmap

- [ ] **Phase 1 (Weeks 1–2) — Telemetry & Failure Reproduction:**
  - Set up local vLLM (`--enable-prefix-caching`) or MLX server with a 7B–14B model.
  - Build `logger.py` and verify `cached_tokens` increases on append-only turns.
  - Run `append_only.py` vs. `rolling_sum.py` on `synthetic_20turn.json` and plot the TTFT spike + cache hit crash (Paper Figure 1).
- [ ] **Phase 2 (Weeks 3–6) — Core Method & Ledger:**
  - Implement `epoch_frozen.py` and `ledger.py` (including `OVERRIDE` handling and verification gate).
  - Validate on synthetic 30–50 turn trajectories with injected constraint shifts.
- [ ] **Phase 3 (Weeks 7–14) — Real Benchmarks & Ablations:**
  - Evaluate on SWE-bench Lite (subset) and/or τ-bench.
  - Run cadence sweep ($N = 5, 10, 20$ vs. semantic boundary) and component ablations (No Verifier, No Prefix-Stability).
- [ ] **Phase 4 (Weeks 15–20) — Paper Writing & Open-Source Release:**
  - Draft paper, finalize Pareto plots, and package reproducible harness.

## 8. Co-Pilot Operating Rules (For AI Coding Agent)

When collaborating on this repository, follow these strict engineering and research rules:

1. Always use `python3` for all script execution and virtual environment commands.
2. **Real Telemetry Only:** Never mock or fabricate `cached_tokens`, `prompt_tokens`, or `ttft_ms`. If the local serving engine does not return cache metrics in the API response, stop and fix the server flags or client parsing before proceeding.
3. **Pragmatic, Lightweight Stack:** Prefer SQLite/JSONL, standard `httpx`/`openai` clients, and simple Python modules over heavy frameworks. Keep every strategy (`append_only`, `rolling_sum`, `epoch_frozen`) implementing a single shared interface so benchmarks are apples-to-apples.
4. **Update `LAB_NOTES.md` After Every Run:** Whenever an experiment completes, append an entry with the date, git commit hash, exact model/quantization, serving flags, and a 2-sentence takeaway.
5. **Reproducibility First:** Seed all synthetic generators, save raw prompts/responses to `results/`, and keep plotting scripts decoupled from experiment execution.
6. **Current Immediate Task:** Start at Phase 1—scaffold the repository, build `src/engine.py` and `src/logger.py`, and verify local prefix cache hit telemetry before implementing any compaction logic.
