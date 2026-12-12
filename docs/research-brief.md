# Research Brief: Cache-Preserving, Constraint-Safe Context Compaction for Long-Horizon Agents

## 1. Context & Problem Statement

### The Context

Modern LLM agents (coding assistants, autonomous researchers, multi-step tool-use systems) routinely execute 30 to 100+ turns per task, accumulating tens of thousands of tokens in tool outputs, stack traces, and intermediate reasoning. Even when a model's context window can technically hold the entire history, running uncompacted trajectories hits two walls: linearly escalating inference costs and context rot (monotonic degradation in reasoning accuracy as distractors accumulate).

To manage this, production agent frameworks rely on rolling summarization—periodically asking an LLM to compress older turns into a shorter text summary.

### The Core Problem

Rolling summarization creates a severe, under-studied tension between inference systems efficiency and semantic reliability:

1. **Systems Failure (Prefix Cache Invalidation):** Modern serving engines (vLLM, SGLang, and commercial prompt-caching APIs) rely on immutable prompt prefixes to reuse KV caches across turns. Every time an agent summarizes turns $1 \dots k$ and rewrites the prompt prefix, it alters the prefix hash and invalidates the entire cached KV state. The system pays for a full prefill recomputation just to save tokens—spiking Time-to-First-Token (TTFT) and eroding cost savings.
2. **Semantic Failure (Silent Constraint Loss):** Natural-language summarization is lossy without formal bounds. Critical invariants—exact variable names, file paths, negative results ("Approach A failed because of X"), or user-specified rules—quietly vanish during compaction. Agents then fall into repetitive failure loops or violate earlier constraints.

## 2. Research Objective & Core Contribution

**Goal:** Design a Prefix-Stable, Constraint-Preserving Compaction Framework that lets long-horizon agents bound their context length while preserving high KV cache hit rates and preventing silent constraint loss.

The method rests on two coupled components:

- **Prefix-Stable Compaction Protocol (Systems Layer):** Instead of mutating the prompt prefix on every summary step, partition the agent's context into an immutable cached prefix (system instructions, static task/repo context, and frozen epoch checkpoints) and an append-only working tail. Compaction happens at aligned epoch boundaries rather than continuously, keeping the prefix hash stable across turns and aligning memory blocks with KV cache page boundaries.
- **Active Invariant Ledger & Verifier (Semantic Layer):** Treat compaction as a constrained compression problem rather than free-form summarization. Maintain a lightweight, structured ledger of active invariants (hard constraints, verified facts, symbol tables, and failed tool paths). Before committing a compacted checkpoint, run a fast verification pass (rule-based diff + lightweight model check) to confirm zero active constraints were dropped.

## 3. What Success Looks Like

To clear the bar at a top venue (NeurIPS, ACL, EMNLP, or MLSys), your results should demonstrate Pareto dominance across both systems and accuracy metrics:

- **Systems Efficiency:** Achieve an 80%+ KV cache hit rate across long trajectories (compared to ~20–40% for naive rolling summarization) and reduce cumulative prefill latency (TTFT) by 2x–4x at matched token budgets.
- **Task Accuracy:** Match or outperform uncompacted full-history baselines (by mitigating context rot) while beating naive rolling summarization by +5–15% on multi-turn tasks.
- **Constraint Fidelity:** Reduce measurable constraint-violation rates and "forgotten failed-path" loops by >50% compared to standard text summarization.
- **Reproducibility:** Deliver a clean, open-source evaluation harness that runs on a single 24GB GPU or Apple Silicon machine, making it easy for reviewers and other labs to verify.

## 4. Experimental Plan

### Hardware & Serving Stack (Single 24GB GPU / Apple Silicon)

- **Models:** Open 7B–14B instruction/coding models (e.g., Qwen2.5-Coder-7B/14B, Llama-3.1-8B) so you can run full local inference and log exact internal cache metrics.
- **Serving Engine:** vLLM or SGLang with Automatic Prefix Caching enabled (or MLX on Apple Silicon) to measure exact prefix cache hit rates, prefill latency (TTFT), and total prefill FLOPs/tokens.
- **Benchmarks:**
  - SWE-bench Lite (subset of multi-file debugging tasks) or τ-bench (multi-turn tool-use with strict policy constraints).
  - Custom Diagnostic Benchmark: A controlled synthetic long-horizon task with injected constraints and dead-end paths at turns 5, 15, and 30, allowing exact automated measurement of Constraint Retention Rate.

### Core Experiments & Ablations

| Experiment | What You Compare | What It Proves |
| --- | --- | --- |
| 1. Main Benchmark | Full History vs. Sliding Window vs. Naive Rolling Summary vs. Your Method | Plots the Pareto frontier: Task Success Rate vs. Total Prefill Compute / TTFT. |
| 2. Compaction Cadence Sweep | Compacting every N = 5, 10, 20 turns vs. dynamic/threshold-triggered compaction | Maps the exact trade-off between cache invalidation cost and context-rot degradation. |
| 3. Component Ablation | Full Method vs. No Verifier vs. No Prefix-Stability vs. Rule-only Invariant Extraction | Isolates how much gain comes from the systems layer (cache) vs. the semantic layer (ledger/verifier). |
| 4. Failure Taxonomy | Manual/automated audit of failed trajectories across all baselines | Proves why baselines fail (constraint drop, looping, rot) and shows your method directly eliminates those failure modes. |

## 5. Contingency & Pivot Plans (If Someone Scoops You)

In a fast-moving area, another lab may publish a related paper while you are mid-experiment. Because your setup sits at the intersection of agents and serving systems, you have four clean, high-value pivots that reuse 80% of your codebase:

1. **If someone solves prefix-stable compaction for single agents → Pivot to Multi-Agent Shared Prefix Compaction.**
   - *New Angle:* When a planner spawns 3–5 sub-agents (coding, testing, searching), naive compaction thrashes the shared KV cache tree. Formulate a tree-aware shared compaction protocol that maximizes cross-agent prefix reuse.
2. **If someone solves text-level cache preservation → Pivot to Adaptive Compaction Scheduling (Online Optimization).**
   - *New Angle:* Frame when and what to compact as a decision-theoretic / bandit problem—dynamically balancing the known marginal cost of a KV cache miss against the predicted risk of context rot on the next turn.
3. **If serving engines natively add non-contiguous KV caching → Pivot to the Semantic Layer (Formal Constraint-Preserving Compaction & Benchmark).**
   - *New Angle:* Even if cache invalidation becomes free, silent constraint loss remains unsolved. Turn your diagnostic suite into the definitive Constraint Decay Benchmark and focus the paper on verifiable, zero-loss invariant compression.
4. **If a major lab releases a proprietary closed-source compaction model → Pivot to Training-Free / Lightweight Open-Model Generalization.**
   - *New Angle:* Show that a lightweight, model-agnostic orchestration layer + invariant verifier on open 7B–14B models matches or beats frontier compaction heuristics at a fraction of the serving cost.
