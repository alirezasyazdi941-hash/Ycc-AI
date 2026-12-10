# Architecture and module contracts

```text
User query
  └─ CognitiveAgent
      ├─ Text normalization + attention tokens
      ├─ MemoryStore.recall() ── working / episodic / semantic memory
      ├─ SafeCalculator ──────── arithmetic-only recursive descent parser
      ├─ BM25 ────────────────── explicit knowledge retrieval
      ├─ DecisionPlanner ─────── feedback-weighted candidate utility
      ├─ Executive threshold ─── answer or abstain
      └─ Feedback ────────────── update strategy history + memory

Sleep cycle
  └─ MemoryStore.consolidate()
      ├─ decay episodic trace strength
      ├─ group similar experiences
      ├─ update semantic prototypes
      └─ retain salient episodic traces
```

## Boundaries between subsystems

- `MemoryStore` owns memory records and vectors; it does not decide answers.
- `searchBM25` only retrieves exact lexical evidence from the explicit knowledge base.
- `calculate` only parses arithmetic expressions; it cannot execute arbitrary JavaScript.
- `DecisionPlanner` ranks candidates from heuristic feedback counts. It does not generate candidate content.
- `CognitiveAgent` orchestrates the subsystems and emits a trace for every decision.
- `persistence` serializes versioned state and performs best-effort migration from the two source applications.
- `main.js` is presentation and event wiring only.

## Design choices

The original YCCA used 128-dimensional token hashing for episodic traces and the original NeuroMem used 256-dimensional word/character hashing. The merged engine standardizes on 256-dimensional normalized lexical features and re-embeds migrated text, avoiding incompatible vector dimensions. The optional remote E5 model from the NeuroMem prototype is intentionally omitted so that the merged baseline remains offline-capable and dependency-free.

## v2 learning layer

```text
Feedback (✓/✕, corrections) ─> LearningState.calibLog / pairLog
Train button ─> trainer.trainAgent
   ├─ LogisticCalibrator.fit  (held-out gate vs. hand formula) ─> used in CognitiveAgent.answer confidence
   └─ LearnedProjection.fit   (held-out gate, rollback)        ─> blended 50/50 with hashed cosine in MemoryStore.recall
```
Semantic memory: one representative text per concept + bounded `members`; old concatenated text is migrated on load.
