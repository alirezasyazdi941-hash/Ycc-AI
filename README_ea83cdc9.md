# YCCA × NeuroMem — Unified Cognitive Agent (v2, Alireza Yazdi)

A modular, local-first browser application that combines the YCCA cognitive control loop with NeuroMem's working, episodic and semantic memory model.

## What is combined

- **YCCA cognitive core:** query normalization, domain routing, safe arithmetic AST, BM25 knowledge retrieval, candidate ranking, feedback-based strategy estimates, confidence threshold and explicit abstention.
- **NeuroMem memory engine:** working memory, episodic encoding, similarity retrieval, importance/strength scoring, sleep-cycle consolidation and semantic summaries.
- **Unified feedback loop:** user feedback updates strategy statistics; confirmed answers can be stored as experiences; corrections update both the knowledge base and memory.
- **Local persistence:** versioned `localStorage` state, import/export JSON backup, and best-effort migration from the original `ycca0` and `neuromem_hash` localStorage keys.
- **No backend, API key, npm runtime dependency or language model required in the browser.**

## v2: gradient learning layer (in-house, no dependencies)

Two small components are trained with real gradients (weights, epochs, Adam, mini-batches, L2, early stopping):

1. **Confidence calibrator** (`calibrator.js`): logistic regression, features = raw confidence, strategy success estimate, strategy one-hot, domain. Labels = your ✓/✕ feedback. Adopted only if its held-out log-loss beats the hand-written formula.
2. **Retrieval projection** (`learned-projection.js`): `z = normalize(W·x)` on the 256-d hashed vector, `W` starts as the identity, trained with a contrastive InfoNCE loss on (query → fact) pairs: supervised pairs from your corrections/confirmed answers + self-supervised word-dropout queries. Adopted only if it improves retrieval on held-out documents; otherwise weights are rolled back.

Train from panel **06 / Gradient learning**. Minimums: calibrator ≥ 20 feedback samples (≥ 30 for validation); projection ≥ 12 documents for validation.

Fixes in v2: strategy priors are no longer discarded on first feedback; semantic memory shows one representative sentence (+ bounded `members`) instead of an ever-growing concatenation; flat layout imports work without folders.

## Files (flat, no folders)

`index.html styles.css main.js` · core: `cognitive-agent.js persistence.js benchmark.js text.js` · memory: `embedding.js memory-store.js` · retrieval/reasoning: `bm25.js decision-planner.js safe-calculator.js` · learning: `optim.js metrics.js calibrator.js learned-projection.js learning.js trainer.js` · tests: `core.test.js learning.test.js` · `TOOLS.md` registry.

## Run (v7: HTML only)

Just double-click `index.html` (works from `file://`, no server, no Python, no Node, no build). All code and styles are inlined in that single file; `ycca-scientist-enriched.json` is the optional data file to import. The other `.html` files are the standalone original prototypes and tools.

## Important technical boundaries

1. The default embedding is **deterministic lexical feature hashing with character n-grams**, not a pretrained semantic embedding model. Similarity is approximate and language understanding is limited.
2. BM25 is lexical retrieval, not generative RAG. The application selects stored text; it does not synthesize grounded prose with an LLM.
3. Monte Carlo ranking uses small Beta-like normal approximations over feedback counts. Its scores are heuristic and are not calibrated probabilities.
4. Sleep consolidation is a lightweight clustering/retention heuristic inspired by complementary learning systems, not a biologically faithful model.
5. Gradient-trained components learn from YOUR small dataset: validation sets are tiny and noisy (the report prints their size). A synthetic unit test shows the projection can learn synonyms, which proves the training code works, not that it will help on your data.
6. The benchmark uses synthetic data and is an engineering smoke test, not evidence of scientific superiority. Use independent, representative datasets for research claims.
7. Storage is browser-local and subject to browser quota/clearing. Export backups regularly when data matters.
8. No server-side Node.js execution or general-purpose autonomous agent is claimed.

## Data migration

On first launch, if the unified state is absent, the app attempts a best-effort import from the old YCCA key (`ycca0`) and NeuroMem hash key (`neuromem_hash`). Imported records are re-embedded with the current 256-dimensional feature hasher. The original keys are not deleted or modified. Export a JSON backup before clearing browser storage.

## Privacy

Questions, knowledge, feedback and memories stay in the current browser's local storage. The optional network embedding mode from the original NeuroMem prototype is intentionally not included in this merged offline-first edition.

## v3 (this update)

- **Bigger gradient layer:** hashed space 256 → **512**, so the trainable retrieval projection is **512×512 = 262,144 weights** (4×). Old 256-d saved vectors are re-embedded on load; old 256-d projection weights are discarded (retrain from panel 06).
- **Generator (`generator.js`):** a character-level neural LM (32-char context → 24-d embeddings → tanh(160) → softmax; ~130k parameters), trained from scratch with analytic gradients + Adam on `س: <query> / ج: <fact>` lines built from your knowledge and feedback pairs. Button "✎ تولید پاسخ" samples with temperature/top-k and marks output as *grounded* (matches a stored fact) or *free generation*. Train it from panel 06 ("آموزش مدل مولد").
- **Benchmark (`benchmark.js`):** 46 real facts (capitals, classic books) × 3 wordings; training uses wording #1 only, tests use wordings #2/#3 (held-out paraphrases). Compares BM25 / hashed n-gram / hashed+trained projection at pool sizes 46 / 1,046 / 5,046 (R@1, R@5, MRR, ms per query), plus generator accuracy and held-out perplexity. "Benchmark on my data" accepts `[{"q":"...","d":"...","a":"..."}]`.
- **IndexedDB (`idb.js`):** primary store for state (weights + vectors, no 5 MB quota). Falls back to `localStorage`, then legacy migration.

Measured in Node (seeded): at 5,046 documents R@5 = 0.76 (projection) vs 0.45 (BM25 / hash); at 1,046 R@1 = 0.53 vs 0.37 / 0.39. Generator: 100% on questions seen in training, **0% on unseen paraphrases**, ~8% on unseen facts — it memorises, it does not generalise at this data size. Corpus is templated, not a scientific benchmark.

## v4

Editing tools: ✕ next to every fact (also removes its training pairs and identical memories), collapsible list of training pairs with ✕, "↶ undo last feedback", and bulk add (one fact per line, or `question => fact` to also create a supervised pair).

## v5

Hybrid retrieval (BM25 + dense, RRF) and RAG generation with a copy cache: the generator is now grounded in a retrieved fact and abstains without evidence. See `ROADMAP.md` for the scientific assessment, limits and next steps.

## v6

Adds the **YNLC** transformer language core and a library-knowledge retrieval layer (all files stay flat in one folder):

- `ynlc.html` — YCCA Neural Language Core (small from-scratch transformer, exposes `window.YNLC`).
- `ynlc-rag.html` — same file plus a retrieval panel; loads `ycca-libs-pack.js` and `ynlc-retrieval.js`.
- `ynlc-retrieval.js` — `YNLC_RAG`: BM25 + character-trigram retrieval (Persian-normalised), `ask()` answers only from retrieved records and abstains below `minScore`. Model output is returned separately as an unverified `candidate`.
- `ycca-libs-pack.js` — verified fact records for 10 popular web libraries (pinned CDN versions).
- `ycca-tutorial.html` — Persian tutorial + live search demo.
- `ycca-scientist-enriched.json` — agent export (471 knowledge lines) loadable via `YNLC_RAG.addFromAgentExport` or the file picker in `ynlc-rag.html`.
- `retrieval.test.js` — tests for the retrieval layer.

Limit: YNLC's default context is 16 characters, so retrieved context never reaches the model; answers come from the records themselves. Raise `ctx` (≥256) and retrain before relying on model generation.

Panel **07 / Library knowledge** in `index.html` queries `YNLC_RAG` (abstains without evidence) and can copy the library records into the agent's explicit knowledge base (`agent.addKnowledge`), so BM25/hybrid retrieval and the generator can use them after retraining.

## v7 — text and opinion with a pretrained language model (panel 08)

- **`llm-adapter.js`**: RAG around a pretrained LLM. Evidence = hybrid retrieval over knowledge + recalled memories, numbered `[1] [2]` in the prompt. Three modes: *grounded answer* (abstains **without calling the model** when there is no evidence), *opinion/analysis* (summary, ≤3 reasons, counter-point; own inference marked «به نظر من»), *writing*.
- **Backends**: (1) **WebLLM** in the browser (WebGPU; Qwen2.5 1.5B/3B, Llama 3.2 1B, Gemma 2 2B; first load downloads ~1–2 GB, then browser-cached; module loaded from jsDelivr, pinned `@mlc-ai/web-llm@0.2.79`); (2) any **OpenAI-compatible endpoint** (e.g. Ollama `http://localhost:11434/v1`). API key is held in memory only; never put a paid key in a public static page — use your own proxy.
- **"Learning"**: model weights are NOT trained. Quality improves through your knowledge, memories and feedback: ✓ stores the exchange as a low-importance *episodic memory* (never as explicit knowledge), so generated text cannot silently pollute facts.
- Panel wiring: streaming, stop, history of last 4 turns, evidence viewer. Module sources (`llm-adapter.js`, `llm-ui.js`, …) are inlined, readable, inside `index.html`.
- **Honest limits**: small models are weak in Persian and can hallucinate in *opinion/writing* modes (output is labelled as model output, not fact); WebGPU required for in-browser mode (recent Chrome/Edge); images and video are not part of v7.
