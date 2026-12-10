# Scientific assessment and roadmap

## Measured status (v4 → v5)
| Component | Finding | Interpretation |
|---|---|---|
| Retrieval (hash n-gram + 512×512 projection) | pool 5,046: R@5 0.76 vs 0.45 (BM25 / hash) | real gain on unseen paraphrases; model is linear and sees only character co-occurrence |
| Plain char-LM generator (~130k params) | 100% on seen questions, 0% on unseen paraphrases | memorisation, not generalisation (capacity > information in 74 facts) |
| Confidence calibrator | not yet evaluated on real feedback | needs ≥300 labelled feedbacks before any claim |

## Fundamental limits
Hashing is not semantic; a linear projection cannot learn non-linear meaning; a fixed 32-char window cannot copy long evidence; the benchmark is templated; semantic memory uses naive cosine clustering.

## v5 (implemented)
- **Hybrid retrieval** (`retrieve.js`): BM25 + dense (hash, blended with the trained projection) fused with Reciprocal Rank Fusion.
- **RAG generation** (`generator.js: genCopy`, `agent.generate`): evidence is retrieved first; the LM decodes through a copy cache (mixture of p_LM and the next character of the retrieved document), so output is tied to a stored fact; abstains when no evidence. Without a trained LM it degrades to extractive output.
- Benchmark now includes the RRF method and RAG accuracy on unseen paraphrases / held-out facts.
- Measured (Node, seeded): pool 1,046 R@1 — BM25 0.37, hash 0.39, projection 0.53, **RRF 0.57** (R@5 1.00). RAG answer accuracy on unseen paraphrases and held-out facts: 100% over the 46-fact pool (retrieval is perfect at that size; it falls with retrieval as the pool grows).
- **Honest note:** RAG accuracy is bounded by retrieval accuracy; the LM contributes termination/format, not knowledge.

## Next (not implemented)
1. Subword (BPE) tokenizer for Persian; 2-layer non-linear residual projection; hard negatives in InfoNCE.
2. Evidence-conditioned LM trained on `doc + question → short answer` (span answers), plus abstention training with distractor documents.
3. Calibration: temperature scaling, reliability diagram, bootstrap CIs; claims only with ≥300 feedbacks.
4. Prioritised replay and adaptive clustering for memory.
5. Small transformer (Colab-trained, int8) only if ≥ tens of thousands of sentences are available.

## Evaluation protocol for claims
Train/val/test split with human-written paraphrases from several writers; R@1/5, MRR, nDCG; exact-match/F1; hallucination rate; ECE; held-out perplexity; ≥5 seeds, mean ± sd, significance tests; ablations per component; real user pairs plus a public Persian QA set.

## Scope limits
No language understanding is claimed; benchmark numbers are engineering checks, not proof of superiority; more parameters without more data only increase memorisation; storage is local only (no multi-device sync).
