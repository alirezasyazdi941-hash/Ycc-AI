# Internal tool registry (Build-Before-Buy) — all in-house, zero dependencies

| Tool | Version | Purpose | Interface | Tests |
|---|---|---|---|---|
| optim.js | 1.0.0 | Adam optimiser, seeded RNG, shuffle | `new Adam(size,{lr}).step(params,grads)`, `mulberry32(seed)` | used by all gradient tests |
| metrics.js | 1.0.0 | log-loss, Brier, accuracy, ECE | `binaryMetrics(probs,labels)` | ECE sanity test |
| calibrator.js | 1.0.0 | learned confidence (logistic regression, L2, early stopping, held-out adoption gate) | `fit(examples,opts)`, `predict(x)`, `bceLossAndGrad` | numeric gradient check, adoption test |
| learned-projection.js | 1.0.0 | trainable 256x256 projection, InfoNCE, Adam, rollback gate | `fit(train,val,opts)`, `project(x)`, `lossAndGrad` | numeric gradient check, synonym generalisation, rollback, persistence |
| learning.js | 1.0.0 | learning state + feedback/pair logs, JSON (de)serialisation | `LearningState` | round-trip test |
| trainer.js | 1.0.0 | builds datasets (feedback, supervised pairs, word-dropout), splits held-out docs, runs both trainers | `trainAgent(agent,opts)` | end-to-end test |

Permissions: no network, no credentials, no code execution beyond the page's own module scripts. Data stays in `localStorage`.
| generator.js | 1.0.0 | char-level MLP language model, Adam, sampling | `CharLM.train(text,opts)`, `gen(prompt,opts)`, `lossGrad` | numeric gradient check, memorisation + round-trip |
| idb.js | 1.0.0 | IndexedDB key-value store | `idbGet/idbSet/idbDelete` | browser only |
| llm-adapter.js | 1.0.0 | RAG prompt builder + WebLLM and OpenAI-compatible clients (optional, network only when you load a model) | `generateText(agent,q,{mode,client})`, `gatherEvidence`, `rememberExchange` | llm.test.js (fake client) |
