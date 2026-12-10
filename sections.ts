import { escapeHTML } from '../core/text.ts';
import type { BenchmarkSuite, UnitTestResult } from '../eval/benchmarkSuite.ts';
import { HardwareCapabilities, MODEL_CATALOG } from '../inference/llmEngine.ts';
import type { ConsolidationReport } from '../learning/skillConsolidation.ts';
import type {
  AssistantResponse,
  BenchmarkRow,
  CognitiveModuleSpec,
  ExperienceRecord,
  KnowledgeChunk,
  LanguageCode,
  MemoryItem,
  MemoryRecallHit,
  MemoryTier,
  SecurityAuditItem,
} from '../types.ts';

export type TabId =
  | 'assistant'
  | 'memory'
  | 'knowledge'
  | 'learning'
  | 'benchmarks'
  | 'admin';

export const SECURITY_AUDIT_ITEMS: SecurityAuditItem[] = [
  {
    control: 'Zero External Commercial AI Keys',
    status: 'enforced',
    detail:
      'No OpenAI, Anthropic, or Gemini cloud SDK calls exist anywhere in the runtime path. All inference runs in-browser (YNLC / WebGPU / WASM) or through your private /api/infer proxy.',
  },
  {
    control: 'Server Credential Isolation',
    status: 'enforced',
    detail:
      'SELF_HOSTED_LLM_API_KEY, SELF_HOSTED_LLM_URL, ADMIN_PASSCODE, and SESSION_SECRET are read strictly via server-side process.env and never serialized to client JavaScript.',
  },
  {
    control: 'Safe Arithmetic AST Parser',
    status: 'enforced',
    detail:
      'Arithmetic verification uses a recursive-descent parser restricted to numeric literals and + - * / ^ ( ) operators. No eval() or new Function() is used.',
  },
  {
    control: 'XSS Output Escaping & Shadow DOM Widget',
    status: 'enforced',
    detail:
      'All dynamic model outputs, knowledge chunks, and memory traces pass through escapeHTML() or textContent. The embeddable widget renders inside an isolated Shadow DOM.',
  },
  {
    control: 'SSRF, Path Confinement & Rate Limiting',
    status: 'enforced',
    detail:
      'server.ts blocks cloud metadata IPs on SELF_HOSTED_LLM_URL, confines persistent JSON writes to resolved DATA_DIR paths, and rate-limits /api/* endpoints.',
  },
  {
    control: 'Scrypt + HMAC-SHA256 Admin Session',
    status: 'enforced',
    detail:
      'Self-hosted admin claim hashes passcodes with random 16-byte salts using crypto.scryptSync, verifies with timingSafeEqual, and holds short-lived HMAC Bearer tokens in memory.',
  },
];

export function renderAssistantTab({
  lang,
  messages,
  activeTrace,
  threshold,
  selectedEffort,
  busy,
}: {
  lang: LanguageCode;
  messages: AssistantResponse[];
  activeTrace: AssistantResponse | null;
  threshold: number;
  selectedEffort: string;
  busy: boolean;
}): string {
  const fa = lang === 'fa';
  const latest = activeTrace ?? messages[messages.length - 1] ?? null;

  const chatListHtml =
    messages.length === 0
      ? `<div class="surface-inset rounded-xl p-6 text-sm text-slate-400">
          ${
            fa
              ? 'پرسشی درباره Nononick، معماری YCCA، محاسبات ریاضی (مثل ۱۲ × (۳ + ۴)) یا دانش فارسی/انگلیسی بنویسید تا چرخه کامل ۸ ماژوله اجرا شود.'
              : 'Ask about Nononick, the 8-module YCCA architecture, deterministic arithmetic (e.g. 12 * (3 + 4)), or bilingual English/Persian knowledge.'
          }
        </div>`
      : messages
          .map((m) => {
            const confPct = Math.round(m.verification.calibratedConfidence * 100);
            const rawPct = Math.round(m.verification.rawConfidence * 100);
            return `
            <article class="surface-inset rounded-xl p-4 space-y-3 ${m.abstained ? 'border-amber-500/40' : ''}">
              <div class="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400 border-b border-slate-800/80 pb-2">
                <span class="font-medium text-slate-200">${escapeHTML(m.question)}</span>
                <span class="font-mono tabular-nums text-slate-400">${escapeHTML(m.thinking.budget.category)} · ${m.thinking.elapsedMs}ms</span>
              </div>
              <div class="text-sm leading-relaxed text-slate-100 whitespace-pre-wrap">${escapeHTML(m.answer)}</div>
              <div class="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-800/70 text-xs">
                <div class="flex flex-wrap items-center gap-3 font-mono tabular-nums text-slate-400">
                  <span class="${m.abstained ? 'text-amber-400' : m.verification.passed ? 'text-emerald-400' : 'text-amber-300'}">
                    ${m.abstained ? (fa ? 'عدم قطعیت / توقف' : 'Abstained') : m.verification.passed ? (fa ? 'تایید مستقل' : 'Verified') : (fa ? 'نیاز به احتیاط' : 'Unverified')}
                  </span>
                  <span>Calibrated: ${confPct}% (raw ${rawPct}%)</span>
                  <span>Strategy: ${escapeHTML(m.strategyUsed)}</span>
                  <span>Model: ${escapeHTML(m.modelName)}</span>
                </div>
                <div class="flex items-center gap-1.5">
                  <button type="button" data-select-trace="${escapeHTML(m.id)}" class="px-2.5 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-200 whitespace-nowrap shrink-0">
                    ${fa ? 'رد پردازش' : 'Inspect Trace'}
                  </button>
                  <button type="button" data-copy-resp="${escapeHTML(m.id)}" class="px-2.5 py-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 text-slate-200 whitespace-nowrap shrink-0">
                    ${fa ? 'کپی' : 'Copy'}
                  </button>
                  <button type="button" data-fb-exp="${escapeHTML(m.experienceId)}" data-fb-kind="positive" class="px-2.5 py-1.5 rounded-lg bg-emerald-950/60 hover:bg-emerald-900/70 border border-emerald-700/40 text-emerald-300 whitespace-nowrap shrink-0">✓</button>
                  <button type="button" data-fb-exp="${escapeHTML(m.experienceId)}" data-fb-kind="negative" class="px-2.5 py-1.5 rounded-lg bg-rose-950/60 hover:bg-rose-900/70 border border-rose-700/40 text-rose-300 whitespace-nowrap shrink-0">✕</button>
                </div>
              </div>
              <div class="flex flex-wrap items-center gap-2 pt-1">
                <input type="text" data-teach-input="${escapeHTML(m.experienceId)}" placeholder="${fa ? 'اصلاح پاسخ صحیح برای آموزش…' : 'Provide verified correction to teach YCCA…'}" class="flex-1 min-w-[200px] bg-[#070a0f] border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-cyan-500" />
                <button type="button" data-teach-btn="${escapeHTML(m.experienceId)}" class="px-3 py-1.5 rounded-lg bg-cyan-950/80 hover:bg-cyan-900 border border-cyan-700/50 text-cyan-200 text-xs font-medium whitespace-nowrap shrink-0">
                  ${fa ? 'ثبت اصلاح' : 'Teach Correction'}
                </button>
              </div>
            </article>`;
          })
          .join('');

  const traceHtml = !latest
    ? `<p class="text-sm text-slate-400">${fa ? 'پس از ارسال پرسش، جزئیات بودجه تفکر، گام‌های پالایش و راستی‌آزمایی مستقل اینجا نمایش داده می‌شود.' : 'Submit a query to inspect thinking budget allocation, iterative/hidden-state refinement steps, and independent verification.'}</p>`
    : `
      <div class="space-y-4 text-xs">
        <div class="surface-inset rounded-xl p-3 space-y-1.5">
          <div class="font-semibold text-cyan-300">${fa ? 'ماژول ۳ · بودجه تفکر پویا' : 'M3 · Dynamic Thinking Budget'}</div>
          <div class="grid grid-cols-2 gap-x-3 gap-y-1 font-mono tabular-nums text-slate-300">
            <span>Complexity: ${escapeHTML(latest.thinking.budget.complexity)}</span>
            <span>Effort: ${escapeHTML(latest.thinking.budget.effort)}</span>
            <span>Retrieval: ${latest.thinking.budget.needsRetrieval ? 'Yes' : 'Skipped'} (${latest.thinking.retrievalCostMs}ms)</span>
            <span>Inference: ${latest.thinking.inferenceCostMs}ms</span>
            <span>Steps: ${latest.thinking.refinementStepsRun}/${latest.thinking.budget.maxRefinementSteps}</span>
            <span>Est. Tokens: ${latest.thinking.tokensEstimated}</span>
          </div>
          <p class="text-slate-400 pt-1">${escapeHTML(latest.thinking.budget.rationale)}</p>
          <p class="text-slate-400">${escapeHTML(latest.thinking.stopReason)}</p>
        </div>

        <div class="surface-inset rounded-xl p-3 space-y-2">
          <div class="font-semibold text-violet-300">${fa ? 'ماژول ۶ · موتور پالایش' : 'M6 · Refinement Trace'}</div>
          ${latest.refinementSteps
            .map(
              (s) => `
            <div class="border-b border-slate-800/70 pb-2 last:border-0 last:pb-0">
              <div class="flex justify-between font-mono tabular-nums text-slate-300">
                <span>Step ${s.step} · ${escapeHTML(s.mode)}</span>
                <span>Q=${s.qualityScore.toFixed(2)}${s.deltaNorm !== undefined ? ` · Δh=${s.deltaNorm.toFixed(4)}` : ''}</span>
              </div>
              <div class="text-slate-400 mt-0.5">${escapeHTML(s.notes)}</div>
            </div>`
            )
            .join('')}
        </div>

        <div class="surface-inset rounded-xl p-3 space-y-1.5">
          <div class="font-semibold text-emerald-300">${fa ? 'ماژول ۴ · هسته راستی‌آزمایی مستقل' : 'M4 · Independent Verification Core'}</div>
          <div class="font-mono tabular-nums text-slate-300">
            Status: ${latest.verification.passed ? 'PASSED' : 'FLAGGED'} · Error: ${escapeHTML(latest.verification.errorCategory)} · Uncertainty: ${(latest.verification.uncertainty * 100).toFixed(1)}%
          </div>
          ${
            latest.verification.contradictions.length
              ? `<div class="text-rose-300">${latest.verification.contradictions.map(escapeHTML).join(' | ')}</div>`
              : ''
          }
          <div class="text-slate-400">${latest.verification.notes.map(escapeHTML).join(' · ')}</div>
          ${
            latest.verification.citations.length
              ? `<div class="pt-1 text-cyan-300/90">Citations: ${latest.verification.citations
                  .map((c) => `${escapeHTML(c.title)} [${escapeHTML(c.source)}]`)
                  .join(' · ')}</div>`
              : ''
          }
        </div>
      </div>`;

  return `
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <section class="lg:col-span-7 surface-panel rounded-2xl p-5 flex flex-col gap-4">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-lg font-semibold text-slate-100">${fa ? 'کنسول شناختی نونونیک' : 'Cognitive Assistant Console'}</h2>
            <p class="text-xs text-slate-400">${fa ? 'پاسخ‌گویی مستقل با حافظه ۶ لایه، بازیابی ترکیبی و راستی‌آزمایی' : 'Independent local/self-hosted inference with 6-tier memory & verification'}</p>
          </div>
          <div class="flex items-center gap-2">
            <button type="button" id="btnSampleMath" class="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 whitespace-nowrap shrink-0">12*(3+4)</button>
            <button type="button" id="btnSampleFa" class="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 whitespace-nowrap shrink-0">پرسش فارسی</button>
          </div>
        </div>

        <form id="askForm" class="space-y-3">
          <textarea id="askInput" rows="3" placeholder="${fa ? 'پرسش خود را به فارسی یا انگلیسی بنویسید…' : 'Ask a question in English or Persian…'}" class="w-full bg-[#070a0f] border border-slate-800 rounded-xl p-3 text-sm text-slate-100 focus:outline-none focus:border-cyan-500 resize-y"></textarea>
          <div class="flex flex-wrap items-center justify-between gap-3">
            <div class="flex flex-wrap items-center gap-3 text-xs text-slate-300">
              <label class="flex items-center gap-1.5">
                <span>${fa ? 'بودجه:' : 'Effort:'}</span>
                <select id="effortSelect" class="bg-[#070a0f] border border-slate-800 rounded-lg px-2.5 py-1.5 text-xs">
                  ${['auto', 'fast', 'standard', 'deep']
                    .map(
                      (e) =>
                        `<option value="${e}" ${selectedEffort === e ? 'selected' : ''}>${e}</option>`
                    )
                    .join('')}
                </select>
              </label>
              <label class="flex items-center gap-1.5 font-mono tabular-nums">
                <span>${fa ? 'آستانه:' : 'Threshold:'}</span>
                <input id="thresholdInput" type="number" min="0.15" max="0.95" step="0.05" value="${threshold.toFixed(2)}" class="w-16 bg-[#070a0f] border border-slate-800 rounded-lg px-2 py-1 text-xs" />
              </label>
            </div>
            <div class="flex items-center gap-2">
              <button type="button" id="btnStopGen" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 whitespace-nowrap shrink-0">${fa ? 'توقف' : 'Stop'}</button>
              <button type="submit" id="btnAskSubmit" ${busy ? 'disabled' : ''} class="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-sm font-medium whitespace-nowrap shrink-0 min-h-[42px]">
                ${busy ? (fa ? 'در حال پردازش…' : 'Reasoning…') : (fa ? 'اجرای چرخه شناختی' : 'Run Cognitive Loop')}
              </button>
            </div>
          </div>
        </form>

        <div id="chatStream" class="space-y-3 max-h-[520px] overflow-y-auto pr-1">
          ${chatListHtml}
        </div>
      </section>

      <section class="lg:col-span-5 surface-panel rounded-2xl p-5 flex flex-col gap-3">
        <div class="flex items-center justify-between gap-2">
          <div>
            <h3 class="text-base font-semibold text-slate-100">${fa ? 'ردّ شفافیت شناختی' : 'Cognitive Trace & Verification'}</h3>
            <p class="text-xs text-slate-400">${fa ? 'مسیریابی، شواهد بازیابی و گام‌های راستی‌آزمایی' : 'Routing, retrieved evidence, and independent verification'}</p>
          </div>
        </div>
        ${traceHtml}
      </section>
    </div>`;
}

export function renderMemoryTab({
  lang,
  counts,
  items,
  recallHits,
  cycle,
  footprintKb,
  activeTierFilter,
}: {
  lang: LanguageCode;
  counts: Record<MemoryTier, number>;
  items: MemoryItem[];
  recallHits: MemoryRecallHit[];
  cycle: number;
  footprintKb: number;
  activeTierFilter: MemoryTier | 'all';
}): string {
  const fa = lang === 'fa';
  const tiers: Array<{ id: MemoryTier; label: string }> = [
    { id: 'working', label: fa ? 'حافظه کاری' : 'Working (cap 7)' },
    { id: 'short_term', label: fa ? 'کوتاه‌مدت' : 'Short-Term' },
    { id: 'episodic', label: fa ? 'رویدادی' : 'Episodic' },
    { id: 'skill', label: fa ? 'مهارت تثبیت‌شده' : 'Consolidated Skill' },
    { id: 'knowledge', label: fa ? 'دانش' : 'Knowledge' },
    { id: 'long_term', label: fa ? 'بلندمدت' : 'Long-Term' },
  ];

  const filtered =
    activeTierFilter === 'all'
      ? items
      : items.filter((i) => i.tier === activeTierFilter);

  return `
    <div class="space-y-5">
      <section class="surface-panel rounded-2xl p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 class="text-lg font-semibold text-slate-100">${fa ? 'ماژول ۱ · حافظه شناختی تودرتو (۶ لایه)' : 'M1 · Nested Cognitive Memory (6 Tiers)'}</h2>
            <p class="text-xs text-slate-400 font-mono tabular-nums">
              Cycle #${cycle} · Total ${items.length} items · ${footprintKb} KB IndexedDB footprint
            </p>
          </div>
          <div class="flex flex-wrap gap-2">
            <button type="button" id="btnMemSleep" class="px-3 py-2 rounded-xl bg-amber-950/70 hover:bg-amber-900/70 border border-amber-600/40 text-amber-200 text-xs font-medium whitespace-nowrap shrink-0">${fa ? 'چرخه خواب و تثبیت' : 'Run Sleep Consolidation'}</button>
            <button type="button" id="btnMemForget" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">${fa ? 'حذف کم‌اطمینان‌ها' : 'Forget Low-Confidence'}</button>
            <button type="button" id="btnMemExport" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">${fa ? 'خروجی JSON' : 'Export JSON'}</button>
            <label class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 cursor-pointer whitespace-nowrap shrink-0">
              ${fa ? 'ورود JSON' : 'Import JSON'}
              <input id="memImportFile" type="file" accept=".json" class="hidden" />
            </label>
          </div>
        </div>

        <div class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5">
          ${tiers
            .map(
              (t) => `
            <button type="button" data-tier-filter="${t.id}" class="text-left p-3 rounded-xl border transition ${
                activeTierFilter === t.id
                  ? 'bg-cyan-950/60 border-cyan-500/60'
                  : 'surface-inset hover:border-slate-600'
              }">
              <div class="text-xs text-slate-400">${escapeHTML(t.label)}</div>
              <div class="text-xl font-semibold font-mono tabular-nums text-slate-100 mt-1">${counts[t.id] || 0}</div>
            </button>`
            )
            .join('')}
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          <form id="addMemForm" class="flex flex-wrap gap-2">
            <input id="newMemText" type="text" placeholder="${fa ? 'افزودن خاطره یا مهارت جدید…' : 'Store a new memory trace…'}" class="flex-1 min-w-[180px] bg-[#070a0f] border border-slate-800 rounded-xl px-3 py-2 text-xs text-slate-100" />
            <select id="newMemTier" class="bg-[#070a0f] border border-slate-800 rounded-xl px-2.5 py-2 text-xs text-slate-200">
              ${tiers.map((t) => `<option value="${t.id}">${t.id}</option>`).join('')}
            </select>
            <button type="submit" class="px-3.5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium whitespace-nowrap shrink-0">${fa ? 'ذخیره' : 'Save Trace'}</button>
          </form>

          <form id="recallMemForm" class="flex gap-2">
            <input id="recallQueryInput" type="text" placeholder="${fa ? 'بازیابی معنایی/واژگانی در حافظه…' : 'Relevance recall query…'}" class="flex-1 bg-[#070a0f] border border-slate-800 rounded-xl px-3 py-2 text-xs text-slate-100" />
            <button type="submit" class="px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-100 text-xs font-medium whitespace-nowrap shrink-0">${fa ? 'بازیابی' : 'Recall'}</button>
          </form>
        </div>

        ${
          recallHits.length
            ? `<div class="surface-inset rounded-xl p-3 space-y-2">
                <div class="text-xs font-semibold text-cyan-300">${fa ? 'نتایج بازیابی' : 'Top Relevance Recall Hits'}</div>
                ${recallHits
                  .map(
                    (h) => `
                  <div class="text-xs border-b border-slate-800/70 pb-1.5 last:border-0 flex justify-between gap-2">
                    <span class="text-slate-200">[${escapeHTML(h.item.tier)}] ${escapeHTML(h.item.text)}</span>
                    <span class="font-mono tabular-nums text-cyan-400 shrink-0">${h.score.toFixed(3)}</span>
                  </div>`
                  )
                  .join('')}
              </div>`
            : ''
        }

        <div class="flex items-center justify-between text-xs text-slate-400 pt-1">
          <span>${fa ? 'نمایش لایه:' : 'Viewing tier:'} <strong class="text-slate-200">${escapeHTML(activeTierFilter)}</strong> (${filtered.length})</span>
          <button type="button" data-tier-filter="all" class="text-cyan-400 hover:underline">${fa ? 'نمایش همه' : 'Show all tiers'}</button>
        </div>

        <div class="space-y-2 max-h-[380px] overflow-y-auto pr-1">
          ${
            filtered.length === 0
              ? `<div class="text-xs text-slate-500 p-4 text-center">${fa ? 'رکوردی در این لایه وجود ندارد.' : 'No memory traces in this tier.'}</div>`
              : filtered
                  .slice()
                  .reverse()
                  .slice(0, 60)
                  .map(
                    (m) => `
                <div class="surface-inset rounded-xl p-3 flex items-start justify-between gap-3 text-xs">
                  <div class="space-y-1 min-w-0">
                    <div class="font-mono text-[11px] text-slate-400">
                      ${escapeHTML(m.tier)} · v${m.version} · conf ${(m.confidence * 100).toFixed(0)}% · ${m.verified ? '<span class="text-emerald-400">verified</span>' : 'unverified'} · ${escapeHTML(m.source)}
                    </div>
                    <div class="text-slate-200 break-words">${escapeHTML(m.text)}</div>
                  </div>
                  <button type="button" data-del-mem="${escapeHTML(m.id)}" class="px-2 py-1 rounded-lg bg-slate-800 hover:bg-rose-900/70 text-slate-300 shrink-0">✕</button>
                </div>`
                  )
                  .join('')
          }
        </div>
      </section>
    </div>`;
}

export function renderKnowledgeTab({
  lang,
  chunks,
  searchQuery,
  retrievalEval,
}: {
  lang: LanguageCode;
  chunks: KnowledgeChunk[];
  searchQuery: string;
  retrievalEval: { recallAt1: number; recallAt5: number; mrr: number; tested: number } | null;
}): string {
  const fa = lang === 'fa';
  const qLower = searchQuery.trim().toLowerCase();
  const visible = qLower
    ? chunks.filter(
        (c) =>
          c.text.toLowerCase().includes(qLower) ||
          c.title.toLowerCase().includes(qLower) ||
          c.source.toLowerCase().includes(qLower)
      )
    : chunks;

  return `
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <section class="lg:col-span-5 surface-panel rounded-2xl p-5 space-y-4">
        <div>
          <h2 class="text-lg font-semibold text-slate-100">${fa ? 'ورود و مدیریت دانش نونونیک' : 'Nononick Knowledge Ingestion'}</h2>
          <p class="text-xs text-slate-400">${fa ? 'تکه‌بندی ساختاری، شاخص ترکیبی BM25 + بردار + RRF و ردیابی منبع' : 'Structure-aware chunking, hybrid BM25 + vector RRF indexing & provenance'}</p>
        </div>

        <form id="ingestForm" class="space-y-3">
          <input id="kbTitleInput" type="text" placeholder="${fa ? 'عنوان سند یا بخش…' : 'Document / FAQ title…'}" class="w-full bg-[#070a0f] border border-slate-800 rounded-xl px-3 py-2 text-xs text-slate-100" />
          <input id="kbSourceInput" type="text" placeholder="${fa ? 'منبع (مثلاً docs/faq.md)' : 'Source provenance (e.g. nononick-site/faq.md)'}" class="w-full bg-[#070a0f] border border-slate-800 rounded-xl px-3 py-2 text-xs text-slate-100" />
          <textarea id="kbBodyInput" rows="5" placeholder="${fa ? 'متن Markdown، JSON، HTML یا پرسش و پاسخ را وارد کنید…' : 'Paste Markdown, JSON array, FAQ text, or webpage content…'}" class="w-full bg-[#070a0f] border border-slate-800 rounded-xl p-3 text-xs text-slate-100"></textarea>
          <div class="flex items-center justify-between gap-2">
            <label class="flex items-center gap-2 text-xs text-slate-300">
              <input id="kbVerifiedCheck" type="checkbox" checked class="rounded border-slate-700" />
              <span>${fa ? 'علامت به عنوان منبع تاییدشده' : 'Mark as verified source'}</span>
            </label>
            <button type="submit" class="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium whitespace-nowrap shrink-0">${fa ? 'افزودن به پایگاه دانش' : 'Ingest Document'}</button>
          </div>
        </form>

        <div class="border-t border-slate-800 pt-4 space-y-2.5">
          <div class="text-xs font-semibold text-slate-200">${fa ? 'مجموعه‌داده آماده و ابزارها' : 'Bundled Dataset & Evaluation Tools'}</div>
          <div class="flex flex-wrap gap-2">
            <button type="button" id="btnLoadPersianKb" class="px-3 py-2 rounded-xl bg-violet-950/70 hover:bg-violet-900/70 border border-violet-600/40 text-violet-200 text-xs font-medium whitespace-nowrap shrink-0">
              ${fa ? 'بارگذاری ۴۷۱ دانش فارسی YCCA' : 'Load 471 Persian YCCA Facts'}
            </button>
            <button type="button" id="btnEvalKb" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">
              ${fa ? 'ارزیابی کیفیت بازیابی' : 'Eval Retrieval (R@1 / R@5 / MRR)'}
            </button>
            <button type="button" id="btnExportKb" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">
              ${fa ? 'خروجی JSON' : 'Export KB'}
            </button>
            <label class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 cursor-pointer whitespace-nowrap shrink-0">
              ${fa ? 'ورود JSON' : 'Import JSON'}
              <input id="kbImportFile" type="file" accept=".json" class="hidden" />
            </label>
          </div>
          ${
            retrievalEval
              ? `<div class="surface-inset rounded-xl p-3 font-mono tabular-nums text-xs text-cyan-300">
                  Tested ${retrievalEval.tested} probes · Recall@1: ${(retrievalEval.recallAt1 * 100).toFixed(1)}% · Recall@5: ${(retrievalEval.recallAt5 * 100).toFixed(1)}% · MRR: ${(retrievalEval.mrr * 100).toFixed(1)}%
                </div>`
              : ''
          }
        </div>
      </section>

      <section class="lg:col-span-7 surface-panel rounded-2xl p-5 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <h3 class="text-base font-semibold text-slate-100">${fa ? 'رکوردهای پایگاه دانش' : 'Knowledge Chunks'} (${visible.length}/${chunks.length})</h3>
          <input id="kbSearchInput" type="search" value="${escapeHTML(searchQuery)}" placeholder="${fa ? 'جست‌وجو در اسناد…' : 'Filter chunks…'}" class="w-60 bg-[#070a0f] border border-slate-800 rounded-xl px-3 py-1.5 text-xs text-slate-100" />
        </div>

        <div class="space-y-2 max-h-[540px] overflow-y-auto pr-1">
          ${visible
            .slice(0, 80)
            .map(
              (c) => `
            <div class="surface-inset rounded-xl p-3 flex items-start justify-between gap-3 text-xs">
              <div class="space-y-1 min-w-0">
                <div class="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-400">
                  <span class="text-slate-200 font-semibold">${escapeHTML(c.title)}</span>
                  <span>· ${escapeHTML(c.source)}</span>
                  <span class="${c.verified ? 'text-emerald-400' : 'text-amber-300'}">${c.verified ? 'verified' : 'unverified'}</span>
                </div>
                <div class="text-slate-300 break-words">${escapeHTML(c.text)}</div>
              </div>
              <div class="flex gap-1.5 shrink-0">
                <button type="button" data-toggle-kb="${escapeHTML(c.id)}" class="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300" title="Toggle verified">✓</button>
                <button type="button" data-del-kb="${escapeHTML(c.id)}" class="px-2 py-1 rounded-lg bg-slate-800 hover:bg-rose-900/70 text-slate-300" title="Delete">✕</button>
              </div>
            </div>`
            )
            .join('')}
        </div>
      </section>
    </div>`;
}

export function renderLearningTab({
  lang,
  paramCount,
  calibratorVersion,
  projectionVersion,
  ynlcVersion,
  strategyStats,
  experiences,
  lastReport,
  fastBusy,
}: {
  lang: LanguageCode;
  paramCount: number;
  calibratorVersion: number;
  projectionVersion: number;
  ynlcVersion: number;
  strategyStats: Array<{ key: string; wins: number; losses: number; avgLatencyMs: number }>;
  experiences: ExperienceRecord[];
  lastReport: ConsolidationReport | null;
  fastBusy: boolean;
}): string {
  const fa = lang === 'fa';
  const hist = lastReport?.projectionReport?.history ?? [];

  let svgChart = `<div class="text-xs text-slate-500 p-4 text-center">${fa ? 'پس از اجرای آموزش تطبیقی، نمودار loss اینجا رسم می‌شود.' : 'Run consolidation & fast-weight adaptation to plot real validation loss.'}</div>`;
  if (hist.length > 1) {
    const maxL = Math.max(...hist.map((h) => Math.max(h.trainLoss, h.valLoss)), 0.5);
    const ptsTrain = hist
      .map((h, i) => {
        const x = (i / Math.max(1, hist.length - 1)) * 460 + 10;
        const y = 110 - (h.trainLoss / maxL) * 95;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
    const ptsVal = hist
      .map((h, i) => {
        const x = (i / Math.max(1, hist.length - 1)) * 460 + 10;
        const y = 110 - (h.valLoss / maxL) * 95;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
    svgChart = `
      <svg viewBox="0 0 480 125" class="w-full h-32">
        <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${ptsTrain}" />
        <polyline fill="none" stroke="#fbbf24" stroke-width="2" points="${ptsVal}" />
        <text x="12" y="14" fill="#94a3b8" font-size="10">Train loss (cyan) · Validation loss (amber)</text>
      </svg>`;
  }

  return `
    <div class="space-y-5">
      <section class="surface-panel rounded-2xl p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 class="text-lg font-semibold text-slate-100">${fa ? 'ماژول ۲ و ۷ · تطبیق سریع وزن‌ها و تثبیت مستمر' : 'M2 & M7 · Fast-Weight Adaptation & Continual Consolidation'}</h2>
            <p class="text-xs text-slate-400">
              ${fa ? 'پارامترهای قابل‌یادگیری (Adam + گرادیان تحلیلی) کاملاً جدا از حافظه متنی با دروازه اعتبارسنجی و بازگشت خودکار' : 'Trainable parameters (Adam + analytic gradients) strictly separated from memory with held-out rollback'}
            </p>
          </div>
          <div class="flex flex-wrap gap-2">
            <button type="button" id="btnConsolidateRun" ${fastBusy ? 'disabled' : ''} class="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-xs font-medium whitespace-nowrap shrink-0">
              ${fastBusy ? (fa ? 'در حال آموزش…' : 'Training & Validating…') : (fa ? 'اجرای آموزش و تثبیت مستمر' : 'Run Consolidation & Train')}
            </button>
            <button type="button" id="btnRollbackWeights" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">${fa ? 'بازگشت وزن‌ها' : 'Rollback Snapshot'}</button>
            <button type="button" id="btnResetWeights" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-rose-900/70 text-xs text-slate-200 whitespace-nowrap shrink-0">${fa ? 'بازنشانی' : 'Reset Weights'}</button>
          </div>
        </div>

        <div class="grid grid-cols-2 md:grid-cols-4 gap-3 font-mono tabular-nums text-xs">
          <div class="surface-inset rounded-xl p-3">
            <div class="text-slate-400">Trainable Params</div>
            <div class="text-lg font-semibold text-slate-100 mt-1">${paramCount.toLocaleString()}</div>
          </div>
          <div class="surface-inset rounded-xl p-3">
            <div class="text-slate-400">LogisticCalibrator</div>
            <div class="text-lg font-semibold text-cyan-300 mt-1">v${calibratorVersion}</div>
          </div>
          <div class="surface-inset rounded-xl p-3">
            <div class="text-slate-400">InfoNCE Projection</div>
            <div class="text-lg font-semibold text-violet-300 mt-1">v${projectionVersion}</div>
          </div>
          <div class="surface-inset rounded-xl p-3">
            <div class="text-slate-400">YNLC Recurrent Core</div>
            <div class="text-lg font-semibold text-emerald-300 mt-1">v${ynlcVersion}</div>
          </div>
        </div>

        ${
          lastReport
            ? `<div class="surface-inset rounded-xl p-3.5 text-xs space-y-1 border ${lastReport.rolledBack ? 'border-amber-500/50 text-amber-200' : 'border-emerald-500/40 text-emerald-200'}">
                <div class="font-semibold">${escapeHTML(lastReport.summary)}</div>
                ${lastReport.calibratorReport ? `<div class="text-slate-300">Calibrator: ${escapeHTML(lastReport.calibratorReport.verdict)}</div>` : ''}
                ${lastReport.projectionReport ? `<div class="text-slate-300">Projection: ${escapeHTML(lastReport.projectionReport.verdict)}</div>` : ''}
                ${lastReport.ynlcReport ? `<div class="text-slate-300 font-mono">YNLC Recurrent Core loss: ${lastReport.ynlcReport.initialLoss.toFixed(4)} → ${lastReport.ynlcReport.finalLoss.toFixed(4)}</div>` : ''}
              </div>`
            : ''
        }

        <div class="surface-inset rounded-xl p-3">${svgChart}</div>
      </section>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section class="lg:col-span-5 surface-panel rounded-2xl p-5 space-y-3">
          <h3 class="text-base font-semibold text-slate-100">${fa ? 'ماژول ۵ · آمار یادگیری استراتژی' : 'M5 · Experience-to-Strategy Utility'}</h3>
          <div class="overflow-x-auto">
            <table class="w-full text-xs font-mono tabular-nums">
              <thead>
                <tr class="text-slate-400 border-b border-slate-800">
                  <th class="text-left py-2">Category:Strategy</th>
                  <th class="text-right py-2">Wins</th>
                  <th class="text-right py-2">Losses</th>
                  <th class="text-right py-2">Avg ms</th>
                </tr>
              </thead>
              <tbody>
                ${
                  strategyStats.length === 0
                    ? `<tr><td colspan="4" class="py-4 text-center text-slate-500">Ask questions to populate strategy telemetry.</td></tr>`
                    : strategyStats
                        .map(
                          (s) => `
                      <tr class="border-b border-slate-800/60">
                        <td class="py-2 text-slate-200">${escapeHTML(s.key)}</td>
                        <td class="py-2 text-right text-emerald-400">${s.wins.toFixed(1)}</td>
                        <td class="py-2 text-right text-rose-400">${s.losses.toFixed(1)}</td>
                        <td class="py-2 text-right text-slate-300">${s.avgLatencyMs}</td>
                      </tr>`
                        )
                        .join('')
                }
              </tbody>
            </table>
          </div>
        </section>

        <section class="lg:col-span-7 surface-panel rounded-2xl p-5 space-y-3">
          <h3 class="text-base font-semibold text-slate-100">${fa ? 'بافر بازپخش تجارب (فقط موارد تاییدشده برای آموزش)' : 'Experience Replay Log (Verified-Only Replay Gate)'}</h3>
          <div class="space-y-2 max-h-[300px] overflow-y-auto pr-1">
            ${
              experiences.length === 0
                ? `<div class="text-xs text-slate-500 py-6 text-center">No experiences logged yet.</div>`
                : experiences
                    .slice(0, 25)
                    .map(
                      (e) => `
                  <div class="surface-inset rounded-xl p-3 text-xs space-y-1">
                    <div class="flex flex-wrap justify-between gap-2 font-mono text-[11px]">
                      <span class="text-cyan-300">${escapeHTML(e.category)} · ${escapeHTML(e.selectedStrategy)}</span>
                      <span class="${e.eligibleForReplay ? 'text-emerald-400' : 'text-slate-400'}">
                        ${e.eligibleForReplay ? 'REPLAY-ELIGIBLE' : 'EXCLUDED'} · err=${escapeHTML(e.errorCategory)}
                      </span>
                    </div>
                    <div class="text-slate-200">${escapeHTML(e.question)}</div>
                    <div class="text-slate-400">${escapeHTML(e.reusableLesson)}</div>
                  </div>`
                    )
                    .join('')
            }
          </div>
        </section>
      </div>
    </div>`;
}

export function renderBenchmarksTab({
  lang,
  ablationRows,
  unitTests,
  benchBusy,
  executedAt,
}: {
  lang: LanguageCode;
  ablationRows: BenchmarkRow[];
  unitTests: UnitTestResult[];
  benchBusy: boolean;
  executedAt: string | null;
  suiteRef: BenchmarkSuite;
}): string {
  const fa = lang === 'fa';
  return `
    <div class="space-y-5">
      <section class="surface-panel rounded-2xl p-5 space-y-4">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 class="text-lg font-semibold text-slate-100">${fa ? 'مجموعه ارزیابی علمی و آزمایش حذف ماژول (Ablation)' : 'Scientific Benchmark & 6-Way Ablation Suite'}</h2>
            <p class="text-xs text-slate-400">${fa ? 'تمامی اعداد مستقیماً از اجرای زنده روی این مرورگر به‌دست می‌آیند (هیچ عددی جعلی نیست).' : 'Every metric is measured live from deterministic execution — zero fabricated scores.'}</p>
          </div>
          <div class="flex flex-wrap gap-2">
            <button type="button" id="btnRunAblation" ${benchBusy ? 'disabled' : ''} class="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-xs font-medium whitespace-nowrap shrink-0">
              ${benchBusy ? (fa ? 'در حال اجرای آزمون…' : 'Running Ablations…') : (fa ? 'اجرای بنچمارک و Ablation' : 'Run 6-Way Ablation Suite')}
            </button>
            <button type="button" id="btnRunUnitTests" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">
              ${fa ? 'تست‌های گرادیان و واحد' : 'Run Unit & Gradient Tests'}
            </button>
            <button type="button" id="btnExportBench" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">
              ${fa ? 'خروجی گزارش JSON' : 'Export JSON Report'}
            </button>
          </div>
        </div>

        ${
          ablationRows.length
            ? `<div class="overflow-x-auto">
                <div class="text-[11px] font-mono text-slate-400 mb-2">Executed: ${escapeHTML(executedAt ?? '')}</div>
                <table class="w-full text-xs font-mono tabular-nums border-collapse">
                  <thead>
                    <tr class="text-slate-400 border-b border-slate-800">
                      <th class="text-left py-2 pr-3">Configuration</th>
                      <th class="text-right py-2 px-2">Accuracy</th>
                      <th class="text-right py-2 px-2">R@1 / R@5</th>
                      <th class="text-right py-2 px-2">MRR</th>
                      <th class="text-right py-2 px-2">Verif. Prec</th>
                      <th class="text-right py-2 px-2">Retention</th>
                      <th class="text-right py-2 px-2">Avg ms</th>
                      <th class="text-right py-2 pl-2">Mem KB</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${ablationRows
                      .map(
                        (r) => `
                      <tr class="border-b border-slate-800/70 hover:bg-slate-800/30">
                        <td class="py-2.5 pr-3 text-slate-200">${escapeHTML(r.ablationMode)}</td>
                        <td class="py-2.5 px-2 text-right text-cyan-300 font-semibold">${(r.accuracy * 100).toFixed(1)}%</td>
                        <td class="py-2.5 px-2 text-right text-slate-300">${((r.recallAt1 ?? 0) * 100).toFixed(0)}% / ${((r.recallAt5 ?? 0) * 100).toFixed(0)}%</td>
                        <td class="py-2.5 px-2 text-right text-slate-300">${((r.mrr ?? 0) * 100).toFixed(1)}%</td>
                        <td class="py-2.5 px-2 text-right text-emerald-300">${((r.verificationPrecision ?? 0) * 100).toFixed(1)}%</td>
                        <td class="py-2.5 px-2 text-right text-slate-300">${((r.retentionAfterUpdate ?? 0) * 100).toFixed(0)}%</td>
                        <td class="py-2.5 px-2 text-right text-slate-300">${r.avgLatencyMs}</td>
                        <td class="py-2.5 pl-2 text-right text-slate-400">${r.memoryFootprintKb}</td>
                      </tr>`
                      )
                      .join('')}
                  </tbody>
                </table>
              </div>`
            : `<div class="surface-inset rounded-xl p-6 text-xs text-slate-400 text-center">${fa ? 'برای مقایسه عملکرد پایه در برابر معماری کامل ۸ ماژوله، دکمه اجرا را بزنید.' : 'Click "Run 6-Way Ablation Suite" to measure live accuracy, retrieval, verification precision, retention, and latency across all configurations.'}</div>`
        }
      </section>

      <section class="surface-panel rounded-2xl p-5 space-y-3">
        <h3 class="text-base font-semibold text-slate-100">${fa ? 'نتایج تست‌های واحد و گرادیان' : 'Unit & Gradient Verification Checks'}</h3>
        <div class="space-y-2">
          ${
            unitTests.length === 0
              ? `<div class="text-xs text-slate-500">Click "Run Unit & Gradient Tests" above.</div>`
              : unitTests
                  .map(
                    (t) => `
                <div class="surface-inset rounded-xl p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span class="text-slate-200">${escapeHTML(t.name)}</span>
                  <div class="flex items-center gap-3 font-mono">
                    <span class="text-slate-400">${escapeHTML(t.detail)}</span>
                    <span class="${t.passed ? 'text-emerald-400' : 'text-rose-400'} font-semibold">${t.passed ? 'PASS' : 'FAIL'}</span>
                  </div>
                </div>`
                  )
                  .join('')
          }
        </div>
      </section>
    </div>`;
}

export function renderAdminAndDocsTab({
  lang,
  mode,
  selectedModelId,
  webModelLoaded,
  modelLoadStatus,
  caps,
  modules,
  adminStatus,
}: {
  lang: LanguageCode;
  mode: 'browser-local' | 'self-hosted';
  selectedModelId: string;
  webModelLoaded: boolean;
  modelLoadStatus: string;
  caps: HardwareCapabilities | null;
  modules: CognitiveModuleSpec[];
  adminStatus: { claimed: boolean; envManaged: boolean; authenticated: boolean };
}): string {
  const fa = lang === 'fa';
  return `
    <div class="space-y-5">
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section class="lg:col-span-6 surface-panel rounded-2xl p-5 space-y-4">
          <h2 class="text-lg font-semibold text-slate-100">${fa ? 'حالت اجرا و موتورهای مدل مستقل' : 'Execution Mode & Independent Open-Weight Models'}</h2>
          <div class="flex flex-wrap gap-2">
            <button type="button" data-set-mode="browser-local" class="px-3.5 py-2 rounded-xl text-xs font-medium border ${mode === 'browser-local' ? 'bg-cyan-950/70 border-cyan-500 text-cyan-200' : 'bg-slate-800 border-slate-700 text-slate-300'}">
              Browser-Local (WebGPU / WASM / YNLC)
            </button>
            <button type="button" data-set-mode="self-hosted" class="px-3.5 py-2 rounded-xl text-xs font-medium border ${mode === 'self-hosted' ? 'bg-cyan-950/70 border-cyan-500 text-cyan-200' : 'bg-slate-800 border-slate-700 text-slate-300'}">
              Self-Hosted Server (/api/infer)
            </button>
          </div>

          <div class="surface-inset rounded-xl p-3 font-mono tabular-nums text-xs space-y-1 text-slate-300">
            <div>WebGPU: ${caps?.webgpuAvailable ? '<span class="text-emerald-400">Available</span>' : '<span class="text-amber-300">Unavailable (WASM fallback)</span>'} · WASM: ${caps?.wasmAvailable ? 'Yes' : 'No'}</div>
            <div>Hardware: ${caps?.hardwareConcurrency ?? '?'} CPU cores · Device RAM: ${caps?.deviceMemoryGb ?? 'Unknown'} GB</div>
            <div>Self-Hosted LLM Proxy: ${caps?.selfHostedAvailable ? `<span class="text-emerald-400">Configured (${escapeHTML(caps.selfHostedModelName ?? '')})</span>` : '<span class="text-slate-400">Not configured in env</span>'}</div>
            <div>Loaded Browser ONNX Model: ${webModelLoaded ? `<span class="text-emerald-400">${escapeHTML(selectedModelId)}</span>` : 'None (running YNLC Local Core)'}</div>
          </div>

          <div class="space-y-2.5">
            ${MODEL_CATALOG.map((m) => {
              const active = selectedModelId === m.id;
              return `
              <div class="surface-inset rounded-xl p-3 text-xs space-y-1.5 ${active ? 'border-cyan-500/60' : ''}">
                <div class="flex flex-wrap items-center justify-between gap-2">
                  <strong class="text-slate-100">${escapeHTML(m.label)}</strong>
                  <div class="flex gap-1.5">
                    <button type="button" data-select-model="${escapeHTML(m.id)}" class="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200">
                      ${active ? 'Selected' : 'Select'}
                    </button>
                    ${
                      m.backend === 'webgpu-wasm'
                        ? `<button type="button" data-load-hf="${escapeHTML(m.id)}" class="px-2.5 py-1 rounded-lg bg-cyan-700 hover:bg-cyan-600 text-white">Download & Load</button>`
                        : ''
                    }
                  </div>
                </div>
                <div class="font-mono text-[11px] text-slate-400">
                  ${escapeHTML(m.paramsLabel)} · ${escapeHTML(m.quantization)} · Min RAM ${m.minRamGb}GB · FA: ${m.persianSupport} · Reasoning: ${m.reasoningSupport}
                </div>
                <div class="text-slate-400">${escapeHTML(m.notes)}</div>
              </div>`;
            }).join('')}
          </div>
          ${modelLoadStatus ? `<div class="text-xs font-mono text-cyan-300">${escapeHTML(modelLoadStatus)}</div>` : ''}
        </section>

        <section class="lg:col-span-6 surface-panel rounded-2xl p-5 space-y-4">
          <div class="flex items-center justify-between gap-2">
            <div>
              <h2 class="text-lg font-semibold text-slate-100">${fa ? 'ماژول ۸ · تکامل معماری ماژولار' : 'M8 · Modular Architecture Evolution'}</h2>
              <p class="text-xs text-slate-400">${fa ? 'ثبت ماژول‌ها، وابستگی‌ها، تله‌متری و بازگشت ایمن تنظیمات' : 'Explicit contracts, dependency guards, ablation toggles & safe config rollback'}</p>
            </div>
            <div class="flex gap-2">
              <button type="button" id="btnModRollback" class="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200">Rollback</button>
              <button type="button" id="btnModReset" class="px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200">Enable All</button>
            </div>
          </div>

          <div class="space-y-2 max-h-[420px] overflow-y-auto pr-1">
            ${modules
              .map(
                (mod) => `
              <div class="surface-inset rounded-xl p-3 text-xs flex items-start justify-between gap-3">
                <div class="space-y-1">
                  <div class="font-semibold text-slate-100">${escapeHTML(mod.name)} <span class="font-mono text-slate-400">v${escapeHTML(mod.version)}</span></div>
                  <div class="text-slate-400">${escapeHTML(mod.role)}</div>
                  <div class="font-mono text-[11px] text-slate-500">
                    Deps: ${mod.dependencies.length ? mod.dependencies.join(', ') : 'none'} · Calls: ${mod.invocations} · Avg: ${mod.avgLatencyMs}ms
                  </div>
                </div>
                <button type="button" data-toggle-mod="${escapeHTML(mod.id)}" class="px-3 py-1.5 rounded-lg text-xs font-medium shrink-0 ${mod.enabled ? 'bg-emerald-950/70 border border-emerald-600/50 text-emerald-300' : 'bg-slate-800 text-slate-400'}">
                  ${mod.enabled ? 'Enabled' : 'Disabled'}
                </button>
              </div>`
              )
              .join('')}
          </div>
        </section>
      </div>

      <div class="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section class="lg:col-span-5 surface-panel rounded-2xl p-5 space-y-3">
          <h3 class="text-base font-semibold text-slate-100">${fa ? 'احراز هویت مدیر سرور خودمیزبان' : 'Self-Hosted Admin Session'}</h3>
          <div class="text-xs text-slate-400">
            Status: ${
              adminStatus.authenticated
                ? '<span class="text-emerald-400 font-semibold">Authenticated (Bearer token active in memory)</span>'
                : adminStatus.claimed
                  ? 'Admin claimed — enter passcode to unlock server persistence sync.'
                  : 'Unclaimed — claim initial admin passcode (min 8 chars) for self-hosted server sync.'
            }
          </div>
          <form id="adminAuthForm" class="flex flex-wrap gap-2">
            <input id="adminPassInput" type="password" autocomplete="off" placeholder="Admin passcode (min 8 chars)…" class="flex-1 min-w-[180px] bg-[#070a0f] border border-slate-800 rounded-xl px-3 py-2 text-xs text-slate-100" />
            <button type="submit" class="px-3.5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-medium whitespace-nowrap shrink-0">
              ${adminStatus.claimed ? 'Unlock Admin' : 'Claim Admin'}
            </button>
            ${
              adminStatus.authenticated
                ? `<button type="button" id="btnSyncServer" class="px-3.5 py-2 rounded-xl bg-emerald-700 hover:bg-emerald-600 text-white text-xs font-medium whitespace-nowrap shrink-0">Sync Memory & KB to Server</button>`
                : ''
            }
          </form>

          <div class="border-t border-slate-800 pt-3 space-y-2">
            <h4 class="text-xs font-semibold text-slate-200">Nononick Website Embed (Single Script Tag)</h4>
            <pre class="surface-inset rounded-xl p-3 text-[11px] text-cyan-200 overflow-x-auto">&lt;script src="/nononick-widget.js" data-mode="local" data-lang="fa" data-title="Nononick YCCA"&gt;&lt;/script&gt;</pre>
            <p class="text-xs text-slate-400">Set <code>data-mode="server"</code> to stream from your self-hosted <code>/api/infer</code> Express proxy.</p>
          </div>
        </section>

        <section class="lg:col-span-7 surface-panel rounded-2xl p-5 space-y-3">
          <h3 class="text-base font-semibold text-slate-100">${fa ? 'گزارش امنیت، استقرار و محدودیت‌های صادقانه' : 'Security Audit, Deployment & Honest Limitations'}</h3>
          <div class="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
            ${SECURITY_AUDIT_ITEMS.map(
              (item) => `
              <div class="surface-inset rounded-xl p-3 space-y-1">
                <div class="font-semibold text-emerald-300">${escapeHTML(item.control)}</div>
                <div class="text-slate-400">${escapeHTML(item.detail)}</div>
              </div>`
            ).join('')}
          </div>
          <div class="surface-inset rounded-xl p-3 text-xs text-slate-300 space-y-1">
            <div class="font-semibold text-amber-300">Honest Performance & Scientific Scope</div>
            <p>1. Zero-download <strong>YNLC Local Core</strong> is a compact (~20K param) recurrent architecture + deterministic AST + hybrid BM25/vector RRF engine — it provides grounded retrieval and safe math, not open-ended pretrained LLM prose.</p>
            <p>2. Downloading <strong>Qwen2.5-0.5B</strong> or <strong>SmolLM2-360M</strong> runs genuine transformer weights in-browser via WebGPU/WASM, bounded by browser RAM (~1.5–2.5 GB) and slower first-load weight downloads.</p>
            <p>3. For full 3B–32B+ Persian & multi-step generation, configure <code>SELF_HOSTED_LLM_URL</code> (e.g. Ollama / vLLM) in server environment variables and switch to Self-Hosted Mode.</p>
          </div>
        </section>
      </div>
    </div>`;
}
