import type { CognitiveOrchestrator } from '../core/cognitiveOrchestrator.ts';
import { BenchmarkSuite, type UnitTestResult } from '../eval/benchmarkSuite.ts';
import type { HardwareCapabilities } from '../inference/llmEngine.ts';
import type { ConsolidationReport } from '../learning/skillConsolidation.ts';
import type {
  AssistantResponse,
  BenchmarkRow,
  LanguageCode,
  MemoryRecallHit,
  MemoryTier,
} from '../types.ts';
import type { AmbientCognitiveScene } from '../visual/ambientScene.ts';
import {
  renderAdminAndDocsTab,
  renderAssistantTab,
  renderBenchmarksTab,
  renderKnowledgeTab,
  renderLearningTab,
  renderMemoryTab,
  type TabId,
} from './sections.ts';

export class AppView {
  private root: HTMLElement;
  private orchestrator: CognitiveOrchestrator;
  private benchSuite = new BenchmarkSuite();
  private ambient: AmbientCognitiveScene | null;

  private activeTab: TabId = 'assistant';
  private lang: LanguageCode = 'en';
  private messages: AssistantResponse[] = [];
  private activeTrace: AssistantResponse | null = null;
  private selectedEffort: string = 'auto';
  private busy = false;
  private fastBusy = false;
  private benchBusy = false;

  private activeTierFilter: MemoryTier | 'all' = 'all';
  private recallHits: MemoryRecallHit[] = [];
  private kbSearchQuery = '';
  private retrievalEval: {
    recallAt1: number;
    recallAt5: number;
    mrr: number;
    tested: number;
  } | null = null;

  private lastConsolidationReport: ConsolidationReport | null = null;
  private ablationRows: BenchmarkRow[] = [];
  private ablationExecutedAt: string | null = null;
  private unitTests: UnitTestResult[] = [];

  private caps: HardwareCapabilities | null = null;
  private modelLoadStatus = '';
  private adminToken = '';
  private adminStatus = { claimed: false, envManaged: false, authenticated: false };
  private toastMessage = '';
  private toastTimer = 0;

  constructor(
    root: HTMLElement,
    orchestrator: CognitiveOrchestrator,
    ambient: AmbientCognitiveScene | null
  ) {
    this.root = root;
    this.orchestrator = orchestrator;
    this.ambient = ambient;
  }

  async init(): Promise<void> {
    await this.orchestrator.init();
    this.caps = await this.orchestrator.llm.detectCapabilities();
    await this.refreshAdminStatus();
    this.render();
  }

  private showToast(msg: string): void {
    this.toastMessage = msg;
    window.clearTimeout(this.toastTimer);
    this.render();
    this.toastTimer = window.setTimeout(() => {
      this.toastMessage = '';
      this.render();
    }, 4500);
  }

  private async refreshAdminStatus(): Promise<void> {
    try {
      const headers: Record<string, string> = {};
      if (this.adminToken) headers.Authorization = `Bearer ${this.adminToken}`;
      const resp = await fetch('/api/admin/status', { headers });
      if (resp.ok) {
        this.adminStatus = (await resp.json()) as typeof this.adminStatus;
      }
    } catch {
      // Offline / static preview
    }
  }

  render(): void {
    const fa = this.lang === 'fa';
    const mode = this.orchestrator.llm.getMode();
    const counts = this.orchestrator.memory.getCountsByTier();
    const totalMem = Object.values(counts).reduce((a, b) => a + b, 0);

    const tabs: Array<{ id: TabId; labelEn: string; labelFa: string }> = [
      { id: 'assistant', labelEn: 'Assistant & Trace', labelFa: 'دستیار و ردّ پردازش' },
      { id: 'memory', labelEn: 'Nested Memory', labelFa: 'حافظه ۶ لایه' },
      { id: 'knowledge', labelEn: 'Knowledge Base', labelFa: 'پایگاه دانش' },
      { id: 'learning', labelEn: 'Fast Weights', labelFa: 'یادگیری تطبیقی' },
      { id: 'benchmarks', labelEn: 'Benchmarks', labelFa: 'ارزیابی و آزمون' },
      { id: 'admin', labelEn: 'Models & Admin', labelFa: 'مدل‌ها و مدیریت' },
    ];

    let tabContent = '';
    if (this.activeTab === 'assistant') {
      tabContent = renderAssistantTab({
        lang: this.lang,
        messages: this.messages,
        activeTrace: this.activeTrace,
        threshold: this.orchestrator.getConfidenceThreshold(),
        selectedEffort: this.selectedEffort,
        busy: this.busy,
      });
    } else if (this.activeTab === 'memory') {
      tabContent = renderMemoryTab({
        lang: this.lang,
        counts,
        items: this.orchestrator.memory.getAll(),
        recallHits: this.recallHits,
        cycle: this.orchestrator.memory.getCycle(),
        footprintKb: this.orchestrator.memory.estimateFootprintKb(),
        activeTierFilter: this.activeTierFilter,
      });
    } else if (this.activeTab === 'knowledge') {
      tabContent = renderKnowledgeTab({
        lang: this.lang,
        chunks: this.orchestrator.kb.getAllChunks(),
        searchQuery: this.kbSearchQuery,
        retrievalEval: this.retrievalEval,
      });
    } else if (this.activeTab === 'learning') {
      tabContent = renderLearningTab({
        lang: this.lang,
        paramCount: this.orchestrator.fastWeights.getParameterCount(),
        calibratorVersion: this.orchestrator.fastWeights.calibrator.version,
        projectionVersion: this.orchestrator.fastWeights.projection.version,
        ynlcVersion: this.orchestrator.fastWeights.ynlcCore.version,
        strategyStats: this.orchestrator.experiences.getAllStats(),
        experiences: this.orchestrator.experiences.getRecords(40),
        lastReport: this.lastConsolidationReport,
        fastBusy: this.fastBusy,
      });
    } else if (this.activeTab === 'benchmarks') {
      tabContent = renderBenchmarksTab({
        lang: this.lang,
        ablationRows: this.ablationRows,
        unitTests: this.unitTests,
        benchBusy: this.benchBusy,
        executedAt: this.ablationExecutedAt,
        suiteRef: this.benchSuite,
      });
    } else {
      tabContent = renderAdminAndDocsTab({
        lang: this.lang,
        mode,
        selectedModelId: this.orchestrator.llm.getSelectedModelId(),
        webModelLoaded: this.orchestrator.llm.isWebModelLoaded(),
        modelLoadStatus: this.modelLoadStatus,
        caps: this.caps,
        modules: this.orchestrator.registry.getAll(),
        adminStatus: this.adminStatus,
      });
    }

    this.root.innerHTML = `
      <div dir="${fa ? 'rtl' : 'ltr'}" class="max-w-[1360px] mx-auto px-4 sm:px-6 py-5 space-y-5">
        <header class="surface-panel rounded-2xl px-5 py-4 flex flex-wrap items-center justify-between gap-4">
          <div class="flex items-center gap-3.5">
            <div class="w-10 h-10 rounded-xl bg-cyan-950/80 border border-cyan-500/40 flex items-center justify-center font-mono font-bold text-cyan-300">
              NY
            </div>
            <div>
              <h1 class="text-lg font-semibold tracking-tight text-slate-100">Nononick YCCA AI</h1>
              <p class="text-xs text-slate-400">
                ${mode === 'self-hosted' ? 'Self-Hosted Server Mode' : 'Browser-Local Independent Mode'} · ${this.orchestrator.kb.size()} KB chunks · ${totalMem} memories · 0 external AI APIs
              </p>
            </div>
          </div>

          <div class="flex flex-wrap items-center gap-2">
            <button type="button" id="btnToggleLang" class="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 whitespace-nowrap shrink-0">
              ${fa ? 'English (LTR)' : 'فارسی (RTL)'}
            </button>
            <button type="button" id="btnPreviewWidget" class="px-3.5 py-2 rounded-xl bg-cyan-950/80 hover:bg-cyan-900 border border-cyan-600/50 text-cyan-200 text-xs font-medium whitespace-nowrap shrink-0">
              ${fa ? 'پیش‌نمایش ویجت چت' : 'Toggle Floating Widget'}
            </button>
          </div>
        </header>

        <nav aria-label="Workspace Sections" class="flex items-center gap-1.5 overflow-x-auto pb-1">
          ${tabs
            .map(
              (t) => `
            <button type="button" data-tab="${t.id}" class="px-4 py-2 rounded-xl text-xs font-medium whitespace-nowrap shrink-0 border transition ${
                this.activeTab === t.id
                  ? 'bg-cyan-600/20 border-cyan-500/60 text-cyan-200'
                  : 'bg-slate-900/70 border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
              }">
              ${fa ? t.labelFa : t.labelEn}
            </button>`
            )
            .join('')}
        </nav>

        ${
          this.toastMessage
            ? `<div role="status" class="surface-elevated rounded-xl px-4 py-2.5 text-xs text-cyan-200 border-cyan-500/50">${this.toastMessage.replace(/</g, '&lt;')}</div>`
            : ''
        }

        <main>${tabContent}</main>
      </div>
    `;

    this.bindEvents();
  }

  private bindEvents(): void {
    // Global header & nav
    this.root.querySelectorAll<HTMLButtonElement>('[data-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = btn.getAttribute('data-tab') as TabId | null;
        if (next) {
          this.activeTab = next;
          this.render();
        }
      });
    });

    this.root.querySelector('#btnToggleLang')?.addEventListener('click', () => {
      this.lang = this.lang === 'en' ? 'fa' : 'en';
      this.render();
    });

    this.root.querySelector('#btnPreviewWidget')?.addEventListener('click', () => {
      const w = (window as unknown as { NononickWidget?: { toggle: () => void } }).NononickWidget;
      if (w) {
        w.toggle();
      } else {
        const script = document.createElement('script');
        script.src = '/nononick-widget.js';
        script.setAttribute('data-mode', 'local');
        script.setAttribute('data-lang', this.lang);
        script.setAttribute('data-title', 'Nononick YCCA');
        script.onload = () => {
          (window as unknown as { NononickWidget?: { open: () => void } }).NononickWidget?.open();
        };
        document.body.appendChild(script);
      }
    });

    // Tab 1: Assistant
    this.root.querySelector('#btnSampleMath')?.addEventListener('click', () => {
      const input = this.root.querySelector<HTMLTextAreaElement>('#askInput');
      if (input) input.value = '12 * (3 + 4)';
    });
    this.root.querySelector('#btnSampleFa')?.addEventListener('click', () => {
      const input = this.root.querySelector<HTMLTextAreaElement>('#askInput');
      if (input) input.value = 'ویژگی استقلال سیستم Nononick YCCA چیست؟';
    });
    this.root.querySelector('#effortSelect')?.addEventListener('change', (e) => {
      this.selectedEffort = (e.target as HTMLSelectElement).value;
    });
    this.root.querySelector('#thresholdInput')?.addEventListener('change', (e) => {
      this.orchestrator.setConfidenceThreshold(Number((e.target as HTMLInputElement).value));
    });
    this.root.querySelector('#btnStopGen')?.addEventListener('click', () => {
      this.orchestrator.llm.stopGeneration();
      this.busy = false;
      this.render();
    });

    this.root.querySelector('#askForm')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      const input = this.root.querySelector<HTMLTextAreaElement>('#askInput');
      const q = input?.value.trim() || '';
      if (!q || this.busy) return;
      this.busy = true;
      this.ambient?.pulseActivity(1.1);
      this.render();

      try {
        const resp = await this.orchestrator.ask(q, {
          requestedEffort: this.selectedEffort as 'auto' | 'fast' | 'standard' | 'deep',
        });
        this.messages.push(resp);
        this.activeTrace = resp;
      } catch (err) {
        this.showToast(`Error: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        this.busy = false;
        this.render();
      }
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-select-trace]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.getAttribute('data-select-trace');
        const found = this.messages.find((m) => m.id === id) || null;
        this.activeTrace = found;
        this.render();
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-copy-resp]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-copy-resp');
        const found = this.messages.find((m) => m.id === id);
        if (found && navigator.clipboard) {
          await navigator.clipboard.writeText(found.answer);
          this.showToast('Response copied to clipboard.');
        }
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-fb-exp]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const expId = btn.getAttribute('data-fb-exp') || '';
        const kind = (btn.getAttribute('data-fb-kind') as 'positive' | 'negative') || 'positive';
        await this.orchestrator.submitFeedback(expId, kind);
        this.showToast(`Recorded ${kind} feedback for ${expId}.`);
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-teach-btn]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const expId = btn.getAttribute('data-teach-btn') || '';
        const input = this.root.querySelector<HTMLInputElement>(
          `[data-teach-input="${expId}"]`
        );
        const text = input?.value.trim() || '';
        if (!text) return;
        await this.orchestrator.submitFeedback(expId, 'corrected', text);
        this.showToast('Verified correction saved to Knowledge Base & Experience Replay.');
        this.render();
      });
    });

    // Tab 2: Memory
    this.root.querySelectorAll<HTMLButtonElement>('[data-tier-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const tier = btn.getAttribute('data-tier-filter') as MemoryTier | 'all';
        this.activeTierFilter = tier;
        this.render();
      });
    });

    this.root.querySelector('#addMemForm')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      const text =
        this.root.querySelector<HTMLInputElement>('#newMemText')?.value.trim() || '';
      const tier =
        (this.root.querySelector<HTMLSelectElement>('#newMemTier')?.value as MemoryTier) ||
        'episodic';
      if (!text) return;
      const res = this.orchestrator.memory.add({
        tier,
        text,
        source: 'manual-admin',
        verified: tier === 'knowledge' || tier === 'skill',
      });
      await this.orchestrator.memory.persist();
      this.showToast(res.deduplicated ? 'Duplicate trace reinforced.' : `Stored in ${tier} memory.`);
      this.render();
    });

    this.root.querySelector('#recallMemForm')?.addEventListener('submit', (e) => {
      e.preventDefault();
      const q =
        this.root.querySelector<HTMLInputElement>('#recallQueryInput')?.value.trim() || '';
      if (!q) return;
      const projector = this.orchestrator.fastWeights.projection.active
        ? (v: Float32Array) => this.orchestrator.fastWeights.projection.project(v)
        : undefined;
      this.recallHits = this.orchestrator.memory.recall(q, { limit: 6, projector });
      this.render();
    });

    this.root.querySelector('#btnMemSleep')?.addEventListener('click', async () => {
      const report = this.orchestrator.memory.consolidate();
      await this.orchestrator.memory.persist();
      this.ambient?.pulseActivity(0.9);
      this.showToast(
        `Sleep cycle #${report.cycle}: ${report.consolidatedClusters} consolidated, ${report.compressedCount} compressed, ${report.prunedCount} pruned.`
      );
      this.render();
    });

    this.root.querySelector('#btnMemForget')?.addEventListener('click', async () => {
      const removed = this.orchestrator.memory.forgetLowConfidence(0.45);
      await this.orchestrator.memory.persist();
      this.showToast(`Removed ${removed} low-confidence unverified trace(s).`);
      this.render();
    });

    this.root.querySelector('#btnMemExport')?.addEventListener('click', () => {
      this.downloadJson(
        this.orchestrator.memory.exportSnapshot(),
        'nononick-ycca-memory.json'
      );
    });

    this.root.querySelector('#memImportFile')?.addEventListener('change', async (e) => {
      const file = (e.target as HTMLInputElement).files?.[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        const res = this.orchestrator.memory.importSnapshot(parsed);
        await this.orchestrator.memory.persist();
        this.showToast(`Imported ${res.imported} memory item(s).`);
        this.render();
      } catch (err) {
        this.showToast(`Import error: ${err instanceof Error ? err.message : String(err)}`);
      }
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-del-mem]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-del-mem') || '';
        this.orchestrator.memory.deleteItem(id);
        await this.orchestrator.memory.persist();
        this.render();
      });
    });

    // Tab 3: Knowledge Base
    this.root.querySelector('#ingestForm')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      const title =
        this.root.querySelector<HTMLInputElement>('#kbTitleInput')?.value.trim() ||
        'Custom Document';
      const source =
        this.root.querySelector<HTMLInputElement>('#kbSourceInput')?.value.trim() ||
        'admin-ingest';
      const content =
        this.root.querySelector<HTMLTextAreaElement>('#kbBodyInput')?.value.trim() || '';
      const verified =
        this.root.querySelector<HTMLInputElement>('#kbVerifiedCheck')?.checked ?? true;
      if (!content) return;
      const res = this.orchestrator.kb.ingestDocument({
        title,
        content,
        source,
        verified,
      });
      await this.orchestrator.kb.persist();
      this.showToast(`Ingested ${res.chunksAdded} structured chunk(s).`);
      this.render();
    });

    this.root.querySelector('#btnLoadPersianKb')?.addEventListener('click', async () => {
      try {
        const res = await this.orchestrator.kb.loadBundledPersianDataset(471);
        this.showToast(`Loaded ${res.loaded} new Persian knowledge facts (total ${res.total}).`);
        this.render();
      } catch (err) {
        this.showToast(`Dataset load error: ${err instanceof Error ? err.message : String(err)}`);
      }
    });

    this.root.querySelector('#btnEvalKb')?.addEventListener('click', () => {
      const projector = this.orchestrator.fastWeights.projection.active
        ? (v: Float32Array) => this.orchestrator.fastWeights.projection.project(v)
        : undefined;
      this.retrievalEval = this.orchestrator.kb.evaluateRetrievalQuality(projector);
      this.render();
    });

    this.root.querySelector('#btnExportKb')?.addEventListener('click', () => {
      this.downloadJson(
        this.orchestrator.kb.exportSnapshot(),
        'nononick-ycca-knowledge.json'
      );
    });

    this.root.querySelector('#kbImportFile')?.addEventListener('change', async (e) => {
      const file = (e.target as HTMLInputElement).files?.[0];
      if (!file) return;
      try {
        const parsed = JSON.parse(await file.text());
        const res = this.orchestrator.kb.importSnapshot(parsed);
        await this.orchestrator.kb.persist();
        this.showToast(`Imported ${res.imported} knowledge chunk(s).`);
        this.render();
      } catch (err) {
        this.showToast(`Import error: ${err instanceof Error ? err.message : String(err)}`);
      }
    });

    this.root.querySelector('#kbSearchInput')?.addEventListener('input', (e) => {
      this.kbSearchQuery = (e.target as HTMLInputElement).value;
      this.render();
      const el = this.root.querySelector<HTMLInputElement>('#kbSearchInput');
      if (el) {
        el.focus();
        el.setSelectionRange(el.value.length, el.value.length);
      }
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-toggle-kb]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-toggle-kb') || '';
        const chunk = this.orchestrator.kb.getAllChunks().find((c) => c.id === id);
        if (chunk) {
          this.orchestrator.kb.updateChunk(id, { verified: !chunk.verified });
          await this.orchestrator.kb.persist();
          this.render();
        }
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-del-kb]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-del-kb') || '';
        this.orchestrator.kb.deleteChunk(id);
        await this.orchestrator.kb.persist();
        this.render();
      });
    });

    // Tab 4: Learning & Fast Weights
    this.root.querySelector('#btnConsolidateRun')?.addEventListener('click', async () => {
      if (this.fastBusy) return;
      this.fastBusy = true;
      this.ambient?.pulseActivity(1.2);
      this.render();
      try {
        this.lastConsolidationReport =
          await this.orchestrator.consolidation.runConsolidation({
            memory: this.orchestrator.memory,
            experiences: this.orchestrator.experiences,
            fastWeights: this.orchestrator.fastWeights,
            kb: this.orchestrator.kb,
          });
        await this.orchestrator.memory.persist();
        this.showToast(this.lastConsolidationReport.summary);
      } catch (err) {
        this.showToast(`Consolidation error: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        this.fastBusy = false;
        this.render();
      }
    });

    this.root.querySelector('#btnRollbackWeights')?.addEventListener('click', async () => {
      const ok = this.orchestrator.fastWeights.rollbackLast();
      if (ok) await this.orchestrator.fastWeights.persist();
      this.showToast(ok ? 'Rolled back to previous parameter snapshot.' : 'No previous snapshot in buffer.');
      this.render();
    });

    this.root.querySelector('#btnResetWeights')?.addEventListener('click', async () => {
      this.orchestrator.fastWeights.resetAll();
      await this.orchestrator.fastWeights.persist();
      this.showToast('Fast weights reset to initial identity/untrained state.');
      this.render();
    });

    // Tab 5: Benchmarks
    this.root.querySelector('#btnRunAblation')?.addEventListener('click', async () => {
      if (this.benchBusy) return;
      this.benchBusy = true;
      this.ambient?.pulseActivity(1.2);
      this.render();
      try {
        const res = await this.benchSuite.runFullAblationSuite(this.orchestrator);
        this.ablationRows = res.rows;
        this.ablationExecutedAt = res.executedAt;
        this.unitTests = this.benchSuite.runUnitAndGradientTests();
        this.showToast(`Completed 6-way ablation suite across ${res.rows[0]?.samples ?? 0} probes.`);
      } finally {
        this.benchBusy = false;
        this.render();
      }
    });

    this.root.querySelector('#btnRunUnitTests')?.addEventListener('click', () => {
      this.unitTests = this.benchSuite.runUnitAndGradientTests();
      const passed = this.unitTests.filter((t) => t.passed).length;
      this.showToast(`Unit & gradient tests: ${passed}/${this.unitTests.length} passed.`);
      this.render();
    });

    this.root.querySelector('#btnExportBench')?.addEventListener('click', () => {
      this.downloadJson(
        {
          schema: 'nononick-ycca-benchmark/v1',
          executedAt: this.ablationExecutedAt,
          ablationRows: this.ablationRows,
          unitTests: this.unitTests,
        },
        'nononick-ycca-benchmarks.json'
      );
    });

    // Tab 6: Models, Architecture Evolution & Admin
    this.root.querySelectorAll<HTMLButtonElement>('[data-set-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const m = btn.getAttribute('data-set-mode') as 'browser-local' | 'self-hosted';
        this.orchestrator.llm.setMode(m);
        this.showToast(`Switched execution mode to ${m}.`);
        this.render();
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-select-model]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const id = btn.getAttribute('data-select-model') || '';
        this.orchestrator.llm.selectModel(id);
        this.showToast(`Selected model profile: ${id}`);
        this.render();
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-load-hf]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-load-hf') || '';
        this.modelLoadStatus = `Starting download/init for ${id}…`;
        this.render();
        const res = await this.orchestrator.llm.loadBrowserOpenWeightModel(id, (st) => {
          const pct = st.progress !== undefined ? ` (${Math.round(st.progress)}%)` : '';
          this.modelLoadStatus = `${st.stage}${st.file ? ` · ${st.file}` : ''}${pct}`;
          const statusEl = this.root.querySelector('#modelLoadMsg');
          if (statusEl) statusEl.textContent = this.modelLoadStatus;
        });
        this.modelLoadStatus = res.message;
        this.showToast(res.message);
        this.render();
      });
    });

    this.root.querySelectorAll<HTMLButtonElement>('[data-toggle-mod]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const id = btn.getAttribute('data-toggle-mod') || '';
        const current = this.orchestrator.registry.isEnabled(id);
        const res = this.orchestrator.registry.setEnabled(id, !current, true);
        await this.orchestrator.registry.persist();
        this.showToast(res.message);
        this.render();
      });
    });

    this.root.querySelector('#btnModRollback')?.addEventListener('click', async () => {
      const ok = this.orchestrator.registry.rollback();
      if (ok) await this.orchestrator.registry.persist();
      this.showToast(ok ? 'Module registry rolled back.' : 'No previous module snapshot.');
      this.render();
    });

    this.root.querySelector('#btnModReset')?.addEventListener('click', async () => {
      this.orchestrator.registry.resetAllEnabled();
      await this.orchestrator.registry.persist();
      this.showToast('All 8 cognitive modules enabled.');
      this.render();
    });

    this.root.querySelector('#adminAuthForm')?.addEventListener('submit', async (e) => {
      e.preventDefault();
      const pass =
        this.root.querySelector<HTMLInputElement>('#adminPassInput')?.value || '';
      if (!pass) return;
      const endpoint = this.adminStatus.claimed ? '/api/admin/login' : '/api/admin/claim';
      try {
        const resp = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ passcode: pass }),
        });
        const data = (await resp.json()) as { token?: string; error?: string };
        if (!resp.ok || !data.token) {
          this.showToast(data.error || `Auth failed (${resp.status})`);
          return;
        }
        this.adminToken = data.token;
        await this.refreshAdminStatus();
        this.showToast('Admin session authenticated in memory.');
        this.render();
      } catch (err) {
        this.showToast(`Auth error: ${err instanceof Error ? err.message : String(err)}`);
      }
    });

    this.root.querySelector('#btnSyncServer')?.addEventListener('click', async () => {
      if (!this.adminToken) return;
      try {
        const headers = {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${this.adminToken}`,
        };
        const [r1, r2] = await Promise.all([
          fetch('/api/memory', {
            method: 'POST',
            headers,
            body: JSON.stringify(this.orchestrator.memory.exportSnapshot()),
          }),
          fetch('/api/knowledge', {
            method: 'POST',
            headers,
            body: JSON.stringify(this.orchestrator.kb.exportSnapshot()),
          }),
        ]);
        if (r1.ok && r2.ok) {
          this.showToast('Synced Memory & Knowledge Base to self-hosted server storage.');
        } else {
          this.showToast('Server sync failed. Check admin token.');
        }
      } catch (err) {
        this.showToast(`Sync error: ${err instanceof Error ? err.message : String(err)}`);
      }
    });
  }

  private downloadJson(data: unknown, filename: string): void {
    const blob = new Blob([JSON.stringify(data, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}
