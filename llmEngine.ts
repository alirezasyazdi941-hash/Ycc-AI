import { detectLanguage, normalizeText } from '../core/text.ts';
import type {
  ExecutionMode,
  KnowledgeHit,
  MemoryRecallHit,
  ModelBackendId,
  ModelSpec,
  StrategyKind,
} from '../types.ts';

export const MODEL_CATALOG: ModelSpec[] = [
  {
    id: 'ynlc-local-core',
    backend: 'ynlc-local',
    label: 'YNLC Local Core + Grounded RAG',
    paramsLabel: '~20K trainable params + RRF/AST',
    quantization: 'Float32 (JS)',
    minRamGb: 0.2,
    webgpuRecommended: false,
    persianSupport: 'Strong',
    reasoningSupport: 'Narrow',
    offlineCapable: true,
    notes:
      'Instant zero-download browser execution. Combines real trainable YNLC recurrent weights, deterministic arithmetic AST, and hybrid RRF evidence synthesis. Honest scope: not a pretrained generative LLM.',
  },
  {
    id: 'onnx-community/Qwen2.5-0.5B-Instruct',
    backend: 'webgpu-wasm',
    label: 'Qwen2.5-0.5B-Instruct (ONNX WebGPU/WASM)',
    hfModelId: 'onnx-community/Qwen2.5-0.5B-Instruct',
    paramsLabel: '0.5B parameters',
    quantization: 'q4 / fp16',
    minRamGb: 2.5,
    webgpuRecommended: true,
    persianSupport: 'Moderate',
    reasoningSupport: 'Moderate',
    offlineCapable: true,
    notes:
      'Open-weight compact multilingual model executed locally in the browser via @huggingface/transformers (WebGPU accelerated, WASM fallback). Cached locally after initial model weights download.',
  },
  {
    id: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    backend: 'webgpu-wasm',
    label: 'SmolLM2-360M-Instruct (ONNX WebGPU/WASM)',
    hfModelId: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    paramsLabel: '360M parameters',
    quantization: 'q4',
    minRamGb: 1.5,
    webgpuRecommended: true,
    persianSupport: 'Basic',
    reasoningSupport: 'Moderate',
    offlineCapable: true,
    notes:
      'Lightweight open-weight English-first instruction model for low-RAM browsers. Fast local startup on WebGPU or WASM.',
  },
  {
    id: 'self-hosted-ollama-vllm',
    backend: 'self-hosted-server',
    label: 'Self-Hosted Server (Ollama / llama.cpp / vLLM)',
    paramsLabel: '3B–32B+ open-weight',
    quantization: 'Q4_K_M / FP16',
    minRamGb: 8,
    webgpuRecommended: false,
    persianSupport: 'Strong',
    reasoningSupport: 'Strong',
    offlineCapable: true,
    notes:
      'Runs on your own infrastructure behind /api/infer. Keeps private server endpoints and credentials out of browser JS while delivering stronger Persian & multi-step reasoning.',
  },
];

export interface HardwareCapabilities {
  webgpuAvailable: boolean;
  wasmAvailable: boolean;
  deviceMemoryGb: number | null;
  hardwareConcurrency: number;
  selfHostedAvailable: boolean;
  selfHostedModelName: string | null;
}

export class LanguageModelEngine {
  private executionMode: ExecutionMode = 'browser-local';
  private activeBackend: ModelBackendId = 'ynlc-local';
  private selectedModelId = 'ynlc-local-core';
  private generatorPipeline: unknown = null;
  private loadedHfModelId: string | null = null;
  private loadingModel = false;
  private abortController: AbortController | null = null;
  private selfHostedStatus: { available: boolean; model: string | null } = {
    available: false,
    model: null,
  };

  getMode(): ExecutionMode {
    return this.executionMode;
  }

  getBackend(): ModelBackendId {
    return this.activeBackend;
  }

  getSelectedModelId(): string {
    return this.selectedModelId;
  }

  isWebModelLoaded(): boolean {
    return Boolean(this.generatorPipeline && this.loadedHfModelId);
  }

  isLoading(): boolean {
    return this.loadingModel;
  }

  setMode(mode: ExecutionMode): void {
    this.executionMode = mode;
    if (mode === 'self-hosted') {
      this.activeBackend = 'self-hosted-server';
      this.selectedModelId = 'self-hosted-ollama-vllm';
    } else if (this.activeBackend === 'self-hosted-server') {
      this.activeBackend = this.isWebModelLoaded() ? 'webgpu-wasm' : 'ynlc-local';
      this.selectedModelId = this.loadedHfModelId ?? 'ynlc-local-core';
    }
  }

  selectModel(modelId: string): void {
    const spec = MODEL_CATALOG.find((m) => m.id === modelId);
    if (!spec) return;
    this.selectedModelId = spec.id;
    this.activeBackend = spec.backend;
    this.executionMode =
      spec.backend === 'self-hosted-server' ? 'self-hosted' : 'browser-local';
  }

  async detectCapabilities(): Promise<HardwareCapabilities> {
    const nav = typeof navigator !== 'undefined' ? (navigator as Navigator & { gpu?: unknown; deviceMemory?: number }) : null;
    let webgpuAvailable = false;
    if (nav && nav.gpu && typeof (nav.gpu as { requestAdapter?: () => Promise<unknown> }).requestAdapter === 'function') {
      try {
        const adapter = await (nav.gpu as { requestAdapter: () => Promise<unknown> }).requestAdapter();
        webgpuAvailable = Boolean(adapter);
      } catch {
        webgpuAvailable = false;
      }
    }

    try {
      const resp = await fetch('/api/capabilities');
      if (resp.ok) {
        const data = (await resp.json()) as {
          selfHostedConfigured?: boolean;
          modelName?: string | null;
        };
        this.selfHostedStatus = {
          available: Boolean(data.selfHostedConfigured),
          model: data.modelName ?? null,
        };
      }
    } catch {
      this.selfHostedStatus = { available: false, model: null };
    }

    return {
      webgpuAvailable,
      wasmAvailable: typeof WebAssembly === 'object',
      deviceMemoryGb: nav?.deviceMemory ?? null,
      hardwareConcurrency: nav?.hardwareConcurrency ?? 4,
      selfHostedAvailable: this.selfHostedStatus.available,
      selfHostedModelName: this.selfHostedStatus.model,
    };
  }

  /**
   * Loads a quantized open-weight ONNX model directly in the browser via @huggingface/transformers (WebGPU or WASM).
   */
  async loadBrowserOpenWeightModel(
    modelId: string,
    onProgress?: (status: { stage: string; progress?: number; file?: string }) => void
  ): Promise<{ ok: boolean; device: 'webgpu' | 'wasm'; message: string }> {
    const spec = MODEL_CATALOG.find((m) => m.id === modelId && m.backend === 'webgpu-wasm');
    if (!spec?.hfModelId) {
      return { ok: false, device: 'wasm', message: 'Selected model is not a browser ONNX model.' };
    }

    this.loadingModel = true;
    try {
      const caps = await this.detectCapabilities();
      const device: 'webgpu' | 'wasm' = caps.webgpuAvailable ? 'webgpu' : 'wasm';
      onProgress?.({ stage: `Initializing @huggingface/transformers (${device.toUpperCase()})…` });

      const transformers = await import('@huggingface/transformers');
      transformers.env.allowLocalModels = false;
      transformers.env.useBrowserCache = true;

      const pipe = await transformers.pipeline('text-generation', spec.hfModelId, {
        device,
        dtype: device === 'webgpu' ? 'q4' : 'q8',
        progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
          onProgress?.({
            stage: info.status ?? 'downloading',
            progress: typeof info.progress === 'number' ? info.progress : undefined,
            file: info.file,
          });
        },
      });

      this.generatorPipeline = pipe;
      this.loadedHfModelId = spec.hfModelId;
      this.selectedModelId = spec.id;
      this.activeBackend = 'webgpu-wasm';
      this.executionMode = 'browser-local';

      return {
        ok: true,
        device,
        message: `Loaded ${spec.label} on ${device.toUpperCase()}.`,
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      return {
        ok: false,
        device: 'wasm',
        message: `Open-weight browser load failed (${msg}). Falling back to YNLC Local Core.`,
      };
    } finally {
      this.loadingModel = false;
    }
  }

  stopGeneration(): void {
    this.abortController?.abort();
    this.abortController = null;
  }

  buildMemoryAwarePrompt({
    question,
    knowledgeHits,
    memoryHits,
    priorAttempt,
    critiqueNotes,
    maxTokens,
  }: {
    question: string;
    knowledgeHits: KnowledgeHit[];
    memoryHits: MemoryRecallHit[];
    priorAttempt?: string;
    critiqueNotes?: string;
    maxTokens: number;
  }): { systemPrompt: string; userPrompt: string; estimatedTokens: number } {
    const lang = detectLanguage(question);
    const evidenceLines = knowledgeHits
      .slice(0, 4)
      .map(
        (k, i) =>
          `[KB-${i + 1} | ${k.chunk.source} | verified=${k.chunk.verified}] ${k.chunk.text}`
      );
    const memoryLines = memoryHits
      .slice(0, 3)
      .map(
        (m, i) =>
          `[MEM-${i + 1} | ${m.item.tier} | verified=${m.item.verified}] ${m.item.text}`
      );

    const systemPrompt =
      lang === 'fa'
        ? 'شما دستیار شناختی مستقل Nononick YCCA هستید. فقط بر اساس شواهد ارائه‌شده پاسخ دقیق و مختصر بدهید. اگر شواهد کافی نیست، صریحاً عدم قطعیت را اعلام کنید و حدس نزنید.'
        : 'You are Nononick YCCA, an independent cognitive assistant. Answer concisely and strictly from the retrieved evidence. If evidence is insufficient, state uncertainty explicitly rather than guessing.';

    const parts: string[] = [];
    if (evidenceLines.length) parts.push(`Evidence:\n${evidenceLines.join('\n')}`);
    if (memoryLines.length) parts.push(`Memory:\n${memoryLines.join('\n')}`);
    if (priorAttempt && critiqueNotes) {
      parts.push(`Previous attempt: ${priorAttempt}\nVerification feedback: ${critiqueNotes}`);
    }
    parts.push(`Question: ${question}`);
    const userPrompt = parts.join('\n\n');

    const estimatedTokens =
      Math.ceil((systemPrompt.length + userPrompt.length) / 3.6) + maxTokens;

    return { systemPrompt, userPrompt, estimatedTokens };
  }

  async generate({
    question,
    strategy,
    knowledgeHits,
    memoryHits,
    priorAttempt,
    critiqueNotes,
    maxTokens = 240,
    onToken,
  }: {
    question: string;
    strategy: StrategyKind;
    knowledgeHits: KnowledgeHit[];
    memoryHits: MemoryRecallHit[];
    priorAttempt?: string;
    critiqueNotes?: string;
    maxTokens?: number;
    onToken?: (chunk: string) => void;
  }): Promise<{ text: string; backendUsed: ModelBackendId; modelName: string; tokensEstimated: number }> {
    const { systemPrompt, userPrompt, estimatedTokens } = this.buildMemoryAwarePrompt({
      question,
      knowledgeHits,
      memoryHits,
      priorAttempt,
      critiqueNotes,
      maxTokens,
    });

    // 1. Self-Hosted Server Inference (/api/infer)
    if (this.executionMode === 'self-hosted') {
      try {
        const text = await this.callSelfHostedServer(
          systemPrompt,
          userPrompt,
          maxTokens,
          onToken
        );
        return {
          text,
          backendUsed: 'self-hosted-server',
          modelName: this.selfHostedStatus.model ?? 'self-hosted-open-weight',
          tokensEstimated: estimatedTokens,
        };
      } catch (err) {
        // Graceful transparent fallback if self-hosted endpoint isn't running locally
        const note = err instanceof Error ? err.message : String(err);
        const grounded = this.synthesizeGroundedLocal(question, strategy, knowledgeHits, memoryHits);
        const combined = `${grounded}\n\n[Self-hosted fallback notice: ${note}]`;
        onToken?.(combined);
        return {
          text: combined,
          backendUsed: 'ynlc-local',
          modelName: 'ynlc-local-core (fallback)',
          tokensEstimated: estimatedTokens,
        };
      }
    }

    // 2. Browser-Local Open-Weight WebGPU / WASM Transformer
    if (
      this.activeBackend === 'webgpu-wasm' &&
      this.generatorPipeline &&
      strategy === 'open_weight_rag'
    ) {
      try {
        const transformers = await import('@huggingface/transformers');
        const messages = [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userPrompt },
        ];
        let streamed = '';
        const pipe = this.generatorPipeline as (
          msgs: unknown,
          opts: Record<string, unknown>
        ) => Promise<Array<{ generated_text?: Array<{ content?: string }> | string }>>;

        const streamer = new transformers.TextStreamer(
          (pipe as unknown as { tokenizer: unknown }).tokenizer as ConstructorParameters<
            typeof transformers.TextStreamer
          >[0],
          {
            skip_prompt: true,
            skip_special_tokens: true,
            callback_function: (chunk: string) => {
              streamed += chunk;
              onToken?.(chunk);
            },
          }
        );

        const out = await pipe(messages, {
          max_new_tokens: Math.min(256, maxTokens),
          do_sample: false,
          streamer,
        });

        const rawOut = out?.[0]?.generated_text;
        const finalText =
          typeof rawOut === 'string'
            ? rawOut
            : Array.isArray(rawOut)
              ? String(rawOut[rawOut.length - 1]?.content ?? streamed)
              : streamed;

        return {
          text: finalText.trim() || streamed.trim(),
          backendUsed: 'webgpu-wasm',
          modelName: this.loadedHfModelId ?? this.selectedModelId,
          tokensEstimated: estimatedTokens,
        };
      } catch {
        // Fall back transparently to grounded local synthesis
      }
    }

    // 3. Built-in Zero-Download YNLC + Grounded Cognitive Synthesis
    const synthesized = this.synthesizeGroundedLocal(
      question,
      strategy,
      knowledgeHits,
      memoryHits
    );
    onToken?.(synthesized);
    return {
      text: synthesized,
      backendUsed: 'ynlc-local',
      modelName: 'YNLC Local Core + Hybrid RRF',
      tokensEstimated: estimatedTokens,
    };
  }

  private async callSelfHostedServer(
    systemPrompt: string,
    userPrompt: string,
    maxTokens: number,
    onToken?: (chunk: string) => void
  ): Promise<string> {
    this.abortController?.abort();
    this.abortController = new AbortController();

    const resp = await fetch('/api/infer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: this.abortController.signal,
      body: JSON.stringify({
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: userPrompt },
        ],
        maxTokens,
        stream: true,
      }),
    });

    if (!resp.ok) {
      const errJson = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
      throw new Error((errJson as { error?: string }).error ?? `Server HTTP ${resp.status}`);
    }

    const contentType = resp.headers.get('content-type') ?? '';
    if (!contentType.includes('text/event-stream') || !resp.body) {
      const data = (await resp.json()) as { text?: string };
      const text = data.text ?? '';
      onToken?.(text);
      return text;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let fullText = '';
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const parsed = JSON.parse(payload) as { token?: string; error?: string };
          if (parsed.error) throw new Error(parsed.error);
          if (parsed.token) {
            fullText += parsed.token;
            onToken?.(parsed.token);
          }
        } catch {
          // Ignore malformed SSE lines
        }
      }
    }

    return fullText.trim();
  }

  private synthesizeGroundedLocal(
    question: string,
    strategy: StrategyKind,
    knowledgeHits: KnowledgeHit[],
    memoryHits: MemoryRecallHit[]
  ): string {
    const lang = detectLanguage(question);
    const norm = normalizeText(question);

    // Friendly greeting handling
    if (/^(hi|hello|hey|سلام|درود)/i.test(norm) && norm.split(/\s+/).length <= 4) {
      return lang === 'fa'
        ? 'سلام! من دستیار شناختی مستقل Nononick YCCA هستم. می‌توانید درباره معماری YCCA، دانش ذخیره شده، محاسبات ریاضی یا پرسش‌های فارسی و انگلیسی از من بپرسید.'
        : 'Hello! I am the independent Nononick YCCA cognitive assistant. Ask me about Nononick architecture, stored knowledge, verified arithmetic, or load an open-weight browser/server model.';
    }

    if (strategy === 'memory_recall' && memoryHits.length > 0 && memoryHits[0].score >= 0.2) {
      const topMem = memoryHits[0];
      return lang === 'fa'
        ? `بر اساس حافظه ${topMem.item.tier}: ${topMem.item.text}`
        : `From ${topMem.item.tier} memory: ${topMem.item.text}`;
    }

    if (knowledgeHits.length > 0 && (knowledgeHits[0].bm25Score > 1.2 || knowledgeHits[0].rrfScore >= 0.025)) {
      const primary = knowledgeHits[0].chunk.text;
      if (knowledgeHits.length > 1 && knowledgeHits[1].rrfScore >= knowledgeHits[0].rrfScore * 0.85) {
        return `${primary}\n\n${knowledgeHits[1].chunk.text}`;
      }
      return primary;
    }

    if (memoryHits.length > 0 && memoryHits[0].score >= 0.16) {
      return memoryHits[0].item.text;
    }

    return lang === 'fa'
      ? 'شواهد تاییدشده کافی در پایگاه دانش یا حافظه محلی برای پاسخ قطعی به این پرسش یافت نشد. می‌توانید دانش جدید را در بخش Knowledge Base اضافه کنید یا یک مدل متن‌باز را در مرورگر/سرور متصل نمایید.'
      : 'Insufficient verified evidence was found in the local knowledge base or nested memory to answer confidently. You can ingest domain knowledge in Knowledge Base or enable an open-weight WebGPU/self-hosted model.';
  }
}
