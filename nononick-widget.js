/**
 * Nononick YCCA Floating Chat Widget — Standalone Single-Script-Tag Embed
 * Usage on any webpage:
 *   <script src="/nononick-widget.js" data-mode="local" data-lang="fa" data-title="Nononick YCCA"></script>
 */
(function () {
  'use strict';
  if (window.__NONONICK_WIDGET_MOUNTED__) return;
  window.__NONONICK_WIDGET_MOUNTED__ = true;

  var scriptEl = document.currentScript;
  var cfgMode = (scriptEl && scriptEl.getAttribute('data-mode')) || 'local';
  var cfgLang = (scriptEl && scriptEl.getAttribute('data-lang')) === 'fa' ? 'fa' : 'en';
  var cfgTitle = (scriptEl && scriptEl.getAttribute('data-title')) || 'Nononick YCCA';
  var cfgEndpoint = (scriptEl && scriptEl.getAttribute('data-endpoint')) || '/api/infer';
  var STORAGE_KEY = 'nononick_widget_history_v1';

  var BUILTIN_KB = [
    {
      title: 'Nononick YCCA Overview',
      text: 'Nononick YCCA AI is an independent cognitive assistant operating without OpenAI, Anthropic, or Gemini APIs. It supports browser-local WebGPU/WASM inference and an optional self-hosted server.',
      source: 'nononick-docs/overview.md',
    },
    {
      title: 'معرفی دستیار نونونیک',
      text: 'دستیار Nononick YCCA یک هوش مصنوعی شناختی مستقل است که بدون نیاز به OpenAI یا Gemini کار می‌کند و از حالت مرورگر محلی (WebGPU/WASM و IndexedDB) و سرور خودمیزبان پشتیبانی می‌کند.',
      source: 'nononick-docs/overview-fa.md',
    },
    {
      title: '8 Cognitive Modules',
      text: 'YCCA integrates 8 modules: Nested Cognitive Memory (6 tiers), Fast-Weight Adaptation (Adam + rollback), Dynamic Thinking Budget, Independent Verification Core, Experience-to-Strategy Learning, Iterative Refinement, Continual Skill Consolidation, and Modular Evolution.',
      source: 'nononick-docs/architecture.md',
    },
    {
      title: 'Widget Integration',
      text: 'Embed this assistant on any page with a single script tag pointing to /nononick-widget.js with data-mode, data-lang, and data-title attributes.',
      source: 'nononick-docs/widget.md',
    },
  ];

  function escapeHtml(s) {
    return String(s || '').replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function norm(s) {
    return String(s || '')
      .replace(/[ي]/g, 'ی')
      .replace(/[ك]/g, 'ک')
      .replace(/[۰-۹]/g, function (d) {
        return String('۰۱۲۳۴۵۶۷۸۹'.indexOf(d));
      })
      .toLowerCase()
      .trim();
  }

  function safeMath(expr) {
    var s = norm(expr).replace(/[=؟?]/g, '').replace(/×/g, '*').replace(/÷/g, '/').replace(/\s+/g, '');
    if (!/\d/.test(s) || !/[+\-*/^]/.test(s) || !/^[\d.+\-*/^()]+$/.test(s)) return null;
    var tokens = s.match(/\d+(?:\.\d+)?|[()+\-*/^]/g) || [];
    if (tokens.join('') !== s) return null;
    var idx = 0;
    function primary() {
      var t = tokens[idx++];
      if (t === '(') {
        var v = additive();
        if (tokens[idx++] !== ')') throw new Error('paren');
        return v;
      }
      if (t === '-') return -unary();
      if (t === '+') return unary();
      if (t === undefined || !isFinite(Number(t))) throw new Error('num');
      return Number(t);
    }
    function power() {
      var b = primary();
      if (tokens[idx] === '^') {
        idx++;
        return Math.pow(b, power());
      }
      return b;
    }
    function unary() {
      if (tokens[idx] === '-') { idx++; return -unary(); }
      if (tokens[idx] === '+') { idx++; return unary(); }
      return power();
    }
    function mult() {
      var v = unary();
      while (tokens[idx] === '*' || tokens[idx] === '/') {
        var op = tokens[idx++];
        var r = unary();
        if (op === '/' && r === 0) throw new Error('zero');
        v = op === '*' ? v * r : v / r;
      }
      return v;
    }
    function additive() {
      var v = mult();
      while (tokens[idx] === '+' || tokens[idx] === '-') {
        var op = tokens[idx++];
        var r = mult();
        v = op === '+' ? v + r : v - r;
      }
      return v;
    }
    try {
      var res = additive();
      if (idx !== tokens.length || !isFinite(res)) return null;
      return Number.isInteger(res) ? String(res) : String(Number(res.toFixed(6)));
    } catch (_e) {
      return null;
    }
  }

  function standaloneLocalAnswer(question) {
    var start = performance.now();
    var mathAns = safeMath(question);
    if (mathAns !== null) {
      return {
        answer: mathAns,
        abstained: false,
        confidence: 0.99,
        budgetLabel: 'Fast · AST Deterministic',
        sources: [{ title: 'Recursive-Descent Arithmetic AST', source: 'verifier-core' }],
        diagnostics: 'Complexity: simple | Strategy: ast_deterministic | Elapsed: ' + Math.round(performance.now() - start) + 'ms',
      };
    }
    var qWords = norm(question).split(/[^\p{L}\p{N}]+/u).filter(function (w) { return w.length > 1; });
    var scored = BUILTIN_KB.map(function (doc) {
      var dNorm = norm(doc.title + ' ' + doc.text);
      var hits = qWords.filter(function (w) { return dNorm.indexOf(w) >= 0; }).length;
      return { doc: doc, score: hits / Math.max(1, qWords.length) };
    }).filter(function (x) { return x.score > 0.15; }).sort(function (a, b) { return b.score - a.score; });

    if (scored.length > 0) {
      return {
        answer: scored[0].doc.text,
        abstained: false,
        confidence: Math.min(0.92, 0.45 + scored[0].score * 0.45),
        budgetLabel: 'Standard · Local KB',
        sources: scored.slice(0, 2).map(function (s) { return { title: s.doc.title, source: s.doc.source }; }),
        diagnostics: 'Mode: standalone-widget | Strategy: kb_grounded | Elapsed: ' + Math.round(performance.now() - start) + 'ms',
      };
    }

    var isFa = /[\u0600-\u06FF]{2,}/.test(question);
    return {
      answer: isFa
        ? 'شواهد کافی در حافظه ویجت برای پاسخ قطعی یافت نشد. برای پرسش‌های گسترده از کنسول کامل Nononick YCCA یا حالت سرور خودمیزبان استفاده کنید.'
        : 'Insufficient local evidence in standalone widget cache. Open the full Nononick YCCA workspace or connect self-hosted mode for broader queries.',
      abstained: true,
      confidence: 0.22,
      budgetLabel: 'Abstain · Low Evidence',
      sources: [],
      diagnostics: 'Mode: standalone-widget | Action: explicit_abstention',
    };
  }

  var host = document.createElement('div');
  host.id = 'nononick-ycca-widget-host';
  document.body.appendChild(host);
  var shadow = host.attachShadow({ mode: 'open' });

  var style = document.createElement('style');
  style.textContent =
    ':host{all:initial;font-family:Outfit,Vazirmatn,system-ui,-apple-system,sans-serif;color:#e6edf5;}' +
    '*{box-sizing:border-box;}' +
    '.launcher{position:fixed;bottom:20px;right:20px;z-index:2147483000;display:flex;align-items:center;gap:10px;background:#0e1520;color:#e6edf5;border:1px solid rgba(56,189,248,0.45);border-radius:14px;padding:11px 16px;font-size:14px;font-weight:600;cursor:pointer;box-shadow:0 16px 40px rgba(0,0,0,0.48);}' +
    '.launcher:hover{border-color:#38bdf8;background:#131d2c;}' +
    '.panel{position:fixed;bottom:78px;right:20px;z-index:2147483000;width:min(410px,calc(100vw - 24px));height:min(590px,calc(100vh - 104px));background:#0b1018;border:1px solid rgba(148,163,184,0.25);border-radius:16px;display:none;flex-direction:column;overflow:hidden;box-shadow:0 24px 60px rgba(0,0,0,0.65);}' +
    '.panel.open{display:flex;}' +
    '.hdr{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:12px 14px;background:#101826;border-bottom:1px solid rgba(148,163,184,0.16);}' +
    '.hdr-title{font-size:14px;font-weight:700;color:#f8fafc;}' +
    '.hdr-sub{font-size:11px;color:#94a3b8;}' +
    '.hdr-actions{display:flex;gap:6px;}' +
    '.btn-sm{background:#182334;color:#cbd5e1;border:1px solid rgba(148,163,184,0.22);border-radius:8px;padding:5px 9px;font-size:11px;cursor:pointer;white-space:nowrap;}' +
    '.btn-sm:hover{border-color:#38bdf8;color:#fff;}' +
    '.msgs{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:10px;}' +
    '.msg{padding:10px 12px;border-radius:12px;font-size:13px;line-height:1.55;max-width:92%;word-break:break-word;}' +
    '.msg.user{align-self:flex-end;background:#16304b;border:1px solid rgba(56,189,248,0.3);color:#f1f5f9;}' +
    '.msg.bot{align-self:flex-start;background:#121a27;border:1px solid rgba(148,163,184,0.18);color:#e2e8f0;width:94%;}' +
    '.msg.abstain{border-color:rgba(245,158,11,0.45);background:#1b1710;}' +
    '.meta{margin-top:7px;padding-top:6px;border-top:1px dashed rgba(148,163,184,0.18);font-size:11px;color:#94a3b8;display:flex;flex-wrap:wrap;gap:8px;align-items:center;}' +
    '.diag{margin-top:6px;background:#080c12;border:1px solid rgba(148,163,184,0.16);border-radius:8px;padding:7px;font-family:monospace;font-size:11px;color:#cbd5e1;}' +
    '.composer{padding:10px;border-top:1px solid rgba(148,163,184,0.16);background:#0f1622;display:flex;gap:8px;align-items:center;}' +
    '.composer input{flex:1;min-width:0;background:#080c12;color:#f8fafc;border:1px solid rgba(148,163,184,0.25);border-radius:10px;padding:9px 11px;font-size:13px;outline:none;}' +
    '.composer input:focus{border-color:#38bdf8;}' +
    '.send{background:#0284c7;color:#fff;border:none;border-radius:10px;padding:9px 14px;font-size:13px;font-weight:600;cursor:pointer;}' +
    '.send:disabled{opacity:0.5;cursor:not-allowed;}' +
    '@media(max-width:520px){.panel{right:12px;bottom:74px;width:calc(100vw - 24px);height:72vh;}}';

  shadow.appendChild(style);

  var state = {
    open: false,
    lang: cfgLang,
    mode: cfgMode,
    busy: false,
    history: [],
  };

  try {
    var saved = localStorage.getItem(STORAGE_KEY);
    if (saved) state.history = JSON.parse(saved) || [];
  } catch (_e) {}

  var launcher = document.createElement('button');
  launcher.className = 'launcher';
  launcher.type = 'button';
  launcher.setAttribute('aria-label', 'Toggle Nononick YCCA Assistant');
  launcher.textContent = '◈ ' + cfgTitle;

  var panel = document.createElement('section');
  panel.className = 'panel';
  panel.setAttribute('role', 'dialog');
  panel.setAttribute('aria-label', cfgTitle);

  panel.innerHTML =
    '<div class="hdr">' +
    '  <div><div class="hdr-title">' + escapeHtml(cfgTitle) + '</div><div class="hdr-sub" id="wSub"></div></div>' +
    '  <div class="hdr-actions">' +
    '    <button type="button" class="btn-sm" id="wLang"></button>' +
    '    <button type="button" class="btn-sm" id="wClear"></button>' +
    '    <button type="button" class="btn-sm" id="wClose">✕</button>' +
    '  </div>' +
    '</div>' +
    '<div class="msgs" id="wMsgs" aria-live="polite"></div>' +
    '<form class="composer" id="wForm">' +
    '  <input id="wInput" type="text" autocomplete="off" />' +
    '  <button type="submit" class="send" id="wSend"></button>' +
    '</form>';

  shadow.appendChild(launcher);
  shadow.appendChild(panel);

  var wSub = shadow.getElementById('wSub');
  var wLang = shadow.getElementById('wLang');
  var wClear = shadow.getElementById('wClear');
  var wClose = shadow.getElementById('wClose');
  var wMsgs = shadow.getElementById('wMsgs');
  var wForm = shadow.getElementById('wForm');
  var wInput = shadow.getElementById('wInput');
  var wSend = shadow.getElementById('wSend');

  function syncLabels() {
    var fa = state.lang === 'fa';
    panel.setAttribute('dir', fa ? 'rtl' : 'ltr');
    wSub.textContent = (state.mode === 'server' ? 'Self-Hosted' : 'Browser-Local') + ' · YCCA 8-Module';
    wLang.textContent = fa ? 'EN' : 'FA';
    wClear.textContent = fa ? 'پاک‌کردن' : 'Clear';
    wInput.placeholder = fa ? 'سؤال خود را بنویسید…' : 'Ask Nononick YCCA…';
    wSend.textContent = fa ? 'ارسال' : 'Send';
  }

  function saveHistory() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state.history.slice(-24)));
    } catch (_e) {}
  }

  function renderMessages() {
    wMsgs.innerHTML = '';
    if (state.history.length === 0) {
      var empty = document.createElement('div');
      empty.className = 'msg bot';
      empty.textContent =
        state.lang === 'fa'
          ? 'سلام! من دستیار شناختی مستقل Nononick هستم. پرسش‌های خود را به فارسی یا انگلیسی بپرسید.'
          : 'Hello! I am the independent Nononick YCCA assistant. Ask in English or Persian.';
      wMsgs.appendChild(empty);
      return;
    }

    state.history.forEach(function (entry, idx) {
      var el = document.createElement('div');
      el.className = 'msg ' + (entry.role === 'user' ? 'user' : 'bot' + (entry.abstained ? ' abstain' : ''));
      var body = document.createElement('div');
      body.style.whiteSpace = 'pre-wrap';
      body.textContent = entry.text;
      el.appendChild(body);

      if (entry.role === 'assistant') {
        var meta = document.createElement('div');
        meta.className = 'meta';
        var confPct = Math.round((entry.confidence || 0) * 100);
        meta.innerHTML =
          '<span>' + escapeHtml(entry.budgetLabel || 'YCCA') + ' · ' + confPct + '%</span>' +
          '<button type="button" class="btn-sm" data-copy="' + idx + '">' + (state.lang === 'fa' ? 'کپی' : 'Copy') + '</button>' +
          '<button type="button" class="btn-sm" data-fb="positive:' + idx + '">✓</button>' +
          '<button type="button" class="btn-sm" data-fb="negative:' + idx + '">✕</button>';
        el.appendChild(meta);

        if (entry.sources && entry.sources.length) {
          var srcDiv = document.createElement('div');
          srcDiv.style.fontSize = '11px';
          srcDiv.style.color = '#7dd3fc';
          srcDiv.style.marginTop = '4px';
          srcDiv.textContent =
            (state.lang === 'fa' ? 'منابع: ' : 'Sources: ') +
            entry.sources.map(function (s) { return s.title; }).join(' · ');
          el.appendChild(srcDiv);
        }

        if (entry.diagnostics) {
          var det = document.createElement('details');
          det.style.marginTop = '5px';
          var sum = document.createElement('summary');
          sum.style.fontSize = '11px';
          sum.style.color = '#94a3b8';
          sum.style.cursor = 'pointer';
          sum.textContent = state.lang === 'fa' ? 'تشخیص شناختی' : 'Cognitive diagnostics';
          var diag = document.createElement('div');
          diag.className = 'diag';
          diag.textContent = entry.diagnostics;
          det.appendChild(sum);
          det.appendChild(diag);
          el.appendChild(det);
        }
      }
      wMsgs.appendChild(el);
    });
    wMsgs.scrollTop = wMsgs.scrollHeight;
  }

  wMsgs.addEventListener('click', function (ev) {
    var target = ev.target;
    if (!(target instanceof HTMLElement)) return;
    var copyIdx = target.getAttribute('data-copy');
    if (copyIdx !== null) {
      var item = state.history[Number(copyIdx)];
      if (item && navigator.clipboard) {
        navigator.clipboard.writeText(item.text);
        target.textContent = '✓';
      }
      return;
    }
    var fbAttr = target.getAttribute('data-fb');
    if (fbAttr) {
      var parts = fbAttr.split(':');
      var fbKind = parts[0];
      var idx = Number(parts[1]);
      var item2 = state.history[idx];
      if (item2 && item2.experienceId && window.__NONONICK_YCCA_HOST__ && window.__NONONICK_YCCA_HOST__.submitFeedback) {
        window.__NONONICK_YCCA_HOST__.submitFeedback(item2.experienceId, fbKind);
      }
      target.style.borderColor = '#38bdf8';
    }
  });

  function toggleOpen(force) {
    state.open = typeof force === 'boolean' ? force : !state.open;
    panel.classList.toggle('open', state.open);
    if (state.open) wInput.focus();
  }

  launcher.addEventListener('click', function () { toggleOpen(); });
  wClose.addEventListener('click', function () { toggleOpen(false); });
  wLang.addEventListener('click', function () {
    state.lang = state.lang === 'fa' ? 'en' : 'fa';
    syncLabels();
    renderMessages();
  });
  wClear.addEventListener('click', function () {
    state.history = [];
    saveHistory();
    renderMessages();
  });

  document.addEventListener('keydown', function (e) {
    if (e.altKey && (e.key === 'y' || e.key === 'Y')) {
      e.preventDefault();
      toggleOpen();
    } else if (e.key === 'Escape' && state.open) {
      toggleOpen(false);
    }
  });

  wForm.addEventListener('submit', async function (e) {
    e.preventDefault();
    var q = wInput.value.trim();
    if (!q || state.busy) return;
    wInput.value = '';
    state.busy = true;
    wSend.disabled = true;

    state.history.push({ role: 'user', text: q });
    var botEntry = {
      role: 'assistant',
      text: state.lang === 'fa' ? 'در حال پردازش شناختی…' : 'Thinking…',
      confidence: 0,
      budgetLabel: 'Evaluating',
      sources: [],
      diagnostics: '',
      abstained: false,
    };
    state.history.push(botEntry);
    renderMessages();

    try {
      // 1. If running inside the full Nononick YCCA host, delegate to the full 8-module orchestrator
      if (window.__NONONICK_YCCA_HOST__ && window.__NONONICK_YCCA_HOST__.ask) {
        var streamed = '';
        var res = await window.__NONONICK_YCCA_HOST__.ask(q, function (tok) {
          streamed += tok;
          botEntry.text = streamed;
          renderMessages();
        });
        botEntry.text = res.answer;
        botEntry.confidence = res.verification.calibratedConfidence;
        botEntry.abstained = res.abstained;
        botEntry.experienceId = res.experienceId;
        botEntry.budgetLabel = res.thinking.budget.effort + ' · ' + res.strategyUsed;
        botEntry.sources = res.verification.citations.slice(0, 3);
        botEntry.diagnostics =
          'Backend: ' + res.backendUsed + ' (' + res.modelName + ')\n' +
          'Category: ' + res.thinking.budget.category + ' | Steps: ' + res.thinking.refinementStepsRun +
          ' | Elapsed: ' + res.thinking.elapsedMs + 'ms | Stop: ' + res.thinking.stopReason;
      } else if (state.mode === 'server') {
        // 2. Standalone Self-Hosted Server SSE mode
        var resp = await fetch(cfgEndpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            messages: [{ role: 'user', content: q }],
            maxTokens: 256,
            stream: true,
          }),
        });
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        var reader = resp.body.getReader();
        var decoder = new TextDecoder();
        var acc = '';
        var buf = '';
        while (true) {
          var chunk = await reader.read();
          if (chunk.done) break;
          buf += decoder.decode(chunk.value, { stream: true });
          var lines = buf.split('\n');
          buf = lines.pop() || '';
          for (var i = 0; i < lines.length; i++) {
            if (lines[i].indexOf('data: ') !== 0) continue;
            var payload = lines[i].slice(6).trim();
            if (payload === '[DONE]') continue;
            try {
              var obj = JSON.parse(payload);
              if (obj.token) {
                acc += obj.token;
                botEntry.text = acc;
                renderMessages();
              }
            } catch (_err) {}
          }
        }
        botEntry.confidence = 0.72;
        botEntry.budgetLabel = 'Self-Hosted Stream';
        botEntry.diagnostics = 'Mode: standalone server proxy (' + cfgEndpoint + ')';
      } else {
        // 3. Standalone Browser-Local fallback
        var localRes = standaloneLocalAnswer(q);
        botEntry.text = localRes.answer;
        botEntry.confidence = localRes.confidence;
        botEntry.abstained = localRes.abstained;
        botEntry.budgetLabel = localRes.budgetLabel;
        botEntry.sources = localRes.sources;
        botEntry.diagnostics = localRes.diagnostics;
      }
    } catch (err) {
      var fallback = standaloneLocalAnswer(q);
      botEntry.text = fallback.answer;
      botEntry.confidence = fallback.confidence;
      botEntry.abstained = fallback.abstained;
      botEntry.budgetLabel = fallback.budgetLabel;
      botEntry.diagnostics = 'Fallback reason: ' + (err && err.message ? err.message : String(err));
    } finally {
      state.busy = false;
      wSend.disabled = false;
      saveHistory();
      renderMessages();
    }
  });

  window.NononickWidget = {
    open: function () { toggleOpen(true); },
    close: function () { toggleOpen(false); },
    toggle: function () { toggleOpen(); },
    setLang: function (l) { state.lang = l === 'fa' ? 'fa' : 'en'; syncLabels(); renderMessages(); },
  };

  syncLabels();
  renderMessages();
})();
