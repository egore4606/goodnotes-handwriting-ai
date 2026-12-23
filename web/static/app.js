(() => {
  "use strict";

  // Exact GoodNotes 6 A4 Wide-Ruled geometry
  const A4 = {
    W: 1091.35,
    H: 1543.47,
    FIRST_RULED_Y: 91.20833,
    LINE_SPACING: 45.83333,
    NUM_LINES: 31,
    PAPER_BG: "#F8F7E9",
    LINE_COLOR: "#D0D2D3",
  };

  // Clean generic German + English demo presets (zero personal data)
  const PRESETS = {
    de_en: {
      title: "Digitalisierung und Schule im Wandel",
      date: "18.12.2026",
      text: [
        "In den letzten Jahren hat die Digitalisierung unseren Alltag stark verändert. Besonders in der Schule spielen moderne Geräte und neue Methoden heute eine immer größere Rolle im Unterricht.",
        "",
        "Ein wichtiger Vorteil ist der schnelle Zugang zu Informationen und vielfältigen Materialien. Viele Schüler können komplexe Themen selbstständig recherchieren und ihre Ergebnisse übersichtlich festhalten.",
        "",
        "Gleichzeitig bringt diese Entwicklung aber auch klare Risiken mit sich. Außerdem zeigt die Erfahrung, dass Schreiben mit der Hand beim Lernen hilft und wichtige Inhalte langfristig festigt.",
        "",
        "English Summary:",
        "Modern AI models can learn natural pen strokes and personal writing rhythm on lined A4 paper. Every letter should feel smooth, clear and authentic.",
      ].join("\n"),
    },
    de_short: {
      title: "Kurze Notiz zum Unterricht",
      date: "18.12.2026",
      text: [
        "Heute haben wir die wichtigsten Punkte klar zusammengefasst und direkt auf dem Tablet strukturiert (vgl. S. 63, Z. 11-24).",
        "",
        "Der Gesamtbetrag liegt bei 149,00 EUR pro Kurs und enthält alle Materialien.",
      ].join("\n"),
    },
    en_note: {
      title: "Handwriting Synthesis Notes",
      date: "18.12.2026",
      text: [
        "A well-trained handwriting model captures natural slant, consistent letter height, and smooth pen lifts across every ruled line.",
        "",
        "With real-time stroke streaming and single-line click regeneration, every word appears smoothly on warm ivory GoodNotes paper.",
      ].join("\n"),
    },
    multipage: {
      title: "Wirtschaft und Technologie — Zusammenfassung",
      date: "18.12.2026",
      text: [
        "1. Ausgangslage und zentrale Fragestellung",
        "Die wirtschaftliche Entwicklung der letzten Jahre zeigt deutlich, wie stark digitale Werkzeuge unseren Arbeitsalltag verändern. Unternehmen investieren zunehmend in Automatisierung, effiziente Datenanalyse und flexible Arbeitsmodelle.",
        "",
        "2. Chancen für Bildung und Forschung",
        "Im Bildungsbereich ermöglicht der gezielte Einsatz moderner Software eine individuellere Förderung. Komplexe Sachverhalte lassen sich anschaulich visualisieren und Schritt für Schritt nachvollziehen (vgl. Kap. 4, S. 63).",
        "",
        "Dabei bleibt das handschriftliche Mitschreiben ein entscheidender Faktor für das langfristige Verständnis. Studien belegen, dass eigene Formulierungen auf Papier oder dem Tablet das Gedächtnis deutlich stärker aktivieren als reines Abtippen.",
        "",
        "3. Kosten, Kennzahlen und Praxisbeispiele",
        "Ein typisches Einstiegspaket für digitale Lernmaterialien kostet etwa 149,00 EUR pro Semester. Größere Lizenzen für ganze Fachbereiche liegen zwischen 490,00 EUR und 1.250,00 EUR jährlich.",
        "",
        "In einer Auswertung vom 18.12.2026 gaben über 78 % der Befragten an, strukturierte Notizen regelmäßig für Prüfungsvorbereitungen zu nutzen. Besonders hilfreich waren klare Überschriften, kurze Absätze und hervorgehobene Kernbegriffe.",
        "",
        "4. Kritische Bewertung und Ausblick",
        "Trotz aller Vorteile dürfen Datenschutz, Medienkompetenz und Konzentration nicht vernachlässigt werden. Zu viele parallele Benachrichtigungen stören den Lernfluss und senken die Qualität der eigenen Ergebnisse spürbar.",
        "",
        "Langfristig setzt sich deshalb ein ausgewogener Ansatz durch: digitale Organisation kombiniert mit ruhigem, fokussiertem Arbeiten. Wer beide Welten sinnvoll verbindet, spart Zeit und behält auch bei umfangreichen Themen stets den Überblick.",
        "",
        "English Takeaway:",
        "Multi-page GoodNotes export automatically splits long essays across clean wide-ruled A4 sheets. If any single line needs a cleaner variation, simply click that line directly on the sheet to rewrite it in under a second.",
      ].join("\n"),
    },
  };

  // Speed presets in A4 canvas pixels per second
  const SPEED_PX_PER_SEC = {
    instant: 1e9,
    fast: 2400,
    pencil: 780,
  };

  // DOM Elements
  const el = {
    deviceBadge: document.getElementById("deviceBadge"),
    ckptBadge: document.getElementById("ckptBadge"),
    modeControl: document.getElementById("modeControl"),
    checkpointSelect: document.getElementById("checkpointSelect"),
    includeHeader: document.getElementById("includeHeader"),
    headerFields: document.getElementById("headerFields"),
    titleInput: document.getElementById("titleInput"),
    dateInput: document.getElementById("dateInput"),
    textInput: document.getElementById("textInput"),
    charCount: document.getElementById("charCount"),
    estLines: document.getElementById("estLines"),
    neatnessPresets: document.getElementById("neatnessPresets"),
    biasSlider: document.getElementById("biasSlider"),
    biasVal: document.getElementById("biasVal"),
    compactSlider: document.getElementById("compactSlider"),
    compactVal: document.getElementById("compactVal"),
    lineHeightSlider: document.getElementById("lineHeightSlider"),
    lineHeightVal: document.getElementById("lineHeightVal"),
    penWidthSlider: document.getElementById("penWidthSlider"),
    penWidthVal: document.getElementById("penWidthVal"),
    primeFamilySelect: document.getElementById("primeFamilySelect"),
    hqOptionsBlock: document.getElementById("hqOptionsBlock"),
    numCandsControl: document.getElementById("numCandsControl"),
    multiBiasToggle: document.getElementById("multiBiasToggle"),
    inkSwatches: document.getElementById("inkSwatches"),
    seedInput: document.getElementById("seedInput"),
    randomSeedBtn: document.getElementById("randomSeedBtn"),
    speedControl: document.getElementById("speedControl"),
    generateBtn: document.getElementById("generateBtn"),
    stopBtn: document.getElementById("stopBtn"),
    zoomOutBtn: document.getElementById("zoomOutBtn"),
    zoomInBtn: document.getElementById("zoomInBtn"),
    zoomFitBtn: document.getElementById("zoomFitBtn"),
    zoomLabel: document.getElementById("zoomLabel"),
    pageNav: document.getElementById("pageNav"),
    prevPageBtn: document.getElementById("prevPageBtn"),
    pageLabel: document.getElementById("pageLabel"),
    nextPageBtn: document.getElementById("nextPageBtn"),
    statusPill: document.getElementById("statusPill"),
    statusText: document.getElementById("statusText"),
    statusMetrics: document.getElementById("statusMetrics"),
    replayBtn: document.getElementById("replayBtn"),
    downloadPngBtn: document.getElementById("downloadPngBtn"),
    exportGnBtn: document.getElementById("exportGnBtn"),
    logoutBtn: document.getElementById("logoutBtn"),
    paperViewport: document.getElementById("paperViewport"),
    paperFrame: document.getElementById("paperFrame"),
    canvas: document.getElementById("a4Canvas"),
    lineRegenPill: document.getElementById("lineRegenPill"),
    lineRegenText: document.getElementById("lineRegenText"),
    emptyOverlay: document.getElementById("emptyOverlay"),
    toast: document.getElementById("toast"),
  };

  function createEmptyPage() {
    return {
      strokes: [],
      animCursorIdx: 0,
      // Map<lineIndex, { lineIndex, pageIndex, slot_k, align, text, seed, metrics }>
      linesMeta: new Map(),
    };
  }

  // Application State
  const state = {
    mode: "hq",
    speed: "pencil",
    inkColor: "#1E1B1B",
    penWidth: 3.35,
    numCands: 12,
    zoomMode: "fit",
    zoomScale: 0.65,
    isGenerating: false,
    regenBusyLineKey: null, // "pageIdx:lineIdx" while single-line regen runs
    abortController: null,
    startTimeMs: 0,
    elapsedTimer: null,
    totalLines: 0,
    totalPages: 1,
    currentLine: 0,
    docLang: "de",
    lastSeed: 2026,
    pages: [createEmptyPage()],
    currentPage: 0,
    autoFollowPage: true,
    hoveredLine: null, // { pageIndex, lineIndex, slot_k, align, text }
    rafId: null,
    lastFrameMs: 0,
    needsRedraw: true,
    toastTimer: null,
  };

  const ctx = el.canvas.getContext("2d", { alpha: false });

  // ==================== HELPERS ====================

  function getPage(idx) {
    while (state.pages.length <= idx) {
      state.pages.push(createEmptyPage());
    }
    return state.pages[idx];
  }

  function currentPageObj() {
    return getPage(state.currentPage);
  }

  function totalStrokeCount() {
    let n = 0;
    for (const p of state.pages) n += p.strokes.length;
    return n;
  }

  function showToast(msg, durationMs = 3000) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      el.toast.classList.add("hidden");
    }, durationMs);
  }

  function setStatus(kind, text, metrics = "") {
    el.statusPill.className = `status-pill ${kind}`;
    el.statusText.textContent = text;
    el.statusMetrics.textContent = metrics;
  }

  function makeStrokeObj(lineIndex, slot_k, points, startCompleted = false) {
    const cumLen = [0];
    let total = 0;
    for (let i = 1; i < points.length; i++) {
      const dx = points[i][0] - points[i - 1][0];
      const dy = points[i][1] - points[i - 1][1];
      total += Math.hypot(dx, dy);
      cumLen.push(total);
    }
    const minLen = Math.max(0.5, total);
    return {
      lineIndex,
      slot_k,
      points,
      cumLen,
      totalLen: minLen,
      progress: startCompleted ? minLen : 0,
      done: startCompleted,
    };
  }

  function updateTextCounters() {
    const txt = el.textInput.value || "";
    el.charCount.textContent = `${txt.length} симв.`;
    const comp = parseFloat(el.compactSlider.value);
    const lh = parseFloat(el.lineHeightSlider.value);
    const estPxPerChar = 18.8 * comp * (lh / 23.5);
    const maxChars = Math.max(28, Math.min(72, Math.floor(1042 / Math.max(10, estPxPerChar))));
    let lines = el.includeHeader.checked ? 2 : 0;
    for (const raw of txt.split(/\r?\n/)) {
      const s = raw.trim();
      if (!s) {
        lines += 1;
      } else {
        lines += Math.max(1, Math.ceil(s.length / maxChars));
      }
    }
    const estPages = Math.max(1, Math.ceil(lines / A4.NUM_LINES));
    el.estLines.textContent = `~${lines} строк · ${estPages} стр. A4`;
    el.estLines.style.color = estPages > 12 ? "#fbbf24" : "";
  }

  function updatePageNavUI() {
    const nPages = Math.max(1, state.pages.length);
    if (nPages > 1) {
      el.pageNav.classList.remove("hidden");
    } else {
      el.pageNav.classList.add("hidden");
    }
    el.pageLabel.textContent = `Стр. ${state.currentPage + 1} / ${nPages}`;
    el.prevPageBtn.disabled = state.currentPage <= 0;
    el.nextPageBtn.disabled = state.currentPage >= nPages - 1;
  }

  function setCurrentPage(idx, userInitiated = false) {
    const maxIdx = Math.max(0, state.pages.length - 1);
    const nextIdx = Math.max(0, Math.min(maxIdx, idx));
    if (userInitiated) {
      state.autoFollowPage = false;
    }
    if (nextIdx !== state.currentPage) {
      state.currentPage = nextIdx;
      clearHoverLine();
      updatePageNavUI();
      updateActionButtons();
      ensureAnimLoop();
    } else {
      updatePageNavUI();
    }
  }

  function updateActionButtons() {
    const hasAnyStrokes = totalStrokeCount() > 0;
    const curHasStrokes = currentPageObj().strokes.length > 0;
    el.replayBtn.disabled = !curHasStrokes || state.isGenerating || !!state.regenBusyLineKey;
    el.downloadPngBtn.disabled = !curHasStrokes;
    el.exportGnBtn.disabled = !hasAnyStrokes;
    el.canvas.classList.toggle("can-regen", curHasStrokes && !state.isGenerating);
    el.hqOptionsBlock.classList.toggle("hq-dimmed", state.mode !== "hq");
  }

  // ==================== PAPER SIZING & RENDERING ====================

  function resizePaperCanvas() {
    const vp = el.paperViewport;
    const isMobile = window.innerWidth <= 900;
    const availW = Math.max(260, (vp.clientWidth || window.innerWidth) - (isMobile ? 24 : 64));
    const availH = Math.max(360, vp.clientHeight - 56);

    let scale;
    if (state.zoomMode === "fit") {
      scale = isMobile
        ? Math.min(availW / A4.W, 1.0)
        : Math.min(availW / A4.W, availH / A4.H, 1.0);
      el.zoomLabel.textContent = "Fit";
    } else {
      scale = state.zoomScale;
      el.zoomLabel.textContent = `${Math.round(scale * 100)}%`;
    }

    const cssW = Math.round(A4.W * scale);
    const cssH = Math.round(A4.H * scale);
    el.paperFrame.style.width = `${cssW}px`;
    el.paperFrame.style.height = `${cssH}px`;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.round(cssW * dpr);
    const targetH = Math.round(cssH * dpr);
    if (el.canvas.width !== targetW || el.canvas.height !== targetH) {
      el.canvas.width = targetW;
      el.canvas.height = targetH;
    }
    positionRegenPill();
    state.needsRedraw = true;
  }

  function drawPaperBackground(targetCtx, scaleX, scaleY) {
    targetCtx.fillStyle = A4.PAPER_BG;
    targetCtx.fillRect(0, 0, A4.W * scaleX, A4.H * scaleY);

    targetCtx.strokeStyle = A4.LINE_COLOR;
    targetCtx.lineWidth = Math.max(1, 1.05 * scaleX);
    targetCtx.beginPath();
    for (let k = 0; k < A4.NUM_LINES; k++) {
      const y = (A4.FIRST_RULED_Y + A4.LINE_SPACING * k) * scaleY;
      targetCtx.moveTo(0, y);
      targetCtx.lineTo(A4.W * scaleX, y);
    }
    targetCtx.stroke();
  }

  function drawHoveredSlotBand(targetCtx, scaleX, scaleY) {
    const hov = state.hoveredLine;
    if (!hov || hov.pageIndex !== state.currentPage || state.isGenerating) return;
    const ruledY = A4.FIRST_RULED_Y + A4.LINE_SPACING * hov.slot_k;
    const bandTop = (ruledY - A4.LINE_SPACING + 4) * scaleY;
    const bandH = (A4.LINE_SPACING + 4) * scaleY;
    const isBusy = state.regenBusyLineKey === `${hov.pageIndex}:${hov.lineIndex}`;
    targetCtx.fillStyle = isBusy ? "rgba(99, 102, 241, 0.14)" : "rgba(99, 102, 241, 0.075)";
    targetCtx.fillRect(0, bandTop, A4.W * scaleX, bandH);
  }

  function drawPartialStroke(targetCtx, st, scaleX, scaleY, inkColor, penWidth) {
    const pts = st.points;
    if (!pts || pts.length < 2 || st.progress <= 0) return null;

    targetCtx.strokeStyle = inkColor;
    targetCtx.lineWidth = Math.max(1, penWidth * 0.72 * scaleX);
    targetCtx.lineCap = "round";
    targetCtx.lineJoin = "round";

    let tipX = pts[0][0];
    let tipY = pts[0][1];

    if (st.done || st.progress >= st.totalLen) {
      targetCtx.beginPath();
      targetCtx.moveTo(pts[0][0] * scaleX, pts[0][1] * scaleY);
      if (pts.length === 2) {
        targetCtx.lineTo(pts[1][0] * scaleX, pts[1][1] * scaleY);
      } else {
        for (let i = 1; i < pts.length - 1; i++) {
          const mx = ((pts[i][0] + pts[i + 1][0]) * 0.5) * scaleX;
          const my = ((pts[i][1] + pts[i + 1][1]) * 0.5) * scaleY;
          targetCtx.quadraticCurveTo(pts[i][0] * scaleX, pts[i][1] * scaleY, mx, my);
        }
        const last = pts[pts.length - 1];
        targetCtx.lineTo(last[0] * scaleX, last[1] * scaleY);
      }
      targetCtx.stroke();
      const last = pts[pts.length - 1];
      return { x: last[0], y: last[1], active: false };
    }

    const targetLen = st.progress;
    const vis = [pts[0]];
    for (let i = 1; i < pts.length; i++) {
      if (st.cumLen[i] <= targetLen) {
        vis.push(pts[i]);
        tipX = pts[i][0];
        tipY = pts[i][1];
      } else {
        const segLen = Math.max(1e-4, st.cumLen[i] - st.cumLen[i - 1]);
        const frac = (targetLen - st.cumLen[i - 1]) / segLen;
        tipX = pts[i - 1][0] + (pts[i][0] - pts[i - 1][0]) * frac;
        tipY = pts[i - 1][1] + (pts[i][1] - pts[i - 1][1]) * frac;
        vis.push([tipX, tipY]);
        break;
      }
    }

    if (vis.length >= 2) {
      targetCtx.beginPath();
      targetCtx.moveTo(vis[0][0] * scaleX, vis[0][1] * scaleY);
      if (vis.length === 2) {
        targetCtx.lineTo(vis[1][0] * scaleX, vis[1][1] * scaleY);
      } else {
        for (let i = 1; i < vis.length - 1; i++) {
          const mx = ((vis[i][0] + vis[i + 1][0]) * 0.5) * scaleX;
          const my = ((vis[i][1] + vis[i + 1][1]) * 0.5) * scaleY;
          targetCtx.quadraticCurveTo(vis[i][0] * scaleX, vis[i][1] * scaleY, mx, my);
        }
        const last = vis[vis.length - 1];
        targetCtx.lineTo(last[0] * scaleX, last[1] * scaleY);
      }
      targetCtx.stroke();
    }
    return { x: tipX, y: tipY, active: true };
  }

  function drawPenNib(targetCtx, x, y, scaleX, scaleY) {
    const px = x * scaleX;
    const py = y * scaleY;
    const r = Math.max(7, 13 * scaleX);
    const grad = targetCtx.createRadialGradient(px, py, 1, px, py, r);
    grad.addColorStop(0, "rgba(99, 102, 241, 0.85)");
    grad.addColorStop(0.45, "rgba(99, 102, 241, 0.25)");
    grad.addColorStop(1, "rgba(99, 102, 241, 0)");
    targetCtx.fillStyle = grad;
    targetCtx.beginPath();
    targetCtx.arc(px, py, r, 0, Math.PI * 2);
    targetCtx.fill();

    targetCtx.fillStyle = "#4f46e5";
    targetCtx.beginPath();
    targetCtx.arc(px, py, Math.max(2.2, 3.2 * scaleX), 0, Math.PI * 2);
    targetCtx.fill();
  }

  function renderCanvas(nowMs) {
    const dt = state.lastFrameMs ? Math.min(0.05, (nowMs - state.lastFrameMs) / 1000) : 0.016;
    state.lastFrameMs = nowMs;

    const page = currentPageObj();
    const speedPx = SPEED_PX_PER_SEC[state.speed] || 780;
    let budget = speedPx * dt;
    let activeTip = null;
    let animating = false;

    while (page.animCursorIdx < page.strokes.length && budget > 0) {
      const st = page.strokes[page.animCursorIdx];
      if (st.done) {
        page.animCursorIdx++;
        continue;
      }
      const rem = st.totalLen - st.progress;
      if (budget >= rem) {
        st.progress = st.totalLen;
        st.done = true;
        budget -= rem;
        page.animCursorIdx++;
        state.needsRedraw = true;
        if (speedPx < 1e6) {
          budget = Math.max(0, budget - 8);
        }
      } else {
        st.progress += budget;
        budget = 0;
        animating = true;
        state.needsRedraw = true;
      }
    }

    // Quietly finish non-visible pages so switching pages shows crisp ink immediately
    for (let pi = 0; pi < state.pages.length; pi++) {
      if (pi === state.currentPage) continue;
      const p = state.pages[pi];
      if (p.animCursorIdx < p.strokes.length) {
        for (let k = p.animCursorIdx; k < p.strokes.length; k++) {
          p.strokes[k].progress = p.strokes[k].totalLen;
          p.strokes[k].done = true;
        }
        p.animCursorIdx = p.strokes.length;
      }
    }

    if (state.needsRedraw) {
      const scaleX = el.canvas.width / A4.W;
      const scaleY = el.canvas.height / A4.H;
      drawPaperBackground(ctx, scaleX, scaleY);
      drawHoveredSlotBand(ctx, scaleX, scaleY);

      for (let i = 0; i < page.strokes.length; i++) {
        const st = page.strokes[i];
        if (st.progress <= 0) continue;
        const tip = drawPartialStroke(ctx, st, scaleX, scaleY, state.inkColor, state.penWidth);
        if (tip && tip.active) {
          activeTip = tip;
        }
      }

      if (activeTip && state.speed !== "instant") {
        drawPenNib(ctx, activeTip.x, activeTip.y, scaleX, scaleY);
      } else if (state.isGenerating && page.strokes.length > 0 && state.speed !== "instant") {
        const lastSt = page.strokes[page.strokes.length - 1];
        const lastPt = lastSt.points[lastSt.points.length - 1];
        if (lastPt) drawPenNib(ctx, lastPt[0], lastPt[1], scaleX, scaleY);
      }

      state.needsRedraw = false;
    }

    if (animating || state.isGenerating || page.animCursorIdx < page.strokes.length) {
      state.rafId = requestAnimationFrame(renderCanvas);
    } else {
      state.rafId = null;
      state.lastFrameMs = 0;
    }
  }

  function ensureAnimLoop() {
    state.needsRedraw = true;
    if (!state.rafId) {
      state.lastFrameMs = 0;
      state.rafId = requestAnimationFrame(renderCanvas);
    }
  }

  // ==================== INTERACTIVE SINGLE-LINE REGENERATION ====================

  function hitTestLineAtClientPoint(clientX, clientY) {
    const page = currentPageObj();
    if (!page.linesMeta.size) return null;
    const rect = el.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const xA4 = ((clientX - rect.left) / rect.width) * A4.W;
    const yA4 = ((clientY - rect.top) / rect.height) * A4.H;
    if (xA4 < 0 || xA4 > A4.W || yA4 < 0 || yA4 > A4.H) return null;

    // Find slot_k nearest above/on the cursor
    const estSlot = Math.round((yA4 + 14 - A4.FIRST_RULED_Y) / A4.LINE_SPACING);
    if (estSlot < 0 || estSlot >= A4.NUM_LINES) return null;

    const candidates = [];
    for (const meta of page.linesMeta.values()) {
      if (meta.slot_k === estSlot) {
        candidates.push(meta);
      }
    }
    if (!candidates.length) return null;
    if (candidates.length === 1) return candidates[0];
    // Header row can have left title + right date on slot 0
    if (xA4 > A4.W * 0.65) {
      return candidates.find((m) => m.align === "right") || candidates[0];
    }
    return candidates.find((m) => m.align === "left") || candidates[0];
  }

  function positionRegenPill() {
    const hov = state.hoveredLine;
    if (!hov || hov.pageIndex !== state.currentPage || state.isGenerating) {
      el.lineRegenPill.classList.add("hidden");
      return;
    }
    const ruledY = A4.FIRST_RULED_Y + A4.LINE_SPACING * hov.slot_k;
    const centerY = ruledY - A4.LINE_SPACING * 0.44;
    const topPct = (centerY / A4.H) * 100;
    el.lineRegenPill.style.top = `${topPct}%`;
    const isBusy = state.regenBusyLineKey === `${hov.pageIndex}:${hov.lineIndex}`;
    el.lineRegenPill.classList.toggle("busy", isBusy);
    el.lineRegenText.textContent = isBusy ? "Переписываю…" : "Переписать строку";
    el.lineRegenPill.classList.remove("hidden");
  }

  function clearHoverLine() {
    if (state.hoveredLine && !state.regenBusyLineKey) {
      state.hoveredLine = null;
      el.lineRegenPill.classList.add("hidden");
      ensureAnimLoop();
    }
  }

  async function regenerateLine(meta) {
    if (!meta || state.isGenerating || state.regenBusyLineKey) return;
    const key = `${meta.pageIndex}:${meta.lineIndex}`;
    state.regenBusyLineKey = key;
    state.hoveredLine = meta;
    positionRegenPill();
    updateActionButtons();
    setStatus("running", `Переписываю строку…`, meta.text.slice(0, 32));

    const newSeed = Math.floor(Math.random() * 900000) + 1000;
    const payload = {
      text: meta.text,
      page_index: meta.pageIndex,
      slot_k: meta.slot_k,
      align: meta.align,
      checkpoint: el.checkpointSelect.value || null,
      bias: parseFloat(el.biasSlider.value),
      compactness: parseFloat(el.compactSlider.value),
      line_height: parseFloat(el.lineHeightSlider.value),
      seed: newSeed,
      num_cands: state.numCands,
      multi_bias: el.multiBiasToggle.checked,
      prime_family: el.primeFamilySelect.value || "auto",
      doc_lang: state.docLang,
    };

    try {
      const resp = await fetch("/api/regenerate-line", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.status === 401) {
        window.location.replace("/login");
        return;
      }
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${resp.status}`);
      }

      const page = getPage(meta.pageIndex);
      const instant = state.speed === "instant";
      const fresh = (data.strokes || [])
        .filter((pts) => Array.isArray(pts) && pts.length >= 2)
        .map((pts) => makeStrokeObj(meta.lineIndex, meta.slot_k, pts, instant));

      // Replace ONLY this line's strokes in-place and animate them cleanly!
      const firstIdx = page.strokes.findIndex((s) => s.lineIndex === meta.lineIndex);
      if (firstIdx !== -1) {
        let count = 0;
        while (firstIdx + count < page.strokes.length && page.strokes[firstIdx + count].lineIndex === meta.lineIndex) {
          count++;
        }
        page.strokes.splice(firstIdx, count, ...fresh);
        page.animCursorIdx = instant ? page.strokes.length : Math.min(page.animCursorIdx, firstIdx);
      } else {
        const startIdx = page.strokes.length;
        page.strokes.push(...fresh);
        page.animCursorIdx = instant ? page.strokes.length : Math.min(page.animCursorIdx, startIdx);
      }

      meta.seed = newSeed;
      meta.metrics = data.metrics || {};
      const dt = data.metrics && data.metrics.elapsed_sec != null ? `${data.metrics.elapsed_sec}s` : "";
      const ctc = data.metrics && data.metrics.ctc_score != null ? ` · CTC ${data.metrics.ctc_score}` : "";
      setStatus("done", "Строка обновлена", `${fresh.length} штр. · ${dt}${ctc}`);
      showToast(`Строка переписана (${fresh.length} штр., ${dt})`);
    } catch (err) {
      console.error("Single-line regen error:", err);
      setStatus("idle", "Ошибка перегенерации", "");
      showToast(`Ошибка: ${err.message}`);
    } finally {
      state.regenBusyLineKey = null;
      positionRegenPill();
      updateActionButtons();
      ensureAnimLoop();
    }
  }

  // ==================== SSE GENERATION STREAM ====================

  async function startGeneration() {
    if (state.isGenerating || state.regenBusyLineKey) return;

    const text = el.textInput.value.trim();
    const includeHeader = el.includeHeader.checked;
    const title = el.titleInput.value.trim();
    const date = el.dateInput.value.trim();

    if (!text && !(includeHeader && (title || date))) {
      showToast("Введите текст для генерации");
      return;
    }

    state.isGenerating = true;
    state.pages = [createEmptyPage()];
    state.currentPage = 0;
    state.totalPages = 1;
    state.autoFollowPage = true;
    state.hoveredLine = null;
    el.lineRegenPill.classList.add("hidden");
    state.totalLines = 0;
    state.currentLine = 0;
    state.startTimeMs = performance.now();
    state.lastSeed = parseInt(el.seedInput.value, 10) || 2026;

    el.emptyOverlay.classList.add("fade-out");
    el.generateBtn.classList.add("hidden");
    el.stopBtn.classList.remove("hidden");
    updatePageNavUI();
    updateActionButtons();
    setStatus("running", "Подключение к модели…", "");
    ensureAnimLoop();

    clearInterval(state.elapsedTimer);
    state.elapsedTimer = setInterval(() => {
      if (!state.isGenerating) return;
      const sec = ((performance.now() - state.startTimeMs) / 1000).toFixed(1);
      const pgStr = state.totalPages > 1 ? ` · Стр. ${state.currentPage + 1}/${state.totalPages}` : "";
      const lineStr = state.totalLines > 0 ? `Строка ${state.currentLine}/${state.totalLines}${pgStr}` : "Инициализация";
      setStatus("running", lineStr, `${totalStrokeCount()} штр. · ${sec}s`);
    }, 150);

    const payload = {
      text,
      title,
      date,
      include_header: includeHeader,
      checkpoint: el.checkpointSelect.value || null,
      bias: parseFloat(el.biasSlider.value),
      compactness: parseFloat(el.compactSlider.value),
      line_height: parseFloat(el.lineHeightSlider.value),
      pen_width: state.penWidth,
      ink_color: state.inkColor,
      seed: state.lastSeed,
      mode: state.mode,
      num_cands: state.numCands,
      multi_bias: el.multiBiasToggle.checked,
      prime_family: el.primeFamilySelect.value || "auto",
    };

    const controller = new AbortController();
    state.abortController = controller;

    try {
      const resp = await fetch("/api/generate-stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      if (resp.status === 401) {
        window.location.replace("/login");
        return;
      }
      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let sepIdx;
        while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sepIdx);
          buffer = buffer.slice(sepIdx + 2);
          handleSseBlock(rawEvent);
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        setStatus("idle", "Генерация остановлена", `${totalStrokeCount()} штр.`);
        showToast("Генерация остановлена");
      } else {
        console.error("Stream error:", err);
        setStatus("idle", "Ошибка генерации", "");
        showToast(`Ошибка: ${err.message}`);
      }
    } finally {
      state.isGenerating = false;
      state.abortController = null;
      clearInterval(state.elapsedTimer);
      el.stopBtn.classList.add("hidden");
      el.generateBtn.classList.remove("hidden");
      updatePageNavUI();
      updateActionButtons();
      ensureAnimLoop();
    }
  }

  function handleSseBlock(block) {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;

    let data;
    try {
      data = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }

    if (eventName === "start") {
      state.totalLines = data.total_lines || 0;
      state.totalPages = Math.max(1, data.total_pages || 1);
      state.docLang = data.doc_lang || "de";
      for (let p = 0; p < state.totalPages; p++) getPage(p);
      updatePageNavUI();
      setStatus("running", `Строка 1/${state.totalLines}`, "0 штр. · 0.0s");
      if (Array.isArray(data.warnings) && data.warnings.length > 0) {
        showToast(data.warnings.join(" · "), 5200);
      } else if (data.truncated) {
        showToast("Документ превысил лимит в 12 страниц A4 — хвост обрезан");
      }
    } else if (eventName === "line_start") {
      state.currentLine = (data.line_index || 0) + 1;
      const pIdx = data.page_index || 0;
      const page = getPage(pIdx);
      page.linesMeta.set(data.line_index, {
        lineIndex: data.line_index,
        pageIndex: pIdx,
        slot_k: data.slot_k,
        align: data.align || "left",
        text: data.text || "",
        seed: state.lastSeed,
      });
      if (state.autoFollowPage && pIdx !== state.currentPage) {
        state.currentPage = pIdx;
        updatePageNavUI();
        ensureAnimLoop();
      }
    } else if (eventName === "stroke") {
      if (Array.isArray(data.points) && data.points.length >= 2) {
        const pIdx = data.page_index || 0;
        const page = getPage(pIdx);
        const instant = state.speed === "instant" || pIdx !== state.currentPage;
        page.strokes.push(makeStrokeObj(data.line_index, data.slot_k || 0, data.points, instant));
        ensureAnimLoop();
      }
    } else if (eventName === "line_refined") {
      const pIdx = data.page_index || 0;
      const page = getPage(pIdx);
      const lineIdx = data.line_index;
      const slotK = data.slot_k || 0;
      page.linesMeta.set(lineIdx, {
        lineIndex: lineIdx,
        pageIndex: pIdx,
        slot_k: slotK,
        align: data.align || "left",
        text: data.text || "",
        seed: state.lastSeed,
        metrics: data.metrics || {},
      });
      const refined = (data.strokes || [])
        .filter((pts) => Array.isArray(pts) && pts.length >= 2)
        .map((pts) => makeStrokeObj(lineIdx, slotK, pts, true));

      const firstIdx = page.strokes.findIndex((s) => s.lineIndex === lineIdx);
      if (firstIdx !== -1) {
        let count = 0;
        while (firstIdx + count < page.strokes.length && page.strokes[firstIdx + count].lineIndex === lineIdx) {
          count++;
        }
        page.strokes.splice(firstIdx, count, ...refined);
        page.animCursorIdx = Math.min(page.strokes.length, Math.max(page.animCursorIdx, firstIdx + refined.length));
      } else {
        page.strokes.push(...refined);
      }
      updateActionButtons();
      ensureAnimLoop();
    } else if (eventName === "line") {
      const pIdx = data.page_index || 0;
      const page = getPage(pIdx);
      const lineIdx = data.line_index;
      const slotK = data.slot_k || 0;
      page.linesMeta.set(lineIdx, {
        lineIndex: lineIdx,
        pageIndex: pIdx,
        slot_k: slotK,
        align: data.align || "left",
        text: data.text || "",
        seed: state.lastSeed,
        metrics: data.metrics || {},
      });
      const instant = state.speed === "instant" || pIdx !== state.currentPage;
      for (const pts of data.strokes || []) {
        if (Array.isArray(pts) && pts.length >= 2) {
          page.strokes.push(makeStrokeObj(lineIdx, slotK, pts, instant));
        }
      }
      updateActionButtons();
      ensureAnimLoop();
    } else if (eventName === "done") {
      const sec = data.elapsed_sec != null ? data.elapsed_sec : ((performance.now() - state.startTimeMs) / 1000).toFixed(1);
      const pInfo = state.pages.length > 1 ? ` · ${state.pages.length} стр.` : "";
      setStatus("done", `Готово · ${data.total_lines} строк${pInfo}`, `${totalStrokeCount()} штр. · ${sec}s`);
      showToast(`Готово (${totalStrokeCount()} штр. за ${sec}s) · Клик по любой строке перепишет её`, 4200);
    } else if (eventName === "error") {
      setStatus("idle", "Ошибка", "");
      showToast(data.message || "Неизвестная ошибка");
    }
  }

  function stopGeneration() {
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  // ==================== REPLAY & EXPORTS ====================

  function replayAnimation() {
    const page = currentPageObj();
    if (!page.strokes.length || state.isGenerating || state.regenBusyLineKey) return;
    if (state.speed === "instant") {
      state.speed = "pencil";
      syncSegmented(el.speedControl, "speed", "pencil");
    }
    for (const st of page.strokes) {
      st.progress = 0;
      st.done = false;
    }
    page.animCursorIdx = 0;
    ensureAnimLoop();
  }

  function downloadPng() {
    const page = currentPageObj();
    if (!page.strokes.length) return;
    const scale = 2.0; // Crisp 2183 x 3087 A4 PNG
    const off = document.createElement("canvas");
    off.width = Math.round(A4.W * scale);
    off.height = Math.round(A4.H * scale);
    const octx = off.getContext("2d", { alpha: false });
    drawPaperBackground(octx, scale, scale);
    for (const st of page.strokes) {
      const copy = { ...st, progress: st.totalLen, done: true };
      drawPartialStroke(octx, copy, scale, scale, state.inkColor, state.penWidth);
    }
    const suffix = state.pages.length > 1 ? `_p${state.currentPage + 1}` : "";
    off.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `handwriting_a4${suffix}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      showToast(`PNG сохранён (стр. ${state.currentPage + 1}, 2183 × 3087)`);
    }, "image/png");
  }

  async function exportGoodNotes() {
    if (totalStrokeCount() === 0) return;
    el.exportGnBtn.disabled = true;
    try {
      const payload = {
        title: el.titleInput.value.trim() || "Handwriting AI — A4 Page",
        pen_width: state.penWidth,
        ink_color: state.inkColor,
        pages: state.pages.map((p) => ({
          strokes: p.strokes.map((s) => ({ points: s.points })),
        })),
      };
      const resp = await fetch("/api/export/goodnotes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ error: `HTTP ${resp.status}` }));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "handwriting_a4.goodnotes";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      const pTxt = state.pages.length > 1 ? ` (${state.pages.length} стр.)` : "";
      showToast(`Файл handwriting_a4.goodnotes${pTxt} готов!`);
    } catch (err) {
      showToast(`Ошибка экспорта: ${err.message}`);
    } finally {
      updateActionButtons();
    }
  }

  // ==================== UI WIRING & BOOTSTRAP ====================

  function syncSegmented(container, attr, value) {
    for (const btn of container.querySelectorAll(".seg-btn")) {
      btn.classList.toggle("active", btn.dataset[attr] === String(value));
    }
  }

  function syncNeatnessChips(val) {
    const v = parseFloat(val);
    el.neatnessPresets.querySelectorAll(".chip[data-bias]").forEach((btn) => {
      btn.classList.toggle("active", Math.abs(parseFloat(btn.dataset.bias) - v) < 0.025);
    });
  }

  function applyPreset(key) {
    const p = PRESETS[key];
    if (!p) return;
    el.titleInput.value = p.title;
    el.dateInput.value = p.date;
    el.textInput.value = p.text;
    updateTextCounters();
  }

  async function loadServerInfo() {
    try {
      const [hRes, cRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/checkpoints"),
      ]);
      if (hRes.status === 401 || cRes.status === 401) {
        window.location.replace("/login");
        return;
      }
      if (hRes.ok) {
        const h = await hRes.json();
        if (h.auth_required) {
          window.location.replace("/login");
          return;
        }
        el.deviceBadge.textContent = h.mock ? "Mock · 0 VRAM" : h.device;
        el.deviceBadge.className = `badge ${h.mock ? "badge-mock" : "badge-ok"}`;
        if (h.auth_enabled && el.logoutBtn) {
          el.logoutBtn.classList.remove("hidden");
        }
      }
      if (cRes.ok) {
        const c = await cRes.json();
        const list = c.checkpoints || [];
        el.checkpointSelect.innerHTML = "";
        if (!list.length) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "Нет чекпоинтов (mock)";
          el.checkpointSelect.appendChild(opt);
        } else {
          for (const item of list) {
            const opt = document.createElement("option");
            opt.value = item.id;
            opt.textContent = item.is_default ? `★ ${item.label}` : item.label;
            if (item.id === c.default) opt.selected = true;
            el.checkpointSelect.appendChild(opt);
          }
          el.ckptBadge.textContent = c.default ? c.default.split("/")[0] : "auto";
        }
      }
    } catch {
      el.deviceBadge.textContent = "Offline";
    }
  }

  function bindEvents() {
    el.modeControl.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.mode = btn.dataset.mode;
      syncSegmented(el.modeControl, "mode", state.mode);
      updateActionButtons();
    });

    el.numCandsControl.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.numCands = parseInt(btn.dataset.cands, 10) || 12;
      syncSegmented(el.numCandsControl, "cands", state.numCands);
    });

    el.speedControl.addEventListener("click", (e) => {
      const btn = e.target.closest(".seg-btn");
      if (!btn) return;
      state.speed = btn.dataset.speed;
      syncSegmented(el.speedControl, "speed", state.speed);
      if (state.speed === "instant") {
        const page = currentPageObj();
        for (const st of page.strokes) {
          st.progress = st.totalLen;
          st.done = true;
        }
        page.animCursorIdx = page.strokes.length;
        ensureAnimLoop();
      }
    });

    el.checkpointSelect.addEventListener("change", () => {
      const v = el.checkpointSelect.value || "auto";
      el.ckptBadge.textContent = v.split("/")[0];
    });

    el.includeHeader.addEventListener("change", () => {
      el.headerFields.classList.toggle("disabled", !el.includeHeader.checked);
      updateTextCounters();
    });

    el.textInput.addEventListener("input", updateTextCounters);

    document.querySelectorAll(".chip[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
    });

    el.neatnessPresets.addEventListener("click", (e) => {
      const btn = e.target.closest(".chip[data-bias]");
      if (!btn) return;
      const val = parseFloat(btn.dataset.bias);
      el.biasSlider.value = val.toFixed(2);
      el.biasVal.textContent = val.toFixed(2);
      syncNeatnessChips(val);
    });

    el.biasSlider.addEventListener("input", () => {
      const val = parseFloat(el.biasSlider.value);
      el.biasVal.textContent = val.toFixed(2);
      syncNeatnessChips(val);
    });

    el.compactSlider.addEventListener("input", () => {
      el.compactVal.textContent = parseFloat(el.compactSlider.value).toFixed(2);
      updateTextCounters();
    });

    el.lineHeightSlider.addEventListener("input", () => {
      el.lineHeightVal.textContent = `${parseFloat(el.lineHeightSlider.value).toFixed(1)} px`;
      updateTextCounters();
    });

    el.penWidthSlider.addEventListener("input", () => {
      state.penWidth = parseFloat(el.penWidthSlider.value);
      el.penWidthVal.textContent = `${state.penWidth.toFixed(2)} px`;
      ensureAnimLoop();
    });

    el.inkSwatches.addEventListener("click", (e) => {
      const sw = e.target.closest(".swatch");
      if (!sw) return;
      state.inkColor = sw.dataset.color;
      el.inkSwatches.querySelectorAll(".swatch").forEach((b) => b.classList.toggle("active", b === sw));
      ensureAnimLoop();
    });

    el.randomSeedBtn.addEventListener("click", () => {
      el.seedInput.value = Math.floor(Math.random() * 99999) + 1;
    });

    el.generateBtn.addEventListener("click", startGeneration);
    el.stopBtn.addEventListener("click", stopGeneration);
    el.replayBtn.addEventListener("click", replayAnimation);
    el.downloadPngBtn.addEventListener("click", downloadPng);
    el.exportGnBtn.addEventListener("click", exportGoodNotes);

    el.prevPageBtn.addEventListener("click", () => setCurrentPage(state.currentPage - 1, true));
    el.nextPageBtn.addEventListener("click", () => setCurrentPage(state.currentPage + 1, true));

    // Canvas hover & click-to-regenerate single line
    el.canvas.addEventListener("mousemove", (e) => {
      if (state.isGenerating || state.regenBusyLineKey) return;
      const hit = hitTestLineAtClientPoint(e.clientX, e.clientY);
      const prevKey = state.hoveredLine ? `${state.hoveredLine.pageIndex}:${state.hoveredLine.lineIndex}` : "";
      const nextKey = hit ? `${hit.pageIndex}:${hit.lineIndex}` : "";
      if (prevKey !== nextKey) {
        state.hoveredLine = hit;
        positionRegenPill();
        ensureAnimLoop();
      }
    });

    el.paperFrame.addEventListener("mouseleave", () => {
      clearHoverLine();
    });

    el.canvas.addEventListener("click", (e) => {
      if (state.isGenerating || state.regenBusyLineKey) return;
      const hit = hitTestLineAtClientPoint(e.clientX, e.clientY);
      if (hit) {
        regenerateLine(hit);
      }
    });

    el.lineRegenPill.addEventListener("click", (e) => {
      e.stopPropagation();
      if (state.hoveredLine) {
        regenerateLine(state.hoveredLine);
      }
    });

    if (el.logoutBtn) {
      el.logoutBtn.addEventListener("click", async () => {
        try {
          await fetch("/api/logout", { method: "POST", credentials: "same-origin" });
        } catch {}
        window.location.replace("/login");
      });
    }

    el.zoomInBtn.addEventListener("click", () => {
      if (state.zoomMode === "fit") {
        state.zoomScale = el.paperFrame.clientWidth / A4.W;
      }
      state.zoomMode = "manual";
      state.zoomScale = Math.min(2.0, +(state.zoomScale + 0.15).toFixed(2));
      resizePaperCanvas();
      ensureAnimLoop();
    });

    el.zoomOutBtn.addEventListener("click", () => {
      if (state.zoomMode === "fit") {
        state.zoomScale = el.paperFrame.clientWidth / A4.W;
      }
      state.zoomMode = "manual";
      state.zoomScale = Math.max(0.35, +(state.zoomScale - 0.15).toFixed(2));
      resizePaperCanvas();
      ensureAnimLoop();
    });

    el.zoomFitBtn.addEventListener("click", () => {
      state.zoomMode = "fit";
      resizePaperCanvas();
      ensureAnimLoop();
    });

    window.addEventListener("resize", () => {
      resizePaperCanvas();
      ensureAnimLoop();
    });

    el.textInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        startGeneration();
      }
    });
  }

  // Init
  applyPreset("de_en");
  bindEvents();
  updatePageNavUI();
  updateActionButtons();
  resizePaperCanvas();
  ensureAnimLoop();
  loadServerInfo();
})();
