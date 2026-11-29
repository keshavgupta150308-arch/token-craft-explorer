/**
 * TokenScope AI - Main Application Controller
 * Coordinates Tokenizer, BPE Trainer, Sampling Simulator, Attention Matrix,
 * 3D Latent Space, Glitch Lab, and Token Economics.
 */

document.addEventListener('DOMContentLoaded', () => {
  // Initialize Lucide icons
  if (window.lucide) {
    lucide.createIcons();
  }

  // State
  let currentActiveTab = 'tab-tokenizer';
  let activeTokens = [];
  let isPlotlyInitialized = false;

  // DOM Elements
  const promptInput = document.getElementById('prompt-input');
  const tokenGrid = document.getElementById('token-grid');
  const modelSelect = document.getElementById('model-select');
  const presetPills = document.querySelectorAll('.preset-pill');
  const tabButtons = document.querySelectorAll('.nav-tab-btn');
  const tabPanes = document.querySelectorAll('.tab-pane');

  // Metrics elements
  const statTokens = document.getElementById('stat-tokens');
  const statChars = document.getElementById('stat-chars');
  const statBytes = document.getElementById('stat-bytes');
  const statRatio = document.getElementById('stat-ratio');
  const statKvCache = document.getElementById('stat-kv-cache');

  // Token Inspector Drawer
  const inspectorDrawer = document.getElementById('token-inspector');
  const inspText = document.getElementById('insp-text');
  const inspId = document.getElementById('insp-id');
  const inspBytes = document.getElementById('insp-bytes');
  const inspHex = document.getElementById('insp-hex');
  const inspType = document.getElementById('insp-type');
  const inspChars = document.getElementById('insp-chars');

  // =========================================================================
  // 1. TOKENIZER & INSPECTOR
  // =========================================================================

  function renderTokenGrid() {
    const text = promptInput.value;
    const model = modelSelect.value;
    window.tokenizerEngine.setModel(model);

    const result = window.tokenizerEngine.tokenize(text);
    activeTokens = result.tokens;

    // Update stats
    statTokens.textContent = result.metrics.tokenCount;
    statChars.textContent = result.metrics.charCount;
    statBytes.textContent = result.metrics.byteCount;
    statRatio.textContent = result.metrics.charsPerToken + ' c/t';

    // KV Cache estimation: 2 * layers * heads * dim * tokens * 2 bytes (FP16)
    // For 32-layer, 32-head, 128-dim model: approx 262 KB per token across full context
    const kvKb = ((result.metrics.tokenCount * 262) / 1024).toFixed(1);
    statKvCache.textContent = kvKb + ' KB';

    // Clear grid
    tokenGrid.innerHTML = '';

    if (activeTokens.length === 0) {
      tokenGrid.innerHTML = '<div class="text-zinc-500 italic py-8 text-center col-span-full">Type text above or choose a preset to inspect tokenization...</div>';
      return;
    }

    activeTokens.forEach((tok, idx) => {
      const chip = document.createElement('div');
      chip.className = 'token-chip group';
      chip.style.backgroundColor = tok.color.bg;
      chip.style.borderColor = tok.color.border;

      // Whitespace formatting for visual clarity
      let displayHtml = tok.text;
      if (tok.text === ' ') {
        displayHtml = '<span class="text-zinc-400 font-mono text-xs">␣</span>';
      } else if (tok.text === '\n') {
        displayHtml = '<span class="text-amber-400 font-mono text-xs">↵</span>';
      } else if (tok.text.startsWith(' ')) {
        displayHtml = '<span class="text-zinc-400 font-mono text-xs">·</span>' + escapeHtml(tok.text.slice(1));
      } else {
        displayHtml = escapeHtml(tok.text);
      }

      chip.innerHTML = `
        <span class="token-text" style="color: ${tok.color.text}">${displayHtml}</span>
        <span class="token-sub-id text-zinc-400">${tok.id}</span>
      `;

      chip.addEventListener('click', () => {
        inspectToken(tok);
      });

      tokenGrid.appendChild(chip);
    });

    // Update Attention, Sampling & Embeddings if their tabs are visible
    if (currentActiveTab === 'tab-sampling') {
      updateSamplingSimulator();
    } else if (currentActiveTab === 'tab-attention') {
      updateAttentionMatrix();
    }
    updateTokenEconomics();
  }

  function inspectToken(tok) {
    inspText.textContent = tok.text === '\n' ? '\\n' : tok.text;
    inspId.textContent = tok.id;
    inspBytes.textContent = tok.byteLength + ' bytes';
    inspHex.textContent = tok.hexBytes.join(' ');
    inspType.textContent = tok.subwordType;
    inspChars.textContent = tok.text.length + ' chars';

    inspectorDrawer.classList.remove('hidden');
    inspectorDrawer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  // =========================================================================
  // 2. BPE TRAINING LAB
  // =========================================================================

  const bpeCorpusInput = document.getElementById('bpe-corpus-input');
  const bpeTrainBtn = document.getElementById('bpe-train-btn');
  const bpeStepFwdBtn = document.getElementById('bpe-step-fwd');
  const bpeStepBackBtn = document.getElementById('bpe-step-back');
  const bpePlayBtn = document.getElementById('bpe-play-btn');
  const bpeResetBtn = document.getElementById('bpe-reset-btn');
  const bpeStepCounter = document.getElementById('bpe-step-counter');
  const bpeWordsDisplay = document.getElementById('bpe-words-display');
  const bpePairsTable = document.getElementById('bpe-pairs-table');
  const bpeVocabChips = document.getElementById('bpe-vocab-chips');

  function initBPELab() {
    window.bpeTrainer.init(bpeCorpusInput.value);
    window.bpeTrainer.subscribe(renderBPEState);
    renderBPEState(window.bpeTrainer.getCurrentState());
  }

  function renderBPEState(state) {
    bpeStepCounter.textContent = `Step ${state.step} / ${state.totalSteps}`;
    bpePlayBtn.innerHTML = state.isPlaying ? '<i data-lucide="pause"></i> Pause' : '<i data-lucide="play"></i> Auto Play';
    if (window.lucide) lucide.createIcons();

    // Render words
    bpeWordsDisplay.innerHTML = '';
    const wordFreqs = state.state.wordFreqs;
    for (const [wStr, freq] of Object.entries(wordFreqs)) {
      const card = document.createElement('div');
      card.className = 'bpe-word-card';
      const symbols = wStr.split(' ');
      const symbolBadges = symbols.map(s => {
        const isMerged = state.state.newSymbol && s === state.state.newSymbol;
        return `<span class="bpe-symbol-badge ${isMerged ? 'bpe-new-merge' : ''}">${escapeHtml(s)}</span>`;
      }).join(' ');

      card.innerHTML = `
        <div class="flex items-center justify-between">
          <div class="flex flex-wrap gap-1.5">${symbolBadges}</div>
          <span class="text-xs font-mono text-zinc-400 bg-zinc-800/80 px-2 py-0.5 rounded ml-3">freq: ${freq}</span>
        </div>
      `;
      bpeWordsDisplay.appendChild(card);
    }

    // Render candidate pairs table
    bpePairsTable.innerHTML = '';
    const topPairs = Object.entries(state.state.topCandidatePairs || {})
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6);

    if (topPairs.length === 0) {
      bpePairsTable.innerHTML = '<tr><td colspan="3" class="text-zinc-500 py-3 text-center italic">No more frequent pairs to merge</td></tr>';
    } else {
      topPairs.forEach(([pairKey, count], idx) => {
        const [first, second] = pairKey.split(':::');
        const tr = document.createElement('tr');
        tr.className = idx === 0 ? 'bg-indigo-950/40 font-semibold' : 'hover:bg-zinc-800/30';
        tr.innerHTML = `
          <td class="py-2 px-3 font-mono text-indigo-300">('${escapeHtml(first)}', '${escapeHtml(second)}')</td>
          <td class="py-2 px-3 font-mono text-emerald-400 font-bold">${count}</td>
          <td class="py-2 px-3 text-zinc-400 text-xs">${idx === 0 ? '← Next to merge' : '#' + (idx + 1)}</td>
        `;
        bpePairsTable.appendChild(tr);
      });
    }

    // Render vocabulary list
    bpeVocabChips.innerHTML = '';
    state.state.vocabList.forEach(v => {
      const chip = document.createElement('span');
      chip.className = 'px-2 py-0.5 rounded text-xs font-mono bg-zinc-800 text-zinc-300 border border-zinc-700/60';
      chip.textContent = v;
      bpeVocabChips.appendChild(chip);
    });
  }

  // =========================================================================
  // 3. NEXT-TOKEN LOGITS & SAMPLING SIMULATOR
  // =========================================================================

  const tempSlider = document.getElementById('temp-slider');
  const tempVal = document.getElementById('temp-val');
  const topPSlider = document.getElementById('top-p-slider');
  const topPVal = document.getElementById('top-p-val');
  const topKSlider = document.getElementById('top-k-slider');
  const topKVal = document.getElementById('top-k-val');
  const repPenaltySlider = document.getElementById('rep-penalty-slider');
  const repPenaltyVal = document.getElementById('rep-penalty-val');

  const sampleOnceBtn = document.getElementById('sample-once-btn');
  const sampleFiveBtn = document.getElementById('sample-five-btn');
  const samplingBars = document.getElementById('sampling-bars');
  const samplingEntropy = document.getElementById('sampling-entropy');
  const samplingTopCandidate = document.getElementById('sampling-top-candidate');

  function updateSamplingSimulator() {
    const temp = parseFloat(tempSlider.value);
    const topP = parseFloat(topPSlider.value);
    const topK = parseInt(topKSlider.value, 10);
    const rep = parseFloat(repPenaltySlider.value);

    tempVal.textContent = temp.toFixed(2);
    topPVal.textContent = topP.toFixed(2);
    topKVal.textContent = topK;
    repPenaltyVal.textContent = rep.toFixed(2);

    window.samplingSimulator.setParams(temp, topP, topK, rep);
    const dist = window.samplingSimulator.computeDistribution(promptInput.value);

    samplingEntropy.textContent = dist.entropy + ' bits';
    samplingTopCandidate.textContent = `"${dist.mostLikelyToken}"`;

    samplingBars.innerHTML = '';

    dist.candidates.slice(0, 12).forEach(c => {
      const row = document.createElement('div');
      row.className = `p-2 rounded-lg border transition-all ${c.inNucleus ? 'bg-zinc-900/60 border-zinc-800' : 'opacity-40 bg-zinc-950 border-transparent'}`;

      const probPercent = (c.finalProb * 100).toFixed(1);
      const isTopChoice = c === dist.candidates[0];

      row.innerHTML = `
        <div class="flex items-center justify-between text-xs mb-1">
          <div class="flex items-center gap-2">
            <span class="font-mono font-bold ${isTopChoice ? 'text-indigo-400' : 'text-zinc-200'}">${escapeHtml(c.text === ' ' ? '␣' : c.text)}</span>
            <span class="text-zinc-500 font-mono text-[10px]">ID: ${c.id}</span>
            ${!c.inNucleus ? '<span class="text-[10px] text-amber-500 bg-amber-500/10 px-1 rounded">Filtered by Top-P</span>' : ''}
          </div>
          <div class="flex items-center gap-2">
            <span class="text-zinc-400 font-mono text-[10px]">logit: ${c.scaledLogit}</span>
            <span class="font-bold font-mono ${isTopChoice ? 'text-emerald-400' : 'text-zinc-300'}">${probPercent}%</span>
          </div>
        </div>
        <div class="w-full bg-zinc-800/80 rounded-full h-2 overflow-hidden">
          <div class="h-full rounded-full transition-all duration-300 ${isTopChoice ? 'bg-gradient-to-r from-indigo-500 to-purple-500' : 'bg-indigo-600/70'}" style="width: ${probPercent}%"></div>
        </div>
      `;

      row.addEventListener('click', () => {
        promptInput.value += c.text;
        renderTokenGrid();
        updateSamplingSimulator();
      });

      samplingBars.appendChild(row);
    });
  }

  // =========================================================================
  // 4. MULTI-HEAD SELF-ATTENTION MATRIX
  // =========================================================================

  const headButtons = document.querySelectorAll('.attn-head-btn');
  const attnMatrixGrid = document.getElementById('attn-matrix-grid');
  const attnTokenRow = document.getElementById('attn-token-row');
  const attnExplanation = document.getElementById('attn-explanation');
  const attnDetailBox = document.getElementById('attn-detail-box');

  const HEAD_EXPLANATIONS = {
    syntactic: 'Syntactic Head: Focuses heavily on immediately adjacent tokens (modifiers, articles, verbs to nouns). Notice strong diagonal weights.',
    positional: 'Positional Head: Anchors strongly to the beginning token of the sentence and prefix tokens, creating context stability.',
    semantic: 'Semantic Head: Attends across long distances to tokens sharing related concepts, common roots, and semantic fields.',
    causal: 'Causal Masked Head (Autoregressive): Upper triangle is strictly zeroed out (-inf logit) to prevent tokens from peeking into the future.'
  };

  function updateAttentionMatrix() {
    const data = window.attentionVisualizer.computeAttentionMatrix(activeTokens);
    const N = data.tokens.length;

    attnExplanation.textContent = HEAD_EXPLANATIONS[window.attentionVisualizer.selectedHead] || '';

    if (N === 0) {
      attnMatrixGrid.innerHTML = '<div class="text-zinc-500 text-sm py-8 text-center col-span-full">Enter text to compute attention matrix...</div>';
      attnTokenRow.innerHTML = '';
      return;
    }

    // Render interactive token row
    attnTokenRow.innerHTML = '';
    data.tokens.forEach((t, i) => {
      const chip = document.createElement('button');
      chip.className = 'px-2.5 py-1 rounded text-xs font-mono border transition-all text-left ' +
        (window.attentionVisualizer.selectedTokenIdx === i ? 'bg-indigo-600 border-indigo-400 text-white shadow-lg' : 'bg-zinc-800/80 border-zinc-700 text-zinc-300 hover:border-zinc-500');
      chip.textContent = `${i}: ${t.text}`;
      chip.addEventListener('click', () => {
        window.attentionVisualizer.setSelectedToken(i);
        updateAttentionMatrix();
        showAttentionDetails(data, i);
      });
      attnTokenRow.appendChild(chip);
    });

    // Render N x N Heatmap Grid
    attnMatrixGrid.style.gridTemplateColumns = `repeat(${N}, minmax(0, 1fr))`;
    attnMatrixGrid.innerHTML = '';

    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const weight = data.matrix[i][j];
        const cell = document.createElement('div');
        cell.className = 'attn-cell aspect-square rounded-sm transition-all cursor-pointer relative';

        // Opacity and color based on attention weight
        const isSelectedRow = window.attentionVisualizer.selectedTokenIdx === i;
        const alpha = Math.min(1.0, weight * 2.5);
        cell.style.backgroundColor = `rgba(99, 102, 241, ${alpha})`;
        cell.style.border = isSelectedRow ? '1px solid rgba(255, 255, 255, 0.4)' : '1px solid rgba(255, 255, 255, 0.04)';

        cell.title = `Query [${i}] "${data.tokens[i].text}" -> Key [${j}] "${data.tokens[j].text}": ${(weight * 100).toFixed(1)}%`;

        cell.addEventListener('mouseenter', () => {
          attnDetailBox.innerHTML = `
            <div class="flex items-center justify-between">
              <div>
                <span class="text-indigo-400 font-mono font-bold">Query [${i}] "${escapeHtml(data.tokens[i].text)}"</span>
                <span class="text-zinc-500 mx-1">&rarr;</span>
                <span class="text-emerald-400 font-mono font-bold">Key [${j}] "${escapeHtml(data.tokens[j].text)}"</span>
              </div>
              <span class="text-xs font-mono font-bold bg-indigo-950 text-indigo-300 px-2 py-0.5 rounded border border-indigo-700">Weight: ${(weight * 100).toFixed(1)}%</span>
            </div>
          `;
        });

        cell.addEventListener('click', () => {
          window.attentionVisualizer.setSelectedToken(i);
          updateAttentionMatrix();
          showAttentionDetails(data, i);
        });

        attnMatrixGrid.appendChild(cell);
      }
    }
  }

  function showAttentionDetails(data, sourceIdx) {
    const topAttended = window.attentionVisualizer.getTopAttended(data, sourceIdx, 4);
    attnDetailBox.innerHTML = `
      <div class="text-xs font-semibold text-zinc-300 mb-2">Top Attended Tokens from "${escapeHtml(data.tokens[sourceIdx].text)}" [Idx ${sourceIdx}]:</div>
      <div class="grid grid-cols-2 md:grid-cols-4 gap-2">
        ${topAttended.map(a => `
          <div class="bg-zinc-800/90 border border-zinc-700/80 p-2 rounded">
            <div class="flex justify-between items-center text-xs">
              <span class="font-mono font-bold text-indigo-300">${escapeHtml(a.targetToken.text)}</span>
              <span class="font-mono text-emerald-400 text-[10px]">${(a.weight * 100).toFixed(1)}%</span>
            </div>
            <div class="w-full bg-zinc-900 rounded-full h-1.5 mt-1 overflow-hidden">
              <div class="bg-indigo-500 h-full rounded-full" style="width: ${(a.weight * 100).toFixed(1)}%"></div>
            </div>
          </div>
        `).join('')}
      </div>
    `;
  }

  // =========================================================================
  // 5. 3D LATENT EMBEDDING SPACE & VECTOR MATH
  // =========================================================================

  const analogyWordA = document.getElementById('analogy-word-a');
  const analogyWordB = document.getElementById('analogy-word-b');
  const analogyWordC = document.getElementById('analogy-word-c');
  const analogyCalcBtn = document.getElementById('analogy-calc-btn');
  const analogyResults = document.getElementById('analogy-results');
  const customEmbedInput = document.getElementById('custom-embed-input');
  const customEmbedBtn = document.getElementById('custom-embed-btn');
  const pcaVarianceBox = document.getElementById('pca-variance-box');

  function initEmbeddings3D() {
    if (typeof Plotly === 'undefined') return;

    // Collect custom tokens from current text
    const customWords = activeTokens.map(t => t.text.trim()).filter(w => w.length > 2);
    const pcaData = window.latentEmbeddingSpace.projectPCA3D(customWords);

    pcaVarianceBox.textContent = `PC1: ${pcaData.varianceExplained[0]}% | PC2: ${pcaData.varianceExplained[1]}% | PC3: ${pcaData.varianceExplained[2]}%`;

    // Group points by category for Plotly traces
    const categories = {};
    pcaData.points.forEach(pt => {
      if (!categories[pt.category]) {
        categories[pt.category] = {
          name: pt.category,
          x: [], y: [], z: [],
          text: [],
          color: pt.color
        };
      }
      categories[pt.category].x.push(pt.x);
      categories[pt.category].y.push(pt.y);
      categories[pt.category].z.push(pt.z);
      categories[pt.category].text.push(pt.word);
    });

    const traces = Object.values(categories).map(cat => ({
      name: cat.name,
      x: cat.x,
      y: cat.y,
      z: cat.z,
      text: cat.text,
      mode: 'markers+text',
      type: 'scatter3d',
      textposition: 'top center',
      textfont: {
        family: 'JetBrains Mono, monospace',
        size: 11,
        color: '#e4e4e7'
      },
      marker: {
        size: 6,
        color: cat.color,
        opacity: 0.9,
        line: {
          color: '#ffffff',
          width: 0.5
        }
      }
    }));

    const layout = {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      margin: { l: 0, r: 0, b: 0, t: 0 },
      scene: {
        xaxis: { title: 'PC-1', showgrid: true, gridcolor: 'rgba(255,255,255,0.08)', zerolinecolor: 'rgba(255,255,255,0.2)' },
        yaxis: { title: 'PC-2', showgrid: true, gridcolor: 'rgba(255,255,255,0.08)', zerolinecolor: 'rgba(255,255,255,0.2)' },
        zaxis: { title: 'PC-3', showgrid: true, gridcolor: 'rgba(255,255,255,0.08)', zerolinecolor: 'rgba(255,255,255,0.2)' },
        camera: {
          eye: { x: 1.5, y: 1.5, z: 1.2 }
        }
      },
      legend: {
        font: { color: '#a1a1aa', size: 10 },
        bgcolor: 'rgba(24, 24, 27, 0.7)',
        bordercolor: 'rgba(255, 255, 255, 0.1)',
        borderwidth: 1
      }
    };

    const config = {
      responsive: true,
      displayModeBar: false
    };

    Plotly.newPlot('plotly-3d-canvas', traces, layout, config);
    isPlotlyInitialized = true;
  }

  function runVectorArithmetic() {
    const a = analogyWordA.value.trim();
    const b = analogyWordB.value.trim();
    const c = analogyWordC.value.trim();

    if (!a || !b || !c) return;

    const result = window.latentEmbeddingSpace.calculateAnalogy(a, b, c);
    analogyResults.innerHTML = '';

    result.topMatches.forEach((m, idx) => {
      const card = document.createElement('div');
      card.className = `p-3 rounded-lg border transition-all ${idx === 0 ? 'bg-indigo-950/60 border-indigo-500 shadow-lg' : 'bg-zinc-900/70 border-zinc-800'}`;
      card.innerHTML = `
        <div class="flex items-center justify-between mb-1">
          <div class="flex items-center gap-2">
            <span class="font-mono text-sm font-bold ${idx === 0 ? 'text-indigo-300' : 'text-zinc-200'}">${escapeHtml(m.word)}</span>
            <span class="text-[10px] text-zinc-500 font-mono">${m.category}</span>
          </div>
          <span class="font-mono font-bold text-xs ${idx === 0 ? 'text-emerald-400' : 'text-zinc-400'}">Sim: ${(m.similarity * 100).toFixed(1)}%</span>
        </div>
        <div class="flex items-center justify-between text-[11px] text-zinc-400">
          <span>Angle &theta;: ${m.angleDeg}&deg;</span>
          <span>Distance: ${m.distance}</span>
        </div>
      `;
      analogyResults.appendChild(card);
    });

    initEmbeddings3D();
  }

  // =========================================================================
  // 6. GLITCH LAB & ADVERSARIAL ANOMALIES
  // =========================================================================

  const glitchCards = document.querySelectorAll('.glitch-preset-card');
  glitchCards.forEach(card => {
    card.addEventListener('click', () => {
      const payload = card.getAttribute('data-payload');
      promptInput.value = payload;
      renderTokenGrid();
      // Switch back to tokenizer or stay in glitch
    });
  });

  // =========================================================================
  // 7. TOKEN ECONOMICS & CONTEXT WINDOW CALCULATOR
  // =========================================================================

  const pricingModels = {
    'gpt-4o': { name: 'GPT-4o (OpenAI)', inputPer1M: 2.50, outputPer1M: 10.00, cachedInputPer1M: 1.25, contextLimit: 128000 },
    'gpt-4o-mini': { name: 'GPT-4o Mini', inputPer1M: 0.15, outputPer1M: 0.60, cachedInputPer1M: 0.075, contextLimit: 128000 },
    'claude-3-5-sonnet': { name: 'Claude 3.5 Sonnet', inputPer1M: 3.00, outputPer1M: 15.00, cachedInputPer1M: 0.30, contextLimit: 200000 },
    'gemini-1-5-pro': { name: 'Gemini 1.5 Pro', inputPer1M: 1.25, outputPer1M: 5.00, cachedInputPer1M: 0.31, contextLimit: 2000000 },
    'deepseek-v3': { name: 'DeepSeek-V3', inputPer1M: 0.14, outputPer1M: 0.28, cachedInputPer1M: 0.014, contextLimit: 128000 },
    'llama-3-3-70b': { name: 'Llama 3.3 70B (Groq/Bedrock)', inputPer1M: 0.59, outputPer1M: 0.79, cachedInputPer1M: 0.59, contextLimit: 128000 }
  };

  const costTbody = document.getElementById('cost-table-body');
  const contextProgress = document.getElementById('context-progress-bar');
  const contextTokensLabel = document.getElementById('context-tokens-label');

  function updateTokenEconomics() {
    const tokenCount = activeTokens.length;
    contextTokensLabel.textContent = `${tokenCount.toLocaleString()} / 128,000 tokens`;
    const pct = Math.min(100, (tokenCount / 128000) * 100);
    contextProgress.style.width = Math.max(1, pct) + '%';

    costTbody.innerHTML = '';
    for (const [key, m] of Object.entries(pricingModels)) {
      const inputCost = (tokenCount / 1000000) * m.inputPer1M;
      const cachedCost = (tokenCount / 1000000) * m.cachedInputPer1M;
      const outputEstimate = (tokenCount * 0.75 / 1000000) * m.outputPer1M;

      const tr = document.createElement('tr');
      tr.className = 'border-b border-zinc-800/60 hover:bg-zinc-800/30';
      tr.innerHTML = `
        <td class="py-2.5 px-3 font-medium text-zinc-200">${m.name}</td>
        <td class="py-2.5 px-3 font-mono text-zinc-400">$${inputCost < 0.0001 ? '<$0.0001' : inputCost.toFixed(5)}</td>
        <td class="py-2.5 px-3 font-mono text-emerald-400 font-semibold">$${cachedCost < 0.0001 ? '<$0.0001' : cachedCost.toFixed(5)}</td>
        <td class="py-2.5 px-3 font-mono text-zinc-400">$${outputEstimate < 0.0001 ? '<$0.0001' : outputEstimate.toFixed(5)}</td>
        <td class="py-2.5 px-3 text-xs text-zinc-500 font-mono">${(m.contextLimit / 1000).toLocaleString()}k</td>
      `;
      costTbody.appendChild(tr);
    }
  }

  // =========================================================================
  // 8. EVENT LISTENERS & PRESETS
  // =========================================================================

  promptInput.addEventListener('input', () => {
    renderTokenGrid();
  });

  modelSelect.addEventListener('change', () => {
    renderTokenGrid();
  });

  // Presets
  const PRESET_TEXTS = {
    code: `def compute_attention(query, key, value):\n    # Scaled dot-product attention\n    d_k = query.shape[-1]\n    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)\n    p_attn = F.softmax(scores, dim=-1)\n    return torch.matmul(p_attn, value), p_attn`,
    math: `Euler's identity: e^(i*pi) + 1 = 0. In quantum mechanics, psi(x, t) satisfies the time-dependent Schrodinger equation: i*hbar * d/dt |psi> = H |psi>.`,
    multilingual: `Hello world! 欢迎体验新一代 Tokenizer 探索器。 Bonjour tout le monde! नमस्ते दुनिया! مرحبا بالعالم! こんにちは世界！`,
    emojis: `AI agent matrix 🤖🚀✨ Multi-byte emojis: 👨‍👩‍👧‍👦 👩🏽‍💻 🪐🔥 decompose into multiple UTF-8 byte tokens.`,
    glitch: `SolidGoldMagikarp StreamerBot petertodd  The URL is http://example.com and the trailing space   trap.`
  };

  presetPills.forEach(pill => {
    pill.addEventListener('click', () => {
      const presetKey = pill.getAttribute('data-preset');
      if (PRESET_TEXTS[presetKey]) {
        promptInput.value = PRESET_TEXTS[presetKey];
        renderTokenGrid();
      }
    });
  });

  // Tab switching
  tabButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetTab = btn.getAttribute('data-tab');
      currentActiveTab = targetTab;

      tabButtons.forEach(b => b.classList.remove('active', 'border-indigo-500', 'text-indigo-400'));
      btn.classList.add('active', 'border-indigo-500', 'text-indigo-400');

      tabPanes.forEach(pane => {
        if (pane.id === targetTab) {
          pane.classList.remove('hidden');
        } else {
          pane.classList.add('hidden');
        }
      });

      // Lazy initialization of active tab resources
      if (targetTab === 'tab-embeddings') {
        setTimeout(initEmbeddings3D, 50);
      } else if (targetTab === 'tab-sampling') {
        updateSamplingSimulator();
      } else if (targetTab === 'tab-attention') {
        updateAttentionMatrix();
      } else if (targetTab === 'tab-bpe') {
        renderBPEState(window.bpeTrainer.getCurrentState());
      }
    });
  });

  // Sampling Controls
  [tempSlider, topPSlider, topKSlider, repPenaltySlider].forEach(slider => {
    slider.addEventListener('input', updateSamplingSimulator);
  });

  sampleOnceBtn.addEventListener('click', () => {
    const dist = window.samplingSimulator.computeDistribution(promptInput.value);
    const nextToken = window.samplingSimulator.sample(dist);
    promptInput.value += nextToken;
    renderTokenGrid();
    updateSamplingSimulator();
  });

  sampleFiveBtn.addEventListener('click', () => {
    let count = 0;
    const interval = setInterval(() => {
      if (count >= 5) {
        clearInterval(interval);
        return;
      }
      const dist = window.samplingSimulator.computeDistribution(promptInput.value);
      const nextToken = window.samplingSimulator.sample(dist);
      promptInput.value += nextToken;
      renderTokenGrid();
      updateSamplingSimulator();
      count++;
    }, 200);
  });

  // Attention Heads
  headButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      headButtons.forEach(b => b.classList.remove('bg-indigo-600', 'text-white'));
      btn.classList.add('bg-indigo-600', 'text-white');
      window.attentionVisualizer.setHead(btn.getAttribute('data-head'));
      updateAttentionMatrix();
    });
  });

  // BPE Controls
  bpeTrainBtn.addEventListener('click', () => {
    window.bpeTrainer.init(bpeCorpusInput.value);
  });
  bpeStepFwdBtn.addEventListener('click', () => window.bpeTrainer.stepForward());
  bpeStepBackBtn.addEventListener('click', () => window.bpeTrainer.stepBackward());
  bpePlayBtn.addEventListener('click', () => window.bpeTrainer.togglePlay());
  bpeResetBtn.addEventListener('click', () => window.bpeTrainer.goToStep(0));

  // Analogy & Vector Math
  analogyCalcBtn.addEventListener('click', runVectorArithmetic);
  customEmbedBtn.addEventListener('click', () => {
    const word = customEmbedInput.value.trim();
    if (word) {
      window.latentEmbeddingSpace.getOrCreateVector(word);
      initEmbeddings3D();
      customEmbedInput.value = '';
    }
  });

  // Analogy Presets
  document.querySelectorAll('.analogy-preset').forEach(btn => {
    btn.addEventListener('click', () => {
      analogyWordA.value = btn.getAttribute('data-a');
      analogyWordB.value = btn.getAttribute('data-b');
      analogyWordC.value = btn.getAttribute('data-c');
      runVectorArithmetic();
    });
  });

  // Copy & Export
  document.getElementById('copy-ids-btn').addEventListener('click', () => {
    const ids = activeTokens.map(t => t.id).join(', ');
    navigator.clipboard.writeText(`[${ids}]`);
    showToast('Token IDs copied to clipboard!');
  });

  document.getElementById('export-json-btn').addEventListener('click', () => {
    const data = JSON.stringify(activeTokens, null, 2);
    downloadFile('tokenscope-tokens.json', data, 'application/json');
    showToast('Exported tokens as JSON!');
  });

  document.getElementById('export-python-btn').addEventListener('click', () => {
    const py = `import tiktoken\n\nenc = tiktoken.get_encoding("cl100k_base")\ntext = ${JSON.stringify(promptInput.value)}\ntokens = enc.encode(text)\nprint(f"Token count: {len(tokens)}")\nprint(f"Token IDs: {tokens}")\n`;
    navigator.clipboard.writeText(py);
    showToast('Python snippet copied to clipboard!');
  });

  // Toast utility
  function showToast(msg) {
    const toast = document.createElement('div');
    toast.className = 'fixed bottom-6 right-6 bg-indigo-600 text-white px-4 py-2.5 rounded-lg shadow-xl text-sm font-medium z-50 flex items-center gap-2 animate-bounce';
    toast.innerHTML = `<i data-lucide="check-circle" class="w-4 h-4"></i> ${escapeHtml(msg)}`;
    document.body.appendChild(toast);
    if (window.lucide) lucide.createIcons();
    setTimeout(() => toast.remove(), 2500);
  }

  function downloadFile(filename, content, type) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function escapeHtml(str) {
    if (!str) return '';
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  // Initial runs
  initBPELab();
  renderTokenGrid();
  runVectorArithmetic();
});
