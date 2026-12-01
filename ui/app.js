const $ = (id) => document.getElementById(id);

let lastConvertedPath = null;
let currentTab = 'chat';
let chatMessages = [];
let activeModelName = '';
const HISTORY_KEY = 'runny_recent_chats_v1';

// -----------------------------
// Tab & Glow State Management
// -----------------------------
function updateGlowVisibility() {
  const isChatEmpty = currentTab === 'chat' && $('panel-chat').classList.contains('is-empty');
  const canvas = document.querySelector('.main-canvas');
  if (canvas) {
    canvas.classList.toggle('show-glow', isChatEmpty);
  }
}

function switchTab(tabName) {
  currentTab = tabName;
  document.querySelectorAll('.sidebar-nav-item[data-tab]').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });
  document.querySelectorAll('.view-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `panel-${tabName}`);
  });
  updateGlowVisibility();

  // On mobile, close drawer after navigation
  if (window.innerWidth <= 860) {
    setSidebarCollapsed(true);
  }
}

document.querySelectorAll('.sidebar-nav-item[data-tab]').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

// -----------------------------
// Sidebar Collapse & Search
// -----------------------------
function setSidebarCollapsed(collapsed) {
  const shell = $('appShell');
  shell.classList.toggle('sidebar-collapsed', collapsed);
  const isMobile = window.innerWidth <= 860;
  $('sidebarBackdrop').classList.toggle('hidden', collapsed || !isMobile);
}

$('btnCollapseSidebar').addEventListener('click', () => setSidebarCollapsed(true));
$('btnExpandSidebar').addEventListener('click', () => setSidebarCollapsed(false));
$('sidebarBackdrop').addEventListener('click', () => setSidebarCollapsed(true));

if (window.innerWidth <= 860) {
  setSidebarCollapsed(true);
}

$('btnSidebarSearch').addEventListener('click', () => {
  const wrap = $('sidebarSearchWrap');
  const isHidden = wrap.classList.toggle('hidden');
  if (!isHidden) {
    $('sidebarSearchInput').focus();
  } else {
    $('sidebarSearchInput').value = '';
    filterSidebarItems('');
  }
});

function filterSidebarItems(query) {
  const q = query.trim().toLowerCase();
  ['modelList', 'fileList', 'toolList', 'chatHistoryList'].forEach((listId) => {
    const list = $(listId);
    if (!list) return;
    list.querySelectorAll('.sidebar-item').forEach((item) => {
      const txt = item.textContent.toLowerCase();
      item.style.display = !q || txt.includes(q) ? '' : 'none';
    });
  });
}

$('sidebarSearchInput').addEventListener('input', (e) => {
  filterSidebarItems(e.target.value);
});

// Sidebar Explorer Mini-Tabs (Files | Tools | Chats)
document.querySelectorAll('.mini-tab[data-sidepanel]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.sidepanel;
    document.querySelectorAll('.mini-tab').forEach((t) => t.classList.toggle('active', t === btn));
    $('fileList').classList.toggle('hidden', target !== 'files');
    $('toolList').classList.toggle('hidden', target !== 'tools');
    $('chatHistoryList').classList.toggle('hidden', target !== 'history');
  });
});

// -----------------------------
// New Chat & Recent History
// -----------------------------
function loadChatHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]');
  } catch {
    return [];
  }
}

function saveChatEntry(promptText) {
  const items = loadChatHistory().filter((x) => x.prompt !== promptText);
  items.unshift({ prompt: promptText, ts: Date.now() });
  localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, 15)));
  renderChatHistory();
}

function renderChatHistory() {
  const list = $('chatHistoryList');
  if (!list) return;
  const items = loadChatHistory();
  list.innerHTML = '';
  if (items.length === 0) {
    const empty = document.createElement('div');
    empty.style.cssText = 'padding:8px 12px;font-size:12px;color:var(--muted);';
    empty.textContent = 'No recent chats yet.';
    list.appendChild(empty);
    return;
  }
  items.forEach((item) => {
    const btn = document.createElement('button');
    btn.className = 'sidebar-item';
    btn.title = item.prompt;
    btn.innerHTML = `<span>${escapeHtml(item.prompt)}</span>`;
    btn.onclick = () => {
      switchTab('chat');
      $('promptInput').value = item.prompt;
      $('promptInput').focus();
    };
    list.appendChild(btn);
  });
}

function startNewChat() {
  chatMessages = [];
  $('chatStream').innerHTML = '';
  $('panel-chat').classList.add('is-empty');
  switchTab('chat');
  $('promptInput').focus();
}

$('btnNewChat').addEventListener('click', startNewChat);
$('btnTopNewChat').addEventListener('click', startNewChat);
$('btnHomeBrand').addEventListener('click', startNewChat);

// -----------------------------
// Mode Pills (Chat | Task) & Options Popover
// -----------------------------
function syncFlagsUI() {
  const toolsOn = $('chkTools').checked;
  $('modeChatBtn').classList.toggle('active', !toolsOn);
  $('modeChatBtn').setAttribute('aria-selected', String(!toolsOn));
  $('modeTaskBtn').classList.toggle('active', toolsOn);
  $('modeTaskBtn').setAttribute('aria-selected', String(toolsOn));
  $('toolsIndicatorDot').classList.toggle('off', !toolsOn);
  $('promptInput').placeholder = toolsOn
    ? 'Ask Runy (Agent tools active)'
    : 'Ask Runy';

  const tags = [];
  if ($('chkSpec').checked) tags.push('M=16');
  if ($('chkRacore') && $('chkRacore').checked) tags.push('The1 Racore');
  if ($('chkEarlyExit').checked) tags.push('Early-Exit');
  if ($('chkFastI6').checked) tags.push('i6-FAST');
  if (toolsOn) tags.push('Tools');
  $('activeFlagsSummary').innerHTML = tags.map((t) => `<span class="flag-tag">${t}</span>`).join('');
}

$('modeChatBtn').addEventListener('click', () => {
  $('chkTools').checked = false;
  syncFlagsUI();
});

$('modeTaskBtn').addEventListener('click', () => {
  $('chkTools').checked = true;
  syncFlagsUI();
});

['chkSpec', 'chkRacore', 'chkEarlyExit', 'chkFastI6', 'chkTools', 'chkOracle'].forEach((id) => {
  if ($(id)) $(id).addEventListener('change', syncFlagsUI);
});

$('btnToggleOptions').addEventListener('click', (e) => {
  e.stopPropagation();
  $('optionsPopover').classList.toggle('hidden');
});

document.addEventListener('click', (e) => {
  const pop = $('optionsPopover');
  if (!pop.classList.contains('hidden') && !pop.contains(e.target) && e.target !== $('btnToggleOptions')) {
    pop.classList.add('hidden');
  }
});

// -----------------------------
// Helpers
// -----------------------------
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// -----------------------------
// System, Models & Workspace API
// -----------------------------
function syncActiveModelHighlight() {
  const sel = $('selectModel');
  if (sel && activeModelName && [...sel.options].some((o) => o.value === activeModelName)) {
    sel.value = activeModelName;
  }
  document.querySelectorAll('#modelList .sidebar-item').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.modelPath === activeModelName);
  });
}

async function refreshSystem() {
  try {
    const res = await fetch('/api/system');
    const sys = await res.json();
    activeModelName = sys.model_name || '';
    $('navModelBadge').textContent = sys.model_name;
    const plat = sys.os ? `${sys.os}/${sys.arch || ''}` : 'CPU';
    const ver = sys.version ? `v${sys.version} · ` : '';
    $('hwStatusStrip').textContent = `${ver}${plat} · ${sys.p_cores}P + ${sys.e_cores}E · ${(sys.total_params / 1e6).toFixed(1)}M params · ${sys.ram_mb.toFixed(1)} MB RAM`;
    $('sidebarHwName').textContent = `${sys.p_cores}P + ${sys.e_cores}E · ${(sys.os || 'CPU').toUpperCase()}`;
    $('sidebarHwTier').textContent = `${sys.simd || 'LUT'} · ${sys.ram_mb.toFixed(1)} MB`;
    const promptEl = document.querySelector('.prompt-ps');
    if (promptEl && sys.os && sys.os !== 'windows') {
      promptEl.textContent = '$';
      if ($('termInput')) $('termInput').placeholder = 'Enter bash/sh or runny command...';
    }
    syncActiveModelHighlight();

    const toolList = $('toolList');
    toolList.innerHTML = '';
    (sys.tools || []).forEach((toolName) => {
      const b = document.createElement('button');
      b.className = 'sidebar-item';
      b.innerHTML = `<span>${escapeHtml(toolName)}</span><span class="sidebar-item-meta">tool</span>`;
      b.onclick = () => runSidebarTool(toolName);
      toolList.appendChild(b);
    });
  } catch (e) {
    $('navModelBadge').textContent = 'Offline';
  }
}

async function refreshModelsAndFiles() {
  try {
    const mRes = await fetch('/api/models');
    const mData = await mRes.json();
    const modelList = $('modelList');
    const sel = $('selectModel');
    modelList.innerHTML = '';

    const currentVal = sel.value;
    sel.innerHTML = '';
    (mData.presets || []).forEach((p) => {
      const opt = document.createElement('option');
      opt.value = p;
      opt.textContent = p.replace(/^preset:/, '');
      sel.appendChild(opt);
    });

    (mData.files || []).forEach((f) => {
      if (f.path.endsWith('.rny')) {
        const opt = document.createElement('option');
        opt.value = f.path;
        opt.textContent = `${f.path} (${f.size_mb}M)`;
        sel.appendChild(opt);
      }
      const btn = document.createElement('button');
      btn.className = 'sidebar-item';
      btn.dataset.modelPath = f.path;
      btn.innerHTML = `<span>${escapeHtml(f.path)}</span><span class="sidebar-item-meta">${f.size_mb}M</span>`;
      btn.onclick = async () => {
        if (f.path.endsWith('.rny')) {
          await loadModel(f.path);
          if (currentTab !== 'chat') switchTab('chat');
          $('promptInput').focus();
        } else {
          $('convInput').value = f.path;
          switchTab('converter');
        }
      };
      modelList.appendChild(btn);
    });

    if ([...sel.options].some((o) => o.value === currentVal)) {
      sel.value = currentVal;
    }
    syncActiveModelHighlight();

    const files = await callTool('list_files', { path: '.' });
    const fileList = $('fileList');
    fileList.innerHTML = '';
    if (Array.isArray(files)) {
      files.forEach((item) => {
        const btn = document.createElement('button');
        btn.className = 'sidebar-item';
        btn.innerHTML = `<span>${escapeHtml(item.is_dir ? item.name + '/' : item.name)}</span><span class="sidebar-item-meta">${item.is_dir ? 'dir' : item.size + 'B'}</span>`;
        btn.onclick = async () => {
          if (item.is_dir) {
            const sub = await callTool('list_files', { path: item.name });
            showViewer(`Directory: ${item.name}/`, JSON.stringify(sub, null, 2));
          } else if (item.name.endsWith('.rny')) {
            const insp = await callTool('inspect_rny', { path: item.name });
            showViewer(`RNY Header: ${item.name}`, JSON.stringify(insp, null, 2));
          } else {
            const content = await callTool('read_file', { path: item.name, start: 1, end: 200 });
            showViewer(item.name, content.content || JSON.stringify(content, null, 2));
          }
        };
        fileList.appendChild(btn);
      });
    }
  } catch (e) {
    console.error(e);
  }
}

async function callTool(tool, payload = {}) {
  const res = await fetch('/api/tool', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tool, ...payload }),
  });
  return res.json();
}

function showViewer(title, text) {
  $('viewerTitle').textContent = title;
  $('viewerContent').textContent = text;
  switchTab('viewer');
}

async function runSidebarTool(toolName) {
  if (toolName === 'list_files') {
    const res = await callTool('list_files', { path: '.' });
    showViewer('Tool: list_files(.)', JSON.stringify(res, null, 2));
  } else if (toolName === 'read_file') {
    const res = await callTool('read_file', { path: 'Cargo.toml', start: 1, end: 100 });
    showViewer('Tool: read_file(Cargo.toml)', res.content || JSON.stringify(res, null, 2));
  } else if (toolName === 'grep_search') {
    const q = prompt('Search workspace for:', 'VPSHUFB');
    if (q) {
      const res = await callTool('grep_search', { query: q, path: '.' });
      showViewer(`Tool: grep_search("${q}")`, JSON.stringify(res, null, 2));
    }
  } else if (toolName === 'inspect_rny') {
    const res = await callTool('inspect_rny', { path: 'models/mini_test.rny' });
    showViewer('Tool: inspect_rny(models/mini_test.rny)', JSON.stringify(res, null, 2));
  } else if (toolName === 'convert_model') {
    switchTab('converter');
  } else if (toolName === 'benchmark_compare') {
    switchTab('compare');
    runQuick7BComparison();
  } else if (toolName === 'run_terminal') {
    openTerminal();
  } else if (toolName === 'edit_file') {
    showViewer('Tool: edit_file', 'Available via POST /api/tool {"tool":"edit_file","path":"...","target":"...","replacement":"..."}');
  } else if (toolName === 'the1_discover') {
    const vars = prompt('The1 Symbolic Variables (comma-separated):', 'm,v');
    if (!vars) return;
    const data = prompt('Observation rows (x1,x2,y; ...):', '1,2,2; 2,3,9; 0.5,4,4; 3,1.5,3.375; 2.5,2.5,7.8125');
    if (!data) return;
    const res = await callTool('the1_discover', { vars, data, target: 'y' });
    showViewer('Tool: the1_discover (racore/The1)', JSON.stringify(res, null, 2));
  }
}

async function loadModel(target) {
  $('navModelBadge').textContent = `Loading ${target}…`;
  const res = await fetch('/api/load', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model: target }),
  });
  const data = await res.json();
  if (data.error) {
    alert(data.error);
  } else {
    await refreshSystem();
  }
}

$('selectModel').addEventListener('change', (e) => loadModel(e.target.value));
$('btnLoad7B').addEventListener('click', async () => {
  $('selectModel').value = 'preset:ultra_sparse_7b';
  await loadModel('preset:ultra_sparse_7b');
});
$('btnRefreshModels').addEventListener('click', refreshModelsAndFiles);

$('btnGrepQuick').addEventListener('click', async () => {
  const q = prompt('Workspace grep pattern:', 'AVX2');
  if (q) {
    const res = await callTool('grep_search', { query: q, path: '.' });
    showViewer(`grep_search("${q}")`, JSON.stringify(res, null, 2));
  }
});

// -----------------------------
// Gemini Chat + Agent SSE Stream
// -----------------------------
const AVATAR_SVG = `
  <svg viewBox="0 0 28 28" width="18" height="18" aria-hidden="true">
    <path fill="#25231d" fill-rule="evenodd" d="M4 4h11c5.6 0 8.8 2.9 8.8 7 0 3.3-2.1 5.7-6.1 6.4L24 24h-5.6l-6-6.2H9V24H4V4zm5 3.9v6h5.5c2.6 0 4.1-1.1 4.1-3s-1.5-3-4.1-3H9z"/>
    <path fill="#f54e00" d="M11 8.8l5.4 2.1-5.4 2.1z"/>
  </svg>
`;
const SEND_ICON = `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>`;
const STOP_ICON = `<svg viewBox="0 0 24 24" width="15" height="15" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>`;

let activeStreamController = null;

function setGeneratingState(isGenerating) {
  const btn = $('btnSendPrompt');
  btn.classList.toggle('is-stop', isGenerating);
  btn.innerHTML = isGenerating ? STOP_ICON : SEND_ICON;
  btn.title = isGenerating ? 'Stop generation' : 'Run prompt';
  btn.setAttribute('aria-label', isGenerating ? 'Stop generation' : 'Run prompt');
}

async function sendPrompt() {
  if (activeStreamController) {
    activeStreamController.abort();
    return;
  }

  const promptText = $('promptInput').value.trim();
  if (!promptText) return;
  $('promptInput').value = '';
  $('optionsPopover').classList.add('hidden');

  if (currentTab !== 'chat') switchTab('chat');
  $('panel-chat').classList.remove('is-empty');
  updateGlowVisibility();
  saveChatEntry(promptText);

  const streamEl = $('chatStream');

  const userRow = document.createElement('div');
  userRow.className = 'msg-row user';
  const userBubble = document.createElement('div');
  userBubble.className = 'user-bubble';
  userBubble.textContent = promptText;
  userRow.appendChild(userBubble);
  streamEl.appendChild(userRow);

  const botRow = document.createElement('div');
  botRow.className = 'msg-row assistant';
  botRow.innerHTML = `
    <div class="assistant-card">
      <div class="assistant-avatar">${AVATAR_SVG}</div>
      <div class="assistant-content">
        <div class="assistant-head">
          <span class="msg-role">Runy</span>
          <span class="badge-pill" data-badge>Running</span>
        </div>
        <div class="agent-timeline"></div>
        <div class="msg-body is-streaming"></div>
        <div class="metrics-bar"></div>
      </div>
    </div>
  `;
  streamEl.appendChild(botRow);
  streamEl.scrollTop = streamEl.scrollHeight;

  const timelineEl = botRow.querySelector('.agent-timeline');
  const bodyEl = botRow.querySelector('.msg-body');
  const metricsEl = botRow.querySelector('.metrics-bar');
  const liveBadge = botRow.querySelector('[data-badge]');

  activeStreamController = new AbortController();
  setGeneratingState(true);
  let streamedTokens = 0;

  try {
    const resp = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: activeStreamController.signal,
      body: JSON.stringify({
        prompt: promptText,
        max_tokens: 128,
        speculative: $('chkSpec').checked,
        racore: $('chkRacore') ? $('chkRacore').checked : false,
        early_exit: $('chkEarlyExit').checked,
        fast_i6: $('chkFastI6').checked,
        agent_tools: $('chkTools').checked,
        high_accept_sim: $('chkOracle').checked,
      }),
    });

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const chunks = buffer.split('\n\n');
      buffer = chunks.pop() || '';
      for (const chunk of chunks) {
        let ev = 'message';
        let dataStr = '';
        for (const line of chunk.split('\n')) {
          if (line.startsWith('event:')) ev = line.slice(6).trim();
          if (line.startsWith('data:')) dataStr += line.slice(5).trim();
        }
        if (!dataStr) continue;
        const data = JSON.parse(dataStr);

        if (ev === 'stage') {
          const step = document.createElement('div');
          step.className = 'timeline-step';
          step.innerHTML = `<span class="timeline-pill ${escapeHtml(data.stage)}">${escapeHtml(data.label)}</span><span class="timeline-detail"></span>`;
          step.querySelector('.timeline-detail').textContent = data.detail;
          timelineEl.appendChild(step);
        } else if (ev === 'tool') {
          const box = document.createElement('div');
          box.className = 'tool-result-box';
          box.textContent = `${data.tool}: ${JSON.stringify(data.result, null, 2).slice(0, 600)}`;
          timelineEl.appendChild(box);
        } else if (ev === 'token') {
          streamedTokens += 1;
          bodyEl.textContent += data.text;
          liveBadge.textContent = `Streaming · ${streamedTokens} tok`;
        } else if (ev === 'stats') {
          bodyEl.classList.remove('is-streaming');
          metricsEl.innerHTML = `
            <span>Speed: <strong>${data.tok_per_sec} tok/s</strong></span>
            <span>Pass: <strong>${data.ms_per_pass} ms</strong></span>
            <span>Layers: <strong>${data.avg_layers}</strong></span>
            <span>Accept: <strong>${data.avg_accept} tok/pass</strong></span>
            <span>Emitted: <strong>${data.tokens}</strong></span>
          `;
          liveBadge.textContent = `${data.tok_per_sec} tok/s`;
          liveBadge.className = 'badge-pill badge-success';
        } else if (ev === 'done') {
          bodyEl.classList.remove('is-streaming');
        }
        streamEl.scrollTop = streamEl.scrollHeight;
      }
    }
  } catch (err) {
    if (err.name === 'AbortError') {
      liveBadge.textContent = `Stopped (${streamedTokens} tok)`;
    } else {
      bodyEl.textContent = `Error: ${err}`;
      liveBadge.textContent = 'Error';
      liveBadge.className = 'badge-pill badge-error';
    }
  } finally {
    bodyEl.classList.remove('is-streaming');
    activeStreamController = null;
    setGeneratingState(false);
  }
}

$('btnSendPrompt').addEventListener('click', sendPrompt);
$('promptInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') sendPrompt();
});

// -----------------------------
// Universal Converter
// -----------------------------
$('btnConvertModel').addEventListener('click', async () => {
  const mode = $('convMode').value;
  const quant = $('convQuant') ? $('convQuant').value : 'auto';
  const output = $('convOutput').value.trim() || 'models/converted.rny';
  const hotLayers = parseInt($('convHotLayers').value, 10) || 2;

  if (mode === 'hf') {
    const repoId = $('convInput').value.trim();
    if (!repoId) return;
    const pBox = $('hfProgressBox');
    const pBar = $('hfProgressBar');
    const pFile = $('hfProgressFile');
    const pStats = $('hfProgressStats');
    pBox.classList.remove('hidden');
    pBar.style.width = '0%';
    pFile.textContent = `Connecting to Hugging Face (${repoId})...`;
    pStats.textContent = '0%';
    $('convOutputLog').textContent = `Streaming download & RNY3 conversion for ${repoId}...\n`;
    $('btnConvertModel').disabled = true;

    try {
      const resp = await fetch('/api/hf/download', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ repo_id: repoId, output, quant, hot_layers: hotLayers }),
      });
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const chunks = buf.split('\n\n');
        buf = chunks.pop() || '';
        for (const chunk of chunks) {
          let ev = 'message';
          let dataStr = '';
          for (const line of chunk.split('\n')) {
            if (line.startsWith('event:')) ev = line.slice(6).trim();
            if (line.startsWith('data:')) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          const d = JSON.parse(dataStr);
          if (ev === 'progress') {
            if (d.phase === 'downloading') {
              const mbDone = ((d.bytes_done || 0) / (1024 * 1024)).toFixed(1);
              const mbTot = ((d.bytes_total || 0) / (1024 * 1024)).toFixed(1);
              pBar.style.width = `${d.percent || 0}%`;
              pFile.textContent = `Downloading: ${d.file || ''}`;
              pStats.textContent = `${d.percent || 0}% · ${mbDone}/${mbTot} MB · ${d.mb_s || 0} MB/s`;
            } else if (d.phase === 'converting') {
              pBar.style.width = '100%';
              pFile.textContent = d.detail || 'Converting to RNY3...';
              pStats.textContent = 'Packing';
              $('convOutputLog').textContent += `${d.detail}\n`;
            } else if (d.phase === 'done') {
              pBar.style.width = '100%';
              pFile.textContent = 'Completed';
              pStats.textContent = '100%';
              $('convOutputLog').textContent = JSON.stringify(d.stats, null, 2);
              if (d.stats && d.stats.output) {
                lastConvertedPath = d.stats.output;
                $('btnLoadConverted').disabled = false;
                await refreshModelsAndFiles();
                await refreshHfLocal();
              }
            } else if (d.detail) {
              pFile.textContent = d.detail;
              $('convOutputLog').textContent += `${d.detail}\n`;
            }
          } else if (ev === 'error') {
            $('convOutputLog').textContent += `Error: ${d.error}\n`;
          }
        }
      }
    } catch (e) {
      $('convOutputLog').textContent = `Download/Conversion error: ${e}`;
    } finally {
      $('btnConvertModel').disabled = false;
    }
    return;
  }

  const payload = { output, hot_layers: hotLayers, quant };
  if (mode.startsWith('preset:')) {
    payload.preset = mode.slice(7);
  } else {
    payload.input = $('convInput').value.trim();
  }

  $('convOutputLog').textContent = 'Converting and packing into 64-byte aligned RNY3...';
  $('btnConvertModel').disabled = true;

  try {
    const res = await fetch('/api/convert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    $('convOutputLog').textContent = JSON.stringify(data, null, 2);
    if (!data.error && data.output) {
      lastConvertedPath = data.output;
      $('btnLoadConverted').disabled = false;
      await refreshModelsAndFiles();
      await refreshHfLocal();
    }
  } catch (e) {
    $('convOutputLog').textContent = `Conversion error: ${e}`;
  } finally {
    $('btnConvertModel').disabled = false;
  }
});

$('btnLoadConverted').addEventListener('click', async () => {
  if (lastConvertedPath) {
    await loadModel(lastConvertedPath);
    switchTab('chat');
  }
});

async function refreshHfLocal() {
  try {
    const res = await fetch('/api/hf/local');
    const data = await res.json();
    if ($('hfCacheDirLabel')) {
      $('hfCacheDirLabel').textContent = data.hf_cache_dir || '';
    }

    const hfGrid = $('hfLocalList');
    if (hfGrid) {
      hfGrid.innerHTML = '';
      const hfModels = (data.hf_models || []).filter((m) => m.has_weights !== false);
      const ollamaList = data.ollama_details || [];
      if (hfModels.length === 0 && ollamaList.length === 0) {
        hfGrid.innerHTML = '<div style="font-size:13px;color:var(--muted);">No Hugging Face or Ollama weights found yet. Enter a Repo ID above to download and monitor live.</div>';
      }
      ollamaList.forEach((om) => {
        const card = document.createElement('div');
        card.className = 'hf-card';
        card.innerHTML = `
          <div class="hf-card-title">${escapeHtml(om.target)}</div>
          <div class="hf-card-meta">ollama-gguf · ${om.size_mb} MB</div>
          <div class="action-row" style="margin-top:4px;gap:6px;">
            <button class="button-secondary sm btn-hf-convert">${om.rny_path ? 'Re-pack .rny' : 'Convert to .rny'}</button>
            ${om.rny_path ? `<button class="button-primary sm btn-hf-load" style="height:28px;padding:4px 10px;font-size:12px;">Load .rny</button>` : ''}
          </div>
        `;
        card.querySelector('.btn-hf-convert').onclick = () => {
          $('convMode').value = 'file';
          $('convInput').value = om.target;
          const slug = om.name.replace(/[:/]/g, '-').toLowerCase();
          $('convOutput').value = `models/${slug}.rny`;
          $('btnConvertModel').click();
        };
        const loadBtn = card.querySelector('.btn-hf-load');
        if (loadBtn) {
          loadBtn.onclick = async () => {
            await loadModel(om.rny_path);
            switchTab('chat');
          };
        }
        hfGrid.appendChild(card);
      });
      hfModels.forEach((m) => {
        const card = document.createElement('div');
        card.className = 'hf-card';
        card.innerHTML = `
          <div class="hf-card-title">${escapeHtml(m.repo_id)}</div>
          <div class="hf-card-meta">${escapeHtml(m.arch)} · ${m.n_layers}L · h=${m.hidden_size} · ${m.size_mb} MB (${escapeHtml(m.source_note || 'ready')})</div>
          <div class="action-row" style="margin-top:4px;gap:6px;">
            <button class="button-secondary sm btn-hf-convert">${m.rny_path ? 'Re-pack .rny' : 'Convert to .rny'}</button>
            ${m.rny_path ? `<button class="button-primary sm btn-hf-load" style="height:28px;padding:4px 10px;font-size:12px;">Load .rny</button>` : ''}
          </div>
        `;
        card.querySelector('.btn-hf-convert').onclick = () => {
          $('convMode').value = 'file';
          $('convInput').value = m.snapshot_path;
          const slug = m.repo_id.split('/').pop().toLowerCase();
          $('convOutput').value = `models/${slug}.rny`;
          $('btnConvertModel').click();
        };
        const loadBtn = card.querySelector('.btn-hf-load');
        if (loadBtn) {
          loadBtn.onclick = async () => {
            await loadModel(m.rny_path);
            switchTab('chat');
          };
        }
        hfGrid.appendChild(card);
      });
    }

    // Populate Compare Targets Grid (RUNNY .rny + presets + HF PyTorch CPU + Ollama)
    const grid = $('compareTargetsGrid');
    if (grid) {
      grid.innerHTML = '';
      const addTarget = (kind, target, label, checked) => {
        const lbl = document.createElement('label');
        lbl.className = 'target-chip';
        lbl.innerHTML = `<input type="checkbox" class="compare-target-chk" data-kind="${escapeHtml(kind)}" data-target="${escapeHtml(target)}" ${checked ? 'checked' : ''} /> <span>${escapeHtml(label)}</span>`;
        grid.appendChild(lbl);
      };
      (data.rny_files || []).forEach((f, idx) => {
        addTarget('runny', f.path, `RUNNY: ${f.path} (${f.size_mb}MB)`, idx === 0);
      });
      (data.hf_models || []).forEach((m) => {
        addTarget('pytorch_hf', m.repo_id, `PyTorch CPU: ${m.repo_id}`, false);
      });
      (data.ollama_models || []).forEach((om, idx) => {
        addTarget('ollama', om, `Ollama: ${om}`, idx === 0);
      });
    }
  } catch (e) {
    console.error('HF scan failed:', e);
  }
}

if ($('btnRefreshHf')) {
  $('btnRefreshHf').addEventListener('click', refreshHfLocal);
}

// -----------------------------
// Multi-Runtime x Multi-Prompt Comparison Lab
// -----------------------------
async function runQuick7BComparison() {
  switchTab('compare');
  $('comparePerPromptWrap').classList.add('hidden');
  const tbody = $('compareTbody');
  tbody.innerHTML = '<tr><td colspan="5" class="muted-cell">Running live 7B comparison (PyTorch, ONNX Runtime, Ollama, RUNNY 6.86B)…</td></tr>';
  $('btnRunQuick7B').disabled = true;
  try {
    const res = await fetch('/api/compare', { method: 'POST' });
    const data = await res.json();
    tbody.innerHTML = '';
    (data.results || []).forEach((r) => {
      const tr = document.createElement('tr');
      if (r.runtime.startsWith('RUNNY')) tr.className = 'highlight';
      tr.innerHTML = `
        <td>${escapeHtml(r.runtime)}</td>
        <td>${escapeHtml(r.model)}</td>
        <td>${r.ram_gb !== null && r.ram_gb !== undefined ? r.ram_gb.toFixed(2) + ' GB' : 'n/a'}</td>
        <td>${r.ms_per_pass.toFixed(2)}</td>
        <td><strong>${r.tok_per_sec.toFixed(1)}</strong></td>
      `;
      tbody.appendChild(tr);
    });
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="5" style="color:var(--semantic-error);">Comparison failed: ${escapeHtml(e)}</td></tr>`;
  } finally {
    $('btnRunQuick7B').disabled = false;
  }
}

async function runPromptSuiteComparison() {
  switchTab('compare');
  const targets = [];
  document.querySelectorAll('.compare-target-chk:checked').forEach((el) => {
    targets.push({ kind: el.dataset.kind, target: el.dataset.target });
  });
  const prompts = ($('comparePromptsInput').value || '')
    .split('\n')
    .map((s) => s.trim())
    .filter(Boolean);
  const maxTokens = parseInt($('compareMaxTokens').value, 10) || 48;

  if (targets.length === 0 || prompts.length === 0) {
    alert('Select at least one runtime/model and provide at least one prompt.');
    return;
  }

  const tbody = $('compareTbody');
  const perWrap = $('comparePerPromptWrap');
  const perList = $('comparePerPromptList');
  tbody.innerHTML = `<tr><td colspan="5" class="muted-cell">Running ${prompts.length} prompt(s) across ${targets.length} runtime(s)…</td></tr>`;
  perWrap.classList.add('hidden');
  perList.innerHTML = '';
  $('btnRunCompare').disabled = true;

  try {
    const res = await fetch('/api/compare_suite', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ targets, prompts, max_tokens: maxTokens }),
    });
    const data = await res.json();
    tbody.innerHTML = '';
    (data.summary || []).forEach((s) => {
      const tr = document.createElement('tr');
      if (s.runtime.startsWith('RUNNY')) tr.className = 'highlight';
      tr.innerHTML = `
        <td>${escapeHtml(s.runtime)}</td>
        <td>${escapeHtml(s.model)}</td>
        <td>${s.prompts_run} prompts · ${s.total_tokens} tok</td>
        <td>${s.avg_ms_per_tok.toFixed(2)}</td>
        <td><strong>${s.avg_tok_per_sec.toFixed(1)}</strong></td>
      `;
      tbody.appendChild(tr);
    });

    const rows = data.per_prompt || [];
    if (rows.length > 0) {
      perWrap.classList.remove('hidden');
      rows.forEach((r) => {
        const card = document.createElement('div');
        card.className = 'prompt-result-card';
        card.innerHTML = `
          <div class="prompt-result-head">
            <span class="badge-pill">${escapeHtml(r.runtime)} · ${escapeHtml(r.model)}</span>
            <span class="prompt-result-meta">${r.tokens} tok · ${r.ms_per_tok} ms/tok · <strong>${r.tok_per_sec} tok/s</strong></span>
          </div>
          <div class="prompt-result-meta" style="margin-bottom:6px;">Prompt: ${escapeHtml(r.prompt)}</div>
          <div class="prompt-result-out"></div>
        `;
        card.querySelector('.prompt-result-out').textContent = r.output || '(empty)';
        perList.appendChild(card);
      });
    }
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="5" style="color:var(--semantic-error);">Suite failed: ${escapeHtml(e)}</td></tr>`;
  } finally {
    $('btnRunCompare').disabled = false;
  }
}

$('btnRunCompare').addEventListener('click', runPromptSuiteComparison);
if ($('btnRunQuick7B')) {
  $('btnRunQuick7B').addEventListener('click', runQuick7BComparison);
}

// -----------------------------
// Collapsible Terminal Drawer
// -----------------------------
function openTerminal() {
  $('terminalDrawer').classList.remove('hidden');
  $('btnToggleTerminal').classList.add('active');
  $('termInput').focus();
}

function toggleTerminal() {
  const hidden = $('terminalDrawer').classList.toggle('hidden');
  $('btnToggleTerminal').classList.toggle('active', !hidden);
  if (!hidden) $('termInput').focus();
}

$('btnToggleTerminal').addEventListener('click', toggleTerminal);
$('btnCloseTerm').addEventListener('click', () => {
  $('terminalDrawer').classList.add('hidden');
  $('btnToggleTerminal').classList.remove('active');
});

async function execTerminal() {
  const cmd = $('termInput').value.trim();
  if (!cmd) return;
  $('termInput').value = '';
  const outEl = $('termOutput');
  outEl.textContent += `\nPS> ${cmd}\n`;
  try {
    const res = await callTool('run_terminal', { command: cmd });
    if (res.stdout) outEl.textContent += res.stdout;
    if (res.stderr) outEl.textContent += res.stderr;
    if (res.error) outEl.textContent += `Error: ${res.error}\n`;
  } catch (e) {
    outEl.textContent += `Error: ${e}\n`;
  }
  outEl.scrollTop = outEl.scrollHeight;
}

$('btnRunTerm').addEventListener('click', execTerminal);
$('termInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') execTerminal();
});
$('btnClearTerm').addEventListener('click', () => {
  $('termOutput').textContent = '';
});

// -----------------------------
// CLI & Architecture Modal
// -----------------------------
function openDocsModal() {
  $('docsModal').classList.remove('hidden');
}

function closeDocsModal() {
  $('docsModal').classList.add('hidden');
}

$('btnOpenDocs').addEventListener('click', openDocsModal);
$('btnOpenDocsFooter').addEventListener('click', openDocsModal);
$('btnCloseDocs').addEventListener('click', closeDocsModal);
$('docsModal').addEventListener('click', (e) => {
  if (e.target === $('docsModal')) closeDocsModal();
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    closeDocsModal();
    $('optionsPopover').classList.add('hidden');
  }
});

// -----------------------------
// Initial Boot
// -----------------------------
syncFlagsUI();
updateGlowVisibility();
renderChatHistory();
refreshSystem();
refreshModelsAndFiles();
refreshHfLocal();
