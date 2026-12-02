'use strict';

(() => {
  const CLINICAL_FIELDS = ['uric_acid', 'albumin_globulin_ratio', 'potassium', 'phosphorus'];
  const CLINICAL_LABELS = {
    uric_acid: '尿酸 (µmol/L)',
    albumin_globulin_ratio: '白蛋白/球蛋白比',
    potassium: '血钾 (mmol/L)',
    phosphorus: '血磷 (mmol/L)',
  };

  const state = {
    currentView: 'predict',
    clinicalMode: 'csv',
    selectedFiles: { ct: null, left_roi: null, right_roi: null, clinical: null },
    cases: [],
    activeCaseId: null,
    activeCaseDetail: null,
    activeVizTab: 'shap',
    pollTimer: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function showToast(msg) {
    const el = $('#toast');
    el.textContent = msg;
    el.classList.remove('hidden');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add('hidden'), 3200);
  }

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatBytes(bytes) {
    if (!bytes && bytes !== 0) return '-';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function formatTime(iso) {
    if (!iso) return '-';
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    return d.toLocaleString('zh-CN', { hour12: false });
  }

  function defaultCaseCode() {
    const d = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    return `PA_${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      ...options,
      headers: {
        ...(options.body ? { 'Content-Type': 'application/json' } : {}),
        ...(options.headers || {}),
      },
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `请求失败（HTTP ${res.status}）`);
    }
    return data;
  }

  // 带进度条流式上传单个文件
  function uploadFileWithProgress(caseId, slot, file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('PUT', `/api/cases/${caseId}/files/${slot}`);
      xhr.setRequestHeader('X-File-Name', encodeURIComponent(file.name));
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };
      xhr.onload = () => {
        let data = {};
        try {
          data = JSON.parse(xhr.responseText || '{}');
        } catch {}
        if (xhr.status >= 200 && xhr.status < 300) {
          if (onProgress) onProgress(100);
          resolve(data);
        } else {
          reject(new Error(data.error || `上传 ${file.name} 失败（HTTP ${xhr.status}）`));
        }
      };
      xhr.onerror = () => reject(new Error(`网络异常，上传 ${file.name} 失败`));
      xhr.send(file);
    });
  }

  function switchView(viewName) {
    state.currentView = viewName;
    $$('.view').forEach((v) => v.classList.remove('active'));
    $(`#view-${viewName}`).classList.add('active');
    $$('.nav-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === viewName);
    });
    if (viewName === 'history') {
      refreshHistory();
    }
  }

  // 解析本地 clinical.csv 预览
  async function previewClinicalCsv(file) {
    const box = $('#csvPreviewBox');
    if (!file || !file.name.toLowerCase().endsWith('.csv')) {
      box.classList.add('hidden');
      box.innerHTML = '';
      return;
    }
    try {
      const text = (await file.text()).replace(/^\uFEFF/, '');
      const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      if (lines.length !== 2) throw new Error('应恰好包含 1 行列名 + 1 行患者数值');
      const headers = lines[0].split(',').map((h) => h.trim());
      const vals = lines[1].split(',').map((v) => v.trim());
      const map = {};
      headers.forEach((h, i) => { map[h] = vals[i]; });
      const items = CLINICAL_FIELDS.map((f) => {
        const v = Number(map[f]);
        if (map[f] === undefined || map[f] === '' || !Number.isFinite(v) || v <= 0) {
          throw new Error(`缺少有效数值：${f}`);
        }
        return `<div><strong>${CLINICAL_LABELS[f]}</strong>：<code>${v}</code></div>`;
      });
      box.className = 'csv-preview';
      box.innerHTML = items.join('');
    } catch (err) {
      box.className = 'alert alert-error';
      box.textContent = `CSV 校验未通过：${err.message}`;
    }
  }

  function setSlotFile(slot, file) {
    state.selectedFiles[slot] = file;
    const dz = $(`.dropzone[data-slot="${slot}"]`);
    const label = $(`#label-${slot}`);
    const bar = $(`#bar-${slot}`);
    if (file) {
      dz.classList.add('filled');
      label.textContent = `${file.name}（${formatBytes(file.size)}）`;
      bar.style.width = '0%';
      if (slot === 'clinical') previewClinicalCsv(file);
    } else {
      dz.classList.remove('filled');
      label.textContent = '尚未选择文件';
      bar.style.width = '0%';
      if (slot === 'clinical') previewClinicalCsv(null);
    }
  }

  function initDropzones() {
    $$('.dropzone').forEach((dz) => {
      const slot = dz.dataset.slot;
      const input = $(`#file-${slot}`);
      dz.addEventListener('click', (event) => { if (event.target !== input) input.click(); });
      input.addEventListener('change', () => {
        if (input.files && input.files[0]) setSlotFile(slot, input.files[0]);
      });
      dz.addEventListener('dragover', (e) => {
        e.preventDefault();
        dz.classList.add('dragover');
      });
      dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
      dz.addEventListener('drop', (e) => {
        e.preventDefault();
        dz.classList.remove('dragover');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
          setSlotFile(slot, e.dataTransfer.files[0]);
        }
      });
    });
  }

  function resetForm() {
    $('#caseCodeInput').value = defaultCaseCode();
    $('#caseNoteInput').value = '';
    ['ct', 'left_roi', 'right_roi', 'clinical'].forEach((s) => setSlotFile(s, null));
    CLINICAL_FIELDS.forEach((f) => { $(`#inp-${f}`).value = ''; });
    $('#formError').classList.add('hidden');
  }

  async function handlePredictSubmit(e) {
    e.preventDefault();
    const errBox = $('#formError');
    errBox.classList.add('hidden');

    const caseCode = $('#caseCodeInput').value.trim();
    const note = $('#caseNoteInput').value.trim();
    if (!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$/.test(caseCode)) {
      errBox.textContent = '病例编号格式无效：须以字母或数字开头，仅允许字母、数字、点、下划线或连字符。';
      errBox.classList.remove('hidden');
      return;
    }

    for (const [slot, label] of [['ct', '动脉期 CT'], ['left_roi', '左侧肾上腺 ROI'], ['right_roi', '右侧肾上腺 ROI']]) {
      if (!state.selectedFiles[slot]) {
        errBox.textContent = `请先选择 ${label} 文件（.nii.gz 或 .nii）。`;
        errBox.classList.remove('hidden');
        return;
      }
    }

    let clinicalPayload = null;
    if (state.clinicalMode === 'csv') {
      if (!state.selectedFiles.clinical) {
        errBox.textContent = '请上传 clinical.csv / clinical.xlsx，或切换为「在线填写 4 项数值」。';
        errBox.classList.remove('hidden');
        return;
      }
    } else {
      clinicalPayload = {};
      for (const f of CLINICAL_FIELDS) {
        const raw = $(`#inp-${f}`).value.trim();
        const num = Number(raw);
        if (!raw || !Number.isFinite(num) || num <= 0) {
          errBox.textContent = `请填写有效的临床指标：${CLINICAL_LABELS[f]}`;
          errBox.classList.remove('hidden');
          return;
        }
        clinicalPayload[f] = num;
      }
    }

    const btn = $('#btnStartPredict');
    btn.disabled = true;
    btn.textContent = '正在上传文件并触发预测...';

    let createdCaseId = null;
    try {
      const created = await apiJson('/api/cases', {
        method: 'POST',
        body: JSON.stringify({ case_code: caseCode, note }),
      });
      createdCaseId = created.case.id;

      for (const slot of ['ct', 'left_roi', 'right_roi']) {
        await uploadFileWithProgress(createdCaseId, slot, state.selectedFiles[slot], (pct) => {
          $(`#bar-${slot}`).style.width = `${pct}%`;
        });
      }

      if (state.clinicalMode === 'csv') {
        await uploadFileWithProgress(createdCaseId, 'clinical', state.selectedFiles.clinical, (pct) => {
          $('#bar-clinical').style.width = `${pct}%`;
        });
      } else {
        await apiJson(`/api/cases/${createdCaseId}/clinical-form`, {
          method: 'POST',
          body: JSON.stringify(clinicalPayload),
        });
      }

      await apiJson(`/api/cases/${createdCaseId}/predict`, { method: 'POST' });
      showToast(`病例 ${caseCode} 已开始预测`);
      resetForm();
      await openCaseDetail(createdCaseId);
    } catch (err) {
      
      errBox.textContent = createdCaseId ? `提交中断。请在「病例与报告」查看已保存的任务或删除草稿。 ${err.message}` : err.message;
      errBox.classList.remove('hidden');
    } finally {
      btn.disabled = false;
      btn.textContent = '上传并开始预测';
    }
  }

  function statusBadge(status) {
    const map = {
      draft: ['草稿', 'badge-draft'],
      queued: ['排队等待计算', 'badge-queued'],
      running: ['模型推理中', 'badge-running'],
      completed: ['预测完成', 'badge-completed'],
      failed: ['执行异常', 'badge-failed'],
    };
    const [text, cls] = map[status] || [status, 'badge-draft'];
    return `<span class="badge ${cls}">${text}</span>`;
  }

  async function refreshStatusAndWorkers() {
    try {
      const data = await apiJson('/api/status');
      $('#navTotalCount').textContent = data.stats.total;
      $('#statTotal').textContent = data.stats.total;
      $('#statActive').textContent = data.stats.queued + data.stats.running;
      $('#statDone').textContent = data.stats.completed;
      $('#statFail').textContent = data.stats.failed;

      const onlineWorkers = (data.workers || []).filter((w) => w.online);
      const dot = $('#workerDot');
      const txt = $('#workerStatusText');
      if (onlineWorkers.length > 0) {
        dot.className = 'status-dot online';
        const first = onlineWorkers[0];
        txt.textContent = `本机推理服务在线（${first.gpu_info}）`;
      } else {
        dot.className = 'status-dot offline';
        txt.textContent = '自托管推理服务未就绪';
      }
    } catch {
      // 静默等待下次轮询
    }
  }

  async function refreshHistory() {
    try {
      const data = await apiJson('/api/cases');
      state.cases = data.cases || [];
      const tbody = $('#historyTbody');
      if (state.cases.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">暂无病例记录，请点击「新建病例预测」上传数据</td></tr>';
        return;
      }
      tbody.innerHTML = state.cases
        .map((c) => {
          const cl = c.clinical
            ? `${c.clinical.uric_acid} / ${c.clinical.albumin_globulin_ratio} / ${c.clinical.potassium} / ${c.clinical.phosphorus}`
            : '已上传表格';
          const scoreHtml = c.result
            ? `<strong>${Number(c.result.score_UPA).toFixed(4)}</strong> <span class="badge ${c.result.threshold_class === 'UPA' ? 'badge-upa' : 'badge-bpa'}">${escapeHtml(c.result.threshold_class)}</span>`
            : `<span class="muted">${c.status === 'running' ? `${c.progress_pct}%` : '-'}</span>`;
          return `
            <tr>
              <td><strong>${escapeHtml(c.case_code)}</strong>${c.note ? `<div class="muted">${escapeHtml(c.note)}</div>` : ''}</td>
              <td><code>${escapeHtml(cl)}</code></td>
              <td>${statusBadge(c.status)}</td>
              <td>${scoreHtml}</td>
              <td>${formatTime(c.created_at)}</td>
              <td>
                <button class="btn btn-outline btn-sm" data-open="${c.id}">查看报告</button>
              </td>
            </tr>`;
        })
        .join('');
      tbody.querySelectorAll('[data-open]').forEach((btn) => {
        btn.addEventListener('click', () => openCaseDetail(Number(btn.dataset.open)));
      });
    } catch (err) {
      showToast(`刷新病例列表失败：${err.message}`);
    }
  }

  async function openCaseDetail(caseId) {
    state.activeCaseId = caseId;
    switchView('detail');
    await loadCaseDetail();
  }

  async function loadCaseDetail() {
    if (!state.activeCaseId) return;
    try {
      const data = await apiJson(`/api/cases/${state.activeCaseId}`);
      state.activeCaseDetail = data.case;
      renderCaseDetail(data.case);
    } catch (err) {
      $('#detailContent').innerHTML = `<div class="alert alert-error">加载病例详情失败：${escapeHtml(err.message)}</div>`;
    }
  }

  function findArtifact(artifacts, matcher) {
    return (artifacts || []).find((a) => matcher(a.path.toLowerCase()));
  }

  function renderCaseDetail(c) {
    const root = $('#detailContent');
    $('#btnRerunCase').disabled = ['running', 'queued'].includes(c.status);
    $('#btnDeleteCase').disabled = ['running', 'queued'].includes(c.status);

    if (c.status === 'queued' || c.status === 'running') {
      root.innerHTML = `
        <div class="card progress-card">
          <div style="margin-bottom:10px;">${statusBadge(c.status)}</div>
          <h2 style="margin:6px 0;">病例 ${escapeHtml(c.case_code)} 正在执行 PA-MSP 多模态预测</h2>
          <p class="muted">${escapeHtml(c.progress_stage || '等待计算节点领取任务...')}</p>
          <div class="progress-track">
            <div class="progress-fill" style="width:${c.progress_pct}%"></div>
          </div>
          <div style="font-weight:700;color:var(--navy);">${c.progress_pct}%</div>
          ${c.status === 'queued' ? '<div class="alert alert-info" style="max-width:560px;margin:18px auto 0;text-align:left;">本机按提交顺序处理任务。</div>' : ''}
        </div>`;
      return;
    }

    if (c.status === 'failed') {
      root.innerHTML = `
        <div class="card">
          <div class="section-head">
            <div>
              <h2>病例 ${escapeHtml(c.case_code)} 预测执行失败</h2>
              <p class="muted">提交时间：${formatTime(c.created_at)}</p>
            </div>
            ${statusBadge('failed')}
          </div>
          <pre class="log-pre">${escapeHtml(c.error_message || '未知错误')}</pre>
        </div>`;
      return;
    }

    if (!c.result) {
      root.innerHTML = `<div class="card"><p class="muted">该病例尚未完成预测。</p></div>`;
      return;
    }

    const r = c.result;
    const score = r.score_UPA;
    const thresh = r.fixed_threshold;
    const pred = r.threshold_class;
    const isUpa = pred === 'UPA';
    const markerLeft = Math.max(2, Math.min(98, score * 100));
    const threshPct = Math.max(0, Math.min(100, thresh * 100));
    const branches = r.branches;

    const clinicalHtml = c.clinical
      ? CLINICAL_FIELDS.map((f) => `<span><strong>${CLINICAL_LABELS[f]}</strong>：<code>${c.clinical[f]}</code></span>`).join(' &nbsp;·&nbsp; ')
      : '使用上传临床文件';

    root.innerHTML = `

      <div class="card">
        <div class="section-head">
          <div>
            <h2>病例 ${escapeHtml(c.case_code)} · PA-MSP 多模态分型预测报告</h2>
            <p class="muted">完成时间：${formatTime(c.completed_at)} &nbsp;|&nbsp; 本机科研推理 · 20 通道生境重建</p>
          </div>
          <span class="badge ${isUpa ? 'badge-upa' : 'badge-bpa'}" style="font-size:14px;padding:6px 14px;">
            预测分型：${pred}（${isUpa ? '单侧原醛' : '双侧原醛'}）
          </span>
        </div>

        <div class="result-hero">
          <div>
            <div class="muted">融合预测 PA-MSP UPA Score（2 : 4 : 4 概率加权）</div>
            <div class="score-big ${isUpa ? 'upa' : 'bpa'}">${score.toFixed(4)}</div>
            <div class="threshold-ruler">
              <div class="ruler-bar" style="background:linear-gradient(90deg,#2457d6 0%,#9db7f5 ${threshPct.toFixed(2)}%,#f5a3b6 ${threshPct.toFixed(2)}%,#d1294f 100%);">
                <div class="ruler-thresh" style="left:${threshPct.toFixed(2)}%" title="固定阈值 ${thresh.toFixed(4)}"></div>
                <div class="ruler-marker" style="left:${markerLeft.toFixed(2)}%" title="当前得分 ${score.toFixed(4)}"></div>
              </div>
              <div class="ruler-labels">
                <span>0.00（BPA 倾向）</span>
                <span class="ruler-thresh-label" style="left:${threshPct.toFixed(2)}%">固定阈值 ${thresh.toFixed(4)}</span>
                <span>1.00（UPA 倾向）</span>
              </div>
            </div>

          </div>

          <div class="branch-list">
            <div class="branch-item">
              <div class="branch-head">
                <span>临床分支 · KNN（权重 20%）</span>
                <span>${Number(branches.clinical).toFixed(4)}（贡献 +${(0.2 * branches.clinical).toFixed(4)}）</span>
              </div>
              <div class="branch-bar"><div class="branch-fill" style="width:${(branches.clinical * 100).toFixed(1)}%;background:linear-gradient(90deg,#0f9d8f,#2dd4bf);"></div></div>
            </div>
            <div class="branch-item">
              <div class="branch-head">
                <span>全腺与生境影像组学 · 38 特征 ExtraTrees（权重 40%）</span>
                <span>${Number(branches.radiomics).toFixed(4)}（贡献 +${(0.4 * branches.radiomics).toFixed(4)}）</span>
              </div>
              <div class="branch-bar"><div class="branch-fill" style="width:${(branches.radiomics * 100).toFixed(1)}%;background:linear-gradient(90deg,#2457d6,#60a5fa);"></div></div>
            </div>
            <div class="branch-item">
              <div class="branch-head">
                <span>深度学习 · A510 五折 3D 模型（权重 40%）</span>
                <span>${Number(branches.deep_learning).toFixed(4)}（贡献 +${(0.4 * branches.deep_learning).toFixed(4)}）</span>
              </div>
              <div class="branch-bar"><div class="branch-fill" style="width:${(branches.deep_learning * 100).toFixed(1)}%;background:linear-gradient(90deg,#6d4ae0,#a78bfa);"></div></div>
            </div>
            <div class="branch-item" style="font-size:12.5px;color:var(--text-muted);">
              ${clinicalHtml}
            </div>
          </div>
        </div>
      </div>

      <div class="card">
        <div class="viz-tabs" id="vizTabs">
          <button class="viz-tab ${state.activeVizTab === 'shap' ? 'active' : ''}" data-tab="shap">影像组学 SHAP 归因</button>
          <button class="viz-tab ${state.activeVizTab === 'gradcam' ? 'active' : ''}" data-tab="gradcam">A510 Grad-CAM 可视化</button>
          <button class="viz-tab ${state.activeVizTab === 'ig' ? 'active' : ''}" data-tab="ig">A510 IG 积分梯度</button>
          <button class="viz-tab ${state.activeVizTab === 'features' ? 'active' : ''}" data-tab="features">38 项影像组学特征</button>
          <button class="viz-tab ${state.activeVizTab === 'files' ? 'active' : ''}" data-tab="files">结果文件下载（${(c.artifacts || []).length}）</button>
        </div>
        <div id="vizPane"></div>
      </div>
    `;

    $$('#vizTabs .viz-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.activeVizTab = btn.dataset.tab;
        $$('#vizTabs .viz-tab').forEach((b) => b.classList.toggle('active', b === btn));
        renderVizPane(c);
      });
    });
    renderVizPane(c);
  }

  function artifactUrl(caseId, relPath, download = false) {
    const encoded = relPath.split('/').map(encodeURIComponent).join('/');
    return `/api/cases/${caseId}/artifacts/${encoded}${download ? '?download=1' : ''}`;
  }

  function parseSimpleCsv(text) {
    const clean = text.replace(/^\uFEFF/, '').trim();
    const lines = clean.split(/\r?\n/);
    if (lines.length < 2) return { headers: [], rows: [] };
    const splitRow = (line) => {
      const out = [];
      let cur = '';
      let q = false;
      for (let i = 0; i < line.length; i += 1) {
        const ch = line[i];
        if (ch === '"') q = !q;
        else if (ch === ',' && !q) { out.push(cur); cur = ''; }
        else cur += ch;
      }
      out.push(cur);
      return out;
    };
    const headers = splitRow(lines[0]);
    const rows = lines.slice(1).filter(Boolean).map(splitRow);
    return { headers, rows };
  }

  async function renderVizPane(c) {
    const pane = $('#vizPane');
    const arts = c.artifacts || [];
    const tab = state.activeVizTab;

    if (tab === 'shap') {
      const img =
        findArtifact(arts, (p) => p === 'radiomics_shap.png') ||
        findArtifact(arts, (p) => p === 'radiomics_shap.svg');
      const csv = findArtifact(arts, (p) => p === 'radiomics_shap.csv');
      pane.innerHTML = `
        ${img ? `<img class="viz-figure" src="${artifactUrl(c.id, img.path)}" alt="Radiomics SHAP" />` : '<p class="muted">未找到 SHAP 可视化图像（可能运行参数启用了 --no-shap）。</p>'}
        <div id="shapTableWrap"></div>
      `;
      if (csv) {
        const text = await (await fetch(artifactUrl(c.id, csv.path))).text();
        const { headers, rows } = parseSimpleCsv(text);
        const top = rows.slice(0, 12);
        const tableWrap = pane.querySelector('#shapTableWrap');
        if (!tableWrap || state.activeCaseId !== c.id || state.activeVizTab !== 'shap') return;
        tableWrap.innerHTML = `
          <h3 style="margin:14px 0 8px;font-size:14.5px;">Top 12 影像组学 SHAP 特征贡献</h3>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr>${headers.map((h) => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
              <tbody>${top.map((r) => `<tr>${r.map((cell) => `<td>${escapeHtml(cell)}</td>`).join('')}</tr>`).join('')}</tbody>
            </table>
          </div>`;
      }
      return;
    }

    if (tab === 'gradcam' || tab === 'ig') {
      const dirToken = tab === 'gradcam' ? '/gradcam/' : '/ig/';
      const triImg =
        findArtifact(arts, (p) => p.includes(dirToken) && p.includes('triplanar') && p.endsWith('.png')) ||
        findArtifact(arts, (p) => p.includes(dirToken) && p.includes('triplanar') && p.endsWith('.svg'));
      const volImg =
        findArtifact(arts, (p) => p.includes(dirToken) && p.includes('volume') && p.endsWith('.png'));
      const html3d =
        findArtifact(arts, (p) => p.includes(dirToken) && p.endsWith('.html'));

      pane.innerHTML = `
        ${triImg ? `<h3 style="margin:0 0 10px;font-size:14.5px;">双侧肾上腺三平面签名 ${tab === 'gradcam' ? 'Grad-CAM' : 'Integrated Gradients'} 归因图</h3><img class="viz-figure" src="${artifactUrl(c.id, triImg.path)}" alt="${tab} triplanar" />` : '<p class="muted">未找到三平面归因图（请确认推理时未设置 --dl-visuals none）。</p>'}
        ${volImg ? `<h3 style="margin:20px 0 10px;font-size:14.5px;">静态 3D 体渲染归因图</h3><img class="viz-figure" src="${artifactUrl(c.id, volImg.path)}" alt="${tab} volume" />` : ''}
        ${html3d ? `<div style="margin:20px 0 10px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;"><h3 style="margin:0;font-size:14.5px;">交互式 3D 双侧肾上腺归因视图（支持鼠标拖拽旋转与缩放）</h3><a class="btn btn-outline btn-sm" href="${artifactUrl(c.id, html3d.path)}" target="_blank" rel="noopener">新标签全屏打开 3D 视图</a></div><iframe sandbox="allow-scripts" title="3D attribution" class="viz-iframe" src="${artifactUrl(c.id, html3d.path)}"></iframe>` : ''}
      `;
      return;
    }

    if (tab === 'features') {
      const featCsv = findArtifact(arts, (p) => p === 'radiomics_38_features.csv');
      if (!featCsv) {
        pane.innerHTML = '<p class="muted">未找到 38 项特征表 radiomics_38_features.csv。</p>';
        return;
      }
      const text = await (await fetch(artifactUrl(c.id, featCsv.path))).text();
      if (!pane.isConnected || state.activeCaseId !== c.id || state.activeVizTab !== 'features') return;
      const { headers, rows } = parseSimpleCsv(text);
      pane.innerHTML = `
        <div style="margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;">
          <input id="featSearch" class="search-input" style="max-width:340px;" placeholder="按特征名称搜索（如 h3 / glcm / wavelet）..." />
          <a class="btn btn-outline btn-sm" href="${artifactUrl(c.id, featCsv.path, true)}">下载 CSV 特征表</a>
        </div>
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr>${headers.map((h) => `<th>${escapeHtml(h)}</th>`).join('')}</tr></thead>
            <tbody id="featTbody"></tbody>
          </table>
        </div>
      `;
      const renderRows = (q) => {
        const kw = q.trim().toLowerCase();
        const filtered = kw ? rows.filter((r) => r.join(' ').toLowerCase().includes(kw)) : rows;
        $('#featTbody').innerHTML = filtered
          .map((r) => `<tr>${r.map((cell, i) => `<td>${i === 0 ? `<code>${escapeHtml(cell)}</code>` : escapeHtml(cell)}</td>`).join('')}</tr>`)
          .join('');
      };
      renderRows('');
      $('#featSearch').addEventListener('input', (e) => renderRows(e.target.value));
      return;
    }

    if (tab === 'files') {
      if (arts.length === 0) {
        pane.innerHTML = '<p class="muted">暂无可下载的结果文件。</p>';
        return;
      }
      pane.innerHTML = `
        <div class="file-download-list">
          ${arts
            .map(
              (a) => `
              <div class="file-row">
                <div>
                  <div style="font-weight:600;word-break:break-all;">${escapeHtml(a.path)}</div>
                  <div class="muted">${formatBytes(a.size)}</div>
                </div>
                <a class="btn btn-outline btn-sm" href="${artifactUrl(c.id, a.path, true)}">下载</a>
              </div>`
            )
            .join('')}
        </div>`;
    }
  }

  function startPolling() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      await refreshStatusAndWorkers();
      if (state.currentView === 'history') {
        await refreshHistory();
      } else if (state.currentView === 'detail' && state.activeCaseDetail) {
        if (['queued', 'running'].includes(state.activeCaseDetail.status)) {
          await loadCaseDetail();
        }
      }
    }, 2000);
  }

  function initEvents() {
    $('#brandHome').addEventListener('click', () => switchView('predict'));
    $$('.nav-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchView(btn.dataset.view));
    });
    $('#btnGoPredict').addEventListener('click', () => switchView('predict'));
    $('#btnBackHistory').addEventListener('click', () => switchView('history'));
    $('#btnResetForm').addEventListener('click', resetForm);
    $('#predictForm').addEventListener('submit', handlePredictSubmit);

    $$('#clinicalModeSwitch .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.clinicalMode = btn.dataset.mode;
        $$('#clinicalModeSwitch .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
        $('#clinicalCsvPane').classList.toggle('hidden', state.clinicalMode !== 'csv');
        $('#clinicalFormPane').classList.toggle('hidden', state.clinicalMode !== 'form');
      });
    });

    $('#btnRerunCase').addEventListener('click', async () => {
      if (!state.activeCaseId) return;
      try {
        await apiJson(`/api/cases/${state.activeCaseId}/predict`, { method: 'POST' });
        showToast('已重新提交预测队列');
        await loadCaseDetail();
      } catch (err) {
        showToast(err.message);
      }
    });

    $('#btnDeleteCase').addEventListener('click', async () => {
      if (!state.activeCaseId) return;
      if (!window.confirm('确定删除该病例及其所有上传文件与结果吗？')) return;
      try {
        await apiJson(`/api/cases/${state.activeCaseId}`, { method: 'DELETE' });
        showToast('病例已删除');
        state.activeCaseId = null;
        state.activeCaseDetail = null;
        switchView('history');
      } catch (err) {
        showToast(err.message);
      }
    });
  }

  // 初始化
  $('#caseCodeInput').value = defaultCaseCode();
  initDropzones();
  initEvents();
  refreshStatusAndWorkers();
  refreshHistory();
  startPolling();
})();
