/**
 * MoodTunes — Frontend Application
 * Flow: Welcome → Q&A (rich multi-type) → Webcam (optional) → Loading → Results
 */

const App = (() => {

  // ─── State ────────────────────────────────────────────────────────────────
  const state = {
    questions:     [],
    answers:       [],   // [{ type, value, weights }]
    currentQ:      0,
    textScores:    null,
    facialResult:  null,
    songs:         [],
    cameraStream:  null,
    capturedFrame: null,
    fusionResult:  null,
  };

  const EMOTIONS = ['happy','sad','angry','neutral','surprise','fear','disgust'];

  const EMOTION_EMOJIS = {
    happy:'😊', sad:'😢', angry:'😠',
    neutral:'😐', surprise:'😲', fear:'😨', disgust:'🤢',
  };
  const EMOTION_COLORS = {
    happy:'#F7B731', sad:'#60A5FA', angry:'#EF4444',
    neutral:'#94A3B8', surprise:'#A78BFA', fear:'#F472B6', disgust:'#6EE7B7',
  };

  // ─── Screen navigation ────────────────────────────────────────────────────
  function show(screenId) {
    document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
    const el = document.getElementById(screenId);
    if (el) { el.classList.add('active'); window.scrollTo({ top: 0, behavior: 'smooth' }); }
  }

  // ─── Toast ────────────────────────────────────────────────────────────────
  function toast(msg, type = '') {
    const el = document.getElementById('toast');
    el.textContent = msg;
    el.className = 'toast show ' + type;
    setTimeout(() => el.classList.remove('show'), 3200);
  }

  // ─── HTTP helpers ──────────────────────────────────────────────────────────
  async function post(url, body) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${res.status}`);
    }
    return res.json();
  }

  // ─── Load questions ────────────────────────────────────────────────────────
  async function loadQuestions() {
    try {
      const data = await fetch('/questions').then(r => r.json());
      state.questions = data.questions;
    } catch {
      state.questions = [
        { id:'q1', type:'text', text:'How would you describe your mood right now?', icon:'💬', optional:false },
        { id:'q2', type:'text', text:'What have you been doing today?',              icon:'🌤️', optional:false },
        { id:'q3', type:'text', text:'Is there anything weighing on your mind?',     icon:'🤔', optional:false },
        { id:'q4', type:'text', text:'What energy level are you feeling right now?', icon:'⚡', optional:false },
        { id:'q5', type:'text', text:'What kind of music feels right for this moment?', icon:'🎵', optional:true },
      ];
    }
    state.answers = state.questions.map(() => ({ type: null, value: null, weights: null }));
  }

  // ─── Q&A Entry ────────────────────────────────────────────────────────────
  function startQA() {
    loadQuestions().then(() => {
      state.currentQ = 0;
      show('screen-qa');
      renderQuestion(0);
    });
  }

  // ─── Render question ───────────────────────────────────────────────────────
  function renderQuestion(idx) {
    const q = state.questions[idx];
    if (!q) return;

    document.getElementById('qa-icon').textContent = q.icon || '💬';
    document.getElementById('qa-question').textContent = q.text;
    document.getElementById('qa-step-label').textContent = `${idx + 1} of ${state.questions.length}`;
    document.getElementById('qa-progress-fill').style.width = ((idx / state.questions.length) * 100) + '%';
    document.getElementById('qa-back-btn').disabled = idx === 0;

    const isLast = idx === state.questions.length - 1;
    document.getElementById('qa-next-btn').innerHTML = isLast
      ? 'Analyse My Mood <svg class="btn-arrow" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"/></svg>'
      : 'Next <svg class="btn-arrow" viewBox="0 0 24 24"><path d="M5 12h14M12 5l7 7-7 7"/></svg>';

    const inputArea = document.getElementById('qa-input-area');
    inputArea.innerHTML = _renderInputFor(q, state.answers[idx]);

    // Init slider
    const slider = inputArea.querySelector('.qa-slider');
    if (slider) {
      _updateSliderBg(slider, parseInt(slider.value));
      slider.addEventListener('input', (e) => {
        const val = parseInt(e.target.value);
        const disp = inputArea.querySelector('.slider-val');
        if (disp) disp.textContent = val;
        _updateSliderBg(slider, val);
      });
    }

    // Focus text area
    const ta = inputArea.querySelector('.qa-textarea');
    if (ta) setTimeout(() => ta.focus(), 50);
  }

  // ─── Build input HTML per question type ───────────────────────────────────
  function _renderInputFor(q, savedAnswer) {
    const saved = savedAnswer && savedAnswer.value;

    switch (q.type) {

      case 'emoji_scale':
        return `<div class="emoji-options">
          ${(q.options || []).map((opt, i) => `
            <button class="emoji-option${saved === i ? ' selected' : ''}"
              data-idx="${i}" onclick="App._selectOption(this,'emoji-options')">
              <span class="eo-emoji">${opt.emoji}</span>
              <span class="eo-label">${escHtml(opt.label)}</span>
            </button>`).join('')}
        </div>`;

      case 'slider': {
        const def = (saved !== null && saved !== undefined) ? saved : (q.default || 50);
        return `<div class="slider-wrap">
          <div class="slider-emojis">
            <span>${q.min_emoji || '〰️'}</span>
            <span>${q.max_emoji || '⚡'}</span>
          </div>
          <input type="range" class="qa-slider" min="0" max="100" value="${def}">
          <div class="slider-labels">
            <span>${escHtml(q.min_label || 'Low')}</span>
            <span>${escHtml(q.max_label || 'High')}</span>
          </div>
          <div class="slider-val">${def}</div>
        </div>`;
      }

      case 'visual_cards': {
        const many     = (q.options || []).length > 4 ? ' cards-many' : '';
        const isMulti  = q.multi_select ? ' multi-select' : '';
        const savedArr = Array.isArray(saved) ? saved : (saved !== null && saved !== undefined ? [saved] : []);
        const handler  = q.multi_select ? 'App._toggleChip(this)' : "App._selectOption(this,'visual-cards')";
        return `<div class="visual-cards${many}${isMulti}">
          ${(q.options || []).map((opt, i) => `
            <button class="visual-card${savedArr.includes(i) ? ' selected' : ''}"
              data-idx="${i}" onclick="${handler}">
              <span class="vc-icon">${opt.icon || ''}</span>
              <span class="vc-label">${escHtml(opt.label)}</span>
              <span class="vc-sub">${escHtml(opt.sub || '')}</span>
            </button>`).join('')}
        </div>`;
      }

      case 'word_chips': {
        const savedArr = Array.isArray(saved) ? saved : [];
        return `<div class="word-chips">
          ${(q.words || []).map((w, i) => `
            <button class="word-chip${savedArr.includes(i) ? ' selected' : ''}"
              data-idx="${i}" onclick="App._toggleChip(this)">
              ${escHtml(w.word)}
            </button>`).join('')}
        </div>`;
      }

      case 'color_mood':
        return `<div class="color-swatches">
          ${(q.colors || []).map((c, i) => `
            <button class="color-swatch${saved === i ? ' selected' : ''}"
              data-idx="${i}" onclick="App._selectOption(this,'color-swatches')">
              <div class="swatch-circle" style="background:${c.color}"></div>
              <span class="swatch-label">${escHtml(c.label)}</span>
            </button>`).join('')}
        </div>`;

      case 'text':
      default: {
        const textVal = typeof saved === 'string' ? saved : '';
        return `<textarea id="qa-answer" class="qa-textarea" rows="4"
            placeholder="${escHtml(q.placeholder || 'Type your answer here…')}"
            maxlength="500">${escHtml(textVal)}</textarea>
          <div class="qa-char-count"><span id="qa-char-count">${textVal.length}</span>/500</div>`;
      }
    }
  }

  // ─── Interactive input handlers (called from inline onclick) ─────────────
  function _selectOption(btn, groupClass) {
    const container = btn.closest('.' + groupClass);
    if (container) container.querySelectorAll('[data-idx]').forEach(el => el.classList.remove('selected'));
    btn.classList.add('selected');
  }

  function _toggleChip(chip) {
    chip.classList.toggle('selected');
  }

  function _updateSliderBg(slider, val) {
    slider.style.background =
      `linear-gradient(to right, var(--gold) 0%, var(--gold) ${val}%, var(--bg-card-2) ${val}%)`;
  }

  // ─── Live char count ───────────────────────────────────────────────────────
  document.addEventListener('input', e => {
    if (e.target.id === 'qa-answer') {
      const counter = document.getElementById('qa-char-count');
      if (counter) counter.textContent = e.target.value.length;
    }
  });

  // ─── Collect current answer ────────────────────────────────────────────────
  function _collectAnswer(idx) {
    const q = state.questions[idx];
    if (!q) return;

    const inputArea = document.getElementById('qa-input-area');
    let value = null, weights = null;

    switch (q.type) {
      case 'emoji_scale': {
        const sel = inputArea.querySelector('[data-idx].selected');
        if (sel) {
          const i = parseInt(sel.dataset.idx);
          value   = i;
          weights = ((q.options || [])[i] || {}).weights || null;
        }
        break;
      }
      case 'visual_cards': {
        if (q.multi_select) {
          // Collect all selected indices
          const selected = [...inputArea.querySelectorAll('.visual-card.selected')]
            .map(el => parseInt(el.dataset.idx));
          value = selected;
          // Gather all origin values; collect weights too if any have them
          const origins = selected
            .map(i => (q.options || [])[i] || {})
            .filter(o => o.origin)
            .map(o => o.origin);
          if (origins.length) {
            state.answers[idx] = { type: q.type, value, weights: null, origins };
            return;
          }
          // Fall through to set weights if options had weights instead
          const raw = {};
          selected.forEach(i => {
            const w = ((q.options || [])[i] || {}).weights || {};
            Object.entries(w).forEach(([e, v]) => { raw[e] = (raw[e] || 0) + v; });
          });
          const tot = Object.values(raw).reduce((a, b) => a + b, 0);
          weights = tot > 0 ? Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, v / tot])) : null;
        } else {
          const sel = inputArea.querySelector('[data-idx].selected');
          if (sel) {
            const i   = parseInt(sel.dataset.idx);
            value     = i;
            const opt = (q.options || [])[i] || {};
            weights   = opt.weights || null;
            if (opt.origin) {
              state.answers[idx] = { type: q.type, value, weights: null, origins: [opt.origin] };
              return;
            }
          }
        }
        break;
      }
      case 'color_mood': {
        const sel = inputArea.querySelector('[data-idx].selected');
        if (sel) {
          const i = parseInt(sel.dataset.idx);
          value = i;
          const c = (q.colors || [])[i];
          if (c && c.emotion) weights = { [c.emotion]: 1.0 };
        }
        break;
      }
      case 'slider': {
        const slider = inputArea.querySelector('.qa-slider');
        value = slider ? parseInt(slider.value) : 50;
        weights = _sliderWeights(q, value);
        break;
      }
      case 'word_chips': {
        const selected = [...inputArea.querySelectorAll('.word-chip.selected')]
          .map(el => parseInt(el.dataset.idx));
        value = selected;
        if (selected.length > 0) {
          const raw = {};
          selected.forEach(i => {
            const w = ((q.words || [])[i] || {}).weights || {};
            Object.entries(w).forEach(([e, v]) => { raw[e] = (raw[e] || 0) + v; });
          });
          const total = Object.values(raw).reduce((a, b) => a + b, 0);
          weights = {};
          Object.keys(raw).forEach(k => { weights[k] = total > 0 ? raw[k] / total : 0; });
        }
        break;
      }
      case 'text':
      default: {
        const ta = inputArea.querySelector('.qa-textarea') || document.getElementById('qa-answer');
        value = ta ? ta.value.trim() : '';
        break;
      }
    }

    state.answers[idx] = { type: q.type, value, weights };
  }

  function _sliderWeights(q, val) {
    const t = val / 100;
    if (q.weight_type === 'energy') {
      if (t < 0.25) return { sad: 0.50, neutral: 0.30, disgust: 0.20 };
      if (t < 0.50) return { neutral: 0.60, sad: 0.20, happy: 0.20 };
      if (t < 0.75) return { neutral: 0.45, happy: 0.35, surprise: 0.20 };
      return { happy: 0.50, surprise: 0.30, angry: 0.20 };
    }
    if (q.weight_type === 'intensity') {
      if (t < 0.35) return { neutral: 0.70, happy: 0.20, sad: 0.10 };
      if (t < 0.65) return { happy: 0.35, sad: 0.25, neutral: 0.25, surprise: 0.15 };
      return { angry: 0.30, fear: 0.30, sad: 0.25, surprise: 0.15 };
    }
    return { neutral: 1.0 };
  }

  // ─── Answer validation ─────────────────────────────────────────────────────
  function _isAnswerEmpty(answer, q) {
    if (q && q.optional) return false;
    if (!answer || answer.value === null || answer.value === undefined) return true;
    if (answer.type === 'text') return !String(answer.value || '').trim();
    if (answer.type === 'word_chips') return !Array.isArray(answer.value) || answer.value.length === 0;
    if (typeof answer.value === 'number') return false;
    return answer.value === null;
  }

  // ─── Navigation ───────────────────────────────────────────────────────────
  function nextQuestion() {
    _collectAnswer(state.currentQ);
    const q = state.questions[state.currentQ];
    const answer = state.answers[state.currentQ];

    if (_isAnswerEmpty(answer, q)) {
      toast('Please make a selection to continue.', 'error');
      return;
    }

    if (state.currentQ < state.questions.length - 1) {
      state.currentQ++;
      renderQuestion(state.currentQ);
    } else {
      show('screen-webcam');
    }
  }

  function prevQuestion() {
    _collectAnswer(state.currentQ);
    if (state.currentQ > 0) {
      state.currentQ--;
      renderQuestion(state.currentQ);
    }
  }

  // ─── Compute blended emotion scores from structured answers ───────────────
  function _computeQAScores() {
    const combined = Object.fromEntries(EMOTIONS.map(e => [e, 0]));
    let totalWeight = 0;
    state.answers.forEach(a => {
      if (a && a.weights && typeof a.weights === 'object') {
        Object.entries(a.weights).forEach(([emotion, w]) => {
          if (emotion in combined) { combined[emotion] += w; totalWeight += w; }
        });
      }
    });
    if (totalWeight === 0) return null;
    const norm = {};
    EMOTIONS.forEach(k => { norm[k] = combined[k] / totalWeight; });
    return norm;
  }

  function _blendScores(qaScores, textScores) {
    if (!qaScores && !textScores) {
      return Object.fromEntries(EMOTIONS.map(e => [e, 1 / EMOTIONS.length]));
    }
    if (!qaScores) return textScores;
    if (!textScores) return qaScores;
    // 60% structured QA + 40% NLP text
    const blended = {};
    EMOTIONS.forEach(e => { blended[e] = 0.6 * (qaScores[e] || 0) + 0.4 * (textScores[e] || 0); });
    const total = Object.values(blended).reduce((a, b) => a + b, 0);
    if (total > 0) EMOTIONS.forEach(e => { blended[e] /= total; });
    return blended;
  }

  // ─── Webcam ────────────────────────────────────────────────────────────────
  async function startCamera() {
    const statusEl = document.getElementById('webcam-status');

    // Browsers block getUserMedia on non-secure origins (anything other than localhost / 127.0.0.1).
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const isNonLocalHttp = location.protocol === 'http:' && !['localhost','127.0.0.1'].includes(location.hostname);
      const hint = isNonLocalHttp
        ? `Open the app via http://localhost:${location.port || 5000} instead of the network IP.`
        : 'Your browser does not support camera access on this page.';
      statusEl.textContent = `⚠️ Camera unavailable — ${hint}`;
      toast('Camera blocked — see hint below.', 'error');
      return;
    }

    const guideEl = document.getElementById('webcam-permission-guide');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
      state.cameraStream = stream;
      document.getElementById('webcam-video').srcObject = stream;
      document.getElementById('video-overlay').classList.add('hidden');
      document.getElementById('capture-btn').disabled = false;
      if (guideEl) guideEl.style.display = 'none';
      statusEl.textContent = '✅ Camera active — position your face in the frame.';
    } catch (err) {
      if (err.name === 'NotAllowedError') {
        statusEl.textContent = '';
        if (guideEl) guideEl.style.display = 'block';
        toast('Camera blocked — see instructions below.', 'error');
      } else if (err.name === 'NotFoundError') {
        statusEl.textContent = '⚠️ No camera found on this device.';
        toast('No camera found.', 'error');
      } else if (err.name === 'NotReadableError') {
        statusEl.textContent = '⚠️ Camera is already in use by another application. Close it and try again.';
        toast('Camera in use elsewhere.', 'error');
      } else {
        statusEl.textContent = '⚠️ Camera error: ' + err.message;
        toast('Camera error.', 'error');
      }
    }
  }

  function captureFrame() {
    const video  = document.getElementById('webcam-video');
    const canvas = document.getElementById('webcam-canvas');
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    state.capturedFrame = canvas.toDataURL('image/jpeg', 0.85);
    document.getElementById('webcam-status').textContent = '📸 Frame captured! Proceeding to analysis…';
    stopCamera();
    setTimeout(() => runAnalysis(), 600);
  }

  function stopCamera() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach(t => t.stop());
      state.cameraStream = null;
    }
  }

  function skipWebcam()  { stopCamera(); state.capturedFrame = null; runAnalysis(); }

  function goToWebcam() {
    show('screen-webcam');
    // Show warning banner if camera will be blocked (non-secure context)
    const isBlocked = !window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia;
    const warning   = document.getElementById('webcam-secure-warning');
    const urlEl     = document.getElementById('webcam-localhost-url');
    if (warning) {
      const show = isBlocked && location.protocol === 'http:' && !['localhost','127.0.0.1'].includes(location.hostname);
      warning.style.display = show ? 'block' : 'none';
      if (urlEl) urlEl.textContent = `http://localhost:${location.port || 5000}`;
    }
  }

  // ─── Loading step helpers ──────────────────────────────────────────────────
  function setStep(id, status) {
    const el = document.getElementById(id);
    if (el) el.className = 'step ' + status;
  }
  function setLoadingMsg(main, sub) {
    const m = document.getElementById('loading-msg');
    const s = document.getElementById('loading-sub');
    if (m) m.textContent = main;
    if (s) s.textContent = sub;
  }

  // ─── Main analysis pipeline ────────────────────────────────────────────────
  async function runAnalysis() {
    show('screen-loading');
    ['step-text','step-face','step-fusion','step-recommend'].forEach(id => setStep(id, ''));
    _hideRetryBtn();

    let stage = 'init';
    try {
      // 1. Emotion scores
      stage = 'text-analysis';
      setStep('step-text', 'active');
      setLoadingMsg('Analysing your responses…', 'Computing emotion scores…');

      const qaScores = _computeQAScores();

      const textContent = state.answers
        .filter(a => a && a.type === 'text' && typeof a.value === 'string' && a.value.trim())
        .map(a => a.value.trim())
        .join(' ');

      let textAPIScores = null;
      if (textContent) {
        try {
          const textData = await post('/analyze/text', { text: textContent });
          textAPIScores = textData.scores;
        } catch (e) {
          console.warn('Text API failed, using QA scores only:', e.message);
        }
      }

      state.textScores = _blendScores(qaScores, textAPIScores);
      setStep('step-text', 'done');

      // 2. Facial
      stage = 'facial-analysis';
      setStep('step-face', 'active');
      let facialScores = {}, facialConfidence = 0, useFacial = false;
      if (state.capturedFrame) {
        setLoadingMsg('Analysing facial expression…', 'Running CNN emotion detector…');
        try {
          const facialData = await post('/analyze/facial', { image: state.capturedFrame });
          state.facialResult = facialData;
          if (facialData.face_detected) {
            facialScores     = facialData.scores;
            facialConfidence = facialData.confidence;
            useFacial        = true;
          }
        } catch (fErr) { console.warn('Facial analysis failed:', fErr.message); }
      }
      setStep('step-face', 'done');

      // 3 & 4. Fusion + Recommendations
      stage = 'recommendation';
      setStep('step-fusion',    'active');
      setStep('step-recommend', 'active');
      setLoadingMsg('Curating your playlist…', 'Finding tracks matched to your emotion…');

      const originAnswer = state.answers.find(a => a && a.origins);
      const originFilter = originAnswer ? originAnswer.origins : [];

      const recData = await post('/recommend', {
        text_scores:       state.textScores,
        facial_scores:     facialScores,
        facial_confidence: facialConfidence,
        use_facial:        useFacial,
        k: 10,
        origin_filter:     originFilter,
      });

      state.songs        = recData.songs;
      state.fusionResult = recData.fusion_result;
      setStep('step-fusion',    'done');
      setStep('step-recommend', 'done');

      await delay(400);

      // Render results before switching screen
      stage = 'render';
      renderResults(recData);
      show('screen-results');

    } catch (err) {
      const msg = (err && err.message) ? err.message : String(err);
      console.error('[MoodTunes] Analysis failed at stage:', stage, err);
      setLoadingMsg('Analysis failed', `Error in ${stage}: ${msg}`);
      _showRetryBtn();
      toast('Analysis failed — see details on screen.', 'error');
    }
  }

  function _showRetryBtn() {
    let btn = document.getElementById('retry-btn');
    if (!btn) {
      btn = document.createElement('button');
      btn.id = 'retry-btn';
      btn.className = 'btn btn-primary';
      btn.textContent = '↩ Try Again';
      btn.onclick = () => { _hideRetryBtn(); runAnalysis(); };
      const wrap = document.querySelector('.loading-wrap');
      if (wrap) wrap.appendChild(btn);
    }
    btn.style.display = 'inline-flex';

    let restartBtn = document.getElementById('loading-restart-btn');
    if (!restartBtn) {
      restartBtn = document.createElement('button');
      restartBtn.id = 'loading-restart-btn';
      restartBtn.className = 'btn btn-ghost';
      restartBtn.textContent = '← Start Over';
      restartBtn.onclick = App.restart;
      const wrap = document.querySelector('.loading-wrap');
      if (wrap) wrap.appendChild(restartBtn);
    }
    restartBtn.style.display = 'inline-flex';
  }

  function _hideRetryBtn() {
    const btn = document.getElementById('retry-btn');
    const rb  = document.getElementById('loading-restart-btn');
    if (btn) btn.style.display = 'none';
    if (rb)  rb.style.display  = 'none';
  }

  // ─── Render results ────────────────────────────────────────────────────────
  function renderResults(data) {
    const { songs, primary_emotion, fusion_result } = data;

    document.getElementById('result-emoji').textContent = EMOTION_EMOJIS[primary_emotion] || '🎵';
    document.getElementById('result-label').textContent = capitalize(primary_emotion);

    // Emotion bars
    const barsEl = document.getElementById('emotion-bars');
    barsEl.innerHTML = '';
    Object.entries(fusion_result.scores)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .forEach(([emotion, score]) => {
        const pct = Math.round(score * 100);
        barsEl.innerHTML += `
          <div class="ebar-row">
            <span class="ebar-label">${capitalize(emotion)}</span>
            <div class="ebar-track">
              <div class="ebar-fill" style="width:${pct}%;background:${EMOTION_COLORS[emotion] || 'var(--gold)'}"></div>
            </div>
            <span style="font-size:0.72rem;color:var(--text-3);min-width:30px;text-align:right">${pct}%</span>
          </div>`;
      });

    // Fusion info
    const w = fusion_result.weights;
    const isFusion   = fusion_result.method === 'fusion';
    const faceUsed   = state.facialResult && state.facialResult.face_detected;
    const noCamera   = !state.capturedFrame;
    const faceStatus = noCamera
      ? 'Camera skipped'
      : faceUsed ? 'Detected ✓' : 'No face found';

    document.getElementById('fusion-info').innerHTML = `
      <div style="font-family:'Syne',sans-serif;font-weight:700;font-size:0.92rem;color:var(--text);margin-bottom:4px">Signal Analysis</div>
      <div>Mode: <strong>${isFusion ? 'Multi-modal' : 'Text only'}</strong></div>
      <div>Text: <strong>${Math.round(w.w1 * 100)}%</strong></div>
      <div>Facial: <strong>${isFusion ? Math.round(w.w2 * 100) + '%' : faceStatus}</strong></div>
    `;

    const originAnswer  = state.answers.find(a => a && a.origins);
    const activeOrigins = originAnswer
      ? originAnswer.origins.filter(o => o !== 'all')
      : [];
    const originLabel   = activeOrigins.length ? ` · ${activeOrigins.join(' + ')}` : '';
    document.getElementById('results-subtitle').textContent =
      `${songs.length} tracks matched to your ${capitalize(primary_emotion)} mood${originLabel}`;

    renderSongGrid(songs);
  }

  const ORIGIN_ICONS = {
    Hollywood:'🌍', Bollywood:'🎬', Kollywood:'🌟', Tollywood:'🦚',
    Mollywood:'🌴', Punjabi:'🌾', 'K-Pop':'🌸', Latin:'💃',
  };

  function renderSongGrid(songs) {
    const grid = document.getElementById('song-grid');
    grid.innerHTML = '';
    songs.forEach((song, i) => {
      const isHigh       = song.match_pct >= 80;
      const emotionColor = EMOTION_COLORS[song.emotion_label] || 'var(--gold)';
      const card         = document.createElement('div');
      card.className     = 'song-card';
      card.style.setProperty('--card-accent', emotionColor);

      const originIcon = ORIGIN_ICONS[song.origin] || '';
      // Use direct URL if available, otherwise fall back to Spotify search
      const spotifyHref = song.spotify_url ||
        `https://open.spotify.com/search/${encodeURIComponent((song.title || '') + ' ' + (song.artist || ''))}`;

      card.innerHTML = `
        <div class="song-rank">${i + 1}</div>
        <div class="song-meta">
          <div class="song-title">${escHtml(song.title)}</div>
          <div class="song-artist">${escHtml(song.artist)}</div>
          <div class="song-genre">${originIcon ? `<span class="origin-badge">${originIcon} ${escHtml(song.origin)}</span> · ` : ''}${escHtml(song.genre || '')}</div>
        </div>
        <div class="song-emotion-tag"
          style="border-color:${emotionColor}33;color:${emotionColor};background:${emotionColor}11">
          ${EMOTION_EMOJIS[song.emotion_label] || ''} ${capitalize(song.emotion_label || '')}
        </div>
        <div class="song-footer">
          <div class="song-stats">
            <span class="stat-item" title="Valence">☀️ ${Math.round(song.valence * 100)}%</span>
            <span class="stat-item" title="Energy">⚡ ${Math.round(song.energy * 100)}%</span>
          </div>
          <span class="match-badge ${isHigh ? 'high' : ''}">${song.match_pct}% match</span>
        </div>
        <a class="spotify-link" href="${spotifyHref}" target="_blank" rel="noopener noreferrer">
          ▶ Open in Spotify
        </a>`;

      // Whole card click also opens Spotify (unless clicking the link itself)
      card.style.cursor = 'pointer';
      card.addEventListener('click', e => {
        if (!e.target.closest('a')) window.open(spotifyHref, '_blank', 'noopener,noreferrer');
      });

      grid.appendChild(card);
    });
  }

  // ─── Shuffle & Restart ─────────────────────────────────────────────────────
  function shuffle() {
    const shuffled = [...state.songs].sort(() => Math.random() - 0.5);
    renderSongGrid(shuffled);
    toast('Playlist shuffled! 🔀');
  }

  function restart() {
    stopCamera();
    Object.assign(state, {
      questions:[], answers:[], currentQ:0,
      textScores:null, facialResult:null,
      songs:[], cameraStream:null, capturedFrame:null, fusionResult:null,
    });
    show('screen-welcome');
  }

  // ─── Utils ─────────────────────────────────────────────────────────────────
  function capitalize(s) { return s ? s.charAt(0).toUpperCase() + s.slice(1) : ''; }
  function escHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function delay(ms) { return new Promise(r => setTimeout(r, ms)); }

  // ─── Public API ─────────────────────────────────────────────────────────────
  return {
    startQA, nextQuestion, prevQuestion,
    startCamera, captureFrame, skipWebcam, goToWebcam,
    shuffle, restart, runAnalysis,
    _selectOption, _toggleChip,
  };
})();
