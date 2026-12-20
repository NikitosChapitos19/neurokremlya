const chat = document.getElementById('chat');
const input = document.getElementById('input');
const sendBtn = document.getElementById('send');
const deepCb = document.getElementById('deep');

input.addEventListener('keypress', e => {
  if (e.key === 'Enter') send();
});
sendBtn.addEventListener('click', send);

async function send() {
  const q = input.value.trim();
  if (!q) return;

  input.value = '';
  addMsg('user', q);

  sendBtn.disabled = true;
  const loadingId = addMsg('bot', '<span class="spinner"></span> Думаю...');

  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q, deep: deepCb.checked })
    });
    const data = await res.json();
    document.getElementById(loadingId).remove();
    renderAnswer(q, data);
  } catch (e) {
    document.getElementById(loadingId).remove();
    addMsg('bot unknown', '❌ Ошибка: ' + e.message);
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}

function addMsg(cls, html) {
  const id = 'm' + Date.now() + Math.random();
  const div = document.createElement('div');
  div.className = 'msg ' + cls;
  div.id = id;
  div.innerHTML = html;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return id;
}

function renderAnswer(query, data) {
  const div = document.createElement('div');
  const cls = data.decision === 'confident' ? 'bot'
            : data.decision === 'uncertain' ? 'bot uncertain'
            : 'bot unknown';
  div.className = 'msg ' + cls;

  let html = '';
  if (data.decision === 'confident') {
    html += '🤖 ' + escapeHtml(data.answer);
    html += `<div class="meta">Уверенность: ${(data.score * 100).toFixed(0)}%</div>`;
  } else if (data.decision === 'uncertain') {
    html += '🤔 Я не уверена. Возможно, ты имел в виду:<div class="candidates">';
    data.candidates.forEach((c) => {
      const sc = c.score !== undefined ? c.score : 0;
      html += `<div class="cand" onclick="pickCandidate('${escAttr(query)}', ${c.index})">
        «${escapeHtml(c.entry.raw_question)}»
        <span class="score">${(sc * 100).toFixed(0)}%</span>
      </div>`;
    });
    html += '</div>';
  } else {
    html += `🤔 Не знаю ответа (уверенность ${((data.score || 0) * 100).toFixed(0)}%).<br>
      <button class="secondary" style="margin-top:8px;padding:6px 12px;font-size:0.85rem"
        onclick="openTeach('${escAttr(query)}')">📝 Научить меня</button>`;
  }

  if (data.trace && data.trace.length) {
    const tid = 'tr' + Date.now();
    html += `<div class="trace-toggle"
      onclick="document.getElementById('${tid}').classList.toggle('open')">
      ▸ Показать мыслительный процесс (${data.trace.length} шагов)
    </div>`;
    html += `<div class="trace" id="${tid}">`;
    data.trace.forEach(t => {
      html += `<div class="trace-step"><b>${escapeHtml(t.step)}:</b> ${escapeHtml(t.details)}</div>`;
    });
    html += '</div>';
  }

  div.innerHTML = html;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

async function pickCandidate(query, index) {
  const res = await fetch('/api/confirm', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, chosen_index: index })
  });
  const data = await res.json();
  if (data.ok) {
    addMsg('bot', '🤖 ' + escapeHtml(data.answer) +
      '<div class="meta">Выбрано вручную</div>');
  }
}

function openTeach(query) {
  document.getElementById('newQ').value = query;
  openModal('kbModal');
  setTimeout(() => document.getElementById('newA').focus(), 100);
}

async function addEntry() {
  const q = document.getElementById('newQ').value.trim();
  const a = document.getElementById('newA').value.trim();
  if (!q || !a) {
    alert('Заполни оба поля');
    return;
  }
  await fetch('/api/teach', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: q, answer: a })
  });
  document.getElementById('newQ').value = '';
  document.getElementById('newA').value = '';
  refreshKB();
  refreshStats();
  addMsg('bot', `✅ Запомнила: «${escapeHtml(q)}»`);
  closeModal('kbModal');
}

async function refreshKB() {
  const res = await fetch('/api/list');
  const data = await res.json();
  const list = document.getElementById('kbList');
  if (!data.entries.length) {
    list.innerHTML = '<p style="color:#64748b">База пуста. Добавь первую запись!</p>';
    return;
  }
  list.innerHTML = data.entries.map(e => `
    <div class="entry-row">
      <div>
        <div class="q">${escapeHtml(e.question)}</div>
        <div class="a">${escapeHtml(e.answer)}</div>
      </div>
      <button onclick="delEntry(${e.index})">Удалить</button>
    </div>
  `).join('');
}

async function delEntry(idx) {
  if (!confirm('Удалить запись?')) return;
  await fetch('/api/delete/' + idx, { method: 'DELETE' });
  refreshKB();
  refreshStats();
}

async function refreshStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  document.getElementById('stats').innerHTML =
    `📚 Записей: ${s.total} · 🧠 Модель: ${s.model} · 📐 Размерность: ${s.dim} · 🔤 Лемматизация: ${s.morph ? 'да' : 'нет'}`;
}

function openModal(id) {
  document.getElementById(id).classList.add('open');
  if (id === 'kbModal') refreshKB();
}

function closeModal(id) {
  document.getElementById(id).classList.remove('open');
}

document.querySelectorAll('.modal').forEach(m => {
  m.addEventListener('click', e => {
    if (e.target === m) m.classList.remove('open');
  });
});

function clearChat() {
  chat.innerHTML = '<div class="msg bot">Чат очищен. Спрашивай!</div>';
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function escAttr(s) {
  return String(s).replace(/\\/g, '\\\\').replace(/'/g, "\\'");
}

refreshStats();
setInterval(refreshStats, 5000);
