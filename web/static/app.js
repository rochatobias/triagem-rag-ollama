"use strict";

const $ = (id) => document.getElementById(id);
const ms = (v) => (v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);

// Constrói elementos sem innerHTML (o texto do cliente nunca vira HTML).
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  for (const k of kids.flat()) if (k != null) e.append(k instanceof Node ? k : String(k));
  return e;
}

function row(label, ...value) {
  return el("tr", {}, el("th", {}, label), el("td", {}, ...value));
}

function addLog(cls, text, meta) {
  const li = el("li", { class: cls }, el("small", {}, meta), text);
  $("log").append(li);
  li.scrollIntoView({ block: "nearest" });
  return li;
}

function renderTrace(t) {
  const auto = t.decision === "responder";
  const gates = t.gates.map((g) => {
    const d = g.details || {};
    const info = g.name === "recuperacao" ? ` (similaridade ${d.s1} / limiar ${d.tau_sim})` : "";
    return el("div", { class: g.passed ? "ok" : "fail" },
      `${g.name}: ${g.passed ? "passou" : `falhou, ${g.reason}`}${info}`);
  });
  const hits = el("table", {},
    t.hits.map((h) => el("tr", {},
      el("td", {}, h.faq_id), el("td", {}, h.question), el("td", { class: "num" }, h.score.toFixed(3)))));

  $("trace").replaceChildren(
    el("p", { class: `verdict ${auto ? "auto" : "esc"}` },
      auto ? "Respondido automaticamente" : "Escalado para atendente",
      el("span", {}, `Motivo: ${t.reason}`)),
    el("table", {},
      row("Intenção", t.intent || "—"),
      row("Top-3 no FAQ", t.hits.length ? hits : "—"),
      row("Portões", gates.length ? gates : "—"),
      row("Latência", t.stages.map((s) => el("div", {}, `${s.stage}: ${ms(s.wall_ms)}`)),
        el("div", {}, `total: ${ms(t.total_ms)} (${t.llm_calls} chamada(s) ao modelo)`)),
      t.attendant_note ? row("Nota ao atendente", t.attendant_note) : null));
}

async function loadQueue() {
  const rows = await (await fetch("/escalations?limit=20")).json();
  $("queue").replaceChildren(rows.length
    ? el("table", {},
        el("tr", {}, el("th", {}, "Hora"), el("th", {}, "Motivo"), el("th", {}, "Mensagem (mascarada)")),
        rows.map((r) => el("tr", {},
          el("td", {}, new Date(r.created_at).toLocaleTimeString("pt-BR")),
          el("td", {}, (r.priority ? "PRIORIDADE: " : "") + r.reason),
          el("td", {}, r.summary))))
    : el("p", { class: "muted" }, "Vazia."));
}

async function send(text) {
  if (!text.trim()) return;
  $("error").hidden = true;
  $("send").disabled = true;
  addLog("client", text, "Cliente");
  const start = Date.now();
  const tick = setInterval(() => {
    $("trace").replaceChildren(el("p", { class: "muted" },
      `Processando no modelo local... ${Math.floor((Date.now() - start) / 1000)} s`));
  }, 250);
  try {
    const r = await fetch("/triage", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mensagem: text }),
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(body.detail || `erro HTTP ${r.status}`);
    clearInterval(tick);
    const auto = body.decision === "responder";
    addLog(auto ? "auto" : "esc", body.reply,
      auto ? "Sistema: resposta automática" : "Sistema: escalado para atendente");
    renderTrace(body);
    loadQueue();
  } catch (err) {
    clearInterval(tick);
    $("trace").replaceChildren(el("p", { class: "muted" }, "Sem decisão."));
    $("error").textContent = err instanceof TypeError
      ? "A API não respondeu. Confira se o app está rodando (make demo)."
      : `${err.message}. Se o Ollama estiver parado: docker compose up -d ollama.`;
    $("error").hidden = false;
  } finally {
    $("send").disabled = false;
    $("msg").focus();
  }
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("msg").value;
  $("msg").value = "";
  send(text);
});
$("msg").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("form").requestSubmit();
  }
});
loadQueue();
