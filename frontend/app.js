/* KilimoRAG 前端逻辑：调用 /api/query 并渲染答案、推理路径、候选排序与特征贡献 */
const state = { method: "full", examples: [], stats: null, busy: false };

const METHODS = [
  { id: "bm25_rag", short: "BM25-RAG", desc: "单跳词项检索基线" },
  { id: "astar", short: "A* 路径搜索", desc: "语义代价 + 类型跳数启发" },
  { id: "mcts", short: "MCTS 路径搜索", desc: "UCT 探索，覆盖率奖励" },
  { id: "hybrid", short: "混合搜索（未校准）", desc: "A*+MCTS 候选并集" },
  { id: "full", short: "完整系统", desc: "混合搜索 + 特征校准" },
];
const CAT_ZH = {
  soil: "土壤 · 1 跳", solve: "作物+灾害→措施 · 2 跳", problem_solve: "灾害→措施 · 1 跳",
  resource: "作物+灾害→资源 · 3 跳", outcome: "作物+灾害→效果 · 3 跳",
  practice_resource: "措施→资源 · 1 跳", practice_outcome: "措施→效果 · 1 跳",
};

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function confClass(v) { return v >= 0.75 ? "" : v >= 0.5 ? "mid" : "low"; }

function renderMethods() {
  $("#methods").innerHTML = METHODS.map((m) => `
    <button type="button" class="method-btn ${state.method === m.id ? "active" : ""}" data-method="${m.id}">
      <span class="dot"></span>
      <span><span class="m-name">${esc(m.short)}</span><span class="m-desc">${esc(m.desc)}</span></span>
    </button>`).join("");
  document.querySelectorAll(".method-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.method = btn.dataset.method;
      renderMethods();
      const q = $("#query-input").value.trim();
      if (q) submitQuery(q);
    });
  });
}

function renderExamples() {
  $("#examples").innerHTML = state.examples.map((e) => `
    <button type="button" class="example-btn" data-q="${esc(e.query)}">
      <span class="tag">${esc(CAT_ZH[e.category] || e.category)}</span>
      <span class="q-sw">${esc(e.query)}</span>
      <span class="q-zh">${esc(e.gloss_zh)}</span>
    </button>`).join("");
  document.querySelectorAll(".example-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#query-input").value = btn.dataset.q;
      submitQuery(btn.dataset.q);
    });
  });
}

function renderLegend(types) {
  const order = ["crop", "soil", "problem", "practice", "resource", "outcome"];
  $("#legend").innerHTML = order.filter((t) => types[t]).map((t) => `
    <span class="legend-chip type-${t}">${esc(types[t].zh)}</span>`).join("");
}

function pathHtml(bestPath) {
  if (!bestPath) return '<div class="muted">无可用路径</div>';
  const nodes = bestPath.nodes, preds = bestPath.preds;
  let html = '<div class="path-wrap"><div class="path">';
  nodes.forEach((n, i) => {
    html += `<div class="path-node type-${esc(n.type)}">
      <span class="pn-sw">${esc(n.sw)}</span><span class="pn-zh">${esc(n.zh)}</span><span class="pn-type">${esc(n.type_zh)}</span></div>`;
    if (i < preds.length) {
      html += `<div class="path-edge"><span class="pe-zh">${esc(preds[i].zh)}</span>
        <span class="pe-line"><i></i></span><span class="pe-sw">${esc(preds[i].sw)}</span></div>`;
    }
  });
  html += "</div></div>";
  return html;
}

function candidatesHtml(cands) {
  if (!cands || !cands.length) return '<div class="muted">暂无候选</div>';
  return '<div class="cand-list">' + cands.slice(0, 7).map((c) => {
    const pct = Math.max(2, Math.round((c.prob || 0) * 100));
    const src = c.source === "mcts" ? `MCTS · ${c.visits ?? "-"} 次访问` : c.source === "astar" ? "A* 路径" : c.source === "hybrid" ? "混合候选" : c.source === "bm25" ? "BM25 文档" : "A* + MCTS";
    return `<div class="cand">
      <span class="rank">${c.rank}</span>
      <span class="c-ans"><span class="c-sw">${esc(c.answer_sw)}</span><span class="c-zh">${esc(c.answer_zh)}</span></span>
      <span class="c-bar"><i style="width:${pct}%"></i></span>
      <span class="c-prob">${(c.prob * 100).toFixed(1)}%</span>
      <span class="c-src">${esc(src)}${c.from_astar && c.from_mcts ? " · 双通道命中" : ""}</span>
    </div>`;
  }).join("") + "</div>";
}

function contribHtml(r) {
  if (!r.contributions || !r.contributions.length) return "";
  const top = r.contributions.slice(0, 8);
  const maxAbs = Math.max(...top.map((x) => Math.abs(x[1])), 1e-6);
  return `<div class="panel"><h4>校准特征贡献 <small>logit 空间 · 正值提升置信度</small></h4>
    <div class="feat-list">${top.map(([name, val]) => {
      const w = Math.max(3, Math.round(Math.abs(val) / maxAbs * 50));
      return `<div class="feat"><span class="f-name" title="${esc(name)}">${esc(name)}</span>
        <span class="f-track"><i class="${val >= 0 ? "pos" : "neg"}" style="width:${w}%"></i></span>
        <span class="f-val">${val >= 0 ? "+" : ""}${val.toFixed(3)}</span></div>`;
    }).join("")}</div>
    <div class="feat-note">置信度 = σ(w·z + b)，z 为标准化后的 15 维路径特征；校准器在开发集（含同义改写增强）上训练。</div></div>`;
}

function metaHtml(r) {
  const links = (r.links || []).map((l) => `<span class="mini-chip type-${esc(l.type)}">${esc(l.sw)} → ${esc(l.entity)}${l.method === "fuzzy" ? " (模糊)" : ""}</span>`).join("") || '<span class="muted">未识别到实体</span>';
  const cues = (r.intent.cues || []).map((c) => `<span class="mini-chip">${esc(c)}</span>`).join("") || '<span class="muted">默认策略</span>';
  return `<div class="panel"><h4>问句理解 <small>实体链接 · 意图识别</small></h4>
    <div class="meta-list">
      <div class="meta-row"><span class="k">目标类型</span><span class="v"><span class="mini-chip">${esc(r.intent.target_zh)}（${esc(r.intent.target_type)}）</span><span class="mini-chip">期望关系：${esc(r.intent.expected_rel)}</span></span></div>
      <div class="meta-row"><span class="k">链接实体</span><span class="v">${links}</span></div>
      <div class="meta-row"><span class="k">意图线索</span><span class="v">${cues}</span></div>
    </div></div>`;
}

function evidenceHtml(r) {
  const docs = r.retrieval && r.retrieval.top_docs ? r.retrieval.top_docs : [];
  if (docs.length) {
    return `<details class="evidence"><summary>检索证据 · Top-${docs.length} 三元组文档</summary>
      <ul class="evidence-list">${docs.map((d) => `<li><span class="ev-id">${esc(d.id)}</span><span>${esc(d.text)}</span><span class="ev-score">${Number(d.score).toFixed(3)}</span></li>`).join("")}</ul></details>`;
  }
  if (r.best_path) {
    return `<details class="evidence"><summary>证据路径文本</summary>
      <ul class="evidence-list"><li><span>${esc(r.best_path.text)}</span></li></ul></details>`;
  }
  return "";
}

function renderResult(r) {
  const conf = Number(r.confidence || 0);
  const cls = confClass(conf);
  const pct = Math.round(conf * 1000) / 10;
  const empty = !r.answer;
  const hash = r.method === "bm25_rag" || r.method === "astar" || r.method === "mcts" || r.method === "hybrid";
  const panels = `<div class="panels">
      <div class="panel"><h4>候选答案排序 <small>${esc(r.method_name)}</small></h4>${candidatesHtml(r.candidates)}</div>
      ${r.method === "full" ? contribHtml(r) : metaHtml(r)}
    </div>`;
  const metaExtra = r.method === "full" ? `<div class="section" style="padding-top:14px">${metaHtml(r)}</div>` : "";
  const html = `<article class="result-card">
    <div class="result-head">
      <div class="rh-left">
        <span class="method-badge">${esc(r.method_name)}</span>
        <div class="q">${esc(r.query)}</div>
      </div>
      <div class="rh-right">
        <div class="conf-num ${cls}">${pct.toFixed(1)}<span style="font-size:16px">%</span></div>
        <div class="conf-label">${r.method === "full" ? "校准置信度" : "模型置信度"}</div>
        <div class="conf-track"><div class="conf-fill ${cls}" style="width:${Math.max(2, pct)}%"></div></div>
        <div class="conf-label" style="margin-top:6px">${Number(r.latency_ms).toFixed(1)} ms</div>
      </div>
    </div>
    ${empty ? `<div class="note-box">${esc(r.note || "未能生成答案")}</div>` : `
    <div class="answer-block">
      <div class="answer-kicker">SWAHILI ANSWER · 斯瓦希里语回答</div>
      <div class="answer-sw">${esc(r.answer_sw)}</div>
      <div class="answer-zh">${esc(r.answer_zh)}</div>
    </div>
    <div class="answer-meta">
      <span class="pill green">答案实体：<b>${esc(r.answer_entities.map((a) => a.zh).join("、") || "—")}</b></span>
      <span class="pill">目标类型：<b>${esc(r.intent.target_zh)}</b></span>
      <span class="pill">推理跳数：<b>${r.best_path ? r.best_path.preds.length : 0}</b></span>
      ${r.search_stats ? `<span class="pill">搜索统计：<b>${esc(Object.entries(r.search_stats).map(([k, v]) => `${k}=${v}`).join(" · "))}</b></span>` : ""}
    </div>`}
    ${!empty ? `<div class="section"><div class="section-title">推理路径 <span class="section-sub">最佳证据链 · ${esc(r.best_path ? r.best_path.text : "")}</span></div>${pathHtml(r.best_path)}</div>` : ""}
    ${panels}
    ${metaExtra}
    ${evidenceHtml(r)}
  </article>`;
  $("#result").innerHTML = html;
  $("#welcome").classList.add("hidden");
}

async function submitQuery(query) {
  const q = (query || "").trim();
  if (!q || state.busy) return;
  state.busy = true;
  $("#welcome").classList.add("hidden");
  $("#loading").classList.remove("hidden");
  $("#result").innerHTML = "";
  $("#ask-btn").disabled = true;
  try {
    const res = await fetch("/api/query", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, method: state.method, top_k: 8 }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "请求失败");
    renderResult(data);
  } catch (err) {
    $("#result").innerHTML = `<article class="result-card"><div class="note-box">请求出错：${esc(err.message || err)}</div></article>`;
  } finally {
    state.busy = false;
    $("#loading").classList.add("hidden");
    $("#ask-btn").disabled = false;
  }
}

async function init() {
  renderMethods();
  try {
    const [st, ex] = await Promise.all([fetch("/api/stats").then((r) => r.json()), fetch("/api/examples").then((r) => r.json())]);
    state.stats = st;
    state.examples = ex.examples || [];
    $("#stat-entities").textContent = st.kg.entities;
    $("#stat-triples").textContent = st.kg.triples;
    renderExamples();
    renderLegend(st.types || {});
  } catch (err) {
    console.error(err);
    $("#examples").innerHTML = '<div class="muted" style="font-size:12px;color:#8a958d">示例加载失败，请确认后端已启动（python backend/app.py）</div>';
  }
  $("#query-form").addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuery($("#query-input").value);
  });
  $("#query-input").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      submitQuery($("#query-input").value);
    }
  });
}

document.addEventListener("DOMContentLoaded", init);
