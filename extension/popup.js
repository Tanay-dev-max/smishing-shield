const API = "http://localhost:8000";
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

document.getElementById("go").addEventListener("click", async () => {
  const out = document.getElementById("out");
  const text = document.getElementById("t").value.trim();
  if (!text) { out.textContent = "Paste a message first."; return; }
  out.textContent = "Checking...";
  try {
    const r = await fetch(`${API}/analyze/text`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, explain: true }),
    });
    if (!r.ok) throw new Error(r.status);
    const j = await r.json();
    const words = (j.explanation_lime || []).filter((w) => w.weight > 0).slice(0, 5).map((w) => esc(w.word)).join(", ");
    const links = j.link_analysis.urls.length ? `<br><small>Link risk: ${esc(j.link_analysis.level)}</small>` : "";
    out.innerHTML =
      `<div class="v ${j.verdict}">${j.verdict}</div>` +
      `<div class="bar"><i style="width:${Math.round(j.risk_score * 100)}%"></i></div>` +
      `<small>Risk ${Math.round(j.risk_score * 100)}% · ${esc(j.language_name)}</small>${links}` +
      (words ? `<br><small>Scam-driving words: <b>${words}</b></small>` : "");
  } catch (e) {
    out.textContent = "API not reachable. Start it with: uvicorn api:app --port 8000";
  }
});
