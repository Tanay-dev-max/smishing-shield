// Right-click selected text on any page (WhatsApp Web, Gmail, ...) -> "Check with SMiShing Shield".
const API = "http://localhost:8000";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: "check", title: "Check with SMiShing Shield", contexts: ["selection"] });
});

chrome.contextMenus.onClicked.addListener(async (info) => {
  if (info.menuItemId !== "check" || !info.selectionText) return;
  try {
    const r = await fetch(`${API}/analyze/text`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: info.selectionText }),
    });
    const j = await r.json();
    const icon = { SCAM: "🚨", SUSPICIOUS: "⚠️", SAFE: "✅" }[j.verdict] || "ℹ️";
    chrome.notifications.create({
      type: "basic", iconUrl: "icon.png",
      title: `${icon} ${j.verdict} (risk ${(j.risk_score * 100).toFixed(0)}%)`,
      message: (j.warnings[0] || `Language: ${j.language_name}. Never share OTPs, whatever the verdict.`),
    });
  } catch (e) {
    chrome.notifications.create({ type: "basic", iconUrl: "icon.png", title: "SMiShing Shield",
      message: "API not reachable. Start it with: uvicorn api:app --port 8000" });
  }
});
