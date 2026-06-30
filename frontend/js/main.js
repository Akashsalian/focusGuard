// FocusGuard — main.js

const WS_URL   = "ws://localhost:8000/ws";
const CHAT_URL = "http://localhost:8000/chat";

// ── Chart ─────────────────────────────────────────────────────────────────────
const MAX_PTS     = 60;
const chartLabels = [];
const chartData   = [];

const ctx = document.getElementById("distChart").getContext("2d");
const distChart = new Chart(ctx, {
  type: "line",
  data: {
    labels: chartLabels,
    datasets: [{
      label: "Distance",
      data: chartData,
      borderColor: "#4f9cf9",
      backgroundColor: "rgba(79,156,249,0.07)",
      borderWidth: 2,
      pointRadius: 3,
      tension: 0.4,
      fill: true,
    }]
  },
  options: {
    animation: { duration: 200 },
    responsive: true,
    maintainAspectRatio: false,
    scales: {
      x: { ticks: { color: "#5a6580", maxTicksLimit: 5, font: { size: 10 } }, grid: { color: "#1c2130" } },
      y: {
        min: 0, max: 1,
        ticks: { color: "#5a6580", font: { size: 10 }, callback: v => v === 0 ? "Too Close" : v === 1 ? "Normal" : "" },
        grid: { color: "#1c2130" }
      }
    },
    plugins: { legend: { display: false } }
  }
});

let chartTick = 0;
function pushChartPoint(label) {
  chartTick++;
  if (chartTick % 10 !== 0) return;
  const t  = new Date();
  const ts = `${t.getHours()}:${String(t.getMinutes()).padStart(2,"0")}:${String(t.getSeconds()).padStart(2,"0")}`;
  const val = label === "normal_distance" ? 1 : 0;
  if (chartLabels.length >= MAX_PTS) { chartLabels.shift(); chartData.shift(); }
  chartLabels.push(ts);
  chartData.push(val);
  distChart.update("none");
}

// ── Banner ────────────────────────────────────────────────────────────────────
let lastBannerMsg   = "";
let bannerDismissed = false;

function showBanner(type, msg) {
  if (!msg) { hideBanner(); return; }
  if (bannerDismissed && msg === lastBannerMsg) return;
  if (msg !== lastBannerMsg) { bannerDismissed = false; lastBannerMsg = msg; }
  const el = document.getElementById("banner");
  document.getElementById("bannerIcon").textContent = type === "danger" ? "🚨" : "⚠️";
  document.getElementById("bannerMsg").textContent  = msg;
  el.className = `banner ${type}`;
  if (type === "danger") sendNotification(msg);
}

function hideBanner() { document.getElementById("banner").classList.add("hidden"); }
function closeBanner() { bannerDismissed = true; hideBanner(); }

// ── Notifications ─────────────────────────────────────────────────────────────
function sendNotification(msg) {
  if (!("Notification" in window)) return;
  if (Notification.permission === "granted") {
    new Notification("FocusGuard", { body: msg });
  } else if (Notification.permission !== "denied") {
    Notification.requestPermission().then(p => {
      if (p === "granted") new Notification("FocusGuard", { body: msg });
    });
  }
}

window.addEventListener("load", () => {
  if ("Notification" in window && Notification.permission === "default") {
    Notification.requestPermission();
  }
});

// ── UI Update ─────────────────────────────────────────────────────────────────
function updateUI(data) {
  const { proximity, blink, session } = data;
  const label      = proximity?.label ?? "unknown";
  const isTooClose = label === "too_close";
  const conf       = proximity?.confidence ?? 0;

  const distCard  = document.getElementById("distanceCard");
  const distLabel = document.getElementById("distLabel");
  const distMsg   = document.getElementById("distMsg");
  const confPill  = document.getElementById("confPill");
  const camBox    = document.getElementById("camBox");
  const camBadge  = document.getElementById("camBadge");

  const displayLabel = isTooClose ? "Too Close ⚠️" : label === "normal_distance" ? "Safe Distance ✅" : label;
  const stateClass   = isTooClose ? "danger" : label === "normal_distance" ? "safe" : "";

  distLabel.textContent = displayLabel;
  distLabel.className   = `dist-label ${stateClass}`;
  distMsg.textContent   = proximity?.message ?? "";
  distCard.className    = `card card-distance ${isTooClose ? "danger" : ""}`;
  camBox.className      = `cam-box ${isTooClose ? "danger" : ""}`;
  camBadge.textContent  = isTooClose ? "TOO CLOSE" : label === "normal_distance" ? "SAFE" : "—";
  camBadge.className    = `cam-badge ${isTooClose ? "danger" : ""}`;
  confPill.textContent  = `${(conf * 100).toFixed(0)}% confidence`;
  confPill.className    = `conf-pill ${conf > 0.75 ? "high" : ""}`;

  if (isTooClose) {
    showBanner("danger", proximity.message);
  } else if (session?.break_due) {
    showBanner("warn", session.message);
  } else if (blink?.drowsy) {
    showBanner("warn", blink.message);
  } else {
    hideBanner();
    bannerDismissed = false;
  }

  document.getElementById("blinkVal").textContent  = blink?.blinks_per_min ?? "—";
  document.getElementById("blinkNote").textContent = blink?.eye_strain ? "⚠️ Blink more" : blink?.drowsy ? "😴 Too drowsy" : "Normal";
  document.getElementById("screenTime").textContent = session?.screen_time ?? "—";
  document.getElementById("screenNote").textContent = `Last break: ${session?.since_last_break ?? "—"}`;
  document.getElementById("nextBreak").textContent  = session?.time_to_break ?? "—";
  document.getElementById("breaksNote").textContent = `${session?.break_count ?? 0} break(s) taken`;

  pushChartPoint(label);
}

// ── WebSocket ─────────────────────────────────────────────────────────────────
let socket     = null;
let retryTimer = null;

function connect() {
  socket = new WebSocket(WS_URL);
  socket.onopen = () => {
    document.getElementById("dot").className = "dot on";
    document.getElementById("connText").textContent = "Connected";
    clearTimeout(retryTimer);
  };
  socket.onmessage = e => {
    try { updateUI(JSON.parse(e.data)); }
    catch(err) { console.error("Parse error", err); }
  };
  socket.onclose = () => {
    document.getElementById("dot").className = "dot off";
    document.getElementById("connText").textContent = "Reconnecting...";
    retryTimer = setTimeout(connect, 3000);
  };
  socket.onerror = () => socket.close();
}

connect();

// ── Chat ──────────────────────────────────────────────────────────────────────
let chatBusy = false;

function addMsg(text, role) {
  const box = document.getElementById("chatMessages");
  const div = document.createElement("div");
  div.className   = `msg ${role}`;
  div.textContent = text;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
  return div;
}

async function sendChat() {
  if (chatBusy) return;
  const input    = document.getElementById("chatInput");
  const btn      = document.querySelector(".chat-send");
  const question = input.value.trim();
  if (!question) return;

  addMsg(question, "user");
  input.value = "";

  const thinking = addMsg("Thinking...", "thinking");
  chatBusy     = true;
  btn.disabled = true;

  try {
    const res  = await fetch(CHAT_URL, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ question })
    });
    const data = await res.json();
    thinking.className   = "msg assistant";
    thinking.textContent = data.response;
  } catch (err) {
    thinking.className   = "msg assistant";
    thinking.textContent = "Could not reach chatbot. Make sure backend is running.";
  }

  chatBusy     = false;
  btn.disabled = false;
  document.getElementById("chatMessages").scrollTop = 9999;
}