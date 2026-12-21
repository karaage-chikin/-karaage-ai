const $ = (selector) => document.querySelector(selector);
const STORAGE = { chats: "karaage-ai-chats-v1", settings: "karaage-ai-settings-v1" };
const defaults = { apiUrl: "", accessKey: "", systemPrompt: "あなたはKaraage AI。日本語を中心に、正確で分かりやすく、親切に回答する個人用AIアシスタントです。必要なときは手順を整理し、不確かなことは不確かだと伝えてください。" };
let settings = load(STORAGE.settings, defaults);
let chats = load(STORAGE.chats, []);
let currentChatId = null;
let busy = false;

function load(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } }
function save(key, value) { localStorage.setItem(key, JSON.stringify(value)); }
function makeId() { return crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2); }
function currentChat() { return chats.find(chat => chat.id === currentChatId); }
function toast(message) { const el = $("#toast"); el.textContent = message; el.classList.add("show"); setTimeout(() => el.classList.remove("show"), 2600); }
function apiReady() { if (!settings.apiUrl || !settings.accessKey) { toast("設定からローカルAPI URLと接続キーを登録してください"); showView("settings"); return false; } return true; }
function headers() { return { "Content-Type": "application/json", "Authorization": "Bearer " + settings.accessKey }; }

function showView(name) {
  document.querySelectorAll(".view").forEach(el => el.classList.remove("active"));
  const target = $("#" + name + "View");
  if (target) target.classList.add("active");
  document.querySelectorAll(".nav-item[data-view]").forEach(el => el.classList.toggle("active", el.dataset.view === name));
  $("#topbarTitle").textContent = ({chat:"AIチャット",image:"画像生成",settings:"設定"})[name] || "AI";
  $("#sidebar").classList.remove("open");
  if (name === "settings") fillSettings();
}
document.querySelectorAll("[data-view]").forEach(button => button.addEventListener("click", () => showView(button.dataset.view)));
$("#menuBtn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

function newChat() {
  const chat = { id: makeId(), title: "新しいチャット", messages: [], updatedAt: Date.now() };
  chats.unshift(chat); currentChatId = chat.id; persistChats(); renderChat(); renderHistory(); showView("chat"); $("#chatInput").focus();
}
$("#newChatBtn").addEventListener("click", newChat);
function persistChats() { save(STORAGE.chats, chats.slice(0, 40)); }
function renderHistory() {
  const list = $("#historyList"); list.replaceChildren();
  chats.slice().sort((a,b)=>b.updatedAt-a.updatedAt).slice(0,18).forEach(chat => {
    const button = document.createElement("button"); button.className = "history-item"; button.textContent = chat.title || "新しいチャット";
    button.addEventListener("click", () => { currentChatId = chat.id; renderChat(); showView("chat"); }); list.append(button);
  });
}
function renderChat() {
  const chat = currentChat(); const messages = $("#messages"); messages.replaceChildren();
  $("#welcome").hidden = Boolean(chat?.messages?.length);
  if (!chat) return;
  chat.messages.forEach(message => addMessageNode(message.role, message.content));
  $("#chatScroll").scrollTop = $("#chatScroll").scrollHeight;
}
function addMessageNode(role, content) {
  const row = document.createElement("div"); row.className = "message " + role;
  const avatar = document.createElement("div"); avatar.className = "avatar"; avatar.textContent = role === "user" ? "YOU" : "✳";
  const bubble = document.createElement("div"); bubble.className = "bubble"; bubble.textContent = content;
  row.append(avatar, bubble); $("#messages").append(row); return bubble;
}
function setBusy(value) { busy = value; $("#sendBtn").disabled = value; $("#chatInput").disabled = value; }
async function sendMessage(text) {
  const content = text.trim(); if (!content || busy) return;
  if (!apiReady()) return;
  if (!currentChat()) { const chat = { id: makeId(), title: content.slice(0, 28), messages: [], updatedAt: Date.now() }; chats.unshift(chat); currentChatId = chat.id; }
  const chat = currentChat();
  chat.messages.push({ role: "user", content }); chat.updatedAt = Date.now();
  if (chat.messages.length === 1) chat.title = content.slice(0, 28);
  persistChats(); renderHistory(); $("#welcome").hidden = true; addMessageNode("user", content);
  const answerNode = addMessageNode("assistant", ""); setBusy(true); $("#chatScroll").scrollTop = $("#chatScroll").scrollHeight;
  try {
    const response = await fetch(settings.apiUrl.replace(/\/$/, "") + "/api/chat", {
      method: "POST", headers: headers(),
      body: JSON.stringify({ messages: chat.messages.slice(-24), systemPrompt: settings.systemPrompt })
    });
    if (!response.ok) throw new Error(await readError(response));
    if (!response.body) throw new Error("ストリーミング応答を受信できませんでした");
    const reader = response.body.getReader(); const decoder = new TextDecoder(); let buffer = ""; let full = "";
    while (true) {
      const { value, done } = await reader.read(); if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n"); buffer = events.pop() || "";
      for (const event of events) {
        for (const line of event.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim(); if (!data || data === "[DONE]") continue;
          try { const parsed = JSON.parse(data); const token = parsed.response ?? parsed.choices?.[0]?.delta?.content ?? ""; if (token) { full += token; answerNode.textContent = full; $("#chatScroll").scrollTop = $("#chatScroll").scrollHeight; } } catch {}
        }
      }
    }
    if (!full.trim()) throw new Error("AIから空の応答が返されました");
    chat.messages.push({ role: "assistant", content: full }); chat.updatedAt = Date.now(); persistChats(); renderHistory();
  } catch (error) {
    answerNode.textContent = "エラー: " + error.message;
  } finally { setBusy(false); $("#chatInput").focus(); }
}
async function readError(response) { try { const data = await response.json(); return data.error || data.message || ("HTTP " + response.status); } catch { return "HTTP " + response.status; } }
$("#chatForm").addEventListener("submit", event => { event.preventDefault(); const input = $("#chatInput"); const text = input.value; input.value = ""; input.style.height = "auto"; sendMessage(text); });
$("#chatInput").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("#chatForm").requestSubmit(); } });
$("#chatInput").addEventListener("input", event => { event.target.style.height = "auto"; event.target.style.height = Math.min(event.target.scrollHeight, 180) + "px"; });
document.querySelectorAll(".suggestion").forEach(button => button.addEventListener("click", () => sendMessage(button.dataset.prompt)));

$("#imagePrompt").addEventListener("input", () => { $("#promptCount").textContent = $("#imagePrompt").value.length + " / 1800"; });
$("#imageForm").addEventListener("submit", async event => {
  event.preventDefault(); const prompt = $("#imagePrompt").value.trim(); if (!prompt) { toast("画像の説明を入力してください"); return; }
  $("#imageResult").textContent = "独自の画像生成モデルはまだ開発中です。まず文章生成モデルを完成させます。";
  return;
  const button = $("#generateBtn"); button.disabled = true; button.textContent = "生成中…";
  $("#imageResult").classList.remove("has-image"); $("#imageResult").innerHTML = '<div class="empty-art"><div class="empty-art-icon">✳</div><strong>画像を生成しています</strong><span>数十秒かかる場合があります。</span></div>';
  try {
    const response = await fetch(settings.apiUrl.replace(/\/$/, "") + "/api/image", { method:"POST", headers:headers(), body:JSON.stringify({ prompt }) });
    if (!response.ok) throw new Error(await readError(response));
    const data = await response.json(); if (!data.image) throw new Error("画像データがありません");
    const result = $("#imageResult"); result.replaceChildren(); result.classList.add("has-image");
    const image = document.createElement("img"); image.className = "generated-image"; image.alt = prompt; image.src = "data:image/jpeg;base64," + data.image; result.append(image);
    const link = document.createElement("a"); link.className = "download-link"; link.href = image.src; link.download = "karaage-ai-" + Date.now() + ".jpg"; link.textContent = "↓ 画像をダウンロード"; result.append(link);
  } catch (error) { $("#imageResult").textContent = "生成エラー: " + error.message; }
  finally { button.disabled = false; button.textContent = "✦ 画像を生成"; }
});

function fillSettings() { $("#apiUrl").value = settings.apiUrl || ""; $("#accessKey").value = settings.accessKey || ""; $("#systemPrompt").value = settings.systemPrompt || defaults.systemPrompt; }
$("#saveSettingsBtn").addEventListener("click", () => {
  const apiUrl = $("#apiUrl").value.trim().replace(/\/$/, ""); const accessKey = $("#accessKey").value.trim();
  if (apiUrl && !/^https?:\/\//i.test(apiUrl)) { toast("API URLを正しく入力してください"); return; }
  settings = { ...settings, apiUrl, accessKey }; save(STORAGE.settings, settings); $("#settingsStatus").textContent = "保存しました"; toast("接続設定を保存しました");
});
$("#savePromptBtn").addEventListener("click", () => { settings.systemPrompt = $("#systemPrompt").value.trim() || defaults.systemPrompt; save(STORAGE.settings, settings); toast("AIの基本指示を保存しました"); });
$("#clearHistoryBtn").addEventListener("click", () => { if (!confirm("このブラウザの会話履歴をすべて削除しますか？")) return; chats = []; currentChatId = null; persistChats(); renderHistory(); renderChat(); toast("会話履歴を削除しました"); });

if (chats.length) { currentChatId = chats[0].id; renderChat(); }
renderHistory(); fillSettings();
