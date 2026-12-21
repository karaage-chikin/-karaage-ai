const $ = (selector) => document.querySelector(selector);
const STORAGE_URL = "karaage-ai-api-url";
const STORAGE_KEY = "karaage-ai-api-key";

function showView(name) {
  document.querySelectorAll(".view").forEach((el) => el.classList.remove("active"));
  const target = $("#" + name + "View");
  if (target) target.classList.add("active");
  document.querySelectorAll(".nav-item[data-view]").forEach((el) => {
    el.classList.toggle("active", el.dataset.view === name);
  });
  $("#topbarTitle").textContent = name === "training" ? "モデル開発" : "画像生成";
  $("#sidebar").classList.remove("open");
}
document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
$("#menuBtn")?.addEventListener("click", () => $("#sidebar").classList.toggle("open"));

function apiUrl() { return ($("#apiUrl")?.value || localStorage.getItem(STORAGE_URL) || "").trim().replace(/\/+$/, ""); }
function apiKey() { return $("#apiKey")?.value || localStorage.getItem(STORAGE_KEY) || ""; }
function setStatus(message, ok = false) {
  const node = $("#apiStatus");
  if (node) { node.textContent = message; node.style.color = ok ? "#79d6a7" : "#e6a6b3"; }
}
function toast(message) {
  const node = $("#toast");
  node.textContent = message;
  node.classList.add("show");
  window.setTimeout(() => node.classList.remove("show"), 2800);
}
function saveSettings() {
  const url = apiUrl();
  if (!url) { setStatus("API URLを入力してください"); return false; }
  try { new URL(url); } catch { setStatus("URL形式を確認してください"); return false; }
  localStorage.setItem(STORAGE_URL, url);
  localStorage.setItem(STORAGE_KEY, apiKey());
  setStatus("保存済み", true);
  return true;
}
async function testConnection() {
  if (!apiUrl()) { setStatus("API URLを入力してください"); return; }
  setStatus("接続中…（Renderの起動待ちを含みます）");
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch(apiUrl() + "/health", {
      cache: "no-store",
      signal: controller.signal
    });
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    if (!data.image_model_loaded) throw new Error("APIは応答しましたが、画像モデルが読み込まれていません");
    setStatus("接続・モデル読込OK (" + data.image_device + ")", true);
  } catch (error) {
    if (error.name === "AbortError") {
      setStatus("接続タイムアウト。Renderの起動状態とAPI URLを確認してください");
    } else if (error instanceof TypeError) {
      setStatus("通信失敗。API URLまたはCORS設定を確認してください");
    } else {
      setStatus(error.message || "接続できません");
    }
  } finally {
    window.clearTimeout(timeout);
  }
}
$("#saveApiBtn")?.addEventListener("click", () => { if (saveSettings()) toast("接続設定を保存しました"); });
$("#testApiBtn")?.addEventListener("click", testConnection);

function showImages(images) {
  const result = $("#imageResult");
  result.replaceChildren();
  result.classList.add("has-image");
  const grid = document.createElement("div");
  grid.className = "generated-grid";
  images.forEach((base64, index) => {
    const figure = document.createElement("figure");
    const image = document.createElement("img");
    image.className = "generated-image";
    image.alt = "Karaage AI generated sample " + (index + 1);
    image.src = "data:image/png;base64," + base64;
    const link = document.createElement("a");
    link.className = "download-link";
    link.href = image.src;
    link.download = "karaage-ai-sample-" + (index + 1) + ".png";
    link.textContent = "PNGを保存";
    figure.append(image, link);
    grid.append(figure);
  });
  result.append(grid);
  $("#resultTitle").textContent = "生成完了";
  $("#resultDescription").textContent = "32×32・無条件生成。文章プロンプトは反映されません。";
}
$("#imageForm")?.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!apiUrl() || !apiKey()) { toast("モデル開発タブでAPI URLと接続キーを設定してください"); showView("training"); return; }
  const button = $("#generateBtn");
  button.disabled = true;
  button.textContent = "生成中…";
  $("#resultTitle").textContent = "画像を生成しています";
  $("#resultDescription").textContent = "GPUまたはCPUで推論中です。";
  try {
    const response = await fetch(apiUrl() + "/api/image", {
      method: "POST",
      headers: {"Content-Type":"application/json","Authorization":"Bearer " + apiKey()},
      body: JSON.stringify({count:1,steps:40})
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.detail || "HTTP " + response.status);
    if (!Array.isArray(data.images) || !data.images.length) throw new Error("画像データがありません");
    showImages(data.images);
  } catch (error) {
    $("#resultTitle").textContent = "画像生成に失敗しました";
    $("#resultDescription").textContent = error.message || "APIに接続できません";
    toast(error.message || "画像生成に失敗しました");
  } finally {
    button.disabled = false;
    button.textContent = "✦ ランダム画像を生成";
  }
});

if ($("#apiUrl")) $("#apiUrl").value = localStorage.getItem(STORAGE_URL) || "";
if ($("#apiKey")) $("#apiKey").value = localStorage.getItem(STORAGE_KEY) || "";
if (localStorage.getItem(STORAGE_URL)) testConnection();
