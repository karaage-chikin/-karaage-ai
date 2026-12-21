const $ = (selector) => document.querySelector(selector);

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

document.querySelectorAll("[data-view]").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

$("#menuBtn")?.addEventListener("click", () => $("#sidebar").classList.toggle("open"));

$("#imagePrompt")?.addEventListener("input", () => {
  $("#promptCount").textContent = $("#imagePrompt").value.length + " / 1800";
});

$("#imageForm")?.addEventListener("submit", (event) => {
  event.preventDefault();
  const toast = $("#toast");
  toast.textContent = "画像生成モデルはまだ開発中です。";
  toast.classList.add("show");
  window.setTimeout(() => toast.classList.remove("show"), 2600);
});
