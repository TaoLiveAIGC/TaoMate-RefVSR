const language = document.getElementById("language");
const zh = new URLSearchParams(location.search).get("lang") === "zh";
if (zh) {
  document.documentElement.lang = "zh-Hans";
  document.title = "在线试用 TaoMate-RefVSR · Hugging Face ZeroGPU";
  for (const element of document.querySelectorAll("[data-zh]")) {
    element.textContent = element.dataset.zh;
  }
  language.textContent = "English";
  language.lang = language.hreflang = "en";
  language.href = "?lang=en";
  document.getElementById("full").href = "../tea-1550/?lang=zh";
}

const video = document.getElementById("preview");
const output = document.getElementById("original");
const clips = document.querySelectorAll("[data-clip]");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
function playClip() {
  if (reduceMotion.matches) {
    video.pause();
    return;
  }
  video.play().catch(() => { /* Native controls remain available. */ });
}
for (const button of clips) {
  button.addEventListener("click", () => {
    if (button.getAttribute("aria-pressed") === "true") return;
    for (const item of clips) item.setAttribute("aria-pressed", String(item === button));
    const file = button.dataset.clip + ".mp4";
    video.src = file;
    output.href = file;
    playClip();
  });
}
playClip();

const promptText = document.getElementById("prompt");
const message = document.getElementById("status");
document.getElementById("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(promptText.value);
    message.textContent = zh ? "已复制" : "Copied";
  } catch {
    document.getElementById("manual").open = true;
    promptText.focus();
    promptText.select();
    message.textContent = zh ? "请选择下方全文并复制" : "Select and copy the text below.";
  }
});
