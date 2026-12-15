(() => {
  "use strict";

  const byId = id => document.getElementById(id);
  const buttons = Array.from(document.querySelectorAll("[data-frame]"));
  const slider = byId("split");
  const source = byId("source");
  const result = byId("result");
  const note = byId("notice");
  const panel = byId("test-panel");
  const url = new URL(window.location.href);
  const zh = url.searchParams.get("lang") === "zh";
  const translate = (english, chinese) => zh ? chinese : english;
  const initial = url.searchParams.get("frame");
  const frames = buttons.map(button => button.dataset.frame);
  const observations = {
    "24": translate(byId("observation").textContent, byId("observation").dataset.zh),
    "60": translate(
      "Watch the edge as it turns. Which letters blur first on the narrow side?",
      "看盒子转过来的边缘。侧面哪几个字会先变模糊？"
    ),
    "108": translate(
      "Look below the kettle. Can you read 200 mL and 90°C?",
      "看水壶图案下方。能读出 200 mL 和 90°C 吗？"
    )
  };
  let frame = frames.includes(initial) ? initial : "24";
  let timer;

  if (zh) {
    document.documentElement.lang = "zh-Hans";
    document.title = "动作满意，包装糊了。还得重拍吗？ · TaoMate-RefVSR";
    document.querySelectorAll("[data-zh]").forEach(el => { el.textContent = el.dataset.zh; });
    document.querySelectorAll("[data-zh-label]").forEach(el => {
      el.setAttribute("aria-label", el.dataset.zhLabel);
    });
    document.querySelectorAll("[data-zh-alt]").forEach(el => { el.alt = el.dataset.zhAlt; });
    const language = byId("language");
    language.textContent = "English";
    language.lang = language.hreflang = "en";
  }

  // Include only the selected example and language in a shared link.
  function makeLink(anchor, chinese, selected) {
    const page = new URL(window.location.href);
    page.search = "";
    if (chinese) page.searchParams.set("lang", "zh");
    if (anchor !== "test" && frames.includes(selected)) page.searchParams.set("frame", selected);
    page.hash = anchor;
    return page;
  }

  function languageLink() {
    byId("language").href = makeLink(window.location.hash, !zh, frame).href;
  }

  function position() {
    const percent = Number(slider.value);
    byId("stage").style.setProperty("--split", percent + "%");
    slider.setAttribute("aria-valuetext", translate(
      percent + "% source, " + (100 - percent) + "% result",
      "原片 " + percent + "%，超分 " + (100 - percent) + "%"
    ));
  }

  function updateImages() {
    // Never leave a previous frame on one side while the other loads.
    const loaded = [source, result].every(image => image.complete && image.naturalWidth > 0);
    const failed = [source, result].some(image => image.complete && image.naturalWidth === 0);
    slider.disabled = !loaded;
    note.hidden = loaded;
    note.textContent = loaded ? "" : failed
      ? translate("Frame unavailable. Choose another frame.", "此帧暂时无法加载，请换一帧。")
      : translate("Loading the matched pair…", "正在加载同帧对照…");
  }

  function chooseFrame(n, changeUrl = true) {
    if (!frames.includes(n)) return;
    frame = n;
    source.setAttribute("src", "./frames/input-" + frame + ".jpg");
    result.setAttribute("src", "./frames/result-" + frame + ".jpg");
    buttons.forEach(btn => btn.setAttribute("aria-pressed", String(btn.dataset.frame === frame)));
    byId("observation").textContent = observations[frame];
    updateImages();
    if (changeUrl) {
      const current = new URL(window.location.href);
      current.searchParams.set("frame", frame);
      current.hash = "compare";
      // File previews on some browsers cannot update the query string.
      try { history.replaceState(null, "", current); } catch { /* sharing still works */ }
    }
    languageLink();
  }

  function openTarget() {
    if (window.location.hash === "#test") {
      panel.open = true;
      byId("test").scrollIntoView({ block: "start" });
    }
    languageLink();
  }

  async function copy(anchor) {
    const link = makeLink(anchor, zh, frame);
    if (link.protocol === "file:") {
      const published = new URL("https://taoliveaigc.github.io/TaoMate-RefVSR/examples/tea-1550/");
      published.search = link.search;
      published.hash = link.hash;
      link.href = published.href;
    }
    try {
      await navigator.clipboard.writeText(link.href);
      const feedback = byId("feedback");
      feedback.textContent = translate("Link copied", "已复制链接");
      feedback.hidden = false;
      clearTimeout(timer);
      timer = setTimeout(() => { feedback.hidden = true; }, 1900);
    } catch {
      const input = byId("url");
      input.value = link.href;
      byId("share").showModal();
      input.focus();
      input.select();
    }
  }

  [source, result].forEach(image => {
    image.addEventListener("load", updateImages);
    image.addEventListener("error", updateImages);
  });
  buttons.forEach(btn => btn.addEventListener("click", () => chooseFrame(btn.dataset.frame)));
  slider.addEventListener("input", position);
  document.querySelectorAll("[data-copy]").forEach(btn => {
    btn.addEventListener("click", () => copy(btn.dataset.copy));
  });
  document.querySelectorAll('a[href="#test"]').forEach(a => {
    a.addEventListener("click", () => { panel.open = true; });
  });
  window.addEventListener("hashchange", openTarget);
  panel.addEventListener("toggle", () => {
    if (!panel.open && window.location.hash === "#test") {
      history.replaceState(null, "", window.location.pathname + window.location.search);
      languageLink();
    }
  });
  position();
  chooseFrame(frame, false);
  openTarget();
})();
