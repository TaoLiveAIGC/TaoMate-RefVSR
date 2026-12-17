(() => {
  "use strict";

  const byId = id => document.getElementById(id);
  const cases = [...document.querySelectorAll("[data-frame]")];
  const url = new URL(location.href);
  const zh = url.searchParams.get("lang") === "zh";
  const text = (en, cn) => zh ? cn : en;

  if (zh) {
    document.documentElement.lang = "zh-Hans";
    document.title = "1550-raw 与社区 ComfyUI INT8 同帧对比 · TaoMate-RefVSR";
    document.querySelectorAll("[data-zh]").forEach(el => el.textContent = el.dataset.zh);
    document.querySelectorAll("[data-zh-label]").forEach(el => el.setAttribute("aria-label", el.dataset.zhLabel));
    const language = byId("language");
    language.textContent = "English";
    language.lang = language.hreflang = "en";
    byId("ink-frame").href = "?lang=zh&frame=E033#compare";
  }

  const notes = {
    A024: text(byId("note").textContent,
      "两版都能看清净含量 24 g 和批号 LOT G07 / 02。茶盒转向侧面时，两版的小字都短暂变糊。"),
    B024: text("The egret’s overlapping feathers look similar. Zoom in to see subtle differences in the stitching and the dark blue weave.",
      "白鹭翅羽的层次接近。放大看，针脚走向和深蓝色布纹略有差异。"),
    C060: text("The crescent, strap and stitches along the wing look similar. Individual blue felt fibers follow slightly different paths.",
      "月牙、背带和翅缘缝线接近，蓝色绒毛的细丝排列略有不同。"),
    D108: text("Both show “T-08 / 036” here. In an earlier frame (F024), both versions distorted the number.",
      "此处两版都能读出 T-08 / 036。更早的 F024 中，两版的编号都出现了变形。"),
    E096: text("On the red bottle, both versions show “30 mL” and “LOT B09 / 26”. Compare the fine lines in the waves above them.",
      "红瓶标签上的 30 mL 和 LOT B09 / 26 在两版中都清晰可读。还可以对比上方波浪的细线。"),
    E033: text("On the moving blue bottle, the letters in “INK” are fainter and less distinct in the community output.",
      "蓝瓶移动时，社区版 INK 的笔画比原版更淡，字母轮廓也更模糊。")
  };

  const base = byId("base");
  const int8 = byId("int8");
  const zoom = byId("zoom");
  const notice = byId("notice");
  const split = byId("split");
  const stage = byId("stage");
  const dialog = byId("detail");

  function refreshLanguageLink() {
    const next = new URL(location.href);
    if (zh) next.searchParams.delete("lang");
    else next.searchParams.set("lang", "zh");
    byId("language").href = next.href;
  }

  // Keep the stage covered until both images are from the selected frame.
  function checkPair() {
    const ready = base.complete && int8.complete;
    const valid = ready && base.naturalWidth && int8.naturalWidth;
    notice.hidden = Boolean(valid);
    zoom.disabled = split.disabled = !valid;
    if (valid) return;
    notice.textContent = ready
      ? text("Couldn’t load this pair. Reload the page to retry.", "图片加载失败，请刷新重试。")
      : text("Loading both crops…", "正在加载两张局部图…");
  }

  function select(button) {
    const key = button.dataset.frame;
    const frame = key.slice(1);
    const title = button.querySelector("b").textContent + " · F" + frame;
    cases.forEach(item => item.setAttribute("aria-pressed", item === button));
    byId("stamp").textContent = "F" + frame + " · " + (Number(frame) / 24).toFixed(2) + " s";
    byId("note").textContent = notes[key];
    byId("detail-title").textContent = title;
    for (const image of [base, int8]) {
      const src = "./media/" + key + "-" + image.id + ".png";
      const link = byId(image.id + "-link");
      link.href = src;
      image.alt = title + " · " + link.querySelector("span").textContent;
      if (image.getAttribute("src") !== src) image.src = src;
    }
    // Start clear of the lettering under inspection.
    split.value = button.dataset.split || 50;
    drawSplit();
    checkPair();
  }

  for (const image of [base, int8]) {
    image.addEventListener("load", checkPair);
    image.addEventListener("error", checkPair);
  }

  cases.forEach(button => button.addEventListener("click", () => {
    select(button);
    const current = new URL(location.href);
    current.searchParams.set("frame", button.dataset.frame);
    current.hash = "compare";
    if (location.protocol !== "file:") history.replaceState(null, "", current);
    refreshLanguageLink();
  }));
  window.addEventListener("hashchange", refreshLanguageLink);

  const pair = byId("pair");
  const wipe = byId("wipe");
  function setMode(drag) {
    byId("viewer").classList.toggle("wiping", drag);
    split.hidden = stage.querySelector(".divider").hidden = !drag;
    pair.setAttribute("aria-pressed", !drag);
    wipe.setAttribute("aria-pressed", drag);
  }
  function drawSplit() {
    stage.style.setProperty("--pos", split.value + "%");
    split.setAttribute("aria-valuetext", split.value + "% 1550-raw");
  }
  split.addEventListener("input", drawSplit);
  pair.addEventListener("click", () => setMode(false));
  wipe.addEventListener("click", () => setMode(true));

  const layers = document.querySelectorAll("[data-layer]");
  function showLayer(id) {
    layers.forEach(button => {
      const active = button.dataset.layer === id;
      button.setAttribute("aria-pressed", active);
      byId("detail-" + button.dataset.layer).hidden = !active;
    });
  }
  layers.forEach(button => button.addEventListener("click", () => showLayer(button.dataset.layer)));
  zoom.addEventListener("click", () => {
    for (const image of [base, int8]) {
      const enlarged = byId("detail-" + image.id);
      enlarged.src = image.src;
      enlarged.alt = image.alt;
    }
    showLayer("base");
    dialog.showModal();
    const pan = byId("pan");
    pan.scrollLeft = (pan.scrollWidth - pan.clientWidth) / 2;
    pan.scrollTop = (pan.scrollHeight - pan.clientHeight) / 2;
  });
  byId("close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    if (event.target === dialog) dialog.close();
  });

  byId("ink-frame").addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const ink = document.querySelector('[data-frame="E033"]');
    ink.click();
    ink.focus({ preventScroll: true });
    byId("compare").scrollIntoView();
  });

  // Keep controls below the moving letters on small screens.
  const movie = byId("movie");
  const play = byId("play");
  function reflectPlayback() {
    play.classList.toggle("playing", !movie.paused);
    play.textContent = movie.paused ? text("Play loop", "循环播放") : text("Pause", "暂停");
  }
  movie.controls = false;
  byId("poster").hidden = play.hidden = false;
  movie.addEventListener("playing", () => byId("poster").hidden = true);
  movie.addEventListener("play", reflectPlayback);
  movie.addEventListener("pause", reflectPlayback);
  play.addEventListener("click", async () => {
    if (!movie.paused) return movie.pause();
    try {
      await movie.play();
    } catch (error) {
      if (error.name === "AbortError") return;
      play.textContent = text("Retry playback", "重试播放");
      play.classList.remove("playing");
    }
  });

  setMode(matchMedia("(max-width: 730px)").matches);
  select(cases.find(button => button.dataset.frame === url.searchParams.get("frame")) || cases[0]);
  refreshLanguageLink();
})();
