'use strict';

const find = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const params = new URLSearchParams(location.search);
const zh = params.get('lang') === 'zh';
const language = find('#language');

if (zh) {
  document.documentElement.lang = 'zh-CN';
  for (const node of all('[data-zh]')) node.textContent = node.dataset.zh;
  for (const node of all('[data-zh-label]')) node.setAttribute('aria-label', node.dataset.zhLabel);
  document.title = find('h1').textContent + ' · TaoMate-RefVSR';
  language.textContent = 'English';
  language.lang = 'en';
}

const video = find('video');
const fps = Number(video.dataset.fps);
const play = find('#play');
const timeline = find('#timeline');
const frame = find('#frame');
const previous = find('#previous');
const next = find('#next');
const views = all('[data-view]');
const sizes = all('[data-size]');
const files = all('[data-file]').map(link => [link, link.getAttribute('href')]);
let count = 0;
let index = 0;
let resume = false;

function mark(buttons, selected) {
  for (const button of buttons) button.setAttribute('aria-pressed', String(button === selected));
}

for (const button of views) {
  button.addEventListener('click', () => {
    mark(views, button);
    find('#stage').dataset.view = button.dataset.view;
  });
}

// The two comparison MP4s share one constant frame rate and timeline.
function showFrame(n) {
  if (!count) return;
  index = Math.max(0, Math.min(count - 1, n));
  frame.textContent = zh ? `第 ${index + 1} / ${count} 帧` : `Frame ${index + 1} / ${count}`;
  timeline.value = index + 1;
  timeline.setAttribute('aria-valuetext', frame.textContent);
  previous.disabled = index === 0;
  next.disabled = index === count - 1;
}

function seek(n) {
  video.pause();
  showFrame(n);
  // Seek inside the frame, avoiding the rounding boundary between two frames.
  video.currentTime = (index + 0.25) / fps;
}

function updatePlay() {
  play.classList.toggle('playing', !video.paused);
  const label = video.paused ? (zh ? '播放' : 'Play') : (zh ? '暂停' : 'Pause');
  play.setAttribute('aria-label', label);
}

function togglePlay() {
  if (video.paused) video.play().catch(() => { video.controls = true; });
  else video.pause();
}

play.addEventListener('click', togglePlay);
video.addEventListener('click', () => { if (!video.controls) togglePlay(); });
video.addEventListener('play', updatePlay);
video.addEventListener('pause', updatePlay);
timeline.addEventListener('input', () => seek(Number(timeline.value) - 1));
previous.addEventListener('click', () => seek(index - 1));
next.addEventListener('click', () => seek(index + 1));

function clock() {
  if (!video.seeking) showFrame(Math.floor(video.currentTime * fps + 0.0001));
}
video.addEventListener('seeked', clock);
video.addEventListener('ended', clock);
if (video.requestVideoFrameCallback) {
  const onFrame = (_, { mediaTime }) => {
    if (!video.seeking) showFrame(Math.round(mediaTime * fps));
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  video.addEventListener('timeupdate', clock);
  video.addEventListener('pause', clock);
}

function ready() {
  count = Math.round(video.duration * fps);
  if (!Number.isFinite(count) || count < 1) return;
  // Keep the small print clear of the browser's overlay when paused.
  video.controls = false;
  timeline.max = count;
  find('.tools').hidden = false;
  updatePlay();
  showFrame(index);
  if (index > 0) video.currentTime = (index + 0.25) / fps;
  if (resume) video.play().catch(() => {});
  resume = false;
}

function error() {
  find('#error').hidden = false;
  find('.tools').hidden = true;
  video.controls = true;
}
video.addEventListener('loadedmetadata', ready);
video.addEventListener('error', error);

function setSize(button) {
  mark(sizes, button);
  const small = button.dataset.size === '480';
  const directory = small ? '480/' : '';
  find('#dimensions').textContent = button.dataset.dimensions;
  for (const [link, file] of files) link.setAttribute('href', directory + file);
  find('#file-size').textContent = '· ' + button.dataset.size + 'p';
  if (small) params.set('size', '480');
  else params.delete('size');
  const alternate = new URLSearchParams(params);
  if (zh) alternate.delete('lang');
  else alternate.set('lang', 'zh');
  language.href = '?' + alternate.toString();
  if (video.getAttribute('src') === directory + 'comparison.mp4') return;
  if (count) resume = !video.paused;
  count = 0;
  find('.tools').hidden = true;
  video.controls = true;
  find('#error').hidden = true;
  video.poster = directory + 'poster.jpg';
  video.src = directory + 'comparison.mp4';
}

for (const button of sizes) {
  button.addEventListener('click', () => {
    setSize(button);
    if (location.protocol === 'https:' || location.protocol === 'http:') {
      const search = params.size ? '?' + params.toString() : '';
      history.replaceState(null, '', location.pathname + search + location.hash);
    }
  });
}
setSize(find(params.get('size') === '480' ? '[data-size="480"]' : '[data-size="768"]'));
if (video.readyState >= 1) ready();
if (video.error) error();
find('.resolution').hidden = false;
