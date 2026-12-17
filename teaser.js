'use strict';

(() => {
  const get = id => document.getElementById(id);
  const news = get('community');
  const language = news.querySelector('.news-language');
  function showNews(lang) {
    for (const copy of news.querySelectorAll('div[lang]')) copy.hidden = copy.lang !== lang;
    language.lang = lang === 'en' ? 'zh' : 'en';
    language.textContent = lang === 'en' ? '中文' : 'English';
  }
  showNews(new URLSearchParams(location.search).get('lang') === 'zh' ? 'zh' : 'en');
  language.addEventListener('click', () => {
    const url = new URL(location.href);
    url.searchParams.set('lang', language.lang);
    history.replaceState(history.state, '', url);
    showNews(language.lang);
  });
  language.hidden = false;

  const lightbox = get('teaserLightbox');
  const zoom = get('teaserZoom');
  const large = get('teaserLargeImage');
  const overview = get('teaserOverview');
  const figure = overview.closest('.project-figure');
  const cover = overview.querySelector('picture img');
  const featuredCases = ['terracotta-handwash', 'brick-pattern-lr64'];
  const figureTitle = 'TaoMate-RefVSR: Reference-Based Two-Step Video Super-Resolution';

  function openCustom(src, alt, title) {
    if (lightbox.open) lightbox.close();
    large.src = src;
    large.alt = alt || '';
    get('teaserImageTitle').textContent = title || figureTitle;
    lightbox.classList.remove('actual-size');
    zoom.setAttribute('aria-pressed', 'false');
    lightbox.showModal();
    lightbox.querySelector('.lightbox-scroll').scrollTo(0, 0);
  }
  window.openProjectLightbox = openCustom;

  function viewOverview() {
    if (figure.hidden || lightbox.open) return;
    if (!cover.currentSrc) {
      cover.addEventListener('load', viewOverview, {once: true});
      return;
    }
    openCustom(cover.currentSrc, cover.alt, figureTitle);
  }

  function syncVisibility() {
    const hidden = window.H3TeaserHidden;
    if (!hidden) return;
    figure.hidden = featuredCases.some(id => hidden.has(id));
    if (figure.hidden && lightbox.open) lightbox.close();
  }

  overview.addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    viewOverview();
  });
  zoom.addEventListener('click', () => {
    zoom.setAttribute('aria-pressed', String(lightbox.classList.toggle('actual-size')));
  });
  get('teaserClose').addEventListener('click', () => lightbox.close());
  lightbox.addEventListener('click', event => { if (event.target === lightbox) lightbox.close(); });
  lightbox.addEventListener('close', () => {
    if (location.hash === '#teaser') history.replaceState(null, '', location.pathname + location.search);
  });
  function openTeaserLink() {
    if (location.hash === '#teaser') viewOverview();
  }
  window.addEventListener('hashchange', openTeaserLink);
  window.addEventListener('h3visibilitychange', syncVisibility);
  syncVisibility();
  openTeaserLink();
})();
