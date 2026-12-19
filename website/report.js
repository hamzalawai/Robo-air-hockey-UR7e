'use strict';

const menu = document.querySelector('#menu');
const sections = document.querySelector('#sections');
const navbar = document.querySelector('.nav');

function setMenu(open) {
  menu.setAttribute('aria-expanded', String(open));
  sections.classList.toggle('open', open);
}

menu.hidden = false;
menu.addEventListener('click', event => {
  const open = !sections.classList.contains('open');
  setMenu(open);
  if (open && event.detail === 0) sections.querySelector('a').focus();
});
document.addEventListener('click', event => {
  if (!menu.contains(event.target)) setMenu(false);
});
navbar.addEventListener('keydown', event => {
  if (event.key === 'Escape' && sections.classList.contains('open')) {
    setMenu(false);
    menu.focus();
  }
});
navbar.addEventListener('focusout', event => {
  if (!navbar.contains(event.relatedTarget)) setMenu(false);
});

// Derive each chapter's links from its headings so edits stay in one place.
const chapters = [...sections.querySelectorAll('a')].map(link => {
  const section = document.querySelector(link.hash);
  const chapter = section.querySelector('.chapter');
  const nav = document.createElement('nav');
  nav.setAttribute('aria-label', chapter.querySelector('h2').textContent + ' subsections');
  const items = [...section.querySelectorAll('.chapter-body > h3[id], .part[id]')].map(target => {
    const heading = target.querySelector('h3') || target;
    const anchor = document.createElement('a');
    anchor.href = '#' + target.id;
    anchor.textContent = heading.textContent.replace(/^\d+\.\d+\s+/, '');
    nav.append(anchor);
    return { target, link: anchor };
  });
  if (items.length) chapter.append(nav);
  return { target: section, link, items };
});

let activeSection, activeItem;
function markCurrent(previous, current) {
  if (current !== previous) {
    previous?.link.removeAttribute('aria-current');
    current?.link.setAttribute('aria-current', 'location');
  }
  return current;
}
function trackReading() {
  const boundary = navbar.offsetHeight + Math.min(innerHeight / 4, 180);
  const reached = item => item.target.getBoundingClientRect().top <= boundary;
  const chapter = chapters.findLast(reached);
  activeSection = markCurrent(activeSection, chapter);
  const length = Math.max(1, document.documentElement.scrollHeight - innerHeight);
  const atEnd = scrollY >= length - 1;
  navbar.style.setProperty('--progress', Math.min(100, Math.max(0, 100 * scrollY / length)) + '%');
  navbar.style.setProperty('--show-puck', scrollY > 0 ? 1 : 0);
  const items = chapter?.items || [];
  const destination = items.find(item => item.link.hash === location.hash);
  const endItem = destination && destination.target.getBoundingClientRect().top > boundary
    ? destination : items.at(-1);
  activeItem = markCurrent(activeItem, atEnd ? endItem : items.findLast(reached) || items[0]);
}
window.addEventListener('scroll', trackReading, { passive: true });
window.addEventListener('resize', trackReading);
window.addEventListener('hashchange', trackReading);
window.addEventListener('load', trackReading);
trackReading();

// Use the printed results as the data source for the two independent chart scales.
for (const value of document.querySelectorAll('.benchmarks .num')) {
  value.parentElement.style.setProperty('--value', parseFloat(value.textContent));
}

// The hero link also works without JavaScript, taking readers to the inline video.
const viewer = document.querySelector('#viewer');
const body = viewer.querySelector('.viewer-body');
const watch = document.querySelector('#watch');
const demo = document.querySelector('#offense');
const inlinePlayer = demo.parentElement;

function showMedia(title, media) {
  viewer.querySelector('h2').textContent = title;
  body.append(media);
  viewer.showModal();
}
viewer.querySelector('.close').addEventListener('click', () => viewer.close());
viewer.addEventListener('click', event => {
  if (event.target === viewer) viewer.close();
});
viewer.addEventListener('close', () => {
  if (body.contains(demo)) {
    demo.pause();
    inlinePlayer.append(demo);
  }
  body.replaceChildren();
});
watch.addEventListener('click', event => {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  showMedia('Robot Air Hockey · Offense demo', demo);
  demo.play().catch(() => { /* Native controls remain available. */ });
});

for (const image of document.querySelectorAll('figure > img')) {
  const button = document.createElement('button');
  button.className = 'enlarge';
  button.setAttribute('aria-label', 'Enlarge figure: ' + image.alt);
  image.replaceWith(button);
  button.append(image);
  button.addEventListener('click', () => {
    const title = button.closest('.part')?.querySelector('h3').textContent || image.alt;
    showMedia(title, image.cloneNode());
  });
}
