'use strict';

const $ = (id) => document.getElementById(id);
// The link is the identity: /<name> is that person's study, /admin the statistics page.
const LINK = location.pathname.split('/')[1].toLowerCase();
const IS_ADMIN = LINK === 'admin';
const API = IS_ADMIN ? '/api/admin' : `/api/u/${LINK}`;
const VIEWS = ['login', 'nolink', 'home', 'tour', 'card', 'play', 'loading', 'done', 'admin'];
const SPEEDS = [1, 1.5, 2];

let me = null; // latest /api/me payload: the single source of truth
let view = null; // 'home' | 'tour' | 'card' | null (follow the study flow)
let chosenBlock = null; // a task picked on the welcome page (only while no task is open)
let tourIndex = 0;
let busy = false;
let busyTimer = null;
let roundKey = null; // identifies the rendered round, to reset per-round UI state
let lastTurn = -1;
let selected = { choice: null, steps: null, point: null, camera: null, preview: null, checking: false, error: '' };
let revision = 0;
let imagesReady = false;
let freshFeedback = false;
let hintsOn = localStorage.getItem('study-hints') !== 'off';
// "<round>:<turn>" keys whose newest video (the demo, or the last action's replay) has played to its end
const watched = new Set(JSON.parse(sessionStorage.getItem('study-watched') || '[]'));
function newestSegment(current) {
  const segments = current && current.timeline ? current.timeline.segments : [];
  return segments.find((segment) => segment.turn === current.turn) || null;  // none if that action had no motion
}
function watchKey(current) { return `${roundKey}:${current.turn}`; }

// ---------------------------------------------------------------- helpers
function show(name) {
  const changed = VIEWS.some((item) => item === name && $('view-' + item).hidden);
  for (const item of VIEWS) $('view-' + item).hidden = item !== name;
  $('shell').hidden = name === 'login' || name === 'nolink';
  if (changed) window.scrollTo(0, 0);
}

function toast(text, tone = '') {
  const box = $('toast');
  box.textContent = text;
  box.className = 'toast ' + tone;
  box.hidden = !text;
  clearTimeout(toast.timer);
  if (text) toast.timer = setTimeout(() => { box.hidden = true; }, tone === 'warn' ? 9000 : 5000);
}

function element(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key.startsWith('on')) node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function sentence(text) {
  text = String(text || '').trim();
  return text ? text[0].toUpperCase() + text.slice(1) : '';
}

function clock(seconds) {
  seconds = Math.max(0, Math.floor(seconds));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(API + path, { credentials: 'same-origin', ...options });
  } catch {
    throw new Error('Cannot reach the study server. Check your connection and try again.');
  }
  let data = {};
  try { data = await response.json(); } catch { /* not JSON */ }
  if (response.status === 401 && path !== '/login') {  // only the statistics page signs in
    me = null;
    show('login');
    $('password').focus();
  }
  if (!response.ok) {
    throw Object.assign(new Error(data.error || 'Something went wrong. Please try again.'),
      { status: response.status, crashed: Boolean(data.crashed) });
  }
  return data;
}

// Long calls (setting up a round, robot actions) answer {pending: true} every ~20 s until done.
async function act(path, body) {
  let data = await api(path, body);
  while (data.pending) data = await api('/wait', {});
  return data;
}

async function refresh() {
  try {
    me = await api('/me');
  } catch (error) {
    if (error.status === 404) noLink(error.message);
    else if (error.status !== 401) toast(error.message, 'warn');
    return;
  }
  render();
  if (me.pending) await waitForPending();
}

function noLink(text) {
  $('nolink-text').textContent = text;
  show('nolink');
}

async function waitForPending() {
  setBusy(true, 'The robot is still working…');
  try {
    me = await act('/wait', {});
  } catch (error) {
    failed(error);
  } finally {
    setBusy(false);
  }
  render();
}

function failed(error) {
  if (error.status === 401) return;
  toast(error.message, 'warn');
  if (error.crashed || error.status === 409) refresh();
}

// ---------------------------------------------------------------- flow
function render() {
  if (!me) return;
  $('user-name').textContent = me.user;
  $('sign-out').hidden = !me.admin;
  document.body.classList.toggle('is-admin', Boolean(me.admin));
  if (me.admin) return renderAdmin();
  renderProgress();
  const active = me.active;
  if (view === 'tour') return renderTour();
  if (view === 'home') return renderHome();
  if (active && active.state) return renderPlay();
  if (active || me.pending) return showLoading();
  if (!me.intro_done) return renderHome();
  if (me.finished) return renderDone();
  if (me.next) return renderCard(me.next);  // a started task must be finished first
  const chosen = view === 'card' && me.choices.find((step) => step.block === chosenBlock);
  return chosen ? renderCard(chosen) : renderHome();  // otherwise: choose any task
}

function currentStep() { return me.active ? me.active.step : me.next; }

function renderProgress() {
  const step = currentStep();
  let done = me.overview.finished_rounds, total = me.overview.total_rounds, label = 'episodes';
  if (step && step.kind !== 'test') {  // during a task's tutorial: its two training episodes
    const block = me.overview.blocks[step.block];
    done = Number(block.guided) + Number(block.practice);
    total = 2;
    label = 'tutorial episodes';
  }
  $('meter-fill').style.width = `${total ? (100 * done) / total : 0}%`;
  $('progress-text').textContent = `${done} of ${total} ${label} done`;
}

// Where you are in the current task: ① Guided → ② Practice → ③ Testing k/n
function renderSteps(list, step) {
  const block = me.overview.blocks[step.block];
  const items = [
    ['guided', 'Guided', block.guided], ['practice', 'Practice', block.practice],
    ['test', `Testing ${Math.min(block.finished, block.rounds)}/${block.rounds}`, block.finished >= block.rounds],
  ];
  list.replaceChildren(...items.map(([kind, label, passed], index) => {
    const current = step.kind === kind && !passed;
    const retry = current && kind !== 'test' && step.attempt > 1 ? ` · try ${step.attempt}` : '';
    return element('li', { class: passed ? 'done' : current ? 'current' : '', 'aria-current': current ? 'step' : 'false' },
      element('b', { text: passed ? '✓' : String(index + 1) }), element('span', { text: label + retry }));
  }));
}

function roundsPhrase() {
  const counts = [...new Set(me.overview.blocks.map((block) => block.rounds))].sort((a, b) => a - b);
  return counts.length === 1 ? String(counts[0]) : counts.length === 2 && counts[1] === counts[0] + 1 ?
    `${counts[0]} or ${counts[1]}` : `${counts[0]} to ${counts[counts.length - 1]}`;
}

function stepTitle(step) {
  return step.card ? step.card.title : step.task;
}

// Game-style level icons for the task map: closed lock (upcoming), open lock (current), star (finished).
const ICONS = {
  locked: '<rect x="5" y="11" width="14" height="10" rx="2.5"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
  open: '<rect x="5" y="11" width="14" height="10" rx="2.5"/><path d="M8 11V8a4 4 0 0 1 7.7-1.5"/>',
  done: '<path d="M12 3.5l2.6 5.3 5.9.9-4.3 4.1 1 5.8-5.2-2.8-5.2 2.8 1-5.8-4.3-4.1 5.9-.9z"/>',
};
function levelIcon(kind) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.innerHTML = ICONS[kind]; // static markup above
  return svg;
}

function renderHome() {
  show('home');
  const next = me.next;
  if (!me.intro_done) {
    $('home-title').textContent = `Hi ${me.user}!`;
    $('home-lead').textContent = `Guide a robot arm through ${me.overview.blocks.length} tasks.`;
    $('home-continue').textContent = 'Start the tour';
    $('home-continue').hidden = false;
  } else {
    $('home-title').textContent = next ? `Next: ${stepTitle(next)}` : me.finished ? 'All done' : 'Choose a task';
    $('home-lead').textContent = me.finished ? 'Thank you for taking part!' : '';
    $('home-continue').hidden = !next && !me.active;
    $('home-continue').textContent = me.active ? 'Back to your round' : next ? 'Continue' : 'See summary';
  }
  $('tasks-title').textContent = `Your ${me.overview.blocks.length} tasks`;
  const current = next ? next.block : -1;
  const choosable = new Set(me.intro_done ? me.choices.map((step) => step.block) : []);
  const order = me.overview.blocks.map((block, index) => ({ block, index }))
    .sort((a, b) => (a.block.order ?? a.index) - (b.block.order ?? b.index));
  const groups = SUITES.map(([suite, name]) => [name, order.filter((item) => item.block.suite === suite)])
    .filter(([, items]) => items.length);
  const rest = order.filter((item) => !SUITES.some(([suite]) => suite === item.block.suite));
  if (rest.length) groups.push(['Other', rest]);
  let number = 0;
  $('task-map').replaceChildren(...groups.map(([name, items]) => element('section', { class: 'suite' },
    element('h3', { text: name }),
    element('ol', { class: 'task-map' }, ...items.map(({ block, index }) => taskTile(block, index, ++number, current, choosable, next))))));
}

const SUITES = [['counting', 'Counting'], ['permanence', 'Permanence'], ['reference', 'Reference'], ['imitation', 'Imitation']];

// The number a task has on the welcome page (grouped by suite), so the card and round header agree.
function taskNumber(block) {
  const blocks = (me && me.overview && me.overview.blocks) || [];
  const suite = (item) => { const at = SUITES.findIndex(([name]) => name === item.suite); return at < 0 ? SUITES.length : at; };
  const order = blocks.map((item, index) => ({ item, index }))
    .sort((a, b) => suite(a.item) - suite(b.item) || (a.item.order ?? a.index) - (b.item.order ?? b.index));
  const position = order.findIndex(({ index }) => index === block);
  return position < 0 ? block + 1 : position + 1;
}

function taskTile(block, index, number, current, choosable, next) {
    const complete = block.finished >= block.rounds;
    const state = complete ? 'complete' : index === current ? 'current' : choosable.has(index) ? 'available' : 'locked';
    const status = complete ? 'Cleared' : state === 'current' ?
      (block.finished ? `${block.finished} of ${block.rounds} done` : 'In progress') : `${block.rounds} testing episodes`;
    const title = state === 'locked' && next ? `Finish ${stepTitle(next)} first` : '';
    const tile = element(state === 'available' || state === 'current' ? 'button' : 'li', { class: state, title,
      type: 'button', onclick: state === 'available' ? () => { chosenBlock = index; view = 'card'; render(); } :
        state === 'current' ? () => { view = null; render(); } : null },
      element('span', { class: 'n' }, levelIcon(complete ? 'done' : state === 'locked' ? 'locked' : 'open')),
      element('span', { class: 't' }, element('small', { text: `Task ${number}` }), block.title),
      element('span', { class: 's', text: status }));
    return tile.tagName === 'LI' ? tile : element('li', { class: 'tile-slot' }, tile);
}

$('home-continue').onclick = () => {
  view = me.intro_done ? null : 'tour';
  tourIndex = 0;
  render();
};
$('go-home').onclick = () => { if (me) { view = 'home'; render(); } };

// ---------------------------------------------------------------- tour
const TOUR = [
  { focus: 'all', title: 'You control the robot with subgoals', html:
    '<p>Each action is a short subgoal, like “pick up the cube”. The robot carries it out.</p>' },
  { focus: 'goal', title: 'Read the task goal', html: '<p>It says what to do. Many tasks test your memory.</p>' },
  { focus: 'look', title: 'Look back', html: '<p>Replay the video demo (red frame) and your past actions.</p>' },
  { focus: 'now', title: 'Right now', html: '<p>The current front-view and wrist-view camera images.</p>' },
  { focus: 'move', title: 'Your action', html:
    '<p>Choose an action, click the object in either camera view if needed, then press <strong>Run</strong>.</p>' },
  { focus: 'all', title: 'Each task', html: '<p>A guided round, a practice round, then {rounds} testing episodes.</p>' },
];

function renderTour() {
  show('tour');
  const slide = TOUR[tourIndex];
  $('tour-mock').dataset.focus = slide.focus;
  $('tour-title').textContent = slide.title;
  $('tour-copy').innerHTML = slide.html.replace('{rounds}', roundsPhrase()); // static copy defined above
  $('tour-dots').replaceChildren(...TOUR.map((_, index) => element('i', { class: index <= tourIndex ? 'on' : '' })));
  $('tour-back').disabled = tourIndex === 0;
  const last = tourIndex === TOUR.length - 1;
  $('tour-next').textContent = last ? 'Choose a task' : 'Next';
  $('tour-title').focus();
}

$('tour-back').onclick = () => { tourIndex = Math.max(0, tourIndex - 1); renderTour(); };
$('tour-next').onclick = async () => {
  if (tourIndex < TOUR.length - 1) { tourIndex++; return renderTour(); }
  if (!me.intro_done) {
    try { me = await api('/intro', {}); } catch (error) { return failed(error); }
  }
  view = null;
  render();
};

// ---------------------------------------------------------------- task card
function fillCard(card, prefix) {
  $(prefix + '-tips').replaceChildren(...card.tips.map((tip) => element('li', { text: tip })));
  $(prefix + '-actions').replaceChildren(...card.actions.map((item) => element('li', {},
    element('strong', {}, item.label, element('span', { class: 'tag ' + (item.needs_click ? 'click' : 'noclick'),
      text: item.needs_click ? 'click a target' : 'no click' })),
    element('span', { text: item.help }))));
}

function renderCard(step) {
  show('card');
  const card = step.card;
  $('card-eyebrow').replaceChildren(element('span', { class: 'unlocked' }, levelIcon('open')),
    `Task ${taskNumber(step.block)} of ${step.blocks}`);
  $('card-title').textContent = card.title;
  $('card-summary').textContent = card.summary;
  renderSteps($('card-steps'), step);
  $('card-start').textContent = `Start ${roundName(step)}`;
  $('card-start').dataset.block = String(step.block);
  $('card-back').hidden = Boolean(me.next);  // a started task cannot be swapped
  $('card-title').focus();
}

function roundName(step) {
  return step.kind === 'guided' ? 'the guided round' : step.kind === 'practice' ? 'the practice round' :
    `testing episode ${step.round} of ${step.rounds}`;
}

$('card-start').onclick = () => startRound(Number($('card-start').dataset.block));
$('card-back').onclick = () => { chosenBlock = null; view = 'home'; render(); };

function showLoading(step = me && me.active ? me.active.step : me && me.next) {
  show('loading');
  $('loading-title').textContent = step ? `Setting up ${roundName(step)}…` : 'Setting up the robot…';
}

async function startRound(block = me.next ? me.next.block : null) {
  showLoading(me.next || (me.choices || []).find((step) => step.block === block));
  try {
    me = await act('/start', block === null ? {} : { block });
  } catch (error) {
    failed(error);
    await refresh();
    return;
  }
  view = null;
  chosenBlock = null;
  render();
}

function renderDone() {
  show('done');
}

// ---------------------------------------------------------------- cameras
const cameras = {};
for (const camera of ['front', 'wrist']) {
  const img = element('img', { alt: camera === 'front' ? 'Front-view camera, right now' : 'Wrist-view camera, right now', draggable: 'false' });
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  const hintSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('aria-hidden', 'true');
  hintSvg.setAttribute('aria-hidden', 'true');
  const marker = element('span', { class: 'marker', hidden: '' });
  const photo = element('div', { class: 'photo' }, img, hintSvg, svg, marker);
  photo.addEventListener('click', (event) => pick(camera, event));
  $('cameras').append(element('figure', { class: 'camera' },
    element('figcaption', {}, camera === 'front' ? 'Front-view camera' : 'Wrist-view camera',
      ), photo));
  cameras[camera] = { img, svg, hintSvg, marker, photo };
}

// ---------------------------------------------------------------- look-back timeline player
const video = $('tl-video');
const player = { timeline: null, url: null, frame: 0, dragging: false, pendingFrame: null, playOnLoad: false, items: [] };

const DEFAULT_SPEED = 1;
video.playbackRate = video.defaultPlaybackRate = DEFAULT_SPEED;
for (const rate of SPEEDS) {
  $('tl-speed').append(element('button', {
    type: 'button', 'aria-pressed': String(rate === DEFAULT_SPEED), 'aria-label': `Play at ${rate} times speed`, text: `${rate}×`,
    onclick: () => {
      video.playbackRate = video.defaultPlaybackRate = rate;
      for (const button of $('tl-speed').children) button.setAttribute('aria-pressed', String(button.textContent === `${rate}×`));
    },
  }));
}

function totalFrames() { return player.timeline ? player.timeline.frames : 0; }
function fps() { return player.timeline ? player.timeline.fps : 20; }
function segmentAt(frame) {
  const segments = player.timeline ? player.timeline.segments : [];
  return segments.findIndex((segment) => frame >= segment.start && frame < segment.start + segment.frames);
}

function setFrame(frame, seek) {
  const total = totalFrames();
  if (!total) return;
  frame = Math.max(0, Math.min(total - 1, Math.round(frame)));
  player.frame = frame;
  if (seek) {
    if (video.readyState >= 1) video.currentTime = (frame + 0.5) / fps();
    else player.pendingFrame = frame;
  }
  $('tl-head').style.left = `${total > 1 ? (100 * frame) / (total - 1) : 0}%`;
  $('tl-bar').setAttribute('aria-valuenow', String(frame));
  const index = segmentAt(frame);
  const segment = index >= 0 ? player.timeline.segments[index] : null;
  const demo = Boolean(segment && segment.kind === 'demo');
  const current = me && me.active && me.active.state;
  const newest = current && newestSegment(current);
  if (newest && segment && segment.turn === newest.turn && frame >= newest.start + newest.frames - 2 &&
      !watched.has(watchKey(current))) {
    watched.add(watchKey(current));
    sessionStorage.setItem('study-watched', JSON.stringify([...watched].slice(-200)));
    updateCameras(current);  // "Right now" catches up with the video
    coach();  // the hint moves on from the video to the next action
    paintMove();
  }
  $('tl-frame').classList.toggle('in-demo', demo);
  $('tl-badge').hidden = !demo;
  $('tl-bar').setAttribute('aria-valuetext', segment ? `${demo ? 'Video demo' : `Action ${segment.turn}`}, ${clock(frame / fps())}` : '');
  [...$('tl-segments').children].forEach((span, position) => span.classList.toggle('current', position === index));
  drawClicks(segment);
  for (const item of player.items) {
    const current = Boolean(segment) && item.segment === segment;
    if (item.button.getAttribute('aria-current') !== String(current)) {
      item.button.setAttribute('aria-current', String(current));
      if (current) item.button.scrollIntoView({ block: 'nearest' });
    }
  }
}

// The participant's click for the action being played, drawn where they clicked (front | wrist halves).
function drawClicks(segment) {
  const svg = $('tl-clicks');
  const shown = segment && player.clicks ? player.clicks.get(segment) : null;
  const key = shown ? `${segment.turn}` : '';
  if (svg.dataset.key === key) return;
  svg.dataset.key = key;
  svg.replaceChildren();
  if (!shown) return;
  const width = (video.videoWidth || 512) / 2, height = video.videoHeight || 256;
  svg.setAttribute('viewBox', `0 0 ${2 * width} ${height}`);
  for (const [view, [row, col]] of shown.clicks) {
    const x = (view === 'wrist' ? width : 0) + col + 0.5, y = row + 0.5;
    for (const [cls, radius] of [['ring', 7], ['dot', 4.5]]) {
      const circle = document.createElementNS(svg.namespaceURI, 'circle');
      circle.setAttribute('class', cls);
      circle.setAttribute('cx', x); circle.setAttribute('cy', y); circle.setAttribute('r', radius);
      if (cls === 'dot') circle.setAttribute('fill', shown.color);
      svg.append(circle);
    }
  }
}

function frameFromPointer(event) {
  const bounds = $('tl-bar').getBoundingClientRect();
  return ((event.clientX - bounds.left) / bounds.width) * (totalFrames() - 1);
}

$('tl-bar').addEventListener('pointerdown', (event) => {
  if (!totalFrames()) return;
  player.dragging = true;
  $('tl-bar').setPointerCapture(event.pointerId);
  video.pause();
  setFrame(frameFromPointer(event), true);
});
$('tl-bar').addEventListener('pointermove', (event) => { if (player.dragging) setFrame(frameFromPointer(event), true); });
for (const type of ['pointerup', 'pointercancel']) {
  $('tl-bar').addEventListener(type, () => { player.dragging = false; });
}
$('tl-bar').addEventListener('keydown', (event) => {
  if (!totalFrames()) return;
  const moves = { ArrowLeft: -1, ArrowRight: 1, PageDown: -fps(), PageUp: fps() };
  if (event.key in moves) setFrame(player.frame + moves[event.key] * (event.shiftKey ? 10 : 1), true);
  else if (event.key === 'Home') setFrame(0, true);
  else if (event.key === 'End') setFrame(totalFrames() - 1, true);
  else if (event.key === ' ') togglePlay();
  else return;
  event.preventDefault();
});

function togglePlay() {
  if (!totalFrames()) return;
  if (video.paused) {
    if (player.frame >= totalFrames() - 1) setFrame(0, true);
    video.play().catch(() => {});
  } else video.pause();
}
$('tl-play').onclick = togglePlay;
video.addEventListener('play', () => { $('tl-play').textContent = '❚❚'; $('tl-play').setAttribute('aria-label', 'Pause'); updatePlayShine(); });
video.addEventListener('pause', () => { $('tl-play').textContent = '▶'; $('tl-play').setAttribute('aria-label', 'Play'); updatePlayShine(); });
video.addEventListener('loadedmetadata', () => {
  video.playbackRate = video.defaultPlaybackRate;
  if (player.pendingFrame !== null) {
    const frame = player.pendingFrame;
    player.pendingFrame = null;
    setFrame(frame, true);
  }
  if (player.playOnLoad) { player.playOnLoad = false; video.play().catch(() => {}); }
});
const fromVideo = () => { if (!player.dragging && totalFrames()) setFrame(Math.floor(video.currentTime * fps() + 1e-3), false); };
if ('requestVideoFrameCallback' in video) {
  const tick = () => { fromVideo(); video.requestVideoFrameCallback(tick); };
  video.requestVideoFrameCallback(tick);
}
video.addEventListener('timeupdate', fromVideo);
video.addEventListener('seeked', fromVideo);

// One color per action type (menu order), validated for color-vision deficiencies; helper actions are gray
// and the demo keeps its red. Colors mark the timeline segment and its list entry; labels stay in ink.
const ACTION_COLORS = ['#257de0', '#00b894', '#f2a600', '#6a4ce2', '#008a17'];
const HELPER_COLOR = '#a39689';
const HELPERS = new Set(['wait', 'home']);
function actionColor(current, key) {
  if (HELPERS.has(key)) return HELPER_COLOR;
  const keys = current.actions.map((item) => item.key).filter((item) => !HELPERS.has(item));
  return ACTION_COLORS[Math.max(0, keys.indexOf(key)) % ACTION_COLORS.length];
}

function renderTimeline(current, arrived, newRound) {
  const timeline = current.timeline;
  const changed = (timeline && timeline.url) !== player.url;
  player.timeline = timeline;
  $('tl-empty').hidden = Boolean(timeline);
  video.hidden = !timeline;
  $('tl-play').disabled = !timeline;
  $('tl-bar').setAttribute('aria-disabled', String(!timeline));
  $('tl-bar').setAttribute('aria-valuemax', String(timeline ? timeline.frames - 1 : 0));
  const choiceOf = new Map(current.history.map((item) => [item.turn, item]));
  $('tl-segments').replaceChildren(...(timeline ? timeline.segments.map((segment) => {
    const item = choiceOf.get(segment.turn);
    const span = element('span', { class: segment.kind,
      title: segment.kind === 'demo' ? 'Video demo' : `${segment.turn}. ${sentence(item ? item.label : '')}` });
    span.style.flex = `${segment.frames} 0 0`;
    if (segment.kind === 'action' && item) span.style.background = actionColor(current, item.choice);
    return span;
  }) : []));

  // The list: the demo, then every action (actions without motion are listed but have no video).
  const segments = timeline ? timeline.segments : [];
  const demoSegment = segments.find((segment) => segment.kind === 'demo');
  const rows = [];
  player.items = [];
  const addRow = (cls, badge, label, note, segment, problem, color) => {
    const button = element('button', {
      type: 'button', class: problem ? 'problem' : '', 'aria-current': 'false',
      onclick: () => { if (segment) { setFrame(segment.start, true); video.play().catch(() => {}); } },
    }, element('b', { text: badge }), element('span', { text: label }), element('small', { text: note }));
    if (!segment) button.disabled = true;
    if (color) button.style.setProperty('--action', color);
    rows.push(element('li', { class: cls }, button));
    player.items.push({ button, segment });
  };
  if (demoSegment) addRow('demo', '▶', 'Video demo', '', demoSegment, false);
  player.clicks = new Map();
  for (const item of current.history) {
    const segment = segments.find((piece) => piece.kind === 'action' && piece.turn === item.turn);
    const problem = item.trial_reset ? 'scene reset' : item.action_error ? 'could not do' : '';
    const clicks = Object.entries(item.points || {}).filter(([, point]) => point);
    const where = clicks.map(([view, [row, col]]) => `${view}-view [${row}, ${col}]`).join(' · ');
    addRow('', String(item.turn), sentence(item.label), [problem, where].filter(Boolean).join(' · '), segment,
      item.action_error || item.trial_reset, actionColor(current, item.choice));
    if (segment && clicks.length) player.clicks.set(segment, { clicks, color: actionColor(current, item.choice) });
  }
  $('tl-list').replaceChildren(...rows);

  if (!timeline) {
    player.url = null;
    video.removeAttribute('src');
    video.load();
    return;
  }
  if (changed) {
    player.url = timeline.url;
    // A new round with a demo plays from the start; after an action, jump to that action and play it.
    const newest = arrived ? [...segments].reverse().find((segment) => segment.kind === 'action') : null;
    const start = newest ? newest.start : newRound ? 0 : Math.min(player.frame, timeline.frames - 1);
    player.pendingFrame = start;
    player.playOnLoad = Boolean(newest);  // a new action's replay plays itself; the demo waits for a click
    video.setAttribute('src', timeline.url);
    video.load();
  }
  setFrame(player.pendingFrame ?? player.frame, false);
}

// ---------------------------------------------------------------- play: render
function state() { return me.active.state; }
function menuItem(key) { return state().actions.find((item) => item.key === key); }
function needsClick() { const item = selected.choice && menuItem(selected.choice); return Boolean(item && item.needs_click); }

function resetSelection() {
  revision++;
  selected = { choice: null, steps: null, point: null, camera: null, preview: null, checking: false, error: '' };
  for (const camera of Object.values(cameras)) { camera.svg.replaceChildren(); camera.marker.hidden = true; }
}

// "Right now" follows the video: it switches to the new view only once the newest video (the demo,
// or the replay of the last action) has played to its end. Until then the cameras show the scene before
// that action (or nothing on the first turn), and clicking and Run wait.
let shownState = null;
function camerasWaiting(current) { return Boolean(newestSegment(current)) && !watched.has(watchKey(current)); }

function updateCameras(current) {
  const waiting = camerasWaiting(current);
  const blank = waiting && (current.turn === 0 || !shownState);
  for (const camera of Object.values(cameras)) {
    camera.photo.classList.toggle('empty', blank);  // no text, no dimming: it just updates when the video ends
  }
  if (waiting) { imagesReady = false; return; }
  if (shownState === current) return;
  shownState = current;
  imagesReady = false;
  Promise.all(['front', 'wrist'].map((camera) => {
    cameras[camera].img.src = current.images[camera];
    return cameras[camera].img.decode();
  })).then(() => {
    if (me && me.active && me.active.state === current) { imagesReady = true; renderHint(current); paintMove(); }
  }).catch(() => toast('A camera picture could not be shown. Please reload the page.', 'warn'));
}

function renderPlay() {
  show('play');
  const { step, state: current, result } = me.active;
  const key = me.active.id;  // unique per round, so a reset account never inherits old "watched" marks
  const newRound = key !== roundKey;
  if (newRound) {
    roundKey = key; lastTurn = -1; player.url = null; player.frame = 0;
    // Link reopened in the middle of a round: show the current images at once, without replaying first.
    if (current.turn > 0) watched.add(watchKey(current));
  }
  const turnChanged = current.turn !== lastTurn;
  if (turnChanged) {
    resetSelection();
    freshFeedback = !newRound && current.turn > 0;
  }

  $('task-label').textContent = `Task ${taskNumber(step.block)} of ${step.blocks} · ${step.card.title}`;
  renderSteps($('play-steps'), step);
  $('goal-text').textContent = sentence(current.goal);

  if (newRound) shownState = null;
  updateCameras(current);
  const time = current.time;
  $('time-left').hidden = !time;
  if (time) {
    const share = Math.max(0, Math.min(1, time.limit ? time.remaining / time.limit : 0));
    $('time-fill').style.width = `${share * 100}%`;
    $('time-left').className = 'time-left' + (share < 0.1 ? ' critical' : share < 0.25 ? ' low' : '');
    $('time-text').textContent = `Time left ${Math.round(share * 100)}%`;
  }

  renderTimeline(current, turnChanged && !newRound && current.turn > 0, newRound);
  lastTurn = current.turn;

  $('move-controls').hidden = Boolean(result);
  $('result').hidden = !result;
  if (result) renderResult(step, result, current);
  else renderControls(current, step);
  paintMove();
  updatePlayShine();
  if (turnChanged && newRound) $('goal-text').focus({ preventScroll: true });
}

function renderControls(current, step) {
  const hint = $('first-hint');
  hint.hidden = current.turn !== 0 || Boolean(current.hint && hintsOn) || camerasWaiting(current);
  hint.textContent = 'Watch the video demo first.';
  hint.hidden = hint.hidden || !current.has_demo;
  const helperText = {
    wait: current.wait.kind === 'checkpoint' ? 'Helper action: wait for the next chance to act.' :
      'Helper action: let time pass; the arm stays still.',
    home: 'Helper action: move the arm back for a clearer view.',
  };
  $('actions').replaceChildren(...current.actions.map((item) => element('button', {
    type: 'button', role: 'radio', 'aria-checked': 'false', 'data-key': item.key, class: HELPERS.has(item.key) ? 'helper' : '',
    onclick: () => choose(item.key),
  }, element('span', { text: item.label }), HELPERS.has(item.key) ? element('small', { text: helperText[item.key] }) : null)));
  $('leave').hidden = step.kind !== 'test';
  $('leave').textContent = 'Give up this episode';

  const feedback = $('feedback');
  const last = current.history[current.history.length - 1];
  feedback.hidden = !(freshFeedback && last && (last.action_error || last.trial_reset || last.message));
  if (!feedback.hidden) {
    const label = sentence(last.label);
    feedback.className = 'feedback' + (last.action_error || last.trial_reset ? ' warn' : '');
    feedback.textContent = last.trial_reset ? `The scene was reset for a new try. ${last.message || ''}` :
      last.action_error ? `Could not do “${label}”. ${friendly(last.message)}` :
      `${label}: ${friendly(last.message)}`;
  }
  renderHint(current);
}

function renderHint() { coach(); }

// Procedural hint (guided rounds): the step to do now shines red, with a pop-up message.
// 1 the hinted action button; 2 once chosen, the object's box in the cameras; 3 the Run button.
function hintStage() {
  const current = me && me.active && me.active.state;
  const hint = current && current.hint;
  if (!hint || !hintsOn || busy || me.active.result || $('view-play').hidden) return null;
  if (newestSegment(current) && !watched.has(watchKey(current))) return { stage: 'watch' };  // the video first
  const button = hint.choice && $('actions').querySelector(`[data-key="${hint.choice}"]`);
  if (!button) return { stage: 'info', target: $('move-title'), text: hint.text };
  if (selected.choice !== hint.choice) return { stage: 'action', target: button, text: `Next: ${hint.subgoal}. Choose this action.` };
  const views = Object.keys(hint.boxes || {});
  if (needsClick() && views.length) {
    const inside = selected.point && !selected.checking && selected.preview && insideHint(hint);
    if (!inside) {
      const wrong = selected.point && !selected.checking && !insideHint(hint);
      const both = views.length > 1;
      const only = views[0] === 'front' ? 'the front-view (left image above)' : 'the wrist-view (right image above)';
      return { stage: 'target', view: views.includes('front') ? 'front' : views[0],
        text: wrong ? `Not that one. Click inside ${both ? 'a' : 'the'} red box.` :
          both ? 'Click the object in the red box in either view: front-view (left image above) or wrist-view (right image above).'
            : `Click the object in the red box in ${only}.` };
    }
  }
  return { stage: 'run', target: $('run'), text: 'Press Run.' };
}

function insideHint(hint) {
  const box = selected.point && hint.boxes[selected.camera];
  if (!box) return false;
  const [row, col] = selected.point;
  return row >= box[0] - 2 && row <= box[2] + 2 && col >= box[1] - 2 && col <= box[3] + 2;
}

function updatePlayShine() {
  const current = me && me.active && me.active.state;
  const newest = current && newestSegment(current);
  $('tl-play').classList.toggle('shine', Boolean(newest && newest.kind === 'demo' && !watched.has(watchKey(current)) &&
    video.paused && !me.active.result && !$('view-play').hidden));
}

function coach() {
  const plan = hintStage();
  const current = me && me.active && me.active.state;
  updatePlayShine();
  if (current && plan && plan.stage === 'watch') {
    $('first-hint').hidden = false;
    $('first-hint').textContent = current.turn === 0 ? 'Watch the video demo first.' : 'Check the execution video first.';
  } else if (current && current.hint && hintsOn) $('first-hint').hidden = true;
  $('hint-switch').hidden = !(current && current.hint && !me.active.result);  // guided rounds only
  $('hints-toggle').checked = hintsOn;
  $('hints-state').textContent = hintsOn ? 'on' : 'off';
  for (const button of $('actions').children) button.classList.toggle('hinted', Boolean(plan && plan.stage === 'action' && plan.target === button));
  $('run').classList.toggle('hinted', Boolean(plan && plan.stage === 'run'));
  let target = plan && plan.target;
  for (const [name, camera] of Object.entries(cameras)) {
    camera.hintSvg.replaceChildren();
    const box = plan && plan.stage === 'target' && current.hint.boxes[name];
    if (!box || !camera.img.naturalWidth) continue;
    camera.hintSvg.setAttribute('viewBox', `0 0 ${camera.img.naturalWidth} ${camera.img.naturalHeight}`);
    const rect = document.createElementNS(camera.hintSvg.namespaceURI, 'rect');
    const [top, left, bottom, right] = box;
    rect.setAttribute('class', 'hint-box');
    rect.setAttribute('x', left); rect.setAttribute('y', top);
    rect.setAttribute('width', Math.max(4, right - left + 1)); rect.setAttribute('height', Math.max(4, bottom - top + 1));
    rect.setAttribute('rx', 3);
    camera.hintSvg.append(rect);
    if (name === plan.view) target = rect;
  }
  const under = plan && plan.stage === 'target' && cameras[plan.view] ? cameras[plan.view].photo : null;
  const bubble = $('coach');
  if (!plan || !target) { bubble.hidden = true; return; }
  if ($('coach-text').textContent !== plan.text || bubble.hidden) {
    $('coach-text').textContent = plan.text;
    bubble.hidden = false;
    bubble.style.animation = 'none';
    void bubble.offsetWidth; // restart the pop animation for a new step
    bubble.style.animation = '';
  }
  placeCoach(target, under);
}

// Point at ``target``; with ``under`` (a camera picture) the bubble sits below the pictures, so it
// never covers them or their camera names.
function placeCoach(target, under = null) {
  const bubble = $('coach');
  const rect = target.getBoundingClientRect();
  const height = bubble.offsetHeight, width = bubble.offsetWidth;
  if (under) {
    const bottom = under.getBoundingClientRect().bottom;
    bubble.classList.remove('above');
    bubble.classList.add('below');
    const left = Math.max(8, Math.min(window.innerWidth - width - 8, rect.left + Math.min(24, rect.width / 2) - 22));
    bubble.style.left = `${left + window.scrollX}px`;
    bubble.style.top = `${bottom + 12 + window.scrollY}px`;
    return;
  }
  const edge = rect.top;
  const above = edge - height - 14 > 70;
  bubble.classList.toggle('above', above);
  bubble.classList.toggle('below', !above);
  const left = Math.max(8, Math.min(window.innerWidth - width - 8, rect.left + Math.min(24, rect.width / 2) - 22));
  bubble.style.left = `${left + window.scrollX}px`;
  bubble.style.top = `${(above ? edge - height - 12 : rect.bottom + 12) + window.scrollY}px`;
}

for (const type of ['resize', 'scroll']) window.addEventListener(type, () => { if (!$('coach').hidden) coach(); }, { passive: true });

function setHints(on) {
  hintsOn = on;
  localStorage.setItem('study-hints', on ? 'on' : 'off');
  if (me && me.active && me.active.state) { renderControls(state(), me.active.step); paintMove(); }
}
$('hints-toggle').onchange = () => setHints($('hints-toggle').checked);

function friendly(message) {
  message = String(message || '');
  if (message.startsWith('Select a visible')) return 'Click right on an object this action can use.';
  if (message.includes('ambiguous')) return 'That click is between two objects. Click closer to one.';
  if (message.startsWith('Front and wrist clicks')) return 'The two clicks point at different objects.';
  if (message.startsWith('Point outside')) return 'Click inside a camera picture.';
  if (message.startsWith('No remaining wait checkpoints')) return 'Time did not advance.';
  return sentence(message.replace(/\.$/, '')) + (message ? '.' : '');
}

// ---------------------------------------------------------------- play: choosing and clicking
function choose(key) {
  if (busy || !me.active || me.active.result) return;
  selected.choice = key;
  selected.error = '';
  const current = state();
  selected.steps = key === 'wait' && current.wait.kind === 'steps' ? (selected.steps || current.wait.default) : null;
  if (!needsClick()) {
    revision++;
    selected.point = selected.camera = selected.preview = null;
    selected.checking = false;
    for (const camera of Object.values(cameras)) { camera.svg.replaceChildren(); camera.marker.hidden = true; }
  } else if (selected.point) {
    checkTarget();
  }
  paintMove();
}

function pick(camera, event) {
  if (!canPick()) return;
  const { img } = cameras[camera];
  const bounds = img.getBoundingClientRect();
  const width = img.naturalWidth, height = img.naturalHeight;
  const row = Math.max(0, Math.min(height - 1, Math.floor(((event.clientY - bounds.top) * height) / bounds.height)));
  const col = Math.max(0, Math.min(width - 1, Math.floor(((event.clientX - bounds.left) * width) / bounds.width)));
  selected.point = [row, col];
  selected.camera = camera;
  checkTarget();
}

function canPick() {
  return Boolean(me && me.active && me.active.state && !me.active.result && !busy && imagesReady && needsClick());
}

function action() {
  const result = { choice: selected.choice, points: {} };
  if (needsClick() && selected.point) result.points[selected.camera] = selected.point;
  if (selected.steps) result.steps = selected.steps;
  return result;
}

async function checkTarget() {
  const ticket = ++revision;
  selected.preview = null;
  selected.error = '';
  selected.checking = true;
  for (const camera of Object.values(cameras)) camera.svg.replaceChildren();
  paintMove();
  try {
    const data = await api('/preview', { turn: state().turn, action: action() });
    if (ticket !== revision) return;
    selected.preview = data.views || {};
    for (const [camera, match] of Object.entries(selected.preview)) {
      const { svg, img } = cameras[camera];
      svg.setAttribute('viewBox', `0 0 ${img.naturalWidth} ${img.naturalHeight}`);
      for (const contour of match.outlines) {
        const shape = document.createElementNS(svg.namespaceURI, 'polygon');
        shape.setAttribute('points', contour.map(([x, y]) => `${x + 0.5},${y + 0.5}`).join(' '));
        svg.append(shape);
      }
    }
  } catch (error) {
    if (ticket !== revision) return;
    selected.error = friendly(error.message);
    if (error.crashed || error.status === 409) failed(error);
  } finally {
    if (ticket === revision) { selected.checking = false; paintMove(); }
  }
}

function paintMove() {
  if (!me || !me.active || !me.active.state) return;
  const current = state();
  const done = Boolean(me.active.result);
  for (const button of $('actions').children) {
    button.setAttribute('aria-checked', String(button.dataset.key === selected.choice));
    button.disabled = busy || done;
  }
  const item = selected.choice && menuItem(selected.choice);

  const waits = $('wait-options');
  waits.hidden = !(selected.choice === 'wait' && current.wait.kind === 'steps');
  if (!waits.hidden) {
    const rate = current.wait.fps || current.fps || 20;
    waits.replaceChildren(...current.wait.options.map((steps, index) => element('button', {
      type: 'button', role: 'radio', 'aria-checked': String(steps === selected.steps),
      onclick: () => { selected.steps = steps; paintMove(); },
      text: `${index === 0 ? 'Short' : 'Long'} (${(steps / rate).toFixed(1)} s)`,
    })));
    for (const button of waits.children) button.disabled = busy;
  }

  const clicking = needsClick();
  $('target-head').className = 'step-head' + (clicking ? '' : ' off');
  const status = $('target-status');
  status.className = 'target-status';
  $('target-head').hidden = status.hidden = Boolean(selected.choice) && !clicking;  // no target needed
  if (!selected.choice) status.textContent = '';
  else if (!selected.point) status.textContent = 'Click the object in the front-view or wrist-view camera.';
  else if (selected.checking) status.textContent = 'Checking…';
  else if (selected.error) { status.textContent = selected.error; status.classList.add('bad'); }
  else if (selected.preview) {
    status.textContent = 'Target chosen.';
    status.classList.add('ok');
  }

  for (const [name, camera] of Object.entries(cameras)) {
    camera.photo.classList.toggle('pickable', canPick());
    camera.photo.classList.toggle('has-mark', Boolean(selected.point));
    const point = selected.camera === name && selected.point;
    camera.marker.hidden = !point || !camera.img.naturalWidth;
    if (point && camera.img.naturalWidth) {
      camera.marker.style.left = `${(100 * (point[1] + 0.5)) / camera.img.naturalWidth}%`;
      camera.marker.style.top = `${(100 * (point[0] + 0.5)) / camera.img.naturalHeight}%`;
    }
  }

  const ready = Boolean(selected.choice) && imagesReady && !busy && !done &&
    (!clicking || (selected.point && selected.preview && !selected.checking));
  $('run').disabled = !ready;
  $('run').textContent = item ? `Run: ${item.label}` : 'Run';
  $('leave').disabled = busy;
  coach();
}

function setBusy(on, text = 'The robot is moving…') {
  busy = on;
  $('robot-busy').hidden = !on;
  clearInterval(busyTimer);
  if (on) {
    const started = Date.now();
    $('busy-text').textContent = text;
    busyTimer = setInterval(() => {
      const seconds = Math.round((Date.now() - started) / 1000);
      if (seconds >= 4) $('busy-text').textContent = `${text} (${seconds} s)`;
    }, 1000);
  }
  paintMove();
}

$('run').onclick = async () => {
  if ($('run').disabled) return;
  const item = menuItem(selected.choice);
  setBusy(true, `Running: ${item.label}…`);
  try {
    me = await act('/step', { turn: state().turn, action: action() });
  } catch (error) {
    setBusy(false);
    selected.error = friendly(error.message);
    failed(error);
    paintMove();
    return;
  }
  setBusy(false);
  render();
};

// ---------------------------------------------------------------- leaving and results
$('leave').onclick = () => {
  $('leave-title').textContent = 'Give up this episode?';
  $('leave-copy').textContent = 'It counts as failed.';
  $('leave-confirm').textContent = 'Give up';
  $('leave-dialog').returnValue = 'stay';
  $('leave-dialog').showModal();
};
$('leave-dialog').addEventListener('close', async () => {
  if ($('leave-dialog').returnValue !== 'leave') return;
  setBusy(true, 'Saving…');
  try { me = await api('/leave', { turn: state().turn }); } catch (error) { failed(error); }
  setBusy(false);
  render();
});

const RESULTS = {
  guided: {
    success: ['Guided round passed!', 'Next: a practice round on your own.'],
    fail: ['Task failed', 'Try the guided round again in a new scene.'],
    timeout: ['Time ran out', 'Try the guided round again in a new scene.'],
  },
  practice: {
    success: ['Practice passed!', 'Next: testing.'],
    fail: ['Task failed', 'Try another practice round.'],
    timeout: ['Time ran out', 'Try another practice round, with fewer actions.'],
  },
  test: {
    success: ['Success!', ''],
    fail: ['Task failed', ''],
    timeout: ['Time ran out', ''],
    gave_up: ['Round ended', ''],
  },
};

function renderResult(step, outcome, current) {
  const [title, copy] = (RESULTS[step.kind] || {})[outcome] || ['Round finished', ''];
  $('result-icon').className = 'result-icon ' + outcome;
  $('result-title').textContent = title;
  const reason = outcome === 'fail' || outcome === 'timeout' ? current.failure_reason || '' : '';
  $('result-reason').hidden = !reason;
  $('result-reason').textContent = reason;
  $('result-copy').hidden = true;
  const next = me.next;
  const button = $('result-next');
  if (!next) button.textContent = me.finished ? 'Finish' : 'Choose the next task';
  else button.textContent = `Start ${roundName(next)}`;
  for (const camera of Object.values(cameras)) camera.hintSvg.replaceChildren();
  $('result-title').focus({ preventScroll: true });
}

async function acknowledge() {
  try { me = await api('/continue', {}); } catch (error) { failed(error); return false; }
  return true;
}

$('result-next').onclick = async () => {
  const before = me.active.step;
  if (!(await acknowledge())) return;
  const next = me.next;
  if (next && next.block === before.block) return startRound();  // same task: straight to its next round
  view = me.finished ? null : 'home';  // the task is finished: choose the next one
  render();
};


// ---------------------------------------------------------------- researcher dashboard
let adminTimer = null;
const OUTCOME_LABELS = {
  success: '✓ Success', fail: '✕ Task failed', timeout: '⏱ Time ran out', gave_up: '→ Gave up',
  interrupted: '↻ Interrupted',
};

function percent(part, whole) { return whole ? `${Math.round((100 * part) / whole)}%` : '–'; }

function ago(iso) {
  if (!iso) return '–';
  const seconds = (Date.now() - new Date(iso).getTime()) / 1000;
  if (seconds < 60) return 'just now';
  if (seconds < 3600) return `${Math.floor(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} h ago`;
  return new Date(iso).toLocaleDateString();
}

function meter(part, whole, cls = 'meter') {
  const fill = element('span');
  fill.style.width = `${whole ? Math.min(100, (100 * part) / whole) : 0}%`;
  return element('div', { class: cls, role: 'img', 'aria-label': `${part} of ${whole}`, title: `${part} of ${whole}` }, fill);
}

function kpi(label, value, note, extra = null, hero = false) {
  return element('div', { class: 'kpi' + (hero ? ' kpi-hero' : '') }, element('p', { class: 'label', text: label }),
    element('p', { class: 'value' }, ...value), extra, note ? element('p', { class: 'note', text: note }) : null);
}

function emptyRow(columns, text) {
  return element('tr', {}, element('td', { class: 'empty', colspan: String(columns), text }));
}

async function renderAdmin() {
  show('admin');
  clearInterval(adminTimer);
  adminTimer = setInterval(() => { if (me && me.admin && !$('view-admin').hidden) loadStats(); }, 15000);
  await loadStats();
}

async function resetDebug(user) {
  if (!window.confirm(`Reset ${user}? Its progress is archived and it starts again from the welcome page.`)) return;
  try { drawStats(await api('/reset', { user })); toast(`${user} starts from scratch.`); }
  catch (error) { toast(error.message, 'warn'); }
}

async function loadStats() {
  try { drawStats(await api('/stats')); } catch (error) { if (error.status !== 401) toast(error.message, 'warn'); }
}

function drawStats(stats) {
  const t = stats.totals;
  $('admin-updated').textContent = `Updated ${new Date(stats.generated).toLocaleTimeString()}`;
  $('admin-kpis').replaceChildren(
    kpi('Testing episodes done', [String(t.done), element('small', { text: ` of ${t.planned}` })],
      '', meter(t.done, t.planned), true),
    kpi('Success rate', [percent(t.success, t.done)], ''),
    kpi('Participants started', [String(t.started), element('small', { text: ` of ${t.participants}` })],
      ''),
    kpi('In a round now', [String(t.in_round)], ''),
    kpi('Tutorial episodes', [String(t.practice)], ''),
    kpi('Restarted rounds', [String(t.interrupted)], ''));

  $('admin-tasks').replaceChildren(...stats.tasks.filter((row) => row.planned).map((row) => {
    const counts = ['success', 'fail', 'timeout', 'gave_up'].filter((name) => row[name])
      .map((name) => `${OUTCOME_LABELS[name].split(' ')[0]} ${row[name]} ${OUTCOME_LABELS[name].slice(2).toLowerCase()}`);
    const levels = row.levels.map((cell) => `${cell.level} ${cell.success}/${cell.done}`);
    const bar = meter(row.success, row.done, 'ml-bar');
    bar.title = row.done ? `${row.success} successes in ${row.done} finished rounds` : 'No finished rounds yet';
    return element('li', {},
      element('div', { class: 'ml-name' }, element('strong', { text: row.title })),
      bar,
      element('div', { class: 'ml-fig' }, element('strong', { text: percent(row.success, row.done) }),
        element('span', { text: `${row.done} of ${row.planned} done` })),
      row.done ? element('div', { class: 'ml-detail', text: [counts.join(' · '), levels.join(' · ')].filter(Boolean).join('   |   ') }) :
        element('div', { class: 'ml-detail' }));
  }));

  $('admin-people').replaceChildren(...(stats.people.length ? stats.people.map((person) => {
    const state = element('span', { class: 'state ' + person.state.replaceAll(' ', '-'), text: person.state });
    const current = person.current;
    const detail = current ? `Task ${current.block}/${current.blocks} · ${current.title} · ` +
      (current.kind === 'test' ? `testing ${current.round} of ${current.rounds}` : current.kind) :
      person.state === 'finished' ? 'all done' : '';
    return element('tr', {},
      element('td', {}, element('strong', { text: person.user }),
        person.debug ? element('span', { class: 'tag debug', text: 'debug' }) : null,
        person.debug ? element('button', { type: 'button', class: 'link quiet', text: 'Reset', onclick: () => resetDebug(person.user) }) : null),
      element('td', {}, element('div', { class: 'cell-meter' }, meter(person.done, person.planned), `${person.done} / ${person.planned}`)),
      element('td', { text: person.done ? `${person.success} (${percent(person.success, person.done)})` : '–' }),
      element('td', { class: 'now-cell' }, state, element('span', { class: 'now-detail', text: detail })),
      element('td', { text: String(person.practice) }),
      element('td', { text: String(person.interrupted) }),
      element('td', { text: ago(person.last), title: person.last || '' }));
  }) : [emptyRow(7, 'No participants in this study.')]));

  $('admin-recent').replaceChildren(...(stats.recent.length ? stats.recent.map((item) => element('tr', {},
    element('td', { text: ago(item.ended), title: item.ended || '' }),
    element('td', {}, item.user, item.debug ? element('span', { class: 'tag debug', text: 'debug' }) : null),
    element('td', { text: item.title }),
    element('td', { text: item.kind === 'guided' ? 'Guided' : item.kind === 'practice' ? 'Practice' : `Testing ${item.round} of ${item.rounds}` }),
    element('td', {}, element('span', { class: 'outcome ' + item.outcome, text: OUTCOME_LABELS[item.outcome] || item.outcome })),
    element('td', { text: item.commands ?? '–' }))) : [emptyRow(6, 'No finished rounds yet.')]));
}

$('admin-refresh').onclick = () => loadStats();

// ---------------------------------------------------------------- statistics sign in / out
$('login-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  $('login-error').textContent = '';
  $('login-button').disabled = true;
  try {
    me = await api('/login', { password: $('password').value });
    $('password').value = '';
    render();
  } catch (error) {
    $('login-error').textContent = error.message;
  } finally {
    $('login-button').disabled = false;
  }
});

$('sign-out').onclick = async () => {
  try { await api('/logout', {}); } catch { /* signed out anyway */ }
  me = null;
  clearInterval(adminTimer);
  show('login');
};

if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  for (const art of document.querySelectorAll('svg.robot')) art.pauseAnimations();
}

if (LINK) refresh();
else noLink('Please open your personal link.');
