'use strict';
// Runs the project's Python simulator (tools/play_sim.py) in the browser with Pyodide.
// build.py copies the Python files listed in py/manifest.json next to this page.

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.27.2/full/';

const canvas = document.querySelector('#rink');
const g = canvas.getContext('2d');
const status = document.querySelector('#status');
const auto = document.querySelector('#auto');
const strike = document.querySelector('#strike');
const pause = document.querySelector('#pause');
const loadButton = document.querySelector('#load');
const buttons = ['#direct', '#bank', '#pause'].map(s => document.querySelector(s));

let update = null;
let paused = false, bank = false, next = {command: 'view'}, center = null, scale = 1, frame;

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error('Could not load ' + src));
    document.head.append(s);
  });
}

async function start() {
  loadButton.disabled = true;
  try {
    status.textContent = 'Loading Python…';
    await loadScript(PYODIDE + 'pyodide.js');
    const py = await loadPyodide({indexURL: PYODIDE});
    status.textContent = 'Loading NumPy and PyYAML…';
    await py.loadPackage(['numpy', 'pyyaml']);
    status.textContent = 'Loading the project code…';
    const files = await (await fetch('py/manifest.json')).json();
    for (const path of files) {
      const response = await fetch('py/' + path);
      if (!response.ok) throw new Error('Missing ' + path);
      const full = '/repo/' + path;
      py.FS.mkdirTree(full.slice(0, full.lastIndexOf('/')));
      py.FS.writeFile(full, await response.text());
    }
    py.runPython(`
import sys, json
sys.path[:0] = ['/repo/tools', '/repo/src/prediction', '/repo/src/vision']
from play_sim import Session
_session = Session(seed=7)
def _update(request):
    return json.dumps(_session.update(json.loads(request)), allow_nan=False)
`);
    const pyUpdate = py.globals.get('_update');
    update = request => JSON.parse(pyUpdate(JSON.stringify(request)));
    loadButton.remove();
    buttons.forEach(b => b.disabled = false);
    requestAnimationFrame(tick);
  } catch (error) {
    status.textContent = 'The simulator could not load: ' + error.message;
    loadButton.disabled = false;
  }
}

function draw(data) {
  frame = data;
  const {width: w, height: h} = canvas;
  const [length, width] = data.size;
  scale = Math.min((w - 50) / length, (h - 50) / width);
  const px = x => w / 2 + x * scale, py = y => h / 2 - y * scale;
  function line(points, color, thickness, dash = []) {
    g.strokeStyle = color; g.lineWidth = thickness;
    g.setLineDash(dash); g.beginPath();
    points.forEach(([x, y], i) => i ? g.lineTo(px(x), py(y)) : g.moveTo(px(x), py(y)));
    g.stroke();
  }
  function disk([x, y, radius], color, fill = true) {
    g.beginPath(); g.setLineDash([]); g.arc(px(x), py(y), radius * scale, 0, Math.PI * 2);
    if (fill) { g.fillStyle = color; g.fill(); }
    else { g.strokeStyle = color; g.lineWidth = 2; g.stroke(); }
  }
  g.clearRect(0, 0, w, h);
  const lx = length / 2, wy = width / 2;
  g.fillStyle = '#13272d'; g.fillRect(px(-lx), py(wy), length * scale, width * scale);
  line([[-lx, -wy], [-lx, wy], [lx, wy], [lx, -wy], [-lx, -wy]], '#a8c7c9', 3);
  for (const x of [-lx, lx]) line([[x, -data.goal / 2], [x, data.goal / 2]], '#71e3ae', 6);
  line([[0, wy], [0, -wy]], '#2d4d55', 1);
  line([[data.line, wy], [data.line, -wy]], '#93adb1', 1, [4, 6]);
  if (data.path.length > 1) line(data.path, '#f3ca76', 2, [7, 6]);
  if (data.estimate) disk([...data.estimate, data.puck[2] * 1.25], '#f3ca76', false);
  disk(data.puck, '#ff7965'); disk(data.paddle, '#6ad5e6');
  const label = {scored: 'Robot scored', conceded: 'Goal against the robot', timeout: 'Time up'}[data.status] || data.status;
  status.textContent = (paused ? 'Paused' : label) + ' · ' + data.time.toFixed(2) + ' s · ' +
    data.contacts + ' paddle contact' + (data.contacts === 1 ? '' : 's');
}

function reset(isBank) {
  bank = isBank; paused = false; center = null;
  pause.textContent = 'Pause'; pause.setAttribute('aria-pressed', 'false');
  next = {command: 'reset', bank, strike: strike.checked};
}

document.querySelector('#direct').onclick = () => reset(false);
document.querySelector('#bank').onclick = () => reset(true);
strike.onchange = () => { if (update) reset(bank); };
loadButton.onclick = start;
pause.onclick = () => {
  paused = !paused;
  pause.textContent = paused ? 'Resume' : 'Pause';
  pause.setAttribute('aria-pressed', String(paused));
  if (frame) draw(frame);
};
canvas.addEventListener('pointermove', event => {
  const r = canvas.getBoundingClientRect();
  center = [((event.clientX - r.left) * canvas.width / r.width - canvas.width / 2) / scale,
            (canvas.height / 2 - (event.clientY - r.top) * canvas.height / r.height) / scale];
});
window.addEventListener('keydown', event => {
  if (auto.checked || !frame) return;
  const delta = {ArrowLeft: [-.012, 0], ArrowRight: [.012, 0], ArrowUp: [0, .012], ArrowDown: [0, -.012]}[event.key];
  if (!delta) return;
  event.preventDefault();
  center = (center || frame.paddle.slice(0, 2)).map((x, i) => x + delta[i]);
});

let last = 0;
function tick(now) {
  if (now - last >= 1000 / 61) {
    last = now;
    const request = next || (!paused ? {command: 'step', paddle: auto.checked ? null : center || frame.paddle.slice(0, 2)} : null);
    next = null;
    try {
      if (request) draw(update(request));
    } catch (error) {
      status.textContent = error.message;
    }
  }
  requestAnimationFrame(tick);
}

// Draw an empty table before the simulator loads.
draw({size: [0.73152, 0.38735], goal: 0.13716, line: -0.26, puck: [0.2, 0.05, 0.016],
      paddle: [-0.26, 0, 0.0275], estimate: null, path: [], time: 0, contacts: 0, status: 'Not loaded'});
frame = null;
status.textContent = 'Not loaded';
