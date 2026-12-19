'use strict';
// Runs the project's Python simulator (tools/play_sim.py) in the browser with Pyodide.
// build.py copies the Python files listed in py/manifest.json next to this page.

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.27.2/full/';

const canvas = document.querySelector('#rink');
const g = canvas.getContext('2d');
const readout = document.querySelector('#status');
const auto = document.querySelector('#auto');
const strike = document.querySelector('#strike');
const pause = document.querySelector('#pause');
const loadButton = document.querySelector('#load');
const controls = document.querySelector('.controls');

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
  loadButton.textContent = 'Loading simulator…';
  try {
    readout.textContent = 'Loading Python…';
    await loadScript(PYODIDE + 'pyodide.js');
    const py = await loadPyodide({indexURL: PYODIDE});
    readout.textContent = 'Loading NumPy and PyYAML…';
    await py.loadPackage(['numpy', 'pyyaml']);
    readout.textContent = 'Loading the project code…';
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
    controls.querySelectorAll('button, input').forEach(control => control.disabled = false);
    schedule();
  } catch (error) {
    readout.textContent = 'The simulator could not load: ' + error.message;
    loadButton.disabled = false;
    loadButton.textContent = 'Retry simulator';
  }
}

function draw(data) {
  frame = data;
  const {width: w, height: h} = canvas;
  const [length, width] = data.size;
  const unit = w / 900;
  scale = Math.min((w - 50 * unit) / length, (h - 50 * unit) / width);
  const px = x => w / 2 + x * scale, py = y => h / 2 - y * scale;
  function line(points, color, thickness, dash = []) {
    g.strokeStyle = color; g.lineWidth = thickness * unit;
    g.setLineDash(dash.map(d => d * unit)); g.beginPath();
    points.forEach(([x, y], i) => i ? g.lineTo(px(x), py(y)) : g.moveTo(px(x), py(y)));
    g.stroke();
  }
  function disk([x, y, radius], color, fill = true) {
    g.beginPath(); g.setLineDash([]); g.arc(px(x), py(y), radius * scale, 0, Math.PI * 2);
    if (fill) { g.fillStyle = color; g.fill(); }
    else { g.strokeStyle = color; g.lineWidth = 2.5 * unit; g.stroke(); }
  }
  g.clearRect(0, 0, w, h);
  const lx = length / 2, wy = width / 2;
  const blue = '#1856df';
  const red = '#e65e64';
  // Keep markings in table coordinates. The simulator's walls are straight.
  g.fillStyle = '#f7faff';
  g.fillRect(px(-lx), py(wy), length * scale, width * scale);
  g.lineCap = 'round';
  for (const side of [-1, 1]) {
    const x = side * lx;
    line([[x / 3, wy], [x / 3, -wy]], '#bacdf4', 2);
    for (const y of [-wy / 2, wy / 2]) {
      disk([x * .66, y, width * .145], '#f4cbd2', false);
      disk([x * .66, y, .003], '#efb6c1');
    }
    line([[x, -data.goal / 2], [x, data.goal / 2]], red, 9);
  }
  line([[0, wy], [0, -wy]], '#efb6c1', 2, [6, 5]);
  disk([0, 0, width * .15], '#bacdf4', false);
  disk([0, 0, .004], '#bacdf4');
  line([[data.line, wy], [data.line, -wy]], '#798cae', 1.5, [4, 6]);
  if (data.path.length > 1) line(data.path, blue, 3.5, [8, 8]);
  if (data.estimate) disk([...data.estimate, data.puck[2] * 1.28], '#182c4b', false);
  disk(data.puck, '#60bd32');
  disk(data.puck, '#37811b', false);
  disk(data.paddle, '#e33b4a');
  disk(data.paddle, '#bb2633', false);
  disk([...data.paddle.slice(0, 2), data.paddle[2] * .6], '#ffffffaa', false);
  const label = {scored: 'Robot scored', conceded: 'Goal against the robot', timeout: 'Time up'}[data.status] || data.status;
  readout.textContent = (paused ? 'Paused' : label) + ' · ' + data.time.toFixed(2) + ' s · ' +
    data.contacts + ' paddle contact' + (data.contacts === 1 ? '' : 's');
}

function reset(isBank) {
  bank = isBank; paused = false; center = null;
  pause.disabled = false;
  pause.textContent = 'Pause'; pause.setAttribute('aria-pressed', 'false');
  next = {command: 'reset', bank, strike: strike.checked};
  schedule();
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
  if (!paused) schedule();
};
function aim(event) {
  if (auto.checked || !frame) return;
  const r = canvas.getBoundingClientRect();
  center = [((event.clientX - r.left) * canvas.width / r.width - canvas.width / 2) / scale,
            (canvas.height / 2 - (event.clientY - r.top) * canvas.height / r.height) / scale];
}
canvas.addEventListener('pointermove', aim);
canvas.addEventListener('pointerdown', aim);
document.querySelector('.sim-card').addEventListener('keydown', event => {
  if (auto.checked || !frame) return;
  const delta = {ArrowLeft: [-.012, 0], ArrowRight: [.012, 0], ArrowUp: [0, .012], ArrowDown: [0, -.012]}[event.key];
  if (!delta) return;
  event.preventDefault();
  center = (center || frame.paddle.slice(0, 2)).map((x, i) => x + delta[i]);
});

// Stop stepping Python and repainting once a shot ends or the user pauses.
let last = 0, animation;
function schedule() {
  cancelAnimationFrame(animation);
  animation = requestAnimationFrame(tick);
}

function tick(now) {
  if (now - last >= 1000 / 61) {
    last = now;
    const request = next || (!paused ? {command: 'step', paddle: auto.checked ? null : center || frame.paddle.slice(0, 2)} : null);
    next = null;
    try {
      if (request) draw(update(request));
    } catch (error) {
      readout.textContent = error.message;
      return;
    }
  }
  if (!next && frame && ['scored', 'conceded', 'timeout'].includes(frame.status)) {
    pause.disabled = true;
    return;
  }
  if (!paused || next) schedule();
}

// Draw an empty table before the simulator loads.
draw({size: [0.73152, 0.38735], goal: 0.13716, line: -0.26, puck: [0.235, 0.09, 0.016],
      paddle: [-0.26, 0, 0.0275], estimate: null, path: [], time: 0, contacts: 0, status: 'Not loaded'});
frame = null;
readout.textContent = 'Not loaded';
