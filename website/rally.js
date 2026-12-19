// Illustrative rally in metres, independent of the Python benchmark and simulator.
// Table x runs from the robot to its opponent. Contacts are puck-centre positions.
const table = [.825462, .087705, .114363];
const radius = .020, rail = .198 - radius;
const shots = [
  // x, y, next rail (0 for a direct shot), flight time in seconds
  [.215, .091, -rail, 1.25],
  [-.195, .048, 0, .98],
  [.204, -.092, 0, .93],
  [-.215, -.114, rail, 1.34],
  [.192, -.044, 0, .96],
  [-.183, .104, 0, 1.04],
];
const cycle = shots.reduce((sum, shot) => sum + shot[3], 0);
const at = i => shots[(i + shots.length) % shots.length];
const mix = (a, b, t) => a + (b - a) * t;
function smooth(x) {
  const t = Math.max(0, Math.min(1,x));
  return t*t*(3-2*t);
}
const {sin, cos, atan2, hypot, sqrt, acos, PI} = Math;

function flight(i) {
  const [x, y, wall, duration] = at(i);
  const [endX, endY] = at(i + 1);
  // A rail preserves longitudinal speed and reflects 80% of the lateral speed.
  const fraction = wall ? (wall-y) / ((wall-y) + (wall-endY)/.8) : 1;
  const vx = (endX-x)/duration, vy = ((wall || endY)-y)/(duration*fraction);
  return { x, y, endX, endY, duration, fraction, wall, vx, vy, outY: wall ? -.8*vy : vy };
}
const flights = shots.map((_,i) => flight(i));

// The change in velocity gives the contact normal. Offset the striker by both
// radii, then use the relative normal velocity to set its speed at impact.
const hits = flights.map((f,i) => {
  const prev = flights[(i + flights.length - 1) % flights.length];
  const dx = f.vx-prev.vx, dy = f.vy-prev.outY;
  const nx = dx/hypot(dx,dy), ny = dy/hypot(dx,dy);
  const speed = ((f.vx + .65*prev.vx)*nx + (f.vy + .65*prev.outY)*ny)/1.65;
  const offset = radius + (i%2 ? .029 : .028);
  return [f.x-offset*nx, f.y-offset*ny, speed*nx, speed*ny];
});

// Each mallet follows through, recovers toward the crease, and winds up for
// its next interception. The short stroke has continuous velocity at contact.
function mallet(index, seconds) {
  const next = (index+2)%hits.length;
  const remaining = flights[index].duration + flights[(index+1)%flights.length].duration - seconds;
  const stroke = t => .29 * Math.tanh(t/.29);
  return [0,1].map(axis => {
    const home = axis ? 0 : (index%2 ? -.296 : .296);
    const after = hits[index][axis] + hits[index][axis+2]*stroke(seconds);
    const before = hits[next][axis] - hits[next][axis+2]*stroke(remaining);
    return mix(mix(after, home, smooth((seconds-.15)/.78)), before, 1-smooth((remaining-.15)/.82));
  });
}

function rally(time) {
  let i = 0, t = time % cycle;
  while (i < flights.length-1 && t >= flights[i].duration) {
    t -= flights[i].duration;
    i++;
  }
  const f = flights[i], u = t / f.duration;
  const prior = (i+flights.length-1)%flights.length;
  const from = [f.x,f.y], to = [f.endX,f.endY];
  const bounce = [mix(f.x,f.endX,f.fraction), f.wall || f.endY];
  const puck = [f.x + t*f.vx, u <= f.fraction ? f.y + t*f.vy : f.wall + f.outY*(t-f.fraction*f.duration)];
  const active = mallet(i,t), receiving = mallet(prior,t+flights[prior].duration);
  return {from,bounce,to,puck, robot:i%2 ? active : receiving, opponent:i%2 ? receiving : active};
}

// Column-major rigid transforms. Each exported part is local to its pivot.
function pose(x=0,y=0,z=0,yaw=0,pitch=0) {
  const c = cos(yaw), s = sin(yaw), a = cos(pitch), b = sin(pitch);
  return [c*a,s*a,-b,0,-s,c,0,0,c*b,s*b,a,0,x,y,z,1];
}

function rig({robot,opponent,puck}) {
  const [x,y,z] = [table[0]+robot[0],table[1]+robot[1],table[2]+.181];
  // Inverse kinematics for a vertical tool. Subtract the wrist offsets,
  // solve the two-link triangle and keep the gripper parallel to the table.
  const l1 = .425, l2 = .3922, lateral = .1333;
  const reach = sqrt(x*x+y*y-lateral*lateral);
  const yaw = atan2(y,x)-atan2(lateral,reach);
  const u = reach-.0997, v = z+.0996-.1625;
  const bend = acos((u*u+v*v-l1*l1-l2*l2)/(2*l1*l2));
  const lift = -atan2(v,u)-atan2(l2*sin(bend),l1+l2*cos(bend));
  const ex = l1*cos(lift)*cos(yaw), ey = l1*cos(lift)*sin(yaw), ez = .1625-l1*sin(lift);
  const onTable = ([px,py]) => pose(table[0]+px,table[1]+py,table[2]);
  return [
    pose(), pose(0,0,0,yaw), pose(0,0,.1625,yaw,lift), pose(ex,ey,ez,yaw,lift+bend),
    pose(x,y,z,yaw), pose(x,y,z), onTable(opponent), onTable(puck)
  ];
}

const vertex = `#version 300 es
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in float joint;
layout(location=3) in vec3 baseColor;
layout(location=4) in vec3 surface;
uniform mat4 parts[8];
uniform mat4 projection;
out vec3 p, n;
flat out vec3 color, material;
void main() {
  mat4 part = parts[int(joint)];
  p = (part * vec4(position/24000.,1.)).xyz;
  n = mat3(part)*normal;
  color = baseColor;
  material = surface;
  gl_Position = projection * vec4(p,1.);
}`;

const fragment = `#version 300 es
precision highp float;
in vec3 p, n;
flat in vec3 color, material;
uniform vec3 eye, table;
uniform vec2 puck, robot, opponent, start, bounce, end;
out vec4 pixel;

// Distance to a segment and distance travelled along it.
vec2 segment(vec2 q, vec2 a, vec2 b) {
  vec2 delta = b-a;
  float t = clamp(dot(q-a,delta)/max(dot(delta,delta),.000001),0.,1.);
  return vec2(length(q-a-t*delta),t*length(delta));
}
vec2 path(vec2 q) {
  vec2 first = segment(q,start,bounce);
  vec2 last = segment(q,bounce,end);
  last.y += distance(start,bounce);
  return first.x <= last.x ? first : last;
}

vec3 markings(vec2 q) {
  vec2 d = path(q);
  float ahead = d.y - path(puck).y;
  float aa = .0015;
  float dash = 1.-smoothstep(.005,.005+aa,abs(mod(d.y,.024)-.012));
  float trail = smoothstep(-.16,-.015,ahead);
  float width = ahead>0. ? .0034 : .013*trail;
  float alpha = (1.-smoothstep(width-aa,width+aa,d.x)) * (ahead>0. ? dash : trail*.93);
  if (bounce != end) alpha = max(alpha,(1.-smoothstep(.006,.008,distance(q,bounce)))*trail);
  vec3 c = mix(color*1.075,vec3(.055,.32,.94),alpha);
  float paddle = min(distance(q,robot),distance(q,opponent));
  float edge = min(.393-abs(q.x),.198-abs(q.y));
  float shade = .17*exp(-max(edge,0.)*85.) + .41*exp(-max(paddle-.026,0.)*92.)
              + .32*exp(-max(distance(q,puck)-.019,0.)*260.) + .13*exp(-distance(q,robot)*11.);
  return c*(1.-shade);
}

void main() {
  vec2 q = p.xy-table.xy;
  if (material.z>8.) {
    vec2 extent = max(abs(q)-vec2(.323,.131),0.);
    float tableShadow = max(length(extent)-.035,0.);
    float baseShadow = max(length(p.xy)-.113,0.);
    float alpha = .48*exp(-tableShadow*21.) + .46*exp(-baseShadow*42.);
    alpha *= 1.-smoothstep(1.24,1.354,p.x);
    pixel = vec4(.03,.065,.125,alpha);
    return;
  }
  if (material.z==1.) {
    pixel=vec4(markings(q),1.);
    return;
  }
  // Broad studio panels reflected in the aluminium links and enamel caps.
  vec3 N = normalize(n);
  vec3 V = normalize(eye-p);
  if(dot(N,V)<0.) N = -N;
  vec3 R = reflect(-V,N);
  float metal = material.x/255.;
  float rough = material.y/255.;
  float light = .7+.21*N.z+.18*dot(N,normalize(vec3(.38,.78,.6)));
  float fresnel = pow(1.-clamp(dot(V,N),0.,1.),3.);
  float sky = smoothstep(-.27,.32,R.z);
  float bands = smoothstep(.17,.34,abs(R.x))*(1.-smoothstep(.53,.7,abs(R.x)));
  float panel = pow(max(0.,dot(R,normalize(vec3(.45,.52,.72)))),12.)
              + pow(max(0.,dot(R,normalize(vec3(.15,-.9,.35)))),9.)
              + pow(max(0.,dot(R,normalize(vec3(-.5,.88,.1)))),16.);
  float spec = (.34*bands + .58*panel) * (1.-rough*.93);
  vec3 env = mix(vec3(.48,.53,.6),vec3(1.02,1.06,1.13),sky) + spec;
  vec3 c = mix(color*light,color*env,metal);
  c += vec3(.9,.95,1.)*(spec*(.18+.25*metal)+fresnel*(.20+.13*metal));
  if (color.b>.93 && color.r<.28) c = mix(c,vec3(.59,.76,.99),.31);
  if (material.z==2.) c = mix(c, color*1.1, .83);
  pixel=vec4(c,1.);
}`;

function camera(time, top) {
  const phase = time*PI/cycle;
  const a = mix(.52 + .095*sin(phase), .34, top);
  const e = mix(.47 + .055*sin(phase*2), PI/2, top);
  const center = [.64,mix(.112,.074,top),mix(.255,.21,top)];
  const distance = 3.15, f = distance*2 / mix(1.47,1.58,top);
  const direction = [sin(a)*cos(e),cos(a)*cos(e),sin(e)];
  const right = [-cos(a),sin(a),0], up = [-sin(a)*sin(e),-cos(a)*sin(e),cos(e)];
  const eye = center.map((v,i) => v + distance*direction[i]);
  const projection = new Float32Array(16);
  for (let i=0;i<3;i++) {
    const column = [f*right[i],1.25*f*up[i],-1.5*direction[i],-direction[i]];
    projection.set(column,i*4);
    column.forEach((v,k) => projection[12+k] -= center[i]*v);
  }
  projection[15] += distance;
  return {eye, projection};
}

// Project the three annotation pins with the same view as the moving model.
function annotate(svg) {
  const labels = [...svg.querySelectorAll('.callout')].map(g => ({
    path: g.querySelector('path'), pin: g.querySelector('circle')
  }));
  return (matrix, parts, top) => {
    svg.style.opacity = Math.max(0,1-top*4);
    if (top >= .25) return;
    function pin(i, leader, x, y, z) {
      const project = j => x*matrix[j]+y*matrix[j+4]+z*matrix[j+8]+matrix[j+12];
      const w = project(3);
      const left = (500*(1+project(0)/w)).toFixed(1);
      const up = (400*(1-project(1)/w)).toFixed(1);
      labels[i].path.setAttribute('d', leader + ' L' + left + ' ' + up);
      labels[i].pin.setAttribute('cx',left);
      labels[i].pin.setAttribute('cy',up);
    }
    const arm = parts[3], tool = parts[5];
    pin(0,'M377 112 H514',arm[12]+arm[0]*.19,arm[13]+arm[1]*.19,arm[14]+arm[2]*.19);
    pin(1,'M214 305 H390',tool[12],tool[13]+.079,tool[14]-.031);
    pin(2,'M843 585 H725',tool[12],tool[13],table[2]+.008);
  };
}

function renderer(gl, data) {
  const program = gl.createProgram();
  for (const [type,source] of [[gl.VERTEX_SHADER,vertex],[gl.FRAGMENT_SHADER,fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader,source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);

  // rig.bin is a gzip-compressed mesh. A uint32 vertex count precedes 16-byte
  // vertices (local xyz, normal, part index, sRGB, metal/roughness/surface)
  // followed by uint32 triangle indices. All lengths below are in bytes.
  const count = new DataView(data).getUint32(0,true);
  const offset = 4+count*16;
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER,new Uint8Array(data,4,count*16),gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());
  const indices = new Uint32Array(data,offset);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,indices,gl.STATIC_DRAW);
  const attributes = [[3,gl.SHORT,false,0],[3,gl.BYTE,true,6],[1,gl.UNSIGNED_BYTE,false,9],
    [3,gl.UNSIGNED_BYTE,true,10],[3,gl.UNSIGNED_BYTE,false,13]];
  attributes.forEach(([size,type,normalize,start],i) => {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i,size,type,normalize,16,start);
  });
  gl.enable(gl.DEPTH_TEST);
  const uniforms = {};
  for (const name of ['projection','eye','parts','table','puck','robot','opponent','start','bounce','end']) {
    uniforms[name]=gl.getUniformLocation(program,name);
  }
  gl.uniform3fv(uniforms.table,table);
  const labels = annotate(document.querySelector('.assembly > svg'));
  return (time,top) => {
    const state = rally(time);
    const {eye,projection} = camera(time,top);
    gl.viewport(0,0,gl.canvas.width,gl.canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix4fv(uniforms.projection,false,projection);
    gl.uniform3fv(uniforms.eye,eye);
    const parts = rig(state);
    gl.uniformMatrix4fv(uniforms.parts,false,parts.flat());
    labels(projection,parts,top);
    gl.uniform2fv(uniforms.puck,state.puck);
    gl.uniform2fv(uniforms.robot,state.robot);
    gl.uniform2fv(uniforms.opponent,state.opponent);
    gl.uniform2fv(uniforms.start,state.from);
    gl.uniform2fv(uniforms.bounce,state.bounce);
    gl.uniform2fv(uniforms.end,state.to);
    gl.drawElements(gl.TRIANGLES,indices.length,gl.UNSIGNED_INT,0);
  };
}

async function init() {
  const root = document.querySelector('.assembly');
  const canvas = root.querySelector('canvas');
  const toggle = root.querySelector('.motion-toggle');
  const angle = root.querySelector('.view-toggle');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const gl = canvas.getContext('webgl2',{alpha:true,antialias:true,premultipliedAlpha:false});
  if (!gl || !window.DecompressionStream) return;
  const response = await fetch('media/rig.bin');
  if (!response.ok) throw new Error('Could not load the 3D rig');
  const data = await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const stillLabels = root.querySelector(':scope > svg').cloneNode(true);
  let draw = renderer(gl,data);
  let time = .24, top = 0, target = 0, previous, request;
  let visible = true, playing = !reduced.matches;
  const viewer = document.querySelector('#viewer');
  function frame(now) {
    request = null;
    if (document.hidden || viewer.open || !visible || gl.isContextLost()) {
      previous = null;
      return;
    }
    const elapsed = previous == null ? 0 : Math.min(.075,(now-previous)/1000);
    if (playing) time = (time+elapsed) % (2*cycle);
    const step = reduced.matches ? 1 : elapsed*1.4;
    top += Math.sign(target-top)*Math.min(step,Math.abs(target-top));
    draw(time,smooth(top));
    if (!root.classList.contains('ready')) root.classList.add('ready');
    previous = now;
    if (playing || top!==target) refresh();
    else previous = null;
  }
  function refresh() {
    if (request == null) request = requestAnimationFrame(frame);
  }
  function resize() {
    const width = Math.round(canvas.clientWidth*Math.min(2,Math.max(1.6, devicePixelRatio)));
    canvas.width = Math.min(width,1550);
    canvas.height = Math.round(canvas.width*.8);
    refresh();
  }
  function playback(on) {
    playing = on;
    toggle.setAttribute('aria-label',on ? 'Pause rally' : 'Play rally');
    toggle.classList.toggle('paused',!on);
    refresh();
  }
  toggle.onclick = () => playback(!playing);
  angle.onclick = () => {
    target = 1-target;
    angle.querySelector('span').textContent = target ? 'Side view' : 'Top view';
    refresh();
  };
  playback(playing);
  reduced.addEventListener('change',() => playback(!reduced.matches));
  document.addEventListener('visibilitychange',refresh);
  new MutationObserver(refresh).observe(viewer,{attributes:true,attributeFilter:['open']});
  new IntersectionObserver(([entry]) => {visible=entry.isIntersecting;refresh();}).observe(canvas);
  new ResizeObserver(resize).observe(canvas);
  canvas.addEventListener('webglcontextlost',event => {
    event.preventDefault();
    root.classList.remove('ready');
    root.querySelector(':scope > svg').replaceWith(stillLabels.cloneNode(true));
  });
  canvas.addEventListener('webglcontextrestored',() => {draw=renderer(gl,data);refresh();});
  resize();
}

init().catch(error => console.warn('Using the still illustration.',error));
