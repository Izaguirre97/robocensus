// Shared helpers for the real-footage scripts: paths, an ffmpeg PNG-pipe encoder, a static file server.
'use strict';

const fs = require('fs');
const http = require('http');
const path = require('path');
const { spawn } = require('child_process');

const REAL = __dirname;                                  // video/real
const ATLAS = path.resolve(REAL, '..', '..');            // 
const OUT = path.join(ATLAS, 'video', 'out', 'real');    // git-ignored
const RAW = path.join(OUT, 'raw');
const STILLS = path.join(OUT, 'stills');
const FPS = 30;
const SIZE = { width: 1920, height: 1080 };
const DATE = '2026-12-20';
const EDL = path.join(REAL, 'edl.json');

// edl.json value -> string: a JSON path in a committed file, or a regex group in a raw capture log.
function readValue(spec) {
  if (spec.file) {
    let v = JSON.parse(fs.readFileSync(path.join(ATLAS, spec.file), 'utf8'));
    for (const k of spec.path.split('.')) v = v[k];
    if (typeof v !== 'number') throw new Error(`${spec.file} ${spec.path}: not a number`);
    return Number.isInteger(v) ? v.toLocaleString('en-US') : String(v);
  }
  const m = fs.readFileSync(path.join(ATLAS, spec.log), 'utf8').match(new RegExp(spec.regex));
  if (!m) throw new Error(`${spec.log}: /${spec.regex}/ not found`);
  return m[1];
}

function fill(text, values) {
  return text.replace(/\{([a-z]+)\}/g, (_, k) => {
    if (!values[k]) throw new Error(`unknown value {${k}}`);
    return readValue(values[k]);
  });
}

// The EDL shot whose src is video/out/real/<clip>, with its Studio shell options (headline, chapter, progress).
function shotFor(clip) {
  const edl = JSON.parse(fs.readFileSync(EDL, 'utf8'));
  const secs = (t) => { const [m, s] = t.split(':'); return Number(m) * 60 + Number(s); };
  const last = edl.shots[edl.shots.length - 1];
  const total = secs(last.t) + last.len;
  const want = `video/out/real/${clip}`;
  const shot = edl.shots.find((s) => s.src === want || (s.fallback && s.fallback.src === want));
  if (!shot) throw new Error(`no EDL shot uses ${want}`);
  const look = shot.src === want ? shot : { ...shot, ...shot.fallback };   // a fallback clip has its own headline
  return {
    n: shot.n, len: shot.len,
    shell: { chapters: edl.chapters, chapter: shot.chapter, headline: fill(look.headline, edl.values),
      amber: look.amber ? fill(look.amber, edl.values) : null, start: secs(shot.t), total },
    fill: (text) => fill(text, edl.values),
  };
}

// PNG frames in, H.264 out (1920x1080, 30 fps, yuv420p, CRF 20).
function encoder(outPath, { fps = FPS } = {}) {
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const args = ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', String(fps), '-c:v', 'png', '-i', '-',
    '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', String(fps),
    '-movflags', '+faststart', outPath];
  const p = spawn('ffmpeg', args, { stdio: ['pipe', 'ignore', 'pipe'] });
  let err = '';
  p.stderr.on('data', (d) => { err += d; });
  const done = new Promise((resolve, reject) => {
    p.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg ${code}: ${err.slice(-600)}`))));
  });
  return {
    write: (buf) => new Promise((resolve) => { if (p.stdin.write(buf)) resolve(); else p.stdin.once('drain', resolve); }),
    end: () => { p.stdin.end(); return done; },
  };
}

// Read-only static server for one directory (no listing). Resolves to { server, port }.
function serveDir(root) {
  const base = path.resolve(root);
  const types = { '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.json': 'application/json',
    '.svg': 'image/svg+xml', '.png': 'image/png', '.woff2': 'font/woff2' };
  const server = http.createServer((req, res) => {
    let url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    if (url.endsWith('/')) url += 'index.html';
    const file = path.normalize(path.join(base, url));
    if (file !== base && !file.startsWith(base + path.sep)) { res.writeHead(403).end(); return; }
    fs.stat(file, (e, st) => {
      if (e || !st.isFile()) { res.writeHead(404).end(); return; }
      res.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'application/octet-stream' });
      fs.createReadStream(file).pipe(res);
    });
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port })));
}

function run(cmd, args) {
  return new Promise((resolve, reject) => {
    const p = spawn(cmd, args, { stdio: ['ignore', 'ignore', 'pipe'] });
    let err = '';
    p.stderr.on('data', (d) => { err += d; });
    p.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`${cmd} ${code}: ${err.slice(-600)}`))));
  });
}

module.exports = { REAL, ATLAS, OUT, RAW, STILLS, FPS, SIZE, DATE, encoder, serveDir, run, shotFor, fill };
