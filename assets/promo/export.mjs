#!/usr/bin/env node
// Renders the promo to a file. Uses only Node built-ins, an installed Chrome, and ffmpeg
// (or img2webp for .webp), so this folder needs no packages. See README.md for examples.

import { spawn, spawnSync } from 'node:child_process';
import { createServer } from 'node:http';
import { mkdir, mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, extname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const here = import.meta.dirname;
const { values: opt } = parseArgs({
  options: {
    ratio: { type: 'string', default: '16:9' },
    cut: { type: 'string', default: 'full' },
    theme: { type: 'string', default: 'red' }, // A key of THEMES in promo.js.
    'no-captions': { type: 'boolean', default: false }, // Leaves out the text that explains each node.
    speed: { type: 'string', default: '1' }, // 1.25 plays 25% faster.
    size: { type: 'string', default: '1080' }, // Short side, in pixels.
    fps: { type: 'string', default: '60' },
    quality: { type: 'string' }, // mp4: CRF, lower is better. webp: 0-100, higher is better.
    stills: { type: 'string' }, // Comma-separated seconds; writes PNGs instead of a video.
    out: { type: 'string' },
  },
});

const fps = Number(opt.fps);
const speed = Number(opt.speed);
if (!(speed > 0)) throw new Error('--speed must be a number above 0');
const base = `delve-anything-${opt.cut}-${opt.ratio.replace(/[:x]/, 'x')}`;
const out = resolve(opt.out ?? join(here, 'out', opt.stills ? base : `${base}.mp4`));
const format = opt.stills ? 'png' : extname(out).slice(1);
if (!['png', 'mp4', 'gif', 'webp'].includes(format)) throw new Error(`Unsupported format: ${format}`);
if (!['full', 'loop'].includes(opt.cut)) throw new Error('--cut must be full or loop');

const chromePath = [
  process.env.CHROME_PATH,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/chromium',
  'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
].find(p => p && existsSync(p));
if (!chromePath) throw new Error('Chrome not found. Set CHROME_PATH.');

const files = { '/': ['index.html', 'text/html'], '/promo.js': ['promo.js', 'text/javascript'] };
const server = createServer(async (req, res) => {
  const file = files[new URL(req.url, 'http://x').pathname];
  if (!file) return res.writeHead(404).end();
  res.writeHead(200, { 'content-type': file[1] }).end(await readFile(join(here, file[0])));
});
await new Promise(done => server.listen(0, '127.0.0.1', done));

const temp = await mkdtemp(join(tmpdir(), 'promo-'));
const chrome = spawn(chromePath, [
  '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${join(temp, 'profile')}`,
  '--no-first-run', '--no-default-browser-check', '--disable-extensions', 'about:blank',
], { stdio: ['ignore', 'ignore', 'pipe'] });

try {
  const endpoint = await new Promise((done, fail) => {
    let log = '';
    chrome.stderr.on('data', d => {
      log += d;
      const m = log.match(/listening on ws:\/\/([^/]+)/);
      if (m) done(m[1]);
    });
    chrome.on('exit', () => fail(new Error(`Chrome exited early:\n${log}`)));
  });
  const page = (await (await fetch(`http://${endpoint}/json`)).json()).find(p => p.type === 'page');
  const socket = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((done, fail) => { socket.onopen = done; socket.onerror = fail; });
  let id = 0;
  const waiting = new Map();
  socket.onmessage = e => {
    const m = JSON.parse(e.data);
    waiting.get(m.id)?.(m);
    waiting.delete(m.id);
  };
  const send = (method, params = {}) => new Promise((done, fail) => {
    waiting.set(++id, m => (m.error ? fail(new Error(m.error.message)) : done(m.result)));
    socket.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async expression => {
    const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result.value;
  };

  const query = new URLSearchParams({ export: '1', ratio: opt.ratio, size: opt.size, theme: opt.theme, captions: opt['no-captions'] ? 'off' : 'on' });
  await send('Page.navigate', { url: `http://127.0.0.1:${server.address().port}/?${query}` });
  for (let i = 0; !(await evaluate('Boolean(window.promo)')); i++) {
    if (i > 100) throw new Error('The page did not load. Check --ratio and --theme.');
    await new Promise(done => setTimeout(done, 100));
  }
  const info = await evaluate('({ width: promo.width, height: promo.height, duration: promo.duration })');
  const grab = async (t, type) => Buffer.from(await evaluate(`(async () => {
    promo.draw(${t}, '${opt.cut}');
    const blob = await new Promise(done => document.getElementById('stage').toBlob(done, '${type}', 0.98));
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let s = '';
    for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768));
    return btoa(s);
  })()`), 'base64');

  if (opt.stills) {
    await mkdir(out, { recursive: true });
    for (const t of opt.stills.split(',').map(Number)) {
      await writeFile(join(out, `${t.toFixed(2).padStart(5, '0')}.png`), await grab(t, 'image/png'));
    }
  } else {
    await mkdir(dirname(out), { recursive: true });
    const total = Math.round((info.duration[opt.cut] / speed) * fps);
    const frames = [];
    let encoder;
    let encoded;
    if (format !== 'webp') {
      const args = format === 'mp4'
        ? ['-c:v', 'libx264', '-preset', 'slow', '-crf', opt.quality ?? '17', '-pix_fmt', 'yuv420p',
          '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
          '-color_trc', 'bt709', '-movflags', '+faststart']
        : ['-filter_complex', '[0:v]split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4', '-loop', '0'];
      encoder = spawn('ffmpeg', ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-c:v', 'mjpeg', '-framerate', String(fps), '-i', '-', ...args, out],
        { stdio: ['pipe', 'inherit', 'inherit'] });
      encoded = new Promise((done, fail) => {
        encoder.on('error', fail);
        encoder.on('exit', code => (code ? fail(new Error(`ffmpeg exited with ${code}`)) : done()));
      });
      encoded.catch(() => {}); // Reported by the await below.
      encoder.stdin.on('error', () => {});
    }
    for (let i = 0; i < total; i++) {
      const image = await grab((i / fps) * speed, format === 'webp' ? 'image/png' : 'image/jpeg');
      if (encoder) {
        if (!encoder.stdin.write(image)) await Promise.race([new Promise(done => encoder.stdin.once('drain', done)), encoded]);
      } else {
        frames.push(join(temp, `${String(i).padStart(5, '0')}.png`));
        await writeFile(frames[i], image);
      }
      if (process.stderr.isTTY) process.stderr.write(`\r${i + 1}/${total} frames`);
    }
    if (process.stderr.isTTY) process.stderr.write('\n');
    if (encoder) {
      encoder.stdin.end();
      await encoded;
    } else {
      // Every frame is a keyframe: partial updates leave ghosts of the previous scene.
      const run = spawnSync('img2webp', ['-loop', '0', '-kmin', '0', '-kmax', '1', '-lossy', '-q', opt.quality ?? '70', '-m', '4', '-d', String(Math.round(1000 / fps)), ...frames, '-o', out]);
      if (run.error || run.status) throw run.error ?? new Error(String(run.stderr));
    }
    console.log(`${out}  ${info.width}x${info.height}  ${(total / fps).toFixed(1)}s  ${((await stat(out)).size / 1e6).toFixed(1)} MB`);
  }
} finally {
  const closed = new Promise(done => chrome.once('exit', done));
  if (chrome.exitCode === null && chrome.kill()) await closed;
  server.close();
  await rm(temp, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}
process.exit(0);
