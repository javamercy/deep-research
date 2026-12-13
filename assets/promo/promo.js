/* delve-anything promo.
 *
 * Every frame is a pure function of time: `createPromo(canvas, options).draw(seconds)`.
 * Nothing depends on the clock, so the browser preview and the exported video match.
 *
 * Reading order: copy -> icons -> timing -> layout -> flow line -> camera -> nodes -> ending -> cuts.
 */

// ---------------------------------------------------------------- copy & look

const COPY = {
  question: 'What happens to information that falls into a black\u00a0hole?',
  clarify: 'Should I focus on the paradox’s history, or on the latest solutions?',
  answer: 'Solutions since 2019, and what physicists still\u00a0dispute.',
  tasks: ['Hawking radiation', 'Holography', 'Open objections'],
  recon: ['information paradox', 'solutions since 2019', 'open disputes'],
  searches: ['island formula 2019', 'Page curve results', 'replica wormholes'],
  report: 'Information paradox',
};

/** 60% ground, 30% ink, 10% flow. The flow colour only ever marks what is running right now. */
export const THEMES = {
  red: { label: 'Swiss Red', ground: [255, 255, 255], ink: [26, 26, 26], flow: [227, 38, 46] },
  blue: { label: 'Klein Blue', ground: [255, 255, 255], ink: [17, 20, 34], flow: [28, 63, 255] },
  pine: { label: 'Pine & Orange', ground: [243, 247, 244], ink: [14, 54, 43], flow: [232, 84, 20] },
  cobalt: { label: 'Cobalt & Coral', ground: [240, 245, 252], ink: [24, 44, 140], flow: [240, 72, 62] },
  emerald: { label: 'Graphite & Emerald', ground: [246, 247, 248], ink: [43, 48, 56], flow: [0, 145, 90] },
  midnight: { label: 'Midnight & Amber', ground: [15, 22, 41], ink: [237, 241, 248], flow: [255, 176, 32], shadow: [0, 0, 0] },
};
const FONT = '"Helvetica Neue", Helvetica, Arial, sans-serif';

/** Line icons on a 24 x 24 grid. */
const ICONS = {
  user: 'M8 8a4 4 0 1 0 8 0a4 4 0 1 0 -8 0M4 21c0-4.2 3.4-6.5 8-6.5s8 2.3 8 6.5',
  ask: 'M6 4h12a2.5 2.5 0 0 1 2.5 2.5v7a2.5 2.5 0 0 1 -2.5 2.5h-6.5l-4.5 4v-4h-1a2.5 2.5 0 0 1 -2.5 -2.5v-7a2.5 2.5 0 0 1 2.5 -2.5zM10 8.6a2 2 0 1 1 2.7 1.9c-.5.2-.7.5-.7 1M12 13.4v.02',
  brief: 'M8 4.5h-1.5a2 2 0 0 0 -2 2v12.5a2 2 0 0 0 2 2h11a2 2 0 0 0 2 -2v-12.5a2 2 0 0 0 -2 -2h-1.5M9.5 2.8h5a1 1 0 0 1 1 1v1.5a1 1 0 0 1 -1 1h-5a1 1 0 0 1 -1 -1v-1.5a1 1 0 0 1 1 -1zM8.5 11h7M8.5 15h4.5',
  recon: 'M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0M15.9 8.1l-2.3 5.5l-5.5 2.3l2.3-5.5z',
  plan: 'M10 6h10.5M10 12h10.5M10 18h10.5M3.5 6l1.2 1.2l2.3-2.4M3.5 12l1.2 1.2l2.3-2.4M3.5 18l1.2 1.2l2.3-2.4',
  hub: 'M9.6 5a2.4 2.4 0 1 0 4.8 0a2.4 2.4 0 1 0 -4.8 0M2.8 18a2.4 2.4 0 1 0 4.8 0a2.4 2.4 0 1 0 -4.8 0M16.4 18a2.4 2.4 0 1 0 4.8 0a2.4 2.4 0 1 0 -4.8 0M12 7.4v5M12 12.4l-5 3.9M12 12.4l5 3.9',
  bot: 'M7 8h10a3 3 0 0 1 3 3v5a3 3 0 0 1 -3 3h-10a3 3 0 0 1 -3 -3v-5a3 3 0 0 1 3 -3zM12 8v-3.5M12 3.6v.02M9 12.6v1.6M15 12.6v1.6M1.6 12.5v2.5M22.4 12.5v2.5',
  web: 'M3 12a9 9 0 1 0 18 0a9 9 0 1 0 -18 0M3 12h18M12 3c2.6 2.6 3.6 5.6 3.6 9s-1 6.400-3.600 9c-2.600-2.600-3.600-5.600-3.600-9s1-6.400 3.600-9',
  merge: 'M5 3.500v3.500c0 4.500 7 3.500 7 8.500v5M19 3.500v3.500c0 4.500-7 3.500-7 8.500M12 3.500v12M8.800 17.500l3.200 3.200l3.200-3.200',
  shield: 'M12 2.800l7.800 3v5.700c0 4.900-3.300 8.200-7.800 9.700c-4.500-1.500-7.800-4.800-7.800-9.700v-5.700zM8.600 12l2.400 2.400l4.500-4.700',
  pen: 'M4 20l1.100-4.800l11-11a1.900 1.900 0 0 1 2.700 0l1 1a1.900 1.900 0 0 1 0 2.700l-11 11zM13.600 6.700l3.700 3.700',
  review: 'M3.300 10.500a7.200 7.200 0 1 0 14.400 0a7.200 7.200 0 1 0 -14.400 0M15.800 15.800l5 5M7.500 10.600l2.100 2.100l3.900-4',
  report: 'M7.500 2.800h7l5 5v11a2.400 2.400 0 0 1 -2.400 2.400h-9.600a2.400 2.400 0 0 1 -2.400 -2.400v-13.600a2.400 2.400 0 0 1 2.400 -2.400zM14.300 2.800v5.200h5.200M9 13h6.500M9 17h4',
  radiation: 'M8.8 12a3.2 3.2 0 1 0 6.4 0a3.2 3.2 0 1 0 -6.4 0M16.5 6.6a7 7 0 0 1 0 10.8M7.5 6.6a7 7 0 0 0 0 10.8M18.6 4.1a10.3 10.3 0 0 1 0 15.8M5.4 4.1a10.3 10.3 0 0 0 0 15.8',
  hologram: 'M12 2.800l8 4.600v9.200l-8 4.600l-8-4.600v-9.200zM4 7.400l8 4.600l8-4.600M12 12v9.200',
  scales: 'M12 3.200v17.300M7.500 20.500h9M4.500 6.200h15M4.500 6.200l-2.700 7a2.700 2.700 0 0 0 5.400 0zM19.500 6.200l-2.700 7a2.700 2.700 0 0 0 5.400 0z',
};
const TASK_ICONS = ['radiation', 'hologram', 'scales'];

// --------------------------------------------------------------------- timing

const T = {
  ask: 0.4, typeStart: 0.5, typeEnd: 2.0, askOut: 2.8,
  clarifyIn: 3.3, answerStart: 4.5, answerEnd: 5.5, clarifyOut: 6.4,
  briefIn: 6.9, briefOut: 9.1,
  reconIn: 9.6, reconOut: 12.4,
  planIn: 12.9, planOut: 14.7,
  supIn: 15.2, supOut: 16.5,
  subIn: 17.1, diveStart: 18.4, diveEnd: 19.4,
  riseStart: 25.0, riseEnd: 25.9, subOut: 26.3,
  writeIn: 27.0, writeOut: 28.6,
  reviewIn: 29.1, reviewOut: 30.8,
  reportIn: 31.3, reportOut: 33.3,
  mapStart: 33.4, settle: 34.6, mapEnd: 35.6, traceEnd: 37.6, end: 39.4,
};

/** Inside one sub-agent. */
const I = {
  agentIn: 19.4, agentOut: 20.1, searchIn: 20.5, searchOut: 21.9,
  synthIn: 22.3, synthOut: 23.4, verifyIn: 23.7, verifyOut: 24.9,
};

const STAGES = [
  ['Question', 0], ['Clarification', T.clarifyIn], ['Research Brief', T.briefIn], ['Recon Search', T.reconIn],
  ['Research Plan', T.planIn], ['Supervisor', T.supIn], ['Researchers', T.subIn],
  ['Writer', T.writeIn], ['Reviewer', T.reviewIn], ['Report', T.reportIn],
];
const TEAM = 6; // Index of the stage that is several agents at once.

// What each node does: [from, description]. Each shows until the next one starts.
const CAPTIONS = [
  [T.ask, 'You ask a question in plain language.'],
  [T.clarifyIn, 'Asks a quick question when key details are missing.'],
  [T.briefIn, 'Rewrites your request as a detailed research question.'],
  [T.reconIn, 'Runs quick searches to map the topic before planning.'],
  [T.planIn, 'Creates tasks with objectives and success criteria.'],
  [T.supIn, 'Manages the research and delegates tasks to sub-agents.'],
  [T.subIn, 'Sub-agents work on their tasks in parallel.'],
  [I.agentIn, 'Searches the web for evidence on its task.'],
  [I.searchIn, 'Summarizes each page and keeps the key facts.'],
  [I.synthIn, 'Organizes the facts into cited findings.'],
  [I.verifyIn, 'Checks every finding against its sources.'],
  [T.riseEnd - 0.5, 'Sub-agents return their verified findings.'],
  [T.writeIn, 'Writes one report from the verified findings.'],
  [T.reviewIn, 'Audits the draft and fixes only what is wrong.'],
  [T.reportIn, 'Delivers the final report with numbered sources.'],
];

// README loop: [from, to, speed]. Segments cross-fade, and the last one fades into the first.
const LOOP = [
  [1.2, 2.8, 1.3], [4.4, 6.4, 1.5], [7.1, 9.1, 1.6], [9.8, 12.4, 1.8], [13.1, 14.7, 1.6], [15.3, 18.4, 1.9],
  [19.5, 24.8, 2.4], [27.1, 28.6, 1.6], [29.2, 30.7, 1.6], [31.4, 39.0, 2.3],
];
const FADE = 0.2;

// -------------------------------------------------------------------- helpers

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const lerp = (a, b, k) => a + (b - a) * k;
const prog = (t, a, b) => clamp((t - a) / (b - a));
const inOut = k => (k < 0.5 ? 4 * k ** 3 : 1 - (-2 * k + 2) ** 3 / 2);
const out = k => 1 - (1 - k) ** 3;
const smooth = k => k * k * (3 - 2 * k);
const color = (rgb, a = 1) => `rgba(${rgb.map(Math.round)},${clamp(a)})`;
const mix = (a, b, k) => a.map((v, i) => lerp(v, b[i], k));

// ---------------------------------------------------------------------- paths

/** Boxes are centred on x, y. `r` is the corner radius; half the size makes a circle. */
const box = (x, y, w, h, r = 26) => ({ x, y, w, h, r });
const port = (b, side) => ({
  l: { x: b.x - b.w / 2, y: b.y }, r: { x: b.x + b.w / 2, y: b.y },
  t: { x: b.x, y: b.y - b.h / 2 }, b: { x: b.x, y: b.y + b.h / 2 },
}[side]);

function path(points) {
  const at = [0];
  for (let i = 1; i < points.length; i++) {
    at.push(at[i - 1] + Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y));
  }
  return { points, at, length: at[at.length - 1] };
}

/** Points of `p` between two fractions of its length, corners included. */
function slice(p, from, to) {
  const a = from * p.length;
  const b = to * p.length;
  const at = d => {
    let i = 1;
    while (i < p.at.length - 1 && p.at[i] < d) i++;
    const f = (d - p.at[i - 1]) / (p.at[i] - p.at[i - 1] || 1);
    return { x: lerp(p.points[i - 1].x, p.points[i].x, f), y: lerp(p.points[i - 1].y, p.points[i].y, f) };
  };
  return [at(a), ...p.points.filter((_, i) => p.at[i] > a && p.at[i] < b), at(b)];
}

/** Connector through `points` with rounded corners. */
function rounded(points, radius = 22) {
  const clean = points.filter((p, i) => !i || Math.hypot(p.x - points[i - 1].x, p.y - points[i - 1].y) > 0.5);
  const all = [clean[0]];
  for (let i = 1; i < clean.length - 1; i++) {
    const [a, c, b] = [clean[i - 1], clean[i], clean[i + 1]];
    const la = Math.hypot(a.x - c.x, a.y - c.y);
    const lb = Math.hypot(b.x - c.x, b.y - c.y);
    const r = Math.min(radius, la / 2, lb / 2);
    const p = { x: c.x + ((a.x - c.x) / la) * r, y: c.y + ((a.y - c.y) / la) * r };
    const q = { x: c.x + ((b.x - c.x) / lb) * r, y: c.y + ((b.y - c.y) / lb) * r };
    for (let s = 0; s <= 8; s++) {
      const k = s / 8;
      all.push({
        x: (1 - k) ** 2 * p.x + 2 * k * (1 - k) * c.x + k * k * q.x,
        y: (1 - k) ** 2 * p.y + 2 * k * (1 - k) * c.y + k * k * q.y,
      });
    }
  }
  all.push(clean[clean.length - 1]);
  return all;
}

/** Right-angled connector. `bend` is where the cross-piece sits along the main axis. */
const elbow = (a, b, axis, bend) => rounded(axis === 'x'
  ? [a, { x: bend, y: a.y }, { x: bend, y: b.y }, b]
  : [a, { x: a.x, y: bend }, { x: b.x, y: bend }, b]);

/** Both ways round a box from one side to another. Together they cover the whole border. */
function around(b, from, to) {
  const r = Math.min(b.r, b.w / 2, b.h / 2);
  const ring = [];
  const corner = (sx, sy, deg) => {
    for (let i = 0; i <= 12; i++) {
      const a = ((deg + (i / 12) * 90) * Math.PI) / 180;
      ring.push({ x: b.x + sx * (b.w / 2 - r) + Math.cos(a) * r, y: b.y + sy * (b.h / 2 - r) + Math.sin(a) * r });
    }
  };
  ring.push({ ...port(b, 't'), side: 't' });
  corner(1, -1, -90);
  ring.push({ ...port(b, 'r'), side: 'r' });
  corner(1, 1, 0);
  ring.push({ ...port(b, 'b'), side: 'b' });
  corner(-1, 1, 90);
  ring.push({ ...port(b, 'l'), side: 'l' });
  corner(-1, -1, 180);
  const start = ring.findIndex(p => p.side === from);
  const walk = step => {
    const points = [ring[start]];
    for (let i = start + step; ; i += step) {
      const p = ring[((i % ring.length) + ring.length) % ring.length];
      points.push(p);
      if (p.side === to) return path(points);
    }
  };
  return [walk(1), walk(-1)];
}

const union = (...bs) => {
  const x0 = Math.min(...bs.map(b => b.x - b.w / 2));
  const x1 = Math.max(...bs.map(b => b.x + b.w / 2));
  const y0 = Math.min(...bs.map(b => b.y - b.h / 2));
  const y1 = Math.max(...bs.map(b => b.y + b.h / 2));
  return box((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0);
};

// ------------------------------------------------------------------ flow steps

/** The line runs along a connector, then its tail follows it into the next node. */
const wire = (points, t0, t1, show) => ({ kind: 'wire', paths: [path(points)], t0, t1, d0: t1, d1: t1 + 0.45, show });

/** The line wraps the whole border, holds while the node works, then drains towards the exit. */
const visit = (b, from, to, t0, t1) => ({
  kind: 'node', paths: around(b, from, to), t0, t1: Math.min(t1, t0 + 0.8), d0: t1, d1: t1 + 0.5,
});

// --------------------------------------------------------------------- layout

/** Landscape flows left to right; square and portrait flow top to bottom. Sub-agents always stack. */
function buildWorld(wide) {
  const ask = wide ? box(-60, 0, 760, 172, 86) : box(0, 0, 700, 172, 86);
  const clarify = wide ? box(800, 0, 680, 262, 32) : box(0, 350, 700, 262, 32);
  const brief = wide ? box(1590, 0, 620, 320, 32) : box(0, 755, 660, 320, 32);
  const recon = wide ? box(2390, 0, 700, 340, 32) : box(0, 1199, 700, 340, 32);
  const plan = wide ? box(3130, 0, 500, 380, 32) : box(0, 1673, 500, 380, 32);
  const sup = wide ? box(3645, 0, 168, 168, 84) : box(0, 2062, 168, 168, 84);
  const subs = [0, 1, 2].map(i => (wide ? box(4200, (i - 1) * 168, 440, 132) : box(0, 2362 + i * 168, 480, 132)));
  const writer = wide ? box(4830, 0, 340, 300, 32) : box(0, 3058, 380, 300, 32);
  const reviewer = wide ? box(5330, 0, 340, 300, 32) : box(0, 3478, 380, 300, 32);
  const report = wide ? box(5880, 0, 420, 540, 18) : box(0, 4028, 420, 540, 18);

  const [inn, ex] = wide ? ['l', 'r'] : ['t', 'b'];
  const between = (a, b, t0, t1, show) => wire([port(a, ex), port(b, inn)], t0, t1, show);
  const fanOut = subs.map(b => {
    const a = port(sup, ex);
    const z = port(b, 'l');
    if (wide) return elbow(a, z, 'x', (a.x + z.x) / 2);
    const y = subs[0].y - subs[0].h / 2 - 52;
    return rounded([a, { x: a.x, y }, { x: z.x - 64, y }, { x: z.x - 64, y: z.y }, z]);
  });
  const fanIn = subs.map(b => {
    const a = port(b, 'r');
    const z = port(writer, inn);
    if (wide) return elbow(a, z, 'x', (a.x + z.x) / 2);
    const y = subs[2].y + subs[2].h / 2 + 52;
    return rounded([a, { x: a.x + 64, y: a.y }, { x: a.x + 64, y }, { x: z.x, y }, z]);
  });

  const flow = [
    visit(ask, inn, ex, T.ask, T.askOut),
    between(ask, clarify, T.askOut, T.clarifyIn, 2.5),
    visit(clarify, inn, ex, T.clarifyIn, T.clarifyOut),
    between(clarify, brief, T.clarifyOut, T.briefIn, T.clarifyOut - 0.3),
    visit(brief, inn, ex, T.briefIn, T.briefOut),
    between(brief, recon, T.briefOut, T.reconIn, T.briefOut - 0.3),
    visit(recon, inn, ex, T.reconIn, T.reconOut),
    between(recon, plan, T.reconOut, T.planIn, T.reconOut - 0.3),
    visit(plan, inn, ex, T.planIn, T.planOut),
    between(plan, sup, T.planOut, T.supIn, T.planOut - 0.3),
    visit(sup, inn, ex, T.supIn, T.supOut),
    ...fanOut.map(p => wire(p, T.supOut, T.subIn, T.supIn + 0.2)),
    ...subs.map(b => visit(b, 'l', 'r', T.subIn, T.subOut)),
    ...fanIn.map(p => wire(p, T.subOut, T.writeIn, T.supIn + 0.7)),
    visit(writer, inn, ex, T.writeIn, T.writeOut),
    between(writer, reviewer, T.writeOut, T.reviewIn, T.writeOut - 0.4),
    visit(reviewer, inn, ex, T.reviewIn, T.reviewOut),
    between(reviewer, report, T.reviewOut, T.reportIn, T.reviewOut - 0.4),
    visit(report, inn, ex, T.reportIn, T.reportOut),
  ];
  return { ask, clarify, brief, recon, plan, sup, subs, writer, reviewer, report, flow };
}

/** The steps inside one sub-agent, seen after the camera dives into its card. */
function buildInner(wide) {
  const agent = wide ? box(-680, 0, 210, 210, 105) : box(0, -300, 360, 120, 60);
  const searches = [0, 1, 2].map(i => (wide ? box(-255, (i - 1) * 182, 380, 146) : box((i - 1) * 310, -88, 284, 176)));
  const synth = wide ? box(235, 0, 290, 300, 32) : box(-222, 180, 420, 236, 32);
  const verify = wide ? box(665, 0, 290, 300, 32) : box(222, 180, 420, 236, 32);
  const [inn, ex] = wide ? ['l', 'r'] : ['t', 'b'];
  const axis = wide ? 'x' : 'y';
  const join = (a, b, t0, t1) => wire(elbow(a, b, axis, (a[axis] + b[axis]) / 2), t0, t1, 0);
  const flow = [
    visit(agent, inn, ex, I.agentIn, I.agentOut),
    ...searches.map(b => join(port(agent, ex), port(b, inn), I.agentOut, I.searchIn)),
    ...searches.map(b => visit(b, inn, ex, I.searchIn, I.searchOut)),
    ...searches.map(b => join(port(b, ex), port(synth, inn), I.searchOut, I.synthIn)),
    visit(synth, inn, 'r', I.synthIn, I.synthOut),
    wire([port(synth, 'r'), port(verify, 'l')], I.synthOut, I.verifyIn, 0),
    visit(verify, 'l', 'r', I.verifyIn, I.verifyOut),
  ];
  return { agent, searches, synth, verify, flow, bounds: union(agent, ...searches, synth, verify) };
}

/** The whole graph as icon tiles, centred in the frame. */
function buildMap(wide, W, H) {
  const u = wide ? W / 1920 : 1;
  const tileAt = (x, y, size) => box(x, y, size * u, size * u, size * 0.26 * u);
  let tiles;
  let subs;
  if (wide) {
    const at = (column, lane = 0) => tileAt(W / 2 + (column - 4.5) * 184 * u, H / 2 + lane * 186 * u, 114);
    tiles = [0, 1, 2, 3, 4, 5, 7, 8, 9].map(column => at(column));
    subs = [-1, 0, 1].map(lane => at(6, lane));
  } else {
    const row = Math.min(330, H * 0.222);
    const at = (column, r) => tileAt(W / 2 + column * 320, H / 2 + (r - 1.5) * row, 150);
    // The second row runs back from right to left.
    tiles = [at(-1, 0), at(0, 0), at(1, 0), at(1, 1), at(0, 1), at(-1, 1), at(-1, 3), at(0, 3), at(1, 3)];
    subs = [-1, 0, 1].map(column => at(column, 2));
  }
  const [ask, clarify, brief, recon, plan, sup, writer, reviewer, report] = tiles;
  // Each hop is a group of paths that light up together.
  const hop = (...points) => points.map(p => path(p));
  const ring = (b, from, to) => around(b, from, to);
  const line = (a, b) => hop([port(a, 'r'), port(b, 'l')]);
  const back = (a, b) => hop([port(a, 'l'), port(b, 'r')]);
  const bend = (a, b, axis) => elbow(a, b, axis, (a[axis] + b[axis]) / 2);
  const hops = [
    ring(ask, 'l', 'r'), line(ask, clarify), ring(clarify, 'l', 'r'), line(clarify, brief),
    ...(wide ? [
      ring(brief, 'l', 'r'), line(brief, recon), ring(recon, 'l', 'r'), line(recon, plan),
      ring(plan, 'l', 'r'), line(plan, sup), ring(sup, 'l', 'r'),
      hop(...subs.map(p => bend(port(sup, 'r'), port(p, 'l'), 'x'))), subs.flatMap(p => ring(p, 'l', 'r')),
      hop(...subs.map(p => bend(port(p, 'r'), port(writer, 'l'), 'x'))),
    ] : [
      ring(brief, 'l', 'b'), hop([port(brief, 'b'), port(recon, 't')]), ring(recon, 't', 'l'), back(recon, plan),
      ring(plan, 'r', 'l'), back(plan, sup), ring(sup, 'r', 'b'),
      hop(...subs.map(p => bend(port(sup, 'b'), port(p, 't'), 'y'))), subs.flatMap(p => ring(p, 't', 'b')),
      hop(...subs.map(p => bend(port(p, 'b'), port(writer, 't'), 'y'))),
    ]),
    ring(writer, wide ? 'l' : 't', 'r'), line(writer, reviewer), ring(reviewer, 'l', 'r'), line(reviewer, report),
    ring(report, 'l', 'r'),
  ];
  return { ask, clarify, brief, recon, plan, sup, subs, writer, reviewer, report, hops };
}

// ---------------------------------------------------------------------- promo

export function createPromo(canvas, { ratio = 16 / 9, short = 1080, theme = 'red', captions = true } = {}) {
  if (!Object.hasOwn(THEMES, theme)) throw new Error(`Unknown theme "${theme}". Use one of: ${Object.keys(THEMES).join(', ')}.`);
  const { ground: GROUND, ink: INK, flow: FLOW, shadow: SHADOW = INK } = THEMES[theme];
  const even = v => 2 * Math.round(v / 2);
  canvas.width = even(ratio >= 1 ? short * ratio : short);
  canvas.height = even(ratio >= 1 ? short : short / ratio);
  const px = short / 1080; // All drawing below uses a frame whose short side is 1080.
  const W = canvas.width / px;
  const H = canvas.height / px;
  const ctx = canvas.getContext('2d');

  const wide = ratio > 1.25;
  const phone = ratio < 0.7; // Keeps clear of the buttons that vertical video apps overlay.
  const world = buildWorld(wide);
  const inner = buildInner(wide);
  const map = buildMap(wide, W, H);

  // The scene plays in a stage; the flow indicator has its own space below it.
  const edge = wide ? 90 : 64;
  const top = phone ? 200 : 0;
  const note = captions && !wide ? 64 : 0; // Portrait keeps a strip for captions; landscape has room beside the nodes.
  const bottom = (wide ? H - 150 : phone ? H - 520 : H - 226) - note;
  const centre = { x: W / 2, y: (top + bottom) / 2 + (wide ? 14 : 0) };
  const fit = (b, max, padX = wide ? 130 : 70, padY = wide ? 70 : 50) =>
    Math.min((W - padX * 2) / b.w, (bottom - top - padY * 2) / b.h, max);

  // ------------------------------------------------------------------- camera

  const stack = union(...world.subs);
  const team = wide ? union(world.sup, stack) : union(world.sup, box(stack.x, stack.y, stack.w + 140, stack.h));
  const dive = world.subs[1];
  const diveZoom = Math.max(W / dive.w, H / dive.h) * 1.8;
  const near = wide ? 1.3 : 1.25;
  const everything = union(world.ask, stack, world.report);
  const shots = [
    { t0: 0, t1: 0, b: world.ask, max: near },
    { t0: 2.7, t1: 3.7, b: world.clarify, max: near },
    { t0: T.clarifyOut - 0.1, t1: T.briefIn + 0.3, b: world.brief, max: near },
    { t0: T.briefOut - 0.1, t1: T.reconIn + 0.3, b: world.recon, max: near },
    { t0: T.reconOut - 0.1, t1: T.planIn + 0.3, b: world.plan, max: near },
    { t0: T.planOut - 0.1, t1: T.supIn + 0.7, b: team, max: 1.2 },
    { t0: T.diveStart, t1: T.diveEnd, b: dive, zoom: diveZoom },
    { t0: T.riseStart, t1: T.riseEnd, b: team, max: 1.2 },
    { t0: T.subOut - 0.1, t1: T.writeIn + 0.3, b: world.writer, max: near },
    { t0: T.writeOut - 0.1, t1: T.reviewIn + 0.4, b: world.reviewer, max: near },
    { t0: T.reviewOut - 0.1, t1: T.reportIn + 0.4, b: world.report, max: near },
    { t0: T.mapStart, t1: T.settle + 0.15, b: everything, max: near, middle: true },
  ].map(s => ({ ...s, z: s.zoom ?? (s.middle ? Math.min((W - 120) / s.b.w, (H - 120) / s.b.h) : fit(s.b, s.max)) }));

  function camera(t) {
    let { x, y } = shots[0].b;
    let { z } = shots[0];
    let oy = centre.y;
    for (const s of shots.slice(1)) {
      const k = inOut(prog(t, s.t0, s.t1));
      if (k <= 0) break;
      // While diving the pan finishes early, so the card stays centred as it grows.
      const p = s.zoom ? out(prog(t, s.t0, s.t1)) : k;
      x = lerp(x, s.b.x, p);
      y = lerp(y, s.b.y, p);
      z = Math.exp(lerp(Math.log(z), Math.log(s.z), k));
      oy = lerp(oy, s.middle ? H / 2 : centre.y, k);
    }
    return { x, y, z, ox: centre.x, oy };
  }

  // ------------------------------------------------------------------ drawing

  let scale = 1; // Current zoom, for shadows, which canvas does not scale by itself.
  const icons = Object.fromEntries(Object.entries(ICONS).map(([k, d]) => [k, new Path2D(d)]));
  const setFont = (size, w) => { ctx.font = `${w} ${size}px ${FONT}`; };

  function text(s, x, y, size, rgb, { w = 400, align = 'left', a = 1 } = {}) {
    if (a <= 0 || !s) return;
    setFont(size, w);
    ctx.textAlign = align;
    ctx.textBaseline = 'middle';
    ctx.fillStyle = color(rgb, a);
    ctx.fillText(s, x, y + size * 0.05);
  }

  const wraps = new Map();
  function wrap(s, size, w, max) {
    const key = `${s}|${size}|${w}|${max}`;
    if (!wraps.has(key)) {
      setFont(size, w);
      wraps.set(key, s.split(' ').reduce((rows, word) => {
        const last = rows[rows.length - 1];
        const next = last ? `${last} ${word}` : word;
        if (last && ctx.measureText(next).width > max) rows.push(word); else rows[rows.length - 1] = next;
        return rows;
      }, ['']));
    }
    return wraps.get(key);
  }

  /** Types wrapped text, centred vertically on y. Lines never reflow: wrapping uses the full text. */
  function typed(s, x, y, size, rgb, max, k, { w = 500, caret = false, lead = 1.28 } = {}) {
    const rows = wrap(s, size, w, max);
    const y0 = y - ((rows.length - 1) / 2) * size * lead;
    let left = Math.round(k * s.length);
    let done = false;
    rows.forEach((row, i) => {
      const part = row.slice(0, Math.max(0, left));
      text(part, x, y0 + i * size * lead, size, rgb, { w });
      if (caret && !done && (left <= row.length || i === rows.length - 1)) {
        setFont(size, w);
        ctx.fillStyle = color(rgb);
        ctx.fillRect(x + ctx.measureText(part).width + 3, y0 + i * size * lead - size * 0.5, 3, size);
        done = true;
      }
      left -= row.length + 1;
    });
  }

  function shape(b) {
    ctx.beginPath();
    ctx.roundRect(b.x - b.w / 2, b.y - b.h / 2, b.w, b.h, Math.min(b.r, b.w / 2, b.h / 2));
  }

  /** A raised card: soft neutral shadow and a hairline edge. */
  function card(b, fill = GROUND, edgeA = 0.16) {
    ctx.save();
    ctx.shadowColor = color(SHADOW, 0.13);
    ctx.shadowBlur = 44 * scale * px;
    ctx.shadowOffsetY = 16 * scale * px;
    ctx.fillStyle = color(fill);
    shape(b);
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = color(INK, edgeA);
    ctx.lineWidth = 1.5;
    shape(b);
    ctx.stroke();
  }

  function icon(name, x, y, size, rgb, a = 1, weight = 1.7) {
    if (a <= 0) return;
    ctx.save();
    ctx.translate(x - size / 2, y - size / 2);
    ctx.scale(size / 24, size / 24);
    ctx.strokeStyle = color(rgb, a);
    ctx.lineWidth = weight;
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.stroke(icons[name]);
    ctx.restore();
  }

  /** Solid square with a line icon: the mark that identifies a node. */
  function tile(b, name, fill = INK, ink = GROUND) {
    ctx.fillStyle = color(fill);
    shape(b);
    ctx.fill();
    icon(name, b.x, b.y, Math.min(b.w, b.h) * 0.56, ink);
  }

  /** Placeholder for a line of writing. */
  function bar(x, y, w, k, rgb, a = 1, h = 10) {
    if (k <= 0.01) return;
    ctx.fillStyle = color(rgb, a);
    ctx.beginPath();
    ctx.roundRect(x, y - h / 2, Math.max(h, w * k), h, h / 2);
    ctx.fill();
  }

  function trace(points) {
    ctx.beginPath();
    points.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.stroke();
  }

  /** Filled disc with a tick that draws itself. */
  function badge(x, y, r, k, fill, ink) {
    if (k <= 0) return;
    ctx.save();
    ctx.globalAlpha *= smooth(prog(k, 0, 0.4));
    ctx.fillStyle = color(fill);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 7);
    ctx.fill();
    ctx.strokeStyle = color(ink);
    ctx.lineWidth = r * 0.22;
    ctx.lineCap = ctx.lineJoin = 'round';
    trace(slice(path([{ x: x - r * 0.4, y: y + r * 0.04 }, { x: x - r * 0.1, y: y + r * 0.32 }, { x: x + r * 0.42, y: y - r * 0.3 }]), 0, smooth(k)));
    ctx.restore();
  }

  function appear(t, at, draw) {
    const k = prog(t, at, at + 0.5);
    if (k <= 0) return;
    ctx.save();
    ctx.globalAlpha *= smooth(k);
    ctx.translate(0, (1 - out(k)) * 22);
    draw();
    ctx.restore();
  }

  // ---------------------------------------------------------------- flow line

  const thin = z => 1 / Math.max(0.8, Math.min(z, 1.5));

  function drawWires(flow, t, rgb, z) {
    ctx.save();
    ctx.lineWidth = 2.5 * thin(z);
    ctx.strokeStyle = color(rgb, 0.28);
    for (const s of flow) {
      const k = s.kind === 'wire' ? smooth(prog(t, s.show, s.show + 0.5)) : 0;
      if (k > 0) trace(slice(s.paths[0], 0, k));
    }
    ctx.restore();
  }

  function drawFlow(flow, t, z, kind) {
    ctx.save();
    ctx.lineWidth = 5 * thin(z);
    ctx.lineJoin = ctx.lineCap = 'round';
    ctx.strokeStyle = color(FLOW);
    for (const s of flow) {
      if (s.kind !== kind) continue;
      const head = smooth(prog(t, s.t0, s.t1));
      const tail = smooth(prog(t, s.d0, s.d1));
      if (head > tail) for (const p of s.paths) trace(slice(p, tail, head));
    }
    ctx.restore();
  }

  // -------------------------------------------------------------------- nodes

  const L = b => b.x - b.w / 2;
  const R = b => b.x + b.w / 2;
  const C = b => b.y - b.h / 2;

  // Where each node's icon tile sits. The ending lifts these tiles out into the map.
  const marks = {
    ask: box(L(world.ask) + 86, world.ask.y, 108, 108, 54),
    clarify: box(L(world.clarify) + 68, C(world.clarify) + 68, 72, 72, 20),
    brief: box(L(world.brief) + 64, C(world.brief) + 62, 68, 68, 19),
    recon: box(L(world.recon) + 64, C(world.recon) + 62, 68, 68, 19),
    plan: box(L(world.plan) + 64, C(world.plan) + 62, 68, 68, 19),
    sup: world.sup,
    subs: world.subs.map(b => box(L(b) + 62, b.y, 80, 80, 22)),
    writer: box(L(world.writer) + 64, C(world.writer) + 62, 68, 68, 19),
    reviewer: box(L(world.reviewer) + 64, C(world.reviewer) + 62, 68, 68, 19),
    report: box(L(world.report) + 72, C(world.report) + 74, 68, 68, 19),
  };

  function drawAsk(t) {
    const b = world.ask;
    appear(t, -0.5, () => {
      card(b);
      tile(marks.ask, 'user');
      const x = L(b) + 166;
      typed(COPY.question, x, b.y, 31, INK, b.w - 166 - 56, prog(t, T.typeStart, T.typeEnd), { caret: t < T.askOut - 0.3 });
    });
  }

  function drawClarify(t) {
    const b = world.clarify;
    appear(t, 2.8, () => {
      card(b);
      tile(marks.clarify, 'ask');
      typed(COPY.clarify, L(b) + 126, C(b) + 68, 29, INK, b.w - 160, prog(t, 3.5, 4.1));
      // The reply is the user's own message, so it sits on the right and is solid.
      const k = smooth(prog(t, 4.25, 4.55));
      if (k <= 0) return;
      ctx.save();
      ctx.globalAlpha *= k;
      const f = box(b.x + 30, C(b) + 180, b.w - 124, 104, 24);
      ctx.fillStyle = color(INK);
      ctx.beginPath();
      ctx.roundRect(L(f), C(f), f.w, f.h, [24, 24, 6, 24]);
      ctx.fill();
      typed(COPY.answer, L(f) + 30, f.y, 27, GROUND, f.w - 70, prog(t, T.answerStart, T.answerEnd), { caret: t < T.clarifyOut - 0.3 });
      ctx.restore();
    });
  }

  /** Connector inside a card: a hairline that the flow passes along once. */
  function pass(points, t, t0, t1) {
    ctx.save();
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.lineWidth = 2;
    ctx.strokeStyle = color(INK, 0.28);
    trace(points);
    const head = smooth(prog(t, t0, t1));
    const tail = smooth(prog(t, t0 + (t1 - t0) * 0.5, t1 + 0.3));
    ctx.lineWidth = 4;
    ctx.strokeStyle = color(FLOW);
    if (head > tail) trace(slice(path(points), tail, head));
    ctx.restore();
  }

  /** The question and the answer flow together into one paragraph. */
  function drawBrief(t) {
    const b = world.brief;
    const at = T.briefIn;
    appear(t, T.clarifyOut, () => {
      card(b);
      tile(marks.brief, 'brief');
      text('Research brief', L(b) + 116, C(b) + 62, 30, INK, { w: 700 });
      const sheet = box(R(b) - 178, C(b) + 206, 292, 172, 18);
      const talk = [box(L(b) + 127, C(b) + 160, 190, 80, 20), box(L(b) + 127, C(b) + 252, 190, 80, 20)];
      talk.forEach(m => pass(elbow(port(m, 'r'), port(sheet, 'l'), 'x', (R(m) + L(sheet)) / 2), t, at + 0.35, at + 1));
      talk.forEach((m, i) => {
        ctx.fillStyle = color(mix(GROUND, INK, i ? 1 : 0.08));
        shape(m);
        ctx.fill();
        [0.95, 0.6].forEach((f, n) => bar(L(m) + 22, m.y - 12 + n * 24, (m.w - 44) * f, 1, i ? GROUND : INK, 0.6, 10));
      });
      ctx.fillStyle = color(GROUND);
      shape(sheet);
      ctx.fill();
      ctx.strokeStyle = color(INK, 0.28);
      ctx.lineWidth = 1.5;
      ctx.stroke();
      [1, 0.9, 0.96, 0.6].forEach((f, n) => {
        const from = at + 0.85 + n * 0.15;
        bar(L(sheet) + 24, C(sheet) + 38 + n * 32, (sheet.w - 48) * f, out(prog(t, from, from + 0.4)), INK, 1, 12);
      });
    });
  }

  // Recon results as a small map of the topic: [x, y, size] from -1 to 1, three points per search.
  const FOUND = [
    [-0.72, -0.5, 9], [-0.3, -0.72, 6], [-0.28, -0.12, 12],
    [0.22, -0.6, 8], [0.72, -0.5, 6], [0.38, -0.04, 10],
    [-0.66, 0.5, 7], [-0.08, 0.6, 9], [0.64, 0.56, 7],
  ];
  const LINKS = [[0, 1], [0, 2], [1, 2], [3, 4], [3, 5], [4, 5], [6, 7], [7, 8], [2, 5], [2, 6], [2, 7], [5, 8], [5, 7], [1, 3]];

  /** Three quick searches at once. What they find links up into a map of the topic. */
  function drawRecon(t) {
    const b = world.recon;
    const at = T.reconIn;
    appear(t, T.briefOut, () => {
      card(b);
      tile(marks.recon, 'recon');
      text('Recon search', L(b) + 116, C(b) + 62, 30, INK, { w: 700 });
      const area = box(R(b) - 140, C(b) + 212, 216, 188, 18);
      const rows = [0, 1, 2].map(i => box(L(b) + 198, C(b) + 146 + i * 66, 336, 56, 16));
      rows.forEach((q, i) => {
        pass(elbow(port(q, 'r'), port(area, 'l'), 'x', (R(q) + L(area)) / 2), t, at + 0.75 + i * 0.12, at + 1.2 + i * 0.12);
        ctx.fillStyle = color(mix(GROUND, INK, 0.055));
        shape(q);
        ctx.fill();
        icon('web', L(q) + 32, q.y, 28, INK);
        typed(COPY.recon[i], L(q) + 60, q.y, 22, INK, 400, prog(t, at + 0.15 + i * 0.1, at + 0.65 + i * 0.1));
      });
      ctx.fillStyle = color(GROUND);
      shape(area);
      ctx.fill();
      ctx.strokeStyle = color(INK, 0.28);
      ctx.lineWidth = 1.5;
      ctx.stroke();
      const spot = ([x, y]) => ({ x: area.x + x * (area.w / 2 - 14), y: area.y + y * (area.h / 2 - 12) });
      ctx.save();
      ctx.strokeStyle = color(INK, 0.35);
      ctx.lineWidth = 2;
      LINKS.forEach(([m, n], i) => {
        const k = smooth(prog(t, at + 1.6 + i * 0.04, at + 1.9 + i * 0.04));
        if (k > 0) trace(slice(path([spot(FOUND[m]), spot(FOUND[n])]), 0, k));
      });
      FOUND.forEach((f, i) => {
        const k = out(prog(t, at + 1.15 + Math.floor(i / 3) * 0.12 + (i % 3) * 0.07, at + 1.5 + Math.floor(i / 3) * 0.12 + (i % 3) * 0.07));
        if (k <= 0) return;
        const p = spot(f);
        ctx.fillStyle = color(INK);
        ctx.beginPath();
        ctx.arc(p.x, p.y, f[2] * k, 0, 7);
        ctx.fill();
      });
      ctx.restore();
    });
  }

  /** Each task gets an objective and success criteria. The dots stand for their text. */
  function drawPlan(t) {
    const b = world.plan;
    appear(t, T.reconOut, () => {
      card(b);
      tile(marks.plan, 'plan');
      text('Research plan', L(b) + 116, C(b) + 62, 30, INK, { w: 700 });
      COPY.tasks.forEach((label, i) => {
        const at = T.planIn + 0.2 + i * 0.22;
        const k = prog(t, at, at + 0.4);
        if (k <= 0) return;
        ctx.save();
        ctx.globalAlpha *= smooth(k);
        ctx.translate((1 - out(k)) * 18, 0);
        const f = box(b.x, C(b) + 150 + i * 84, b.w - 48, 76, 16);
        ctx.fillStyle = color(INK, 0.055);
        shape(f);
        ctx.fill();
        icon(TASK_ICONS[i], L(f) + 38, f.y, 32, INK);
        text(label, L(f) + 74, f.y - 14, 24, INK, { w: 700 });
        [['Objective', 0, 86], ['Success criteria', 152, 138]].forEach(([name, dx, w], n) => {
          const x = L(f) + 74 + dx;
          text(name, x, f.y + 17, 18, INK, { a: 0.65 });
          [0, 1, 2].forEach(d => {
            const from = at + 0.3 + n * 0.2 + d * 0.1;
            ctx.fillStyle = color(INK, smooth(prog(t, from, from + 0.15)));
            ctx.beginPath();
            ctx.arc(x + w + 4 + d * 10, f.y + 20, 2.6, 0, 7);
            ctx.fill();
          });
        });
        ctx.restore();
      });
    });
  }

  function drawSupervisor(t) {
    const b = world.sup;
    appear(t, T.planOut - 0.1, () => {
      card(b, INK, 0);
      ctx.strokeStyle = color(GROUND, 0.28);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(b.x, b.y, 69, 0, 7);
      ctx.stroke();
      icon('hub', b.x, b.y, 76, GROUND, 1, 1.5);
      if (wide) text('Supervisor', b.x, b.y + 122, 28, INK, { w: 700, align: 'center' });
      else text('Supervisor', b.x + 112, b.y, 28, INK, { w: 700 });
    });
  }

  function drawSub(t, i, inside) {
    const b = world.subs[i];
    appear(t, T.supIn + 0.2 + i * 0.1, () => {
      const dark = i === 1 ? smooth(prog(t, T.diveStart, T.diveStart + 0.4)) * (1 - smooth(prog(t, T.riseEnd - 0.4, T.riseEnd))) : 0;
      const ink = mix(INK, GROUND, dark);
      card(b, mix(GROUND, INK, dark)); // Turns dark as the camera enters it.
      ctx.save();
      if (i === 1) ctx.globalAlpha *= 1 - smooth(prog(inside, 0, 0.4));
      tile(marks.subs[i], 'bot', mix(INK, GROUND, dark), mix(GROUND, INK, dark));
      const x = L(b) + 126;
      text(`Sub-agent ${i + 1}`, x, b.y - 32, 21, ink, { a: 0.66 });
      text(COPY.tasks[i], x, b.y - 2, 28, ink, { w: 700 });
      const w = (R(b) - 34 - x - 24) / 4;
      const k = prog(t, T.subIn + 0.2, T.subOut - 0.1) * 4;
      for (let s = 0; s < 4; s++) {
        bar(x + s * (w + 8), b.y + 36, w, 1, ink, 0.15, 7);
        bar(x + s * (w + 8), b.y + 36, w, clamp(k - s), ink, 1, 7);
      }
      badge(R(b) - 42, b.y - 24, 17, prog(t, T.subOut - 0.1, T.subOut + 0.25), ink, mix(GROUND, INK, dark));
      ctx.restore();
    });
  }

  function drawWriter(t) {
    const b = world.writer;
    appear(t, T.supIn + 0.7, () => {
      card(b);
      tile(marks.writer, 'pen');
      text('Writer', L(b) + 116, C(b) + 62, 30, INK, { w: 700 });
      const x = L(b) + 32;
      const w = b.w - 64;
      [1, 0.9, 0.96, 0.55].forEach((f, i) => {
        const at = T.writeIn + 0.2 + i * 0.3;
        bar(x, C(b) + 142 + i * 36, w * f, 1, INK, 0.09, 13);
        bar(x, C(b) + 142 + i * 36, w * f, smooth(prog(t, at, at + 0.35)), INK, 1, 13);
      });
    });
  }

  /** A line that fades and is replaced by a shorter one. `k` 0 leaves it as it is. */
  function revise(x, y, w, k, rgb, h = 13) {
    bar(x, y, w, 1, rgb, lerp(1, 0.15, prog(k, 0, 0.4)), h);
    if (k > 0) bar(x, y, w * 0.68, out(prog(k, 0.5, 1)), rgb, 1, h);
  }

  function checklist(x, w, ys, t, start, rgb, ground) {
    ys.forEach((y, i) => {
      const at = start + i * 0.3;
      const fixed = i === 1;
      revise(x, y, (w - 52) * [1, 0.94, 0.84][i], fixed ? prog(t, at, at + 0.6) : 0, rgb);
      const done = at + (fixed ? 0.45 : 0);
      ctx.strokeStyle = color(rgb, 0.3);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x + w - 15, y, 14, 0, 7);
      ctx.stroke();
      badge(x + w - 15, y, 15, prog(t, done, done + 0.3), rgb, ground);
    });
  }

  function drawReviewer(t) {
    const b = world.reviewer;
    appear(t, T.writeOut - 0.3, () => {
      card(b);
      tile(marks.reviewer, 'review');
      text('Reviewer', L(b) + 116, C(b) + 62, 30, INK, { w: 700 });
      checklist(L(b) + 32, b.w - 64, [0, 1, 2].map(i => C(b) + 146 + i * 50), t, T.reviewIn + 0.35, INK, GROUND);
    });
  }

  function drawReport(t) {
    const b = world.report;
    appear(t, T.reviewOut - 0.4, () => {
      ctx.save();
      ctx.shadowColor = color(SHADOW, 0.18);
      ctx.shadowBlur = 56 * scale * px;
      ctx.shadowOffsetY = 20 * scale * px;
      ctx.fillStyle = color(GROUND);
      shape(b);
      ctx.fill();
      ctx.restore();
      ctx.strokeStyle = color(INK, 0.16);
      ctx.lineWidth = 1.5;
      shape(b);
      ctx.stroke();
      const x = L(b) + 38;
      const w = b.w - 76;
      const y0 = C(b);
      const show = at => smooth(prog(t, at, at + 0.25));
      tile(marks.report, 'report');
      text('Report', x + 88, y0 + 58, 21, INK, { a: 0.66 * show(T.reportIn) });
      text(COPY.report, x + 88, y0 + 88, 26, INK, { w: 700, a: show(T.reportIn + 0.1) });
      const cite = (cx, cy, n, at) => {
        const a = show(at);
        if (a <= 0) return;
        ctx.fillStyle = color(INK, a);
        ctx.beginPath();
        ctx.arc(cx, cy, 13, 0, 7);
        ctx.fill();
        text(String(n), cx, cy, 16, GROUND, { w: 700, align: 'center', a });
      };
      TASK_ICONS.forEach((name, i) => {
        const y = y0 + 168 + i * 92;
        const at = T.reportIn + 0.25 + i * 0.28;
        ctx.fillStyle = color(INK, 0.06 * show(at));
        shape(box(x + 29, y + 14, 58, 58, 16));
        ctx.fill();
        icon(name, x + 29, y + 14, 32, INK, show(at));
        const ws = [[1, 0.62], [0.92, 0.7], [0.97, 0.5]][i];
        ws.forEach((f, j) => bar(x + 82, y + 2 + j * 26, (w - 82) * f, out(prog(t, at + 0.1 + j * 0.12, at + 0.45 + j * 0.12)), INK, j ? 0.2 : 0.85, 11));
        cite(x + 82 + (w - 82) * ws[1] + 26, y + 28, i + 1, at + 0.5);
      });
      const at = T.reportIn + 1.15;
      ctx.fillStyle = color(INK, 0.16 * show(at));
      ctx.fillRect(x, y0 + 440, w, 1.5);
      for (let i = 0; i < 3; i++) {
        const cx = x + 13 + i * (w / 3);
        cite(cx, y0 + 484, i + 1, at + i * 0.1);
        bar(cx + 24, y0 + 484, w / 3 - 54, out(prog(t, at + i * 0.1, at + 0.35 + i * 0.1)), INK, 0.2, 10);
      }
    });
  }

  // ----------------------------------------------------------- inside a sub-agent

  function drawInner(t, cam, alpha) {
    const z = (cam.z / diveZoom) ** 0.6 * fit(inner.bounds, 1.1, wide ? 120 : 70, wide ? 80 : 60);
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.translate(cam.ox, cam.oy);
    ctx.scale(z, z);
    ctx.translate(-inner.bounds.x, -inner.bounds.y);
    drawWires(inner.flow, t, GROUND, z);
    drawFlow(inner.flow, t, z, 'wire');

    // A step is an outline while it waits and turns solid when the flow reaches it.
    const step = (b, start) => {
      const k = smooth(prog(t, start - 0.05, start + 0.3));
      ctx.fillStyle = color(mix(INK, GROUND, k));
      shape(b);
      ctx.fill();
      ctx.strokeStyle = color(GROUND, lerp(0.34, 1, k));
      ctx.lineWidth = 1.5;
      ctx.stroke();
      return { ink: mix(GROUND, INK, k), ground: mix(INK, GROUND, k) };
    };

    {
      const b = inner.agent;
      const { ink } = step(b, I.agentIn);
      if (wide) {
        icon('bot', b.x, b.y - 22, 78, ink, 1, 1.5);
        text('Researcher', b.x, b.y + 46, 25, ink, { w: 700, align: 'center' });
      } else {
        icon('bot', L(b) + 78, b.y, 66, ink, 1, 1.5);
        text('Researcher', L(b) + 132, b.y, 32, ink, { w: 700 });
      }
    }

    inner.searches.forEach((b, i) => {
      const { ink, ground } = step(b, I.searchIn);
      const s = I.searchIn + 0.1 + i * 0.08;
      const x = L(b) + 24;
      tile(box(x + 27, C(b) + 48, 54, 54, 16), 'web', ink, ground);
      const typing = prog(t, s, s + 0.45);
      if (wide) {
        if (typing > 0) typed(COPY.searches[i], x + 72, C(b) + 48, 24, ink, 400, typing);
        else text('Web search', x + 72, C(b) + 48, 24, ink, { w: 500 });
      } else {
        text('Web search', x + 68, C(b) + 48, 25, ink, { w: 700 });
      }
      for (let r = 0; r < 2; r++) {
        const a0 = s + 0.45 + r * 0.18;
        bar(x, C(b) + (wide ? 100 : 106) + r * (wide ? 22 : 28), (b.w - 48) * [0.96, 0.7, 0.84][(r + i) % 3], out(prog(t, a0, a0 + 0.35)), ink, r ? 0.2 : 0.85, 10);
      }
    });

    const rows = b => [0, 1, 2].map(i => C(b) + (wide ? 144 + i * 50 : 118 + i * 41));
    { // Scattered notes from three searches become three findings.
      const b = inner.synth;
      const { ink, ground } = step(b, I.synthIn);
      const x = L(b) + 30;
      const w = b.w - 60;
      tile(box(x + 29, C(b) + 60, 58, 58, 17), 'merge', ink, ground);
      text('Synthesis', x + 74, C(b) + 60, 27, ink, { w: 700 });
      const k = inOut(prog(t, I.synthIn + 0.4, I.synthIn + 0.9));
      rows(b).forEach((y, g) => [-1, 0, 1].forEach(j => {
        const n = g * 3 + j + 1;
        const a0 = I.synthIn + 0.08 + n * 0.03;
        const f = [0.9, 0.64, 0.8, 0.7, 0.95, 0.58, 0.84, 0.66, 0.76][n];
        bar(x, y + j * 15 * (1 - k), w * lerp(f, [1, 0.94, 0.84][g], k), out(prog(t, a0, a0 + 0.25)), ink, j ? 0.3 * (1 - k) : lerp(0.3, 1, k), lerp(7, 13, k));
      }));
    }
    { // Each finding is checked; one is corrected.
      const b = inner.verify;
      const { ink, ground } = step(b, I.verifyIn);
      const x = L(b) + 30;
      tile(box(x + 29, C(b) + 60, 58, 58, 17), 'shield', ink, ground);
      text('Verification', x + 74, C(b) + 60, 27, ink, { w: 700 });
      ctx.save();
      ctx.globalAlpha *= smooth(prog(t, I.verifyIn, I.verifyIn + 0.25));
      checklist(x, b.w - 60, rows(b), t, I.verifyIn + 0.25, ink, ground);
      ctx.restore();
    }
    drawFlow(inner.flow, t, z, 'node');
    ctx.restore();
  }

  // ------------------------------------------------------------- flow indicator

  /** Bottom left: what the node under the flow does. */
  function drawCaption(t, ink) {
    const i = CAPTIONS.findLastIndex(([at]) => t >= at);
    if (!captions || i < 0) return;
    const [at, about] = CAPTIONS[i];
    const until = CAPTIONS[i + 1]?.[0] ?? T.reportOut + 0.4;
    const k = prog(t, at, at + 0.3);
    const a = smooth(k) * (1 - smooth(prog(t, until - 0.2, until)));
    const y = (wide ? H - 186 : bottom + 30) + (1 - out(k)) * 10;
    text(about, edge, y, 32, ink, { w: 500, a });
  }

  /** All ten steps. Researchers is drawn as three lines running side by side. */
  function drawRail(t, dark) {
    const gone = smooth(prog(t, T.reportOut, T.reportOut + 0.4));
    if (gone >= 1) return;
    const ink = dark ? GROUND : INK;
    ctx.save();
    ctx.globalAlpha = 1 - gone;
    ctx.fillStyle = color(dark ? INK : GROUND);
    ctx.fillRect(0, bottom, W, H - bottom);
    drawCaption(t, ink);
    const perRow = wide ? 10 : 5;
    const y0 = wide ? H - 96 : bottom + note + 50;
    const cell = (W - edge * 2) / perRow;
    let now = 0;
    STAGES.forEach(([, at], i) => { if (t >= at) now = i; });
    STAGES.forEach(([label, at], i) => {
      const x = edge + (i % perRow) * cell;
      const y = y0 + Math.floor(i / perRow) * 88;
      const k = prog(t, at, STAGES[i + 1]?.[1] ?? T.reportOut);
      for (const lane of i === TEAM ? [-1, 0, 1] : [0]) {
        bar(x, y + lane * 10, cell - 16, 1, ink, 0.16, 5);
        bar(x, y + lane * 10, cell - 16, i === now ? k : i < now ? 1 : 0, FLOW, 1, 5);
      }
      text(label, x, y + 38, wide ? 20 : 23, ink, { w: i === now ? 700 : 400, a: i <= now ? 1 : 0.6 });
    });
    ctx.restore();
  }

  // --------------------------------------------------------------------- ending

  /** Once the camera has pulled back, every icon tile settles into the map and the line runs the whole route. */
  function drawMap(t, cam) {
    const k = inOut(prog(t, T.settle, T.mapEnd));
    if (k <= 0) return;
    const on = b => ({ x: cam.ox + (b.x - cam.x) * cam.z, y: cam.oy + (b.y - cam.y) * cam.z, w: b.w * cam.z, h: b.h * cam.z, r: b.r * cam.z });
    const settle = (from, to) => {
      const a = on(from);
      return Object.fromEntries(Object.keys(a).map(q => [q, lerp(a[q], to[q], k)]));
    };
    const shown = smooth(prog(t, T.mapEnd - 0.35, T.mapEnd + 0.1));

    const hops = map.hops.length;
    const run = prog(t, T.mapEnd + 0.1, T.traceEnd) * hops;
    ctx.save();
    ctx.lineCap = ctx.lineJoin = 'round';
    ctx.strokeStyle = color(INK, 0.28 * shown);
    ctx.lineWidth = 2.5;
    map.hops.forEach((paths, i) => { if (i % 2) paths.forEach(p => trace(p.points)); });
    const red = odd => {
      ctx.strokeStyle = color(FLOW);
      ctx.lineWidth = 5;
      map.hops.forEach((paths, i) => {
        const h = clamp(run - i);
        if (i % 2 === odd && h > 0) paths.forEach(p => trace(slice(p, 0, h)));
      });
    };
    red(1);

    const nodes = { ask: 'user', clarify: 'ask', brief: 'brief', recon: 'recon', plan: 'plan', sup: 'hub', writer: 'pen', reviewer: 'review', report: 'report' };
    for (const [id, name] of Object.entries(nodes)) tile(settle(marks[id], map[id]), name);
    map.subs.forEach((to, i) => tile(settle(marks.subs[i], to), 'bot'));
    red(0);
    ctx.restore();
  }

  // -------------------------------------------------------------------- frames

  function drawFull(t) {
    ctx.save();
    ctx.setTransform(px, 0, 0, px, 0, 0);
    ctx.globalAlpha = 1;
    ctx.fillStyle = color(GROUND);
    ctx.fillRect(0, 0, W, H);
    const cam = camera(t);
    scale = cam.z;
    const diving = t > T.diveStart && t < T.riseEnd;
    const inside = diving ? prog(Math.log(cam.z), Math.log(diveZoom * 0.3), Math.log(diveZoom * 0.85)) : 0;
    // While diving, the sub-agent's dark card grows into the ground for everything inside it.
    const ground = {
      x: cam.ox + (dive.x - cam.x) * cam.z, y: cam.oy + (dive.y - cam.y) * cam.z,
      w: dive.w * cam.z, h: dive.h * cam.z, r: dive.r * cam.z,
    };
    const slack = ground.r * 0.3;
    const covered = diving && t > T.diveStart + 0.4 && t < T.riseEnd - 0.4
      && L(ground) + slack <= 0 && C(ground) + slack <= 0 && R(ground) - slack >= W && C(ground) + ground.h - slack >= H;

    const details = 1 - smooth(prog(t, T.settle, T.settle + 0.4));
    if (details > 0) {
      ctx.save();
      ctx.globalAlpha = details;
      ctx.translate(cam.ox, cam.oy);
      ctx.scale(cam.z, cam.z);
      ctx.translate(-cam.x, -cam.y);
      drawWires(world.flow, t, INK, cam.z);
      drawFlow(world.flow, t, cam.z, 'wire');
      drawAsk(t);
      drawClarify(t);
      drawBrief(t);
      drawRecon(t);
      drawPlan(t);
      drawSupervisor(t);
      [0, 2, 1].forEach(i => drawSub(t, i, inside));
      drawWriter(t);
      drawReviewer(t);
      drawReport(t);
      drawFlow(world.flow, t, cam.z, 'node');
      ctx.restore();
    }

    const within = draw => { ctx.save(); shape(ground); ctx.clip(); draw(); ctx.restore(); };
    if (inside > 0) within(() => drawInner(t, cam, smooth(prog(inside, 0.45, 1))));
    if (!covered) drawRail(t, false); // Drawing both would leave a hairline where they meet.
    if (diving && t > T.diveStart + 0.3 && t < T.riseEnd - 0.3) within(() => drawRail(t, true));
    drawMap(t, cam);
    ctx.restore();
  }

  const pieces = [];
  let cursor = 0;
  for (const [a, b, speed] of LOOP) {
    const length = (b - a) / speed;
    pieces.push({ a, speed, start: cursor, length });
    cursor += length - FADE;
  }
  const loopLength = cursor;
  const under = document.createElement('canvas');
  under.width = canvas.width;
  under.height = canvas.height;

  function drawLoop(time) {
    const t = ((time % loopLength) + loopLength) % loopLength;
    // The final fade lands on the opening, so the last frame runs into the first.
    const live = pieces.flatMap(p => [p.start, p.start - loopLength, p.start + loopLength]
      .filter(s => t >= s && t < s + p.length).map(s => ({ p, at: t - s })))
      .sort((m, n) => n.at - m.at);
    drawFull(live[0].p.a + live[0].at * live[0].p.speed);
    if (live.length < 2) return;
    under.getContext('2d').drawImage(canvas, 0, 0);
    drawFull(live[1].p.a + live[1].at * live[1].p.speed);
    ctx.save();
    ctx.globalAlpha = 1 - smooth(prog(live[1].at, 0, FADE));
    ctx.drawImage(under, 0, 0);
    ctx.restore();
  }

  return {
    width: canvas.width,
    height: canvas.height,
    duration: { full: T.end, loop: loopLength },
    draw: (t, cut = 'full') => (cut === 'loop' ? drawLoop(t) : drawFull(clamp(t, 0, T.end))),
  };
}

export function parseRatio(value) {
  const [w, h = 1] = String(value).split(/[:x]/).map(Number);
  if (!(w > 0 && h > 0)) throw new Error(`Invalid ratio "${value}". Use width:height, for example 4:5.`);
  return w / h;
}
