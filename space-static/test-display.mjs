#!/usr/bin/env node
// Guard for the displayFor() freeze fix (display.js). Two things:
//   1. COST — rendering a long English run must evaluate each token a constant
//      number of times (linear), not once per token per token to its left.
//   2. LAWS — the linear pass must produce exactly what the PRE-FIX recursive
//      displayFor() produced, for mixed zh/en buffers (canonical casing, the
//      prevEnTok reset rules, overrides, the in-flight pvChars decode, and the
//      stale-snapshot reuse).
//
// `oracle()` below is a verbatim copy of displayFor()/staleFor() as they were
// in ime.js at a420d75, kept ONLY as the differential reference. It is not a
// second implementation to maintain: ime.js cannot be imported under plain
// node (it fetches the GGUF/WASM and touches document at load time), which is
// why the display computation itself lives in the pure, importable display.js
// rather than being duplicated here.
//                                   node space-static/test-display.mjs
import { createRequire } from 'module';
import { buildDisplay, makeDisplay } from './display.js';
const require = createRequire(import.meta.url);
const { applyCanonicalCasing } = require('./casing.js');

let pass = 0, fail = 0;
function ok(cond, name, extra) {
  if (cond) { pass++; console.log('PASS  ' + name); }
  else { fail++; console.log('FAIL  ' + name + (extra ? '\n      ' + extra : '')); }
}

// ---- state under test ----------------------------------------------------
// A buffer plus the decode state displayFor reads: `overrides`, the pv* preview
// of the CURRENT buffer (pvKey===bufKey()), and the stale snapshot of the last
// successful decode.
const zh = v => ({ t: 'zh', v }), en = v => ({ t: 'en', v }), pu = v => ({ t: 'punct', v });
const bufKey = toks => toks.map(t => t.t + ':' + t.v).join('|');
function state(toks, { overrides = [], pvKey = null, pvChars = [], staleToks = [], staleChars = [] } = {}) {
  return { committed: toks, overrides, pvKey, pvChars, staleToks, staleChars };
}
// accessors(): how ime.js hands its live (reassigned / in-place-spliced) state
// to display.js. `counter` optionally counts casing() calls = the number of
// English tokens the display pass evaluated.
function accessors(s, counter) {
  return {
    committed: () => s.committed, overrides: () => s.overrides,
    pvKey: () => s.pvKey, pvChars: () => s.pvChars, bufKey: () => bufKey(s.committed),
    staleToks: () => s.staleToks, staleChars: () => s.staleChars,
    casing: (v, l, p, f, su) => {
      if (counter) {
        counter.n++;
        // Fail fast instead of hanging: an implementation that re-derives each
        // token's left context trips this long before it finishes.
        if (counter.budget && counter.n > counter.budget) throw new Error('evaluation budget exceeded: ' + counter.n);
      }
      return applyCanonicalCasing(v, l, p, f, su);
    },
  };
}

// ---- oracle: the pre-fix implementation (ime.js @ a420d75), verbatim -----
let EVALS = 0;
function oracle(s) {
  const committed = s.committed, overrides = s.overrides, pvKey = s.pvKey,
    pvChars = s.pvChars, staleToks = s.staleToks, staleChars = s.staleChars;
  const key = () => committed.map(t => t.t + ':' + t.v).join('|');
  function staleFor(i) {                       // === staleFor @ ime.js:233
    const n = committed.length, m = staleToks.length;
    if (i < m && staleToks[i].t === committed[i].t && staleToks[i].v === committed[i].v) {
      let ok = true;
      for (let k = 0; k <= i; k++) { if (k >= m || staleToks[k].t !== committed[k].t || staleToks[k].v !== committed[k].v) { ok = false; break; } }
      if (ok) return staleChars[i];
    }
    const j = m - (n - i);
    if (j >= 0 && j < m && staleToks[j].t === committed[i].t && staleToks[j].v === committed[i].v) {
      let ok = true;
      for (let k = i; k < n; k++) { const q = m - (n - k); if (q < 0 || staleToks[q].t !== committed[k].t || staleToks[q].v !== committed[k].v) { ok = false; break; } }
      if (ok) return staleChars[j];
    }
    return null;
  }
  function displayFor(i) {                     // === displayFor @ ime.js:252
    EVALS++;
    const tok = committed[i];
    if (tok.t !== 'zh') {
      let leftCtx = '';
      let prevEnTok = '';
      for (let k = 0; k < i; k++) {
        const d = displayFor(k);
        leftCtx += d;
        if (committed[k].t === 'zh') prevEnTok = '';
        else if (d !== ' ') prevEnTok = d;
      }
      return applyCanonicalCasing(tok.v, leftCtx, prevEnTok, !!tok.forcedEn, false);
    }
    if (overrides[i]) return overrides[i];
    if (pvKey === key() && pvChars[i] != null) return pvChars[i];
    const st = staleFor(i); if (st != null) return st;
    return tok.v;
  }
  return committed.map((t, i) => displayFor(i));
}

// ---- 1. LAWS: identical to the pre-fix implementation --------------------
const CASES = [
  ['all English + space tokens', state([en('python'), en(' '), en('is'), en(' '), en('fast')])],
  ['casing: google map / apple watch across a space',
    state([en('google'), en(' '), en('map'), en(' '), en('apple'), en(' '), en('watch')])],
  ['a zh token resets prevEnTok, punctuation does not',
    state([en('apple'), zh('ㄓㄜˋ'), en(' '), en('watch'), pu('。'), en('phone')])],
  ['sentence start: after a fullwidth stop vs mid-clause',
    state([en('hello'), pu('。'), en('world'), en(' '), en('and'), pu('，'), en('python')])],
  ['decode landed: pvChars for the current buffer', (() => {
    const t = [zh('ㄐㄧㄢ'), zh('ㄕ'), en(' '), en('python')];
    return state(t, { pvKey: bufKey(t), pvChars: ['簡', '體', ' ', 'python'] });
  })()],
  ['pvChars holes fall through to the stale snapshot / bopomofo', (() => {
    const t = [zh('ㄐㄧㄢ'), zh('ㄕ'), zh('ㄌㄧㄢˋ')];
    const pv = [, '體', undefined];                    // eslint-disable-line no-sparse-arrays
    return state(t, { pvKey: bufKey(t), pvChars: pv, staleToks: t, staleChars: ['前', '體', '詞'] });
  })()],
  ['a user pick (override) beats pvChars and the stale snapshot', (() => {
    const t = [zh('ㄐㄧㄢ'), zh('ㄕ'), en(' '), en('sloth')];
    return state(t, { overrides: ['簡', '事'], pvKey: bufKey(t),
      pvChars: ['簡', '體', ' ', 'sloth'], staleToks: t, staleChars: ['前', '體', ' ', 'sloth'] });
  })()],
  ['stale prefix reuse (buffer grew, decode behind)', (() => {
    const old = [zh('ㄐㄧㄢ'), zh('ㄕ')];
    return state([...old, en(' '), en('python')], { staleToks: old, staleChars: ['簡', '體'] });
  })()],
  ['stale suffix alignment (edited mid-sentence)', (() => {
    const old = [zh('ㄕ'), zh('ㄌㄧㄢˋ'), en(' '), en('python')];
    return state([en('hi'), en(' '), ...old],
      { staleToks: old, staleChars: ['事', '鏈', ' ', 'Python'] });
  })()],
  ['forcedEn stays literal', state([en('abc'), en(' '), { t: 'en', v: 'iphone16', forcedEn: true }, en(' '), en('iphone16')])],
  ['no decode yet: zh tokens are still bopomofo', state([zh('ㄐㄧㄢ'), zh('ㄕ'), en(' '), en('github')])],
  ['empty buffer', state([])],
];
for (const [name, s] of CASES) {
  const want = oracle(s);
  const got = buildDisplay(accessors(s));
  ok(JSON.stringify(got) === JSON.stringify(want), 'laws   ' + name,
    'pre-fix: ' + JSON.stringify(want) + '\n      new:     ' + JSON.stringify(got));
}

// and a few explicit expectations, so the rules cannot drift on both sides
const LAWS = [
  ['brand pair across a space', [en('google'), en(' '), en('map')], [], 'Google Map'],
  ['brand pair survives a space token', [en('apple'), en(' '), en(' '), en('watch')], [], 'Apple  Watch'],
  ['the watch (no brand, mid-clause) stays lowercase', [en('the'), en(' '), en('watch')], [], 'The watch'],
  ['watch after a fullwidth stop capitalizes', [pu('。'), en(' '), en('watch')], [], '。 Watch'],
  ['zh between breaks the brand pair', [en('apple'), zh('ㄓㄜˋ'), en('watch')], ['', '是', ''], 'Apple是watch'],
  ['word after a comma stays lowercase', [en('我'), pu('，'), en(' '), en('python')], ['我', '', ''], '我， Python'],
];
for (const [name, toks, pv, want] of LAWS) {
  const s = state(toks, { pvKey: bufKey(toks), pvChars: pv });
  const got = buildDisplay(accessors(s)).join('');
  ok(got === want, 'laws   ' + name, 'want ' + JSON.stringify(want) + ', got ' + JSON.stringify(got));
}

// ---- 2. COST: linear in the token count ----------------------------------
const WORDS = ('the quick brown fox jumps over a lazy dog while python docker linux ubuntu ' +
  'chrome gitlab kubernetes typescript react postgres graphql rust golang scala perl').split(' ');
const englishRun = n => {                 // n English words + the space tokens between them
  const t = [];
  for (let i = 0; i < n; i++) { if (i) t.push(en(' ')); t.push(en(WORDS[i % WORDS.length])); }
  return t;
};
const runs = {};
[200, 400, 800].forEach(n => {
  const toks = englishRun(n);
  const cnt = { n: 0, budget: toks.length * 3 };      // linear means ~1 per token
  let text = '';
  try {                                               // exactly what render() does
    const d = makeDisplay(accessors(state(toks), cnt));
    for (let i = 0; i < toks.length; i++) text += d.displayFor(i);
  } catch (e) {
    ok(false, 'cost   ' + n + ' English words stays inside a linear budget', e.message);
    return;
  }
  runs[n] = cnt.n;
  ok(cnt.n === toks.length, 'cost   ' + toks.length + ' tokens (' + n + ' English words) -> ' + cnt.n +
    ' evaluations, one per token', 'expected ' + toks.length + ', got ' + cnt.n);
  ok(text.split(' ').length === n, 'cost   ' + n + ' words really rendered (' +
    text.length + ' chars)', text.slice(0, 60));
});
ok(runs[400] <= 2.5 * runs[200] && runs[800] <= 2.5 * runs[400],
  'cost   doubling the run multiplies the work by ' + (runs[400] / runs[200]).toFixed(2) + ' / ' +
  (runs[800] / runs[400]).toFixed(2) + ' (linear), not ~4x',
  [runs[200], runs[400], runs[800]].join(' -> '));
// the bound above has teeth: the pre-fix recursion on the same shape explodes,
// which is why it is only run here at a size that still finishes (15 tokens).
{
  const cnt = { n: 0, budget: 1e6 };
  const t0 = Date.now();
  const d = makeDisplay(accessors(state(englishRun(400)), cnt));
  for (let i = 0; i < 800; i++) d.displayFor(i);
  const ms = Date.now() - t0;
  ok(ms < 2000, 'cost   400 English words renders in ' + ms + 'ms (the pre-fix code froze the tab here)');
  EVALS = 0; oracle(state(englishRun(4))); const e1 = EVALS;
  EVALS = 0; oracle(state(englishRun(8))); const e2 = EVALS;
  EVALS = 0;
  ok(e2 > 8 * e1, 'cost   pre-fix reference grows x' + (e2 / e1).toFixed(0) +
    ' when the run doubles (exponential) — the check above would catch a regression');
}

// ---- 3. the memo cannot go stale -----------------------------------------
{
  const toks = [en('apple'), en(' '), en('watch')];
  const s = state(toks, { pvKey: bufKey(toks), pvChars: ['apple', ' ', 'watch'] });
  const d = makeDisplay(accessors(s));
  ok(d.displayText() === 'Apple Watch', 'cache  first read sees the live buffer', d.displayText());
  s.committed = [en('apple'), en(' '), en('watch'), en(' '), en('zebra')];    // reassigned
  d.invalidate();
  ok(d.displayText() === 'Apple Watch zebra', 'cache  invalidate() rebuilds after a reassign', d.displayText());
  s.committed.push(en(' '), zh('ㄓㄜˋ'));            // mutated IN PLACE, no invalidate()
  await Promise.resolve();                          // the microtask backstop must fire
  ok(d.displayText() === 'Apple Watch zebra ㄓㄜˋ', 'cache  a missed invalidate() cannot survive the task', d.displayText());
  s.staleToks = s.committed.map(t => ({ t: t.t, v: t.v }));
  s.staleChars = ['apple', ' ', 'Watch', ' ', 'zebra', ' ', '這'];
  await Promise.resolve();
  ok(d.displayText() === 'Apple Watch zebra 這', 'cache  a new stale snapshot is picked up', d.displayText());
  const z = state([zh('ㄐㄧㄢ'), en(' '), en('sloth')], { overrides: ['簡'] });
  const dz = makeDisplay(accessors(z));
  const before = dz.displayText();
  z.overrides[0] = '簡'; z.pvKey = bufKey(z.committed); z.pvChars = ['體', ' ', 'sloth'];
  dz.invalidate();
  const after = dz.displayText();
  ok(before === '簡 Sloth' && after === '簡 Sloth', 'cache  overrides outrank a fresh pvChars decode',
    JSON.stringify([before, after]));
  const empty = makeDisplay(accessors(state([])));
  ok(empty.displayText() === '' && empty.displayFor(0) === undefined, 'cache  empty buffer');
}

console.log('\n' + pass + '/' + (pass + fail) + ' passed');
process.exit(fail ? 1 : 0);
