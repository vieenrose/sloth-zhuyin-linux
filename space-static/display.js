// The composition-buffer DISPLAY computation, as a pure module (no DOM, no
// wasm, no imports) so it is importable by both ime.js and `node
// test-display.mjs`. ime.js cannot be imported under plain node (it fetches
// the GGUF/WASM and touches document at load time), so the display rules live
// here instead of being duplicated in the test.
//
// Rules (unchanged from ime.js displayFor):
//   zh token   -> overrides[i] -> pvChars[i] (only while pvKey===bufKey())
//                -> the stale decode snapshot -> the raw bopomofo tok.v
//   other token-> applyCanonicalCasing(tok.v, leftCtx, prevEnTok, forcedEn)
//     where leftCtx   = the display of every token to the LEFT, concatenated,
//     and   prevEnTok = the closest non-space non-zh display to the left,
//                       reset to '' by any zh token (a space leaves it alone).
//
// The naive shape of those rules (each English token re-deriving the whole
// left context by recursion) costs O(2^tokens) per render — spaces are tokens
// too, so ten English words already blow up to ~5e5 evaluations and the tab
// freezes. Computing the array in ONE left-to-right pass keeps every value and
// makes a full render O(tokens): see test-display.mjs.

// Last successful conversion snapshot, read while a decode is in flight: reuse
// the previously decoded char for a token that is unchanged at the same
// position from the start (prefix) or from the end (suffix — covers
// mid-sentence edits). New/changed tokens show bopomofo until their first
// decode, like chewing's cursor. (verbatim port of ime.js staleFor)
export function staleCharFor(i, committed, staleToks, staleChars) {
  const n = committed.length, m = staleToks.length;
  if (i < m && staleToks[i].t === committed[i].t && staleToks[i].v === committed[i].v) {
    let ok = true;                       // prefix must match up to i
    for (let k = 0; k <= i; k++) { if (k >= m || staleToks[k].t !== committed[k].t || staleToks[k].v !== committed[k].v) { ok = false; break; } }
    if (ok) return staleChars[i];
  }
  const j = m - (n - i);                 // suffix alignment
  if (j >= 0 && j < m && staleToks[j].t === committed[i].t && staleToks[j].v === committed[i].v) {
    let ok = true;
    for (let k = i; k < n; k++) { const q = m - (n - k); if (q < 0 || staleToks[q].t !== committed[k].t || staleToks[q].v !== committed[k].v) { ok = false; break; } }
    if (ok) return staleChars[j];
  }
  return null;
}

// One left-to-right pass -> the displayed string for every committed token.
// env is a bag of accessors (functions), because `committed`, `overrides`,
// `pvChars` and the stale snapshot are reassigned/spliced in place by ime.js:
//   { committed, overrides, pvKey, pvChars, bufKey, staleToks, staleChars, casing }
// `bufKey()` is a pure function of `committed`, so it is evaluated once here
// instead of once per token.
export function buildDisplay(env) {
  const committed = env.committed();
  const n = committed.length;
  const out = new Array(n);
  const key = env.bufKey();
  const pvKey = env.pvKey(), pvChars = env.pvChars();
  const overrides = env.overrides();
  const staleToks = env.staleToks(), staleChars = env.staleChars();
  const freshDecode = pvKey === key;     // pvChars is the decode of THIS buffer
  let leftCtx = '', prevEnTok = '';
  for (let i = 0; i < n; i++) {
    const tok = committed[i];
    let d;
    if (tok.t !== 'zh') {
      d = env.casing(tok.v, leftCtx, prevEnTok, !!tok.forcedEn, false);
    } else if (overrides[i]) {
      d = overrides[i];                  // an explicit pick wins over everything
    } else {
      d = (freshDecode && pvChars[i] != null) ? pvChars[i] : null;
      if (d == null) d = staleCharFor(i, committed, staleToks, staleChars);
      if (d == null) d = tok.v;          // bopomofo until the first decode
    }
    out[i] = d;
    leftCtx += d;                        // the next token's left context
    if (tok.t === 'zh') prevEnTok = '';
    else if (d !== ' ') prevEnTok = d;
  }
  return out;
}

// Memoized display over a live buffer. Callers read one token at a time
// (displayFor(i)) and the whole array (displayAll()); the array is built once
// per invalidation epoch.
//
// Invalidation is EXPLICIT because the state is mutated in place: ime.js calls
// invalidate() from every site that splices/assigns `committed`, writes
// `overrides`, or replaces `pvKey`/`pvChars`/the stale snapshot. As a backstop
// the memo also cannot survive past the end of the current task — a queued
// microtask drops it — so a mutation site that forgot to invalidate could never
// be observed across a keystroke, only inside the same synchronous pass.
// A stale cache is worse than the freeze this fixes, so reads always go through
// a freshly built array when anything is in doubt.
export function makeDisplay(env) {
  let cache = null;
  const build = () => {
    if (!cache) {
      cache = buildDisplay(env);
      queueMicrotask(() => { cache = null; });
    }
    return cache;
  };
  return {
    displayFor: i => build()[i],
    displayAll: () => build(),           // read-only: do not mutate the result
    displayText: () => build().join(''),
    invalidate() { cache = null; },
  };
}
