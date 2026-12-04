// Continuous re-segmentation of a raw keystream into zhuyin syllables + English
// runs — one principled DP pass that REPLACES the sticky-enRun FSM and its
// per-case split heuristics (overwrite→English, tone-split, space-split).
//
// The keystream is fundamentally ambiguous (`is`=ㄛㄋ is valid QWERTY *and*
// zhuyin), so we score every possible segmentation and pick the cheapest:
//   - a zhuyin token must be a phonetically-legal syllable (in validBase);
//     a confident syllable (>=2 symbols, e.g. ㄓㄜ) is cheap, a lone single
//     symbol (could be a stray English letter) is expensive;
//   - an English run costs ~per-character, so the DP prefers to peel a real
//     syllable out of a letter run (python這個) but keeps genuine words whole
//     (is he, test123) and never splits a lone ambiguous symbol.
// Irreducibly ambiguous cases (ni = ㄋㄧ vs "ni") default to the cheaper side;
// the Shift English-mode toggle remains the escape hatch, as in every IME.

// A small set of common English words (+ loanwords used in zh/en code-switch)
// so the DP keeps real words whole even when they contain a valid zhuyin
// substring (code=ㄏㄟ+de, api=ㄇㄣ+i). Not exhaustive — the Shift English mode
// covers the rest.
const _casing = await (async () => {
  if (typeof globalThis !== 'undefined' && globalThis.SlothCasing) return globalThis.SlothCasing;
  if (typeof process !== 'undefined' && process.versions?.node) {
    try {
      const { createRequire } = await import('module');
      return createRequire(import.meta.url)('./casing.js');
    } catch { return null; }
  }
  return null;
})();
const isProtectedEnglishOrAlnum = lower => _casing ? _casing.isProtectedEnglishOrAlnum(lower) : false;

export const WORDS = new Set(('a about after all also am an and any api app are as at back be '+
'because been best big but buy by call can check code come could data day deal do does done down '+
'driving each email end even every file find first for free from full get go good google great '+
'group had happy has have he help her here hey hi him his hot hour how i if in info is issue it '+
'its just keyword know last let like line link list live login look mail make man many may me '+
'meeting more most my need new next no not note now number of off ok on one online only open or '+
'order other our out over page part people php play please post pull python read really right run '+
'same say search see server service she should show sir site so some sorry sound support sure '+
'system take team tech test text than thank thanks that the their them then there these they '+
'thing think this those time to today too tool top try two up us use user very video want was '+
'way we web week well what when where which who why will with word work would year yes you your'
).split(' '));

export function makeSegmenter(DACHEN, TONEK, validBase, words=WORDS){
  const isDigit = c => c>='0'&&c<='9';
  const isAlnum = c => isDigit(c) || c>='A'&&c<='Z' || c>='a'&&c<='z';
  // all legal zhuyin syllables starting at i: {len, v, syms, hard}
  // hard = carries a tone or a number-row key -> a real zhuyin signal; a
  // pure-letter syllable (soft) mid letter-run is almost always English.
  function zhAt(keys,i){
    const res=[]; let bopo='', lastSlot=-1, dig=false, letter=false;
    for(let L=0; L<3 && i+L<keys.length; L++){
      const k=keys[i+L], d=DACHEN[k]; if(!d) break;
      if(d[1]<=lastSlot) break;            // initial < medial < final, each once
      lastSlot=d[1]; bopo+=d[0]; if(isDigit(k)) dig=true; else letter=true;
      const tk=keys[i+L+1];
      if(validBase.has(bopo)){
        // hard (a real, cheap zhuyin signal) requires a tone OR a digit key
        // typed ALONGSIDE a letter key. A PURE-digit toneless base (20=ㄉㄢ,
        // 19=ㄅㄞ, 5=ㄓ) is ambiguous with a NUMBER, so it is soft (expensive)
        // — otherwise it gets carved out of number literals (2024-01-15,
        // COVID-19, 3-5). A tone digit still marks it hard (204=ㄉㄢˋ) below.
        res.push({len:L+1, v:bopo, syms:L+1, hard:dig&&letter, hasTone:false});
        if(tk && TONEK[tk]) res.push({len:L+2, v:bopo+TONEK[tk], syms:L+1, hard:true, hasTone:true});
      } else if(tk && TONEK[tk]){
        // typo tolerance: an unknown base followed by a tone key is still
        // unambiguous zhuyin intent (key-slip typo). Emit it at extra cost;
        // the decoder repairs it (model-scored edit-distance-1 correction).
        res.push({len:L+2, v:bopo+TONEK[tk], syms:L+1, hard:true, typo:true, hasTone:true});
      }
    }
    return res;
  }
  // does the whole key string parse as exactly one syllable? (standalone
  // pure-letter syllables like ㄍㄜ=ek, ㄋㄧ=su, committed by space/alone)
  function wholeSyllable(keys){
    for(const s of zhAt(keys,0)) if(s.len===keys.length) return s.v;
    return null;
  }
  // Does `keys` tile COMPLETELY into valid (non-typo) zhuyin syllables?
  // Reachability so a greedy dead-end doesn't reject a parseable run.
  function fullZhParse(keys){
    const n=keys.length, from=new Array(n+1).fill(-2), tok=new Array(n+1);
    from[0]=-1;
    for(let i=0;i<n;i++){ if(from[i]===-2) continue;
      for(const s of zhAt(keys,i)){ if(s.typo) continue;
        if(from[i+s.len]===-2){ from[i+s.len]=i; tok[i+s.len]=s.v; } } }
    if(from[n]===-2) return null;
    const syls=[]; for(let i=n;i>0;i=from[i]) syls.push(tok[i]); syls.reverse();
    return syls;
  }
  const isValid1LetterZhuyinTone = (first, tone, len) =>
    len === 2 && !!TONEK[tone] && !!DACHEN[first] && validBase.has(DACHEN[first][0]);
  const symCount = s => [...s].length; // toneless syllable: chars = symbols
  const hasToneSuffix = s => /[ˊˇˋ˙]$/.test(s);
  return function segment(keys, prevZh=false, explicitSpace=true){
    const n=keys.length;
    const dp=new Array(n+1).fill(null); dp[0]={cost:0,toks:[],dict:false};
    const relax=(j,cost,tok,from,dict=false)=>{ if(!dp[j]||cost<dp[j].cost) dp[j]={cost,toks:[...dp[from].toks,tok],dict}; };
    for(let i=0;i<n;i++){
      if(!dp[i]) continue;
      const isDecimalDot = (keys[i]==='.' && i>0 && isDigit(keys[i-1]) && i+1<n && isDigit(keys[i+1]));
      if(!isDecimalDot){
        for(const s of zhAt(keys,i)){                       // zhuyin syllable
          // hard (tone/digit) syllables are cheap; soft (pure-letter) ones are
          // expensive so they don't get carved out of English words (model, world).
          // A single-symbol syllable is cheap when its one key is a DIGIT and
          // it carries a tone (9+6=ㄞˊ, 1+9+3=ㄅㄞˇ): a digit key never continues
          // an English word, so there is nothing to protect and the zhuyin
          // reading has to win — otherwise the syllable boundary right before
          // the English word is lost (96safari -> ㄞˊ|safari, z0696boba ->
          // ㄈㄢˊ|ㄞˊ|boba). A LETTER + tone key (i+6=ㄛˊ) does continue one
          // (wifi6, 3gpt4), so that case stays expensive at 2.6.
          let c = (s.hard ? ((s.syms>=2||(s.hasTone&&s.syms==1&&isDigit(keys[i])))?1.0:2.6) : (s.syms>=2?3.0:4.2)) + (s.typo?1.5:0);
          if(dp[i].dict && !s.typo) c = Math.min(c, 2.7);
          const nextIsSpace = (i+s.len<n && keys[i+s.len]===' ');
          const anyTone = !s.hasTone && ((i+s.len<n && !nextIsSpace) || (i+s.len===n && !explicitSpace));
          relax(i+s.len, dp[i].cost + c, {t:'zh',v:s.v,anyTone}, i);
        }
      } else {
        relax(i+2, dp[i].cost + 0.5, {t:'en',v:keys.slice(i,i+2)}, i);
      }
      if(isAlnum(keys[i]))                               // English run (each length)
        for(let j=i+1;j<=n && isAlnum(keys[j-1]);j++){
          const seg=keys.slice(i,j), L=j-i;
          const lower=seg.toLowerCase();
          const protectedAlnum=isProtectedEnglishOrAlnum(lower);
          if(TONEK[keys[j-1]] && j-i>=2 && !isDigit(keys[j-2]) &&
             (isValid1LetterZhuyinTone(keys[i], keys[j-1], L) || !protectedAlnum)) break;
          // per-char cost; lone letters penalized (a 1-char English token in
          // zhuyin is almost always a mis-segmentation, e.g. api); known words
          // of length>=3 discounted so they stay whole despite a valid zhuyin
          // substring (code) — but the cost is floored so short dict words
          // ('or','is') can't become negative-cost chain fodder that the DP
          // strings together to undercut honest segmentations (7w|or|ld).
          const isDict=(L>=3 && words.has(lower)) || protectedAlnum;
          const disc=isDict?3:0;
          const cost=dp[i].cost + Math.max(0.9, 1 + 0.6*L + (L===1?1.5:0) - disc);
          relax(j, cost, {t:'en',v:seg}, i, isDict);
        }
      if(!isAlnum(keys[i]) && !DACHEN[keys[i]] && !TONEK[keys[i]]) // stray symbol
        relax(i+1, dp[i].cost + 1.5, {t:'en',v:keys[i]}, i);
      // en punctuation inside en text: a punct key flanked by English/number
      // context (an alnum that is NOT a tone key) is a literal char, not
      // zhuyin — 7-11, a-b, 0912-345. This is the only escape for a dachen-punct
      // key ('-'=ㄦ etc). A tone digit (3/4/6/7) is NOT english context, so a
      // real zhuyin final ㄦ (這兒 "5k4-", 女兒 "sm3-6") is preserved; offered
      // cheaply so it merges into the English run, but the DP still prefers a
      // valid zhuyin syllable when one parses (b.4=ㄖㄡˋ).
      if(!isAlnum(keys[i]) && keys[i]>' ' && keys[i]<'\x7f'){
        const enCtx=c=>isAlnum(c) && !TONEK[c];
        if((i>0 && enCtx(keys[i-1])) || (i+1<n && enCtx(keys[i+1])))
          relax(i+1, dp[i].cost + 0.4, {t:'en',v:keys[i]}, i);
      }
    }
    // merge adjacent English tokens
    const out=[];
    for(const t of (dp[n]||{toks:[]}).toks){
      const p=out[out.length-1];
      if(t.t==='en' && p && p.t==='en') p.v+=t.v; else out.push({...t});
    }
    // zhuyin-wins: any run that parses CLEANLY as zhuyin IS zhuyin, even a
    // dictionary word (up=ㄧㄣ=音, do=ㄎㄟ) — the zhuyin reading always wins,
    // matching 新注音/新酷音/自然. Type such a word as English via the Shift
    // English-mode toggle. "Clean" = a lone single syllable (incl. single
    // vowels), or a multi-syllable run where EVERY syllable is multi-symbol
    // ("upgj"=ㄧㄣㄕㄨ=音輸). Unparseable runs (python, web) and English words
    // that only tile through single-letter syllables (hello, app, api) stay
    // English.
    const refined=[];
    for(let idx=0; idx<out.length; idx++){
      const t=out[idx];
      if(t.t==='en'){
        if(isProtectedEnglishOrAlnum(t.v.toLowerCase())){
          refined.push({...t}); continue;
        }
        const w=wholeSyllable(t.v);
        if(w){
          const isLast=(idx+1===out.length);
          const anyTone=!hasToneSuffix(w) && (!isLast || !explicitSpace);
          refined.push({t:'zh',v:w,anyTone});
          continue;
        }
        const syls=fullZhParse(t.v);
        const confident = syls && syls.length>=2 && syls.every(s=>symCount(s)>=2);
        let adjZhParse = false;
        // At most ONE single-symbol syllable: a toneless zhuyin run typed
        // between CJK is made of real syllables (upgj=ㄨㄆ|ㄍㄧ, xut=ㄌㄧ|ㄔ), while
        // an English word only ever tiles through a chain of single-symbol ones
        // (laptop=ㄅㄚ|ㄠ|ㄇㄣ|ㄔ|ㄟ|ㄣ, install=㄄|ㄛ|ㄙ|ㄋ|ㄔ|ㄇㄠ|ㄠ). Without that limit
        // the recovery swept up every out-of-dictionary word typed right after
        // a tone key (183laptop became ㄅㄚˇ|ㄠ|ㄇㄣ|ㄔ|ㄟ|ㄣ).
        if(!confident && syls && syls.length>=2 && syls.some(s=>symCount(s)>=2) && t.v.length<=8 && syls.filter(s=>symCount(s)<2).length<=1){
          const lower=t.v.toLowerCase();
          const hasUpper=/[A-Z]/.test(t.v);
          const leftZh=refined.length?refined[refined.length-1].t==='zh':prevZh;
          const rightEn=(idx+1<out.length && out[idx+1].t!=='zh');
          if(!hasUpper && leftZh && !rightEn && !words.has(lower) && !isProtectedEnglishOrAlnum(lower)){
            adjZhParse=true;
          }
        }
        if(confident || adjZhParse){
          for(let k=0; k<syls.length; k++){
            const isLast=(k+1===syls.length && idx+1===out.length);
            const anyTone=!hasToneSuffix(syls[k]) && (!isLast || !explicitSpace);
            refined.push({t:'zh',v:syls[k],anyTone});
          }
          continue;
        }
      }
      refined.push({...t});
    }
    return refined;
  };
}
