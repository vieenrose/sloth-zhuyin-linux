#!/usr/bin/env node
// Test the continuous re-segmenter (segment.js) — the global replacement for
// the per-case FSM heuristics. Runs raw keystrings through segment() and checks
// the zh/en token boundaries.  node space-static/test-segment.mjs
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';
import {makeSegmenter} from './segment.js';
const DIR=path.dirname(fileURLToPath(import.meta.url));

const TONES='ˊˇˋ˙';
const strip=s=>[...s].filter(c=>!TONES.includes(c)).join('');
const DACHEN={'1':['ㄅ',0],'q':['ㄆ',0],'a':['ㄇ',0],'z':['ㄈ',0],'2':['ㄉ',0],'w':['ㄊ',0],'s':['ㄋ',0],'x':['ㄌ',0],'e':['ㄍ',0],'d':['ㄎ',0],'c':['ㄏ',0],'r':['ㄐ',0],'f':['ㄑ',0],'v':['ㄒ',0],'5':['ㄓ',0],'t':['ㄔ',0],'g':['ㄕ',0],'b':['ㄖ',0],'y':['ㄗ',0],'h':['ㄘ',0],'n':['ㄙ',0],'u':['ㄧ',1],'j':['ㄨ',1],'m':['ㄩ',1],'8':['ㄚ',2],'i':['ㄛ',2],'k':['ㄜ',2],',':['ㄝ',2],'9':['ㄞ',2],'o':['ㄟ',2],'l':['ㄠ',2],'.':['ㄡ',2],'0':['ㄢ',2],'p':['ㄣ',2],';':['ㄤ',2],'/':['ㄥ',2],'-':['ㄦ',2]};
const TONEK={'6':'ˊ','3':'ˇ','4':'ˋ','7':'˙'};
const validBase=new Set();
for(const l of fs.readFileSync(path.join(DIR,'phonetic_table.tsv'),'utf-8').split('\n')){
  const t=l.indexOf('\t'); if(t<0)continue; validBase.add(strip(l.slice(0,t)));
}
const segment=makeSegmenter(DACHEN,TONEK,validBase);
const show=keys=>segment(keys).map(t=>t.t+':'+t.v).join(' | ');

const T=[
  ['python5k4ek7',   'en:python | zh:ㄓㄜˋ | zh:ㄍㄜ˙',        'English then zhuyin (這個)'],
  ['driving5j;4dj;4','en:driving | zh:ㄓㄨㄤˋ | zh:ㄎㄨㄤˋ',   'English then zhuyin (狀況)'],
  ['happya87',       'en:happy | zh:ㄇㄚ˙',                    'English then neutral-tone 嗎'],
  ['happya8',        'en:happy | zh:ㄇㄚ',                     'English then tone-1 (媽/嗎, no tone key)'],
  ['5k4python',      'zh:ㄓㄜˋ | en:python',                   'zhuyin then English'],
  ['test123',        'en:test123',                            'English+digits stays English (3=tone trap)'],
  ['hello',          'en:hello',                              'pure English'],
  ['is',             'en:is',                                 'short English that is valid-ish zhuyin'],
  ['he',             'en:he',                                 'short English'],
  ['ishe',           'en:ishe',                               '"is he" run stays English'],
  ['5k4',            'zh:ㄓㄜˋ',                               'plain zhuyin syllable'],
  ['rm,6',           'zh:ㄐㄩㄝˊ',                             '覺 (3-symbol + tone)'],
  ['w8 ',            'zh:ㄊㄚ',                                '他 tone-1 (trailing space stripped by caller)'],
  ['api2u4',         'en:api | zh:ㄉㄧˋ',                      'English then 地/弟'],
  ['model',          'en:model',                              'unknown English word not chopped (was mod+ㄍㄠ)'],
  ['world',          'en:world',                              'unknown English word not chopped (was ㄊㄟ+rld)'],
  ['banana',         'en:banana',                             'unknown English word not chopped'],
  ['ek',             'zh:ㄍㄜ',                                'standalone pure-letter syllable 哥 (post-process)'],
  ['vp3',            'zh:ㄒㄣˇ',                               'typo syllable + tone accepted (decoder repairs)'],
  ['ji3vp3',         'zh:ㄨㄛˇ | zh:ㄒㄣˇ',                    'typo syllable in zhuyin context'],
  ['Python',         'en:Python',                              'capital preserved, word whole'],
  ['ji3m/4Python',   'zh:ㄨㄛˇ | zh:ㄩㄥˋ | en:Python',        'capital mid-stream in auto zh/en'],
  ['iPhone',         'en:iPhone',                              'capital not first, still one word'],
  ['do',             'zh:ㄎㄟ',                                 'zhuyin-wins: word that IS a syllable -> zhuyin (Shift for English)'],
  ["let's",          "en:let's",                               'apostrophe rides the English run'],
  ['upgjbj4',        'zh:ㄧㄣ | zh:ㄕㄨ | zh:ㄖㄨˋ',            'toneless zh run stays zhuyin (音輸入)'],
  ['upgj',           'zh:ㄧㄣ | zh:ㄕㄨ',                       'confident multi-syllable run -> zhuyin'],
  ['7-11',           'en:7-11',                                'digit-hyphen-digit literal (not 7兒11)'],
  ['3-5',            'en:3-5',                                 'lone-digit hyphen range stays literal (not 3-|ㄓ)'],
  ['2024-01-15',     'en:2024-01-15',                          'ISO date stays one literal (not ㄉㄢ|24-01-15)'],
  ['COVID-19',       'en:COVID-19',                            'word-hyphen-number stays literal (not COVID-|ㄅㄞ)'],
  ['a-b',            'en:a-b',                                 'letter-hyphen-letter literal English'],
  ['0912-345',       'en:0912-345',                            'phone-number hyphen stays literal'],
  ['5k4-',           'zh:ㄓㄜˋ | zh:ㄦ',                       'trailing ㄦ preserved (這兒)'],
  ['sm3-6',          'zh:ㄋㄩˇ | zh:ㄦˊ',                      'ㄦˊ preserved between tone digits (女兒)'],
  ['deadlineg4',     'en:deadline | zh:ㄕˋ',                    'Bug 1: deadlineg4 splits before toned syllable g4'],
  ['slackj3',        'en:slack | zh:ㄨˇ',                       'Bug 1: unknown EN + toned 1-sym zhuyin splits cleanly'],
  ['v2',             'en:v2',                                   'alphanumeric v2 stays English'],
  ['h264',           'en:h264',                                 'alphanumeric h264 stays English'],
  ['b2b',            'en:b2b',                                  'alphanumeric b2b stays English'],
  ['2026',           'en:2026',                                 'numeric 2026 stays English'],
  ['ipv6',           'en:ipv6',                                 'alphanumeric ipv6 stays English'],
  ['checku',         'en:check | zh:ㄧ',                        'Bug 2: checku splits into check + ㄧ'],
  ['testu',          'en:test | zh:ㄧ',                         'Bug 2: testu splits into test + ㄧ'],
  ['checking',       'en:checking',                             'checking never falsely split'],
  ['checkout',       'en:checkout',                             'checkout never falsely split'],
  ['update',         'en:update',                               'update never falsely split'],
  ['android',        'en:android',                              'android never falsely split'],
  ['testing',        'en:testing',                              'testing never falsely split'],
  ['without',        'en:without',                              'without never falsely split'],
  ['python',         'en:python',                               'python never falsely split'],
  ['github',         'en:github',                               'github never falsely split'],
  ['download',       'en:download',                             'download never falsely split'],
  ['network',        'en:network',                              'network never falsely split'],
  ['5j4upgjbj4z83',  'zh:ㄓㄨˋ | zh:ㄧㄣ | zh:ㄕㄨ | zh:ㄖㄨˋ | zh:ㄈㄚˇ', 'pure_zh 注音輸入法 stays 100% zhuyin'],
  ['upjo6',          'zh:ㄧㄣ | zh:ㄨㄟˊ',                      'pure_zh 因為 stays 100% zhuyin'],
  ['v2.4',           'en:v2.4',                                 'alnum: v2.4 stays literal'],
  ['3.14',           'en:3.14',                                 'alnum: 3.14 stays literal'],
  ['v2.41031p3',     'en:v2.4 | zh:ㄅㄢˇ | zh:ㄅㄣˇ',          'alnum: v2.4版本 splits cleanly'],
  ['gpt4',           'en:gpt4',                                 'alnum: gpt4 stays English'],
  ['mp3',            'en:mp3',                                  'alnum: mp3 stays English'],
  ['MP4',            'en:MP4',                                  'alnum: uppercase MP4 stays English'],
  ['ru,6mp4',        'zh:ㄐㄧㄝˊ | zh:ㄩㄣˋ',                  'zhuyin: 捷運 (ru,6mp4) stays Zhuyin'],
  ['usb4',           'en:usb4',                                 'alnum: usb4 stays English'],
  ['http2',          'en:http2',                                'alnum: http2 stays English'],
  ['cuda13',         'en:cuda13',                               'alnum: cuda13 stays English'],
  ['b2bg;',          'en:b2b | zh:ㄕㄤ',                        'alnum: b2bg; splits b2b + ㄕㄤ'],
  ['iPhone16',       'en:iPhone16',                             'alnum: iPhone16 stays English'],
  ['ipv6',           'en:ipv6',                                 'alnum: ipv6 stays English'],
  ['m4nj04',         'zh:ㄩˋ | zh:ㄙㄨㄢˋ',                      'zhuyin: 預算 (m4nj04) stays Zhuyin'],
  ['284m3',          'zh:ㄉㄚˋ | zh:ㄩˇ',                        'zhuyin: 大雨 (284m3) stays Zhuyin'],
  ['m3vm03yk6',      'zh:ㄩˇ | zh:ㄒㄩㄢˇ | zh:ㄗㄜˊ',           'zhuyin: 與選擇 (m3vm03yk6) stays Zhuyin'],
  ['m4ru42026su06',  'zh:ㄩˋ | zh:ㄐㄧˋ | en:2026 | zh:ㄋㄧㄢˊ', 'zhuyin+alnum: 預計2026年 (m4ru42026su06)'],
  ['v3.6',           'en:v3.6',                                 'alnum: v3.6 stays literal'],
];
let pass=0,fail=0;
for(const [keys,exp,desc] of T){
  const got=show(keys.replace(/ $/,''));  // caller strips a trailing space boundary
  const ok=got===exp; ok?pass++:fail++;
  console.log(`${ok?'PASS':'FAIL'}  ${desc}`);
  if(!ok){ console.log(`      keys ${JSON.stringify(keys)}`); console.log(`      got  ${got}`); console.log(`      want ${exp}`); }
}
const ADJ_T = [
  ['xut',        'zh:ㄌㄧ | zh:ㄔ', 'adjZh: xut between zh runs -> ㄌㄧ | ㄔ'],
  ['pull',       'en:pull',         'adjZh anti-reg: pull stays English'],
  ['full',       'en:full',         'adjZh anti-reg: full stays English'],
  ['pull request', 'en:pull request', 'adjZh anti-reg: pull request stays English'],
  ['full stack', 'en:full stack',   'adjZh anti-reg: full stack stays English'],
  ['docker',     'en:docker',       'adjZh anti-reg: docker stays English'],
  ['linux',      'en:linux',        'adjZh anti-reg: linux stays English'],
  ['vscode',     'en:vscode',       'adjZh anti-reg: vscode stays English'],
  ['figma',      'en:figma',        'adjZh anti-reg: figma stays English'],
  ['slack',      'en:slack',        'adjZh anti-reg: slack stays English'],
  ['gpu',        'en:gpu',          'adjZh anti-reg: gpu stays English'],
  ['hr',         'en:hr',           'adjZh anti-reg: hr stays English'],
  ['pr',         'en:pr',           'adjZh anti-reg: pr stays English'],
  ['ssh',        'en:ssh',          'adjZh anti-reg: ssh stays English'],
  ['sql',        'en:sql',          'adjZh anti-reg: sql stays English'],
  ['bug',        'en:bug',          'adjZh anti-reg: bug stays English'],
  ['log',        'en:log',          'adjZh anti-reg: log stays English'],
  ['git',        'en:git',          'adjZh anti-reg: git stays English'],
  ['mac',        'en:mac',          'adjZh anti-reg: mac stays English'],
  ['deadline',   'en:deadline',     'adjZh anti-reg: deadline stays English'],
  ['kubernetes', 'en:kubernetes',   'adjZh anti-reg: kubernetes stays English'],
];
for(const [keys,exp,desc] of ADJ_T){
  const got=segment(keys,true,true).map(t=>t.t+':'+t.v).join(' | ');
  const ok=got===exp; ok?pass++:fail++;
  console.log(`${ok?'PASS':'FAIL'}  ${desc}`);
  if(!ok){ console.log(`      keys ${JSON.stringify(keys)}`); console.log(`      got  ${got}`); console.log(`      want ${exp}`); }
}
console.log(`\n${pass}/${pass+fail} passed`);
process.exit(fail?1:0);
