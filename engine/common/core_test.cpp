// Offline unit test for the shared IME state machine (core.h) — the
// chewing-parity contracts that used to live only inside eim.cpp. Runs with
// no daemon (daemon calls fail-fast; phrase lists come back empty, rescore
// keeps selections), no fcitx, no ibus.
//   g++ -std=c++17 -I . -I ../fcitx5-chewing/src core_test.cpp -o /tmp/ct && /tmp/ct
#include "assoc.h"
#include "casing.h"
#include "core.h"
#include <cstdio>

using namespace sloth;

static int failures = 0;
#define CHECK(cond, desc)                                                      \
    do {                                                                       \
        const bool ok = (cond);                                                \
        if (!ok) failures++;                                                   \
        printf("%s  %s\n", ok ? "PASS" : "FAIL", desc);                        \
    } while (0)

// A tiny fixture: 我在寫程式 -> 5 zh segments with homophone alternatives.
static ChoosingCore fixture(int pendingFocus = -1) {
    ChoosingCore c;
    std::vector<std::vector<std::string>> pos = {
        {"我", "窩"}, {"在", "再", "載"}, {"寫", "血"},
        {"程", "成", "城"}, {"式", "是", "事"}};
    std::vector<std::pair<int, int>> ivals = {
        {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}};
    std::vector<std::string> syls = {"ㄨㄛˇ", "ㄗㄞˋ", "ㄒㄧㄝˇ", "ㄔㄥˊ",
                                     "ㄕˋ"};
    std::vector<SegTok> toks;
    for (const auto &s : syls) toks.push_back({true, s});
    c.begin(pos, ivals, syls, toks, "我在寫程式", pendingFocus);
    return c;
}

int main() {
    // Isolate from a live slothd: point the socket at nowhere so daemon
    // calls fail fast and phrase lists are deterministically empty.
    setenv("SLOTHD_SOCKET", "/nonexistent/slothd.sock", 1);
    // ---- matchesPositions ----
    {
        std::vector<std::vector<std::string>> pos = {{"我", "窩"}, {"在"}};
        CHECK(matchesPositions("我在", pos), "matchesPositions accepts legal");
        CHECK(!matchesPositions("你在", pos), "matchesPositions rejects illegal");
        CHECK(!matchesPositions("我在了", pos), "matchesPositions rejects extra");
    }

    // ---- ComposingCore ----
    {
        ComposingCore comp;
        comp.insertToken({true, "ㄨㄛˇ"});
        comp.insertToken({false, "python"});
        CHECK(comp.toks.size() == 2 && comp.tokCursor == -1,
              "insertToken appends at end");
        comp.moveCursor(ComposingCore::Move::Home);
        comp.insertToken({true, "ㄋㄧˇ"});
        CHECK(comp.toks[0].v == "ㄋㄧˇ" && comp.tokCursor == 1,
              "insert at cursor advances cursor");
        comp.backspace();
        CHECK(comp.toks.size() == 2 && comp.toks[0].v == "ㄨㄛˇ" &&
                  comp.tokCursor == 0,
              "backspace removes token before cursor");
        comp.rawKeys = "ㄨ"; // multi-byte pending symbol
        comp.backspace();
        CHECK(comp.rawKeys.empty() && comp.toks.size() == 2,
              "backspace pops one UTF-8 char of raw run first");
        comp.moveCursor(ComposingCore::Move::End);
        CHECK(comp.tokCursor == -1, "End -> cursor -1 (end sentinel)");
    }

    // ---- staleDisplay (the no-flicker contract) ----
    {
        std::vector<SegTok> old = {{true, "a"}, {true, "b"}, {true, "c"}};
        std::vector<std::string> oldDisp = {"甲", "乙", "丙"};
        // mid-sentence edit: b replaced by x -> prefix a + suffix c preserved
        std::vector<SegTok> cur = {{true, "a"}, {true, "x"}, {true, "c"}};
        auto d = staleDisplay(cur, old, oldDisp);
        CHECK(d.size() == 3 && d[0] == "甲" && d[1].empty() && d[2] == "丙",
              "staleDisplay keeps unchanged prefix+suffix, blanks the edit");
        // appended token: prefix fully preserved
        std::vector<SegTok> app = {{true, "a"}, {true, "b"}, {true, "c"},
                                   {true, "d"}};
        d = staleDisplay(app, old, oldDisp);
        CHECK(d.size() == 4 && d[0] == "甲" && d[2] == "丙" && d[3].empty(),
              "staleDisplay: append keeps whole old prefix");
        CHECK(staleDisplay(old, old, oldDisp) == oldDisp,
              "staleDisplay: identical toks -> fresh display");
    }

    // ---- ChoosingCore seeding ----
    {
        auto c = fixture();
        CHECK(c.segSel == std::vector<int>({0, 0, 0, 0, 0}),
              "begin seeds selections from best sentence");
        CHECK(c.segFocus == 0 && c.candListOpen && c.phraseHl == -1,
              "begin: focus first ambiguous, window open, no phrase hl");
        auto c2 = fixture(3);
        CHECK(c2.segFocus == 3, "begin honors pendingFocus (↓ at cursor)");
    }

    // ---- composedSentence: faithful, no injected CJK-Latin spaces ----
    {
        ChoosingCore c;
        c.positions = {{"我"}, {"python"}, {"好"}, {"，"}};
        c.segSel = {0, 0, 0, 0};
        c.toks = {{true, "ㄨㄛˇ"}, {false, "python"}, {true, "ㄏㄠˇ"},
                  {false, "，"}};
        CHECK(c.composedSentence() == "我python好，",
              "composedSentence: faithful, no injected CJK-Latin spaces");
    }

    // ---- pick semantics (chewing: pick closes the window) ----
    {
        auto c = fixture();
        c.pickSegment(1);
        CHECK(c.segSel[0] == 1 && !c.candListOpen && c.userFixed.count(0),
              "pickSegment selects, closes window, records userFixed");
        c.reopen();
        CHECK(c.candListOpen && c.chCursor == 1 && c.phraseHl == -1,
              "reopen puts char cursor on current selection");
    }
    {
        auto c = fixture();
        c.segFocus = 1;
        c.pickPhrase(1, "再寫");
        CHECK(c.segSel[1] == 1 && c.segSel[2] == 0 && !c.candListOpen &&
                  c.segFocus == 1 && c.userFixed.count(1) &&
                  c.userFixed.count(2),
              "pickPhrase sets both chars, closes window, focus on word");
    }

    // ---- combined highlight loop (no daemon -> 0 phrases, chars only) ----
    {
        auto c = fixture();
        c.segFocus = 1; // 3 candidates
        c.chCursor = c.segSel[1];
        c.moveHighlight(+1);
        CHECK(c.chCursor == 1 && c.phraseHl == -1, "→ moves char highlight");
        c.moveHighlight(+1);
        c.moveHighlight(+1);
        CHECK(c.chCursor == 0, "highlight loop wraps");
        c.moveHighlight(-1);
        CHECK(c.chCursor == 2, "← wraps backward");
        c.confirmHighlight();
        CHECK(c.segSel[1] == 2 && !c.candListOpen,
              "Enter confirms highlighted char and closes window");
    }

    // ---- focus movement skips unambiguous segments ----
    {
        auto c = fixture();
        c.positions[1] = {"在"}; // make segment 1 unambiguous
        c.segFocus = 0;
        c.moveFocus(+1);
        CHECK(c.segFocus == 2, "moveFocus skips single-candidate segments");
        c.moveFocus(-1);
        CHECK(c.segFocus == 0, "moveFocus back skips too");
    }

    // ---- learn payload ----
    {
        auto c = fixture();
        c.segSel[1] = 1;
        c.segSel[2] = 1;
        c.userFixed = {1, 2};
        json p = c.learnPayload();
        CHECK(p["chars"].size() == 2 && p["chars"][0][1] == "再",
              "learnPayload records changed chars");
        CHECK(p["phrases"].size() == 1 &&
                  p["phrases"][0][1] == "再血",
              "learnPayload records adjacent pair as phrase");
    }

    // ---- AssocEngine (聯想) ----
    {
        AssocEngine a;
        a.load("電\t腦 話 影\n注\t意 音\n", "");
        CHECK(a.predictions().empty(), "assoc: no tail -> no predictions");
        a.record("我要買電");
        auto p = a.predictions();
        CHECK(p.size() >= 3 && p[0] == "腦" && p[1] == "話",
              "assoc: dict completions after tail 電");
        a.record("腦");            // user picked 腦 -> tail chains + bigram 電->腦
        a.record("我要買電");      // tail 電 again
        p = a.predictions();
        CHECK(!p.empty() && p[0] == "腦",
              "assoc: personal bigram outranks dictionary order");
        a.record("好。");          // ends non-CJK
        CHECK(a.predictions().empty(), "assoc: punctuation clears the tail");
        a.record("注");
        p = a.predictions();
        CHECK(!p.empty() && p[0] == "意", "assoc: tail 注 -> dict 意 first");
        a.clearTail();
        CHECK(a.predictions().empty(), "assoc: clearTail drops predictions");
    }

    // ---- punctuation width after English vs Chinese ----
    {
        // "punctuation that follows en has to be en punc"
        std::vector<SegTok> afterEn = {{false, "Expected"}};
        CHECK(punctMark(':', "：", afterEn, 1) == ":",
              "punct: colon after English stays halfwidth (Expected:)");
        CHECK(punctMark('!', "！", afterEn, 1) == "!",
              "punct: bang after English stays halfwidth");
        std::vector<SegTok> afterZh = {{true, "ㄏㄠˇ"}};
        CHECK(punctMark(':', "：", afterZh, 1) == "：",
              "punct: colon after zhuyin/Chinese is fullwidth");
        CHECK(punctMark('>', "。", afterZh, 1) == "。",
              "punct: period after Chinese is fullwidth 。");
        // empty context (start of run) -> fullwidth default
        std::vector<SegTok> none;
        CHECK(punctMark('<', "，", none, 0) == "，",
              "punct: leading punctuation defaults to fullwidth");
        // a number run counts as English context (halfwidth)
        std::vector<SegTok> afterNum = {{false, "7-11"}};
        CHECK(punctMark('(', "（", afterNum, 1) == "(",
              "punct: paren after a number run stays halfwidth");
        // CLAUSE rule: a comma after English but with Chinese earlier in the
        // clause is fullwidth (我推薦 Python，因為…) — binds to the Chinese clause.
        std::vector<SegTok> zhThenEn = {{true, "ㄊㄨㄟ"}, {false, "Python"}};
        CHECK(punctMark('<', "，", zhThenEn, 2) == "，",
              "punct: comma after English but Chinese-led clause is fullwidth");
        // sentence-final period after English in a Chinese clause -> fullwidth
        CHECK(punctMark('>', "。", zhThenEn, 2) == "。",
              "punct: period closing a Chinese clause is fullwidth 。");
        // pure-English clause after a prior terminator -> halfwidth again
        std::vector<SegTok> clause2 = {{true, "ㄏㄠˇ"}, {false, "."},
                                       {false, "Expected"}};
        CHECK(punctMark(':', "：", clause2, 3) == ":",
              "punct: new English clause after a terminator is halfwidth");
    }

    // ---- alignDecodedRun (partial decode / unmapped syllable fallback) ----
    {
        std::vector<std::string> disp;
        CHECK(alignDecodedRun("你先ㄕㄟ吧",
                              {"ㄋㄧˇ", "ㄒㄧㄢ", "ㄕㄟ", "ㄅㄚ˙"}, disp) &&
                  disp == std::vector<std::string>({"你", "先", "ㄕㄟ", "吧"}),
              "alignDecodedRun: preserves unmapped multi-char syllable without dumping whole run");
        CHECK(alignDecodedRun("我在寫程式",
                              {"ㄨㄛˇ", "ㄗㄞˋ", "ㄒㄧㄝˇ", "ㄔㄥˊ", "ㄕˋ"},
                              disp) &&
                  disp == std::vector<std::string>({"我", "在", "寫", "程", "式"}),
              "alignDecodedRun: normal 1-char-per-syllable run");
        CHECK(!alignDecodedRun("你先", {"ㄋㄧˇ", "ㄒㄧㄢ", "ㄅㄚ˙"}, disp) &&
                  disp.empty(),
              "alignDecodedRun: rejects truncated reply");
    }

    // ---- mixed zh/EN rescore() with mock Decoder ----
    {
        struct MockDecoder : public Decoder {
            std::vector<std::string> lastSyls;
            std::map<int, std::string> lastHints;
            std::string lastLeftCtx;
            std::string lastRightCtx;
            int calls = 0;

            DecodeResult decode(const std::vector<std::string> &, int,
                                const std::string &) override {
                return {};
            }
            DecodeResult
            decodeWithHints(const std::vector<std::string> &syllables,
                            const std::map<int, std::string> &hints) override {
                return decodeWithHints(syllables, hints, "", "");
            }
            DecodeResult decodeWithHints(const std::vector<std::string> &syllables,
                                         const std::map<int, std::string> &hints,
                                         const std::string &context,
                                         const std::string &rightContext) override {
                calls++;
                lastSyls = syllables;
                lastHints = hints;
                lastLeftCtx = context;
                lastRightCtx = rightContext;
                DecodeResult dr;
                if (syllables.size() == 2 && syllables[0] == "ㄑㄧㄥˇ") {
                    dr.sentences = {"請寄"};
                    dr.candidates = {{"請", "清"}, {"寄", "記"}};
                } else if (syllables.size() == 2 && syllables[0] == "ㄏㄣˇ") {
                    dr.sentences = {"很趕"};
                    dr.candidates = {{"很", "狠"}, {"趕", "感"}};
                }
                return dr;
            }
            std::vector<std::pair<double, std::string>>
            phrasesScored(const std::vector<std::string> &, int, int) override {
                return {};
            }
        };

        MockDecoder mock;
        ChoosingCore c;
        c.setDecoder(&mock);
        // "請記email給我"
        std::vector<std::vector<std::string>> pos = {
            {"請", "清"}, {"記", "寄"}, {"email"}, {"給"}, {"我", "窩"}};
        std::vector<std::pair<int, int>> ivals = {
            {0, 1}, {1, 2}, {2, 7}, {7, 8}, {8, 9}};
        std::vector<std::string> syls = {"ㄑㄧㄥˇ", "ㄐㄧˋ", "", "ㄍㄟˇ", "ㄨㄛˇ"};
        std::vector<SegTok> toks = {
            {true, "ㄑㄧㄥˇ"}, {true, "ㄐㄧˋ"}, {false, "email"},
            {true, "ㄍㄟˇ"},  {true, "ㄨㄛˇ"}};
        c.begin(pos, ivals, syls, toks, "請記email給我", 0);
        c.pickSegment(0); // user confirms 請 at pos 0 -> rescore run 0..1
        CHECK(mock.calls == 1,
              "mixed rescore: calls decoder once for run containing userFixed");
        CHECK(mock.lastSyls == std::vector<std::string>({"ㄑㄧㄥˇ", "ㄐㄧˋ"}),
              "mixed rescore: passes only the contiguous zh run syllables");
        CHECK(mock.lastHints.size() == 1 && mock.lastHints.at(0) == "請",
              "mixed rescore: maps userFixed to run-local hint index");
        CHECK(mock.lastLeftCtx.empty() && mock.lastRightCtx == "email給我",
              "mixed rescore: passes right_context across EN boundary");
        CHECK(c.composedSentence() == "請寄email給我",
              "mixed rescore: updates untouched position in run (記 -> 寄)");
        CHECK(c.positions[1][0] == "寄",
              "mixed rescore: updates candidate ordering for re-scored run");

        // Second run: "這個deadline很感" -> user fixes 很 (pos 3), run-local 0
        ChoosingCore c2;
        MockDecoder mock2;
        c2.setDecoder(&mock2);
        std::vector<std::vector<std::string>> pos2 = {
            {"這"}, {"個"}, {"deadline"}, {"很", "狠"}, {"感", "趕"}};
        std::vector<std::pair<int, int>> ivals2 = {
            {0, 1}, {1, 2}, {2, 10}, {10, 11}, {11, 12}};
        std::vector<std::string> syls2 = {"ㄓㄜˋ", "ㄍㄜ˙", "", "ㄏㄣˇ", "ㄍㄢˇ"};
        std::vector<SegTok> toks2 = {
            {true, "ㄓㄜˋ"}, {true, "ㄍㄜ˙"}, {false, "deadline"},
            {true, "ㄏㄣˇ"}, {true, "ㄍㄢˇ"}};
        c2.begin(pos2, ivals2, syls2, toks2, "這個deadline很感", 3);
        c2.pickSegment(0); // user confirms 很 at pos 3 (run-local 0)
        CHECK(mock2.calls == 1 && mock2.lastHints.at(0) == "很",
              "mixed rescore (2nd run): maps pos 3 to run-local index 0");
        CHECK(mock2.lastLeftCtx == "這個deadline" && mock2.lastRightCtx.empty(),
              "mixed rescore (2nd run): passes preceding zh+EN as context");
        CHECK(c2.composedSentence() == "這個deadline很趕",
              "mixed rescore (2nd run): updates untouched pos 4 (感 -> 趕)");
    }

    // ---- anyTone + initial shorthand ---------------------------------------
    {
        std::set<std::string> vb = {"ㄉㄧㄢ", "ㄋㄠˇ", "ㄍㄡˋ", "ㄐㄧㄚ"};
        Segmenter seg(vb);

        ComposingCore c1;
        c1.rawKeys = "2u0";
        c1.commitRunKeepSpace(&seg, false);
        CHECK(c1.toks.size() == 1 && c1.toks[0].zh && !c1.toks[0].anyTone,
              "anyTone: explicit Space keeps strict Tone-1 (anyTone=false)");

        ComposingCore c2;
        c2.rawKeys = "2u0sl3";
        c2.commitRun(&seg, false, false);
        CHECK(c2.toks.size() == 2 && c2.toks[0].anyTone && !c2.toks[1].anyTone,
              "anyTone: omitted tone before next syllable sets anyTone=true");

        ComposingCore c3;
        c3.rawKeys = "2u0";
        c3.commitRun(&seg, false, false);
        CHECK(c3.toks.size() == 1 && c3.toks[0].anyTone,
              "anyTone: Enter commit without trailing Space sets anyTone=true");

        std::vector<SegTok> t09 = {
            {true, "ㄊㄧㄢ"}, {false, "2"}, {false, " "}, {true, "ㄐㄧㄝˊ"}};
        ComposingCore::collapseInitialShorthand(t09);
        CHECK(t09.size() == 3 && t09[1].zh && t09[1].v == "ㄉ" &&
                  t09[1].anyTone,
              "initial shorthand: lone '2' + Space between zh collapses to ㄉ(anyTone)");

        std::vector<SegTok> keepNum = {
            {true, "ㄐㄧㄣ"}, {false, "2026"}, {false, " "}, {true, "ㄋㄧㄢˊ"}};
        ComposingCore::collapseInitialShorthand(keepNum);
        CHECK(keepNum.size() == 4 && !keepNum[1].zh && keepNum[1].v == "2026",
              "initial shorthand: multi-digit 2026 never collapsed");
    }

    // ---- Anti-regression: 1-letter+tone Zhuyin, pull/full, xut, alnum ------
    {
        std::set<std::string> vb = {"ㄩ", "ㄙㄨㄢ", "ㄉㄚ", "ㄒㄩㄢ", "ㄗㄜ",
                                    "ㄐㄧ", "ㄋㄧㄢ", "ㄌㄧ", "ㄔ", "ㄈㄢ",
                                    "ㄐㄧㄚ", "ㄨㄛ", "ㄗㄞ", "ㄍㄜ", "ㄨㄟ",
                                    "ㄅㄢ", "ㄅㄣ"};
        Segmenter seg(vb);
        CHECK(!seg.isAlnumContinuation("m", '3'),
              "isAlnumContinuation: m + 3 is Zhuyin ㄩˇ, not alnum");
        CHECK(!seg.isAlnumContinuation("m", '4'),
              "isAlnumContinuation: m + 4 is Zhuyin ㄩˋ, not alnum");
        CHECK(!seg.isAlnumContinuation("u", '4'),
              "isAlnumContinuation: u + 4 is Zhuyin ㄧˋ (when ㄧ in vb), not alnum");
        CHECK(seg.isAlnumContinuation("mp", '3'),
              "isAlnumContinuation: mp + 3 stays alnum (mp3)");
        CHECK(seg.isAlnumContinuation("gpt", '4'),
              "isAlnumContinuation: gpt + 4 stays alnum (gpt4)");
        CHECK(seg.isAlnumContinuation("v", '3'),
              "isAlnumContinuation: v + 3 stays alnum (v3.6)");
        CHECK(seg.isAlnumContinuation("v2.", '4'),
              "isAlnumContinuation: v2. + 4 stays alnum (v2.4)");
        CHECK(seg.isAlnumContinuation("h26", '4'),
              "isAlnumContinuation: h26 + 4 stays alnum (h264)");
        CHECK(seg.isAlnumContinuation("ipv", '6'),
              "isAlnumContinuation: ipv + 6 stays alnum (ipv6)");

        // Simulate key-by-key typing of "m4ru42026su06" (預計2026年)
        ComposingCore n07;
        for (char c : std::string("m4ru42026su06")) {
            if (segToneMark(c) && !n07.rawKeys.empty() &&
                !seg.isAlnumContinuation(n07.rawKeys, c)) {
                n07.rawKeys += c;
                n07.commitRun(&seg, false, false);
            } else {
                n07.rawKeys += c;
            }
        }
        n07.commitRun(&seg, false, false);
        CHECK(n07.toks.size() == 4 && n07.toks[0].zh &&
                  n07.toks[0].v == "ㄩˋ" && n07.toks[1].zh &&
                  n07.toks[1].v == "ㄐㄧˋ" && !n07.toks[2].zh &&
                  n07.toks[2].v == "2026" && n07.toks[3].zh &&
                  n07.toks[3].v == "ㄋㄧㄢˊ",
              "N07: m4ru42026su06 -> ㄩˋ ㄐㄧˋ 2026 ㄋㄧㄢˊ");

        // Simulate key-by-key typing of "ek7pull request" & "jo4full stack"
        auto runKeys = [&](const std::string &keys) {
            ComposingCore c;
            for (char ch : keys) {
                if (ch == ' ') {
                    c.commitRunKeepSpace(&seg, false);
                } else if (segToneMark(ch) && !c.rawKeys.empty() &&
                           !seg.isAlnumContinuation(c.rawKeys, ch)) {
                    c.rawKeys += ch;
                    c.commitRun(&seg, false, false);
                } else {
                    c.rawKeys += ch;
                }
            }
            c.commitRun(&seg, false, false);
            return c.toks;
        };
        auto p02 = runKeys("ek7pull request");
        CHECK(p02.size() == 4 && p02[0].zh && !p02[1].zh &&
                  p02[1].v == "pull" && !p02[2].zh && p02[2].v == " " &&
                  !p02[3].zh && p02[3].v == "request",
              "P02: pull request after zhuyin stays English");
        auto p11 = runKeys("jo4full stack");
        CHECK(p11.size() == 4 && p11[0].zh && !p11[1].zh &&
                  p11[1].v == "full" && !p11[2].zh && p11[2].v == " " &&
                  !p11[3].zh && p11[3].v == "stack",
              "P11: full stack after zhuyin stays English");

        // T02: "ru8 xut z04" -> xut -> ㄌㄧ | ㄔ
        auto t02 = runKeys("ru8 xut z04");
        CHECK(t02.size() == 4 && t02[0].v == "ㄐㄧㄚ" && t02[1].zh &&
                  t02[1].v == "ㄌㄧ" && t02[2].zh && t02[2].v == "ㄔ" &&
                  t02[3].v == "ㄈㄢˋ",
              "T02: ru8 xut z04 -> ㄐㄧㄚ ㄌㄧ ㄔ ㄈㄢˋ");
    }

    // ---- Scoped canonical casing -------------------------------------------
    {
        CHECK(applyCanonicalCasing("api", "請問", "") == "API",
              "casing: acronym api -> API");
        CHECK(applyCanonicalCasing("python", "我推薦", "") == "Python",
              "casing: brand python -> Python");
        CHECK(applyCanonicalCasing("macos", "用", "") == "macOS",
              "casing: macos -> macOS");
        CHECK(applyCanonicalCasing("watch", "我買了", "Apple") == "Watch",
              "casing: Watch after Apple");
        CHECK(applyCanonicalCasing("watch", "我買了", "") == "watch",
              "casing: standalone watch stays lowercase");
        CHECK(applyCanonicalCasing("map", "打開", "Google") == "Map",
              "casing: Map after Google");
        CHECK(applyCanonicalCasing("bug", "這個", "") == "bug",
              "casing: normal word bug stays lowercase mid-sentence");
        CHECK(applyCanonicalCasing("deadline", "他的", "") == "deadline",
              "casing: normal word deadline stays lowercase mid-sentence");
        CHECK(applyCanonicalCasing("hello", "", "") == "Hello",
              "casing: sentence-initial capitalization at empty ctx");
        CHECK(applyCanonicalCasing("good", "你好。", "") == "Good",
              "casing: sentence-initial capitalization after 。");
        CHECK(applyCanonicalCasing("myvar", "這是", "") == "myvar",
              "casing: unknown word mid-sentence stays lowercase");
        CHECK(applyCanonicalCasing("MyVar", "", "") == "MyVar",
              "casing: explicit user uppercase preserved");
        CHECK(applyCanonicalCasing("python", "", "", /*forcedEn=*/true) == "python",
              "casing: Shift passthrough never modified");
        CHECK(applyCanonicalCasing("python", "", "", false, /*suppress=*/true) ==
                  "python",
              "casing: suppressed in password/url/email/terminal");

        ChoosingCore cc;
        cc.begin({{"我"}, {"Python", "python"}}, {{0, 1}, {1, 7}},
                 {"ㄨㄛˇ", ""}, {{true, "ㄨㄛˇ"}, {false, "python"}},
                 "我Python", -1);
        CHECK(cc.composedSentence() == "我Python",
              "ChoosingCore: canonical casing is candidate #1");
        cc.segFocus = 1;
        cc.pickSegment(1);
        CHECK(cc.composedSentence() == "我python",
              "ChoosingCore: raw lowercase is accessible as candidate #2");
    }

    printf("\n%s\n", failures ? "FAILURES" : "all passed");
    return failures ? 1 : 0;
}
