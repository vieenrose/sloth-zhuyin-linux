// The frontend-free Sloth IME IME state machine, shared by the fcitx5 and
// IBus engines (extracted from eim.cpp so the chewing-parity behavior is
// written once and unit-testable offline — see core_test.cpp).
//
//   ComposingCore  — the raw keystream + finalized token buffer with an
//                    insertion cursor, and the stale-preserving live-decode
//                    display (chewing/新注音 never regress to bopomofo).
//   ChoosingCore   — the segment-conversion window: per-position candidate
//                    lists, the combined ←→ highlight loop over 詞 chips and
//                    chars, pick-closes-window, hint-conditioned re-scoring
//                    of untouched positions, and the learn-diff payload.
//
// Frontends own only: key decoding into simple calls, async decode workers,
// and painting (preedit text, lookup table, aux rows) from this state.
#ifndef _SLOTHING_COMMON_CORE_H_
#define _SLOTHING_COMMON_CORE_H_

#include "daemon.h"
#include "decoder.h"
#include "display.h"
#include "segment.h"
#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace sloth {

// Verifies `sentence` is exactly one candidate from each entry of `positions`,
// in order -- so it can only be a combination of legal characters, never
// arbitrary model output. Longest-match per position.
inline bool
matchesPositions(const std::string &sentence,
                 const std::vector<std::vector<std::string>> &positions) {
    size_t off = 0;
    for (const auto &cands : positions) {
        size_t best = 0;
        for (const auto &c : cands) {
            if (c.size() > best && sentence.compare(off, c.size(), c) == 0) {
                best = c.size();
            }
        }
        if (best == 0) {
            return false;
        }
        off += best;
    }
    return off == sentence.size();
}

// ---- Composing ------------------------------------------------------------

struct ComposingCore {
    // Raw keystream of the current run (re-segmented live into zh/en tokens)
    // plus the finalized tokens of earlier runs (a run ends on a tone key or
    // space).
    std::string rawKeys;
    std::vector<SegTok> toks;
    // Insertion cursor over toks (token granularity): index into the token
    // list where the current run / new input lands. -1 = end.
    int tokCursor = -1;

    bool empty() const { return rawKeys.empty() && toks.empty(); }

    // Finalize the current run into tokens at the cursor. forcedEnglish: the
    // run is one literal token, never segmented (lone-Shift mode).
    void commitRun(const Segmenter *segmenter, bool forcedEnglish,
                   bool explicitSpace = true) {
        if (rawKeys.empty() || !segmenter) {
            return;
        }
        std::vector<SegTok> run;
        if (forcedEnglish) {
            run.push_back({false, rawKeys, false, true});
        } else {
            const int ins =
                tokCursor < 0 ? static_cast<int>(toks.size()) : tokCursor;
            const bool prevZh = (ins > 0 && toks[ins - 1].zh);
            run = segmenter->segment(rawKeys, prevZh, explicitSpace);
        }
        insertTokens(std::move(run));
        rawKeys.clear();
    }

    void insertTokens(std::vector<SegTok> run) {
        if (tokCursor < 0 || tokCursor >= static_cast<int>(toks.size())) {
            for (auto &t : run) {
                toks.push_back(std::move(t));
            }
            tokCursor = -1;
        } else {
            toks.insert(toks.begin() + tokCursor, run.begin(), run.end());
            tokCursor += static_cast<int>(run.size());
        }
    }

    void insertToken(SegTok t) { insertTokens({std::move(t)}); }

    // commitRun, then preserve a user-typed space that separates two English
    // words (faithful; no CJK-Latin autospace — see display.h). A space after a
    // zhuyin run was tone-1 (commit only), so no literal space is kept there.
    // Call this ONLY from the space handler, never for tone keys / punctuation.
    void commitRunKeepSpace(const Segmenter *segmenter, bool forcedEnglish) {
        commitRun(segmenter, forcedEnglish, true);
        const int ins =
            tokCursor < 0 ? static_cast<int>(toks.size()) : tokCursor;
        if (ins > 0 && !toks[ins - 1].zh && toks[ins - 1].v != " ") {
            insertToken({false, " "});
        }
    }

    // Collapse a lone Dachen initial consonant separated by Space strictly
    // between two Zhuyin syllables (e.g. "他每天2 捷運上班" -> initial ㄉ
    // with anyTone=true) so the decoder can repair dropped-final/tone slips.
    static void collapseInitialShorthand(std::vector<SegTok> &toks) {
        for (size_t i = 1; i + 2 < toks.size(); i++) {
            if (toks[i - 1].zh && !toks[i].zh && toks[i].v.size() == 1 &&
                !toks[i].forcedEn && !toks[i + 1].zh &&
                toks[i + 1].v == " " && toks[i + 2].zh) {
                auto it = dachenMap().find(toks[i].v[0]);
                if (it != dachenMap().end() &&
                    it->second.second == Slot::Initial) {
                    toks[i] = {true, it->second.first, true, false};
                    toks.erase(toks.begin() + static_cast<ptrdiff_t>(i + 1));
                }
            }
        }
    }

    // Backspace: pop one UTF-8 char of the raw run, else the token before the
    // cursor. Returns false if there was nothing to remove.
    bool backspace() {
        if (!rawKeys.empty()) {
            // pop one UTF-8 character (enMode may hold fullwidth chars)
            while (!rawKeys.empty() &&
                   (static_cast<unsigned char>(rawKeys.back()) & 0xC0) == 0x80) {
                rawKeys.pop_back(); // continuation bytes
            }
            if (!rawKeys.empty()) {
                rawKeys.pop_back(); // lead / ASCII byte
            }
            return true;
        }
        const int n = static_cast<int>(toks.size());
        int cur = tokCursor < 0 ? n : tokCursor;
        if (cur > 0) {
            toks.erase(toks.begin() + (cur - 1));
            if (tokCursor >= 0) {
                tokCursor = cur - 1;
            }
            return true;
        }
        return false;
    }

    enum class Move { Left, Right, Home, End };
    void moveCursor(Move m) {
        const int n = static_cast<int>(toks.size());
        int cur = tokCursor < 0 ? n : tokCursor;
        switch (m) {
        case Move::Left: cur = std::max(0, cur - 1); break;
        case Move::Right: cur = std::min(n, cur + 1); break;
        case Move::Home: cur = 0; break;
        case Move::End: cur = n; break;
        }
        tokCursor = (cur >= n) ? -1 : cur;
    }

    void clear() {
        rawKeys.clear();
        toks.clear();
        tokCursor = -1;
    }
};

// Stale-preserving per-token display (chewing/新注音 never regress to
// bopomofo): while a new decode is in flight, reuse the previous conversion
// for tokens unchanged from the start (prefix) or the end (suffix — covers
// mid-sentence edits); only new tokens show bopomofo until decoded.
inline std::vector<std::string>
staleDisplay(const std::vector<SegTok> &cur, const std::vector<SegTok> &old,
             const std::vector<std::string> &oldDisp) {
    if (!oldDisp.empty() && cur == old) {
        return oldDisp;
    }
    std::vector<std::string> disp;
    if (oldDisp.empty()) {
        return disp;
    }
    disp.assign(cur.size(), std::string());
    size_t pre = 0;
    while (pre < cur.size() && pre < old.size() && cur[pre] == old[pre]) {
        disp[pre] = oldDisp[pre];
        pre++;
    }
    size_t suf = 0;
    while (suf < cur.size() - pre && suf < old.size() - pre &&
           cur[cur.size() - 1 - suf] == old[old.size() - 1 - suf]) {
        disp[cur.size() - 1 - suf] = oldDisp[old.size() - 1 - suf];
        suf++;
    }
    return disp;
}

// ---- Choosing (segment-conversion window) ----------------------------------

class ChoosingCore {
public:
    // The decode's per-syllable candidate lists, interval spans, syllables,
    // and the token list the conversion was started for.
    std::vector<std::vector<std::string>> positions;
    std::vector<std::pair<int, int>> intervals;
    std::vector<std::string> syllables; // zh syllable per token ("" for en)
    std::vector<SegTok> toks;
    // One selected candidate index per interval, and which segment the
    // arrows act on.
    std::vector<int> segSel;
    std::vector<int> initialSel;
    // Segments the user explicitly picked (hints for re-scoring; also the
    // only positions the learn store records).
    std::set<int> userFixed;
    int segFocus = 0;
    // Candidate window visibility (chewing: a pick CLOSES the window; ↓
    // reopens it; Esc closes it before cancelling the whole conversion).
    bool candListOpen = true;
    // ←→ highlight: phraseHl >= 0 = 詞 chip index; -1 = highlight is in the
    // char list at chCursor. Enter confirms whichever is highlighted.
    int phraseHl = -1;
    int chCursor = 0; // cursor within positions[segFocus]
    // Model-ranked 2-char phrase candidates per focus position, fetched
    // lazily from the daemon while Choosing.
    std::map<int, std::vector<std::pair<int, std::string>>> phraseCands;

    // Decode transport. When null (the Linux fcitx5/ibus engines), rescore()
    // and ensurePhrases() call the Unix-socket free functions in daemon.h,
    // exactly as before. When set (the on-device Android frontend injects an
    // in-process OnnxDecoder via SlothSession), they route through it — so
    // the same state machine drives both with no behavioral change on Linux.
    Decoder *decoder_ = nullptr;
    void setDecoder(Decoder *d) { decoder_ = d; }

    // Seed selections from the best decoded sentence; focus lands on
    // pendingFocus (↓ at the cursor's segment) or the first ambiguous one.
    void begin(std::vector<std::vector<std::string>> pos,
               std::vector<std::pair<int, int>> ivals,
               std::vector<std::string> syls, std::vector<SegTok> tokens,
               const std::string &best, int pendingFocus) {
        positions = std::move(pos);
        intervals = std::move(ivals);
        syllables = std::move(syls);
        toks = std::move(tokens);
        phraseCands.clear();
        candListOpen = true;
        phraseHl = -1;
        userFixed.clear();
        segSel.assign(positions.size(), 0);
        for (size_t i = 0; i < positions.size(); i++) {
            std::string span =
                utf8CharSlice(best, intervals[i].first, intervals[i].second);
            for (size_t j = 0; j < positions[i].size(); j++) {
                if (positions[i][j] == span) {
                    segSel[i] = static_cast<int>(j);
                    break;
                }
            }
        }
        segFocus = 0;
        if (pendingFocus >= 0 &&
            pendingFocus < static_cast<int>(positions.size())) {
            segFocus = pendingFocus;
        } else {
            for (size_t i = 0; i < positions.size(); i++) {
                if (positions[i].size() > 1) {
                    segFocus = static_cast<int>(i);
                    break;
                }
            }
        }
        initialSel = segSel;
        chCursor = segSel[segFocus];
    }

    void clear() {
        positions.clear();
        intervals.clear();
        syllables.clear();
        toks.clear();
        segSel.clear();
        initialSel.clear();
        userFixed.clear();
        phraseCands.clear();
        segFocus = 0;
        phraseHl = -1;
        chCursor = 0;
        candListOpen = true;
    }

    bool empty() const { return positions.empty(); }

    std::string composedSentence() const {
        // Faithful transcription: no injected CJK↔Latin spaces (zh-TW
        // convention — see docs/ZH-EN-MIXING.md and joinDisplay).
        std::string out;
        for (size_t i = 0; i < positions.size(); i++) {
            int sel = (i < segSel.size()) ? segSel[i] : 0;
            if (sel >= 0 && sel < static_cast<int>(positions[i].size())) {
                out += positions[i][sel];
            }
        }
        return out;
    }

    // Words COVERING the focused char (chewing/新注音 semantics): both the
    // (focus-1, focus) and (focus, focus+1) windows, merged by the model's
    // joint probability. Fetched lazily; cached per focus.
    const std::vector<std::pair<int, std::string>> &ensurePhrases() {
        if (!phraseCands.count(segFocus)) {
            std::vector<std::string> syls;
            int focusInRun = -1, runStartTok = 0;
            for (int k = 0; k < static_cast<int>(syllables.size()); k++) {
                if (syllables[k].empty()) {
                    if (k > segFocus) break;
                    syls.clear();
                    runStartTok = k + 1;
                    continue;
                }
                if (k == segFocus) focusInRun = static_cast<int>(syls.size());
                syls.push_back(syllables[k]);
            }
            std::vector<std::pair<double, std::pair<int, std::string>>> merged;
            if (focusInRun >= 0) {
                for (int w : {focusInRun - 1, focusInRun}) {
                    if (w < 0 || w + 1 >= static_cast<int>(syls.size())) {
                        continue;
                    }
                    auto scored = decoder_ ? decoder_->phrasesScored(syls, w, 6)
                                           : queryPhrasesScored(syls, w, 6);
                    for (auto &[p, ph] : scored) {
                        merged.push_back({p, {runStartTok + w, ph}});
                    }
                }
            }
            std::sort(merged.begin(), merged.end(),
                      [](const auto &a, const auto &b) {
                          return a.first > b.first;
                      });
            std::vector<std::pair<int, std::string>> out;
            for (auto &[p, sp] : merged) {
                if (out.size() >= 8) break;
                out.push_back(sp);
            }
            phraseCands[segFocus] = std::move(out);
        }
        return phraseCands[segFocus];
    }

    // Re-decode the contiguous zh run(s) containing userFixed, conditioned on
    // the user's picks and surrounding left/right tokens, and update the
    // segments in that run the user has NOT touched; the reply's
    // hint-conditioned candidate ranking replaces those lists.
    void rescore() {
        if (userFixed.empty()) {
            return;
        }
        const int N = static_cast<int>(syllables.size());
        int runStart = 0;
        while (runStart < N) {
            if (syllables[runStart].empty()) {
                runStart++;
                continue;
            }
            int runEnd = runStart;
            while (runEnd < N && !syllables[runEnd].empty()) {
                runEnd++;
            }

            std::map<int, std::string> hints;
            for (int i : userFixed) {
                if (i >= runStart && i < runEnd &&
                    i < static_cast<int>(positions.size())) {
                    hints[i - runStart] = positions[i][segSel[i]];
                }
            }
            if (!hints.empty()) {
                std::vector<std::string> runSyls(
                    syllables.begin() + runStart, syllables.begin() + runEnd);
                std::vector<std::vector<std::string>> runPos(
                    positions.begin() + runStart, positions.begin() + runEnd);
                std::string leftCtx;
                for (int k = 0; k < runStart; k++) {
                    leftCtx += positions[k][segSel[k]];
                }
                std::string rightCtx;
                for (int k = runEnd; k < N; k++) {
                    rightCtx += positions[k][segSel[k]];
                }

                std::vector<std::string> sentences;
                std::vector<std::vector<std::string>> cand;
                if (decoder_) {
                    DecodeResult dr = decoder_->decodeWithHints(
                        runSyls, hints, leftCtx, rightCtx);
                    sentences = std::move(dr.sentences);
                    cand = std::move(dr.candidates);
                } else {
                    json full;
                    sentences = queryDecoderWithHints(runSyls, hints, &full,
                                                      leftCtx, rightCtx);
                    if (full.contains("candidates")) {
                        try {
                            cand =
                                full["candidates"]
                                    .get<std::vector<std::vector<std::string>>>();
                        } catch (const std::exception &) {
                        }
                    }
                }
                if (!sentences.empty() &&
                    matchesPositions(sentences[0], runPos)) {
                    if (!cand.empty() && cand.size() == runPos.size()) {
                        bool ok = true;
                        for (size_t j = 0; j < cand.size(); j++) {
                            if (cand[j].size() != runPos[j].size()) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            for (int i = runStart; i < runEnd; i++) {
                                const std::string cur = positions[i][segSel[i]];
                                const auto &rc = cand[i - runStart];
                                for (size_t j = 0; j < rc.size(); j++) {
                                    if (rc[j] == cur) {
                                        segSel[i] = static_cast<int>(j);
                                        break;
                                    }
                                }
                                positions[i] = std::move(cand[i - runStart]);
                            }
                            phraseCands.clear();
                        }
                    }
                    size_t off = 0;
                    for (int i = runStart; i < runEnd; i++) {
                        size_t bestLen = 0;
                        int bestIdx = -1;
                        for (size_t j = 0; j < positions[i].size(); j++) {
                            const auto &c = positions[i][j];
                            if (c.size() > bestLen &&
                                sentences[0].compare(off, c.size(), c) == 0) {
                                bestLen = c.size();
                                bestIdx = static_cast<int>(j);
                            }
                        }
                        if (bestIdx >= 0 && !userFixed.count(i)) {
                            segSel[i] = bestIdx;
                        }
                        off += bestLen;
                    }
                }
            }

            runStart = runEnd;
        }
    }

    // Number key / click on a char candidate. chewing: the pick CLOSES the
    // candidate window; the cursor stays put. 新注音-style: the pick
    // re-scores the rest.
    void pickSegment(int candIdx) {
        if (segFocus < 0 || segFocus >= static_cast<int>(positions.size())) {
            return;
        }
        if (candIdx >= 0 &&
            candIdx < static_cast<int>(positions[segFocus].size())) {
            segSel[segFocus] = candIdx;
            userFixed.insert(segFocus);
            rescore();
        }
        candListOpen = false;
        chCursor = segSel[segFocus];
    }

    // ⇧1-9 / Enter on a highlighted 詞: set both chars of the 2-char phrase,
    // re-score, close the window; focus stays on the word.
    void pickPhrase(int start, const std::string &phrase) {
        const int i = start;
        if (i < 0 || i + 1 >= static_cast<int>(positions.size())) {
            return;
        }
        // Contract: a 詞 is exactly two chars, applied to segments (i, i+1).
        // Reject anything else (e.g. a stale daemon returning full-sentence
        // n-best) rather than silently misapplying only the first char.
        if (phrase.empty()) {
            return;
        }
        size_t c0len = utf8SeqLen(phrase[0]);
        if (c0len >= phrase.size() ||
            c0len + utf8SeqLen(phrase[c0len]) != phrase.size()) {
            return;
        }
        std::string c0 = phrase.substr(0, c0len);
        std::string c1 = phrase.substr(c0len);
        auto setSel = [this](int pos, const std::string &ch) {
            const auto &cands = positions[pos];
            for (size_t j = 0; j < cands.size(); j++) {
                if (cands[j] == ch) {
                    segSel[pos] = static_cast<int>(j);
                    return;
                }
            }
        };
        setSel(i, c0);
        setSel(i + 1, c1);
        userFixed.insert(i);
        userFixed.insert(i + 1);
        rescore();
        segFocus = i;
        candListOpen = false;
        phraseHl = -1;
        chCursor = segSel[segFocus];
    }

    // ←→ with the window open: walk 詞 chips + chars as ONE wrapping loop
    // (deliberate deviation from chewing's ←→=move-focus, documented in the
    // parity waivers). dir = +1 (→) or -1 (←).
    void moveHighlight(int dir) {
        const int nph =
            static_cast<int>(std::min<size_t>(ensurePhrases().size(), 9));
        const int nch = static_cast<int>(positions[segFocus].size());
        const int total = nph + nch;
        if (total <= 0) {
            return;
        }
        int ci = phraseHl >= 0 ? phraseHl : nph + chCursor;
        ci = (ci + dir + total) % total;
        if (ci < nph) {
            phraseHl = ci;
        } else {
            phraseHl = -1;
            chCursor = ci - nph;
        }
    }

    // ←→ with the window closed: move the focused segment to the next/prev
    // ambiguous one (chewing).
    void moveFocus(int dir) {
        const int nseg = static_cast<int>(positions.size());
        for (int i = segFocus + dir; i >= 0 && i < nseg; i += dir) {
            if (positions[i].size() > 1) {
                segFocus = i;
                phraseHl = -1;
                chCursor = segSel[i];
                break;
            }
        }
    }

    // ↓ with the window closed: reopen at the focused char.
    void reopen() {
        candListOpen = true;
        phraseHl = -1;
        chCursor = segSel[segFocus];
    }

    // Enter with the window open: confirm the highlight (詞 or 字).
    void confirmHighlight() {
        const auto &ph = ensurePhrases();
        if (phraseHl >= 0 && phraseHl < static_cast<int>(ph.size())) {
            auto pick = ph[phraseHl];
            pickPhrase(pick.first, pick.second);
        } else {
            pickSegment(chCursor);
        }
    }

    // Learn payload for the user's corrections (changed zh segments +
    // adjacent changed pairs as phrases), built at commit time.
    json learnPayload() const {
        json chars = json::array(), phrases = json::array();
        for (int i : userFixed) {
            if (i < 0 || i >= static_cast<int>(segSel.size()) ||
                i >= static_cast<int>(syllables.size()) ||
                syllables[i].empty()) {
                continue;
            }
            chars.push_back({syllables[i], positions[i][segSel[i]]});
            if (userFixed.count(i + 1) &&
                i + 1 < static_cast<int>(segSel.size()) &&
                i + 1 < static_cast<int>(syllables.size()) &&
                !syllables[i + 1].empty()) {
                phrases.push_back({syllables[i] + " " + syllables[i + 1],
                                   positions[i][segSel[i]] +
                                       positions[i + 1][segSel[i + 1]]});
            }
        }
        return json{{"chars", chars}, {"phrases", phrases}};
    }
};

} // namespace sloth

#endif // _SLOTHING_COMMON_CORE_H_
