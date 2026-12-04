// Continuous re-segmentation of a raw keystream into zhuyin syllables +
// English runs — a faithful C++ port of the web demo's segment.js (the DP
// that scores every possible segmentation and picks the cheapest). Keeps the
// two implementations in lock-step: same costs, same word list, same
// post-processing. See space-static/segment.js for the design rationale.
//
// Header-only and fcitx5-free so it can be unit-tested offline
// (segment_test.cpp mirrors space-static/test-segment.mjs).
#ifndef _FCITX5_CHEWING_SEGMENT_H_
#define _FCITX5_CHEWING_SEGMENT_H_

#include "casing.h"
#include "zhuyin.h"
#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <vector>

namespace sloth {

struct SegTok {
    bool zh;        // zhuyin syllable (v = bopomofo, tone mark included) …
    std::string v;  // … or literal English/number run
    bool anyTone = false;
    bool forcedEn = false;
    bool operator==(const SegTok &o) const {
        return zh == o.zh && v == o.v && anyTone == o.anyTone &&
               forcedEn == o.forcedEn;
    }
};

// Common English words (+ loanwords used in zh/en code-switch) so the DP
// keeps real words whole even when they contain a valid zhuyin substring.
// MUST match segment.js's WORDS.
inline const std::set<std::string> &segmentWords() {
    static const std::set<std::string> w = [] {
        const char *list =
            "a about after all also am an and any api app are as at back be "
            "because been best big but buy by call can check code come could data "
            "day deal do does done down driving each email end even every "
            "file find first for free from full get go good google great group "
            "had happy has have he help her here hey hi him his hot hour how "
            "i if in info is issue it its just keyword know last let like "
            "line link list live login look mail make man many may me "
            "meeting more most my need new next no not note now number of "
            "off ok on one online only open or order other our out over page "
            "part people php play please post pull python read really right run "
            "same say search see server service she should show sir site so "
            "some sorry sound support sure system take team tech test text "
            "than thank thanks that the their them then there these they "
            "thing think this those time to today too tool top try two up us "
            "use user very video want was way we web week well what when "
            "where which who why will with word work would year yes you your";
        std::set<std::string> out;
        std::string cur;
        for (const char *p = list;; p++) {
            if (*p == ' ' || *p == '\0') {
                if (!cur.empty()) out.insert(cur);
                cur.clear();
                if (*p == '\0') break;
            } else {
                cur += *p;
            }
        }
        return out;
    }();
    return w;
}

// Tone keys the segmenter recognises mid-stream (space is a run finalizer,
// not a tone signal — same as segment.js's TONEK).
inline const char *segToneMark(char c) {
    switch (c) {
    case '6': return "ˊ";
    case '3': return "ˇ";
    case '4': return "ˋ";
    case '7': return "˙";
    default: return nullptr;
    }
}

class Segmenter {
public:
    // validBase: legal TONELESS syllable bases (tone marks stripped).
    explicit Segmenter(std::set<std::string> validBase)
        : validBase_(std::move(validBase)) {}

    std::vector<SegTok> segment(const std::string &keys, bool prevZh = false,
                                bool explicitSpace = true) const {
        const int n = static_cast<int>(keys.size());
        struct Node {
            double cost = 0;
            std::vector<SegTok> toks;
            bool set = false;
            bool endedWithDict = false;
        };
        std::vector<Node> dp(n + 1);
        dp[0].set = true;
        auto relax = [&](int j, double cost, SegTok tok, int from,
                         bool dictWord = false) {
            if (!dp[j].set || cost < dp[j].cost) {
                dp[j].set = true;
                dp[j].cost = cost;
                dp[j].endedWithDict = dictWord;
                dp[j].toks = dp[from].toks;
                dp[j].toks.push_back(std::move(tok));
            }
        };
        auto isDigit = [](char c) { return c >= '0' && c <= '9'; };
        for (int i = 0; i < n; i++) {
            if (!dp[i].set) continue;
            const bool isDecimalDot =
                (keys[i] == '.' && i > 0 && isDigit(keys[i - 1]) &&
                 i + 1 < n && isDigit(keys[i + 1]));
            if (!isDecimalDot) {
                for (const auto &s : zhAt(keys, i)) {
                    // A single-symbol syllable is cheap when its one key is a
                    // DIGIT and it carries a tone (9+6=ㄞˊ, 1+9+3=ㄅㄞˇ): a digit
                    // key never continues an English word, so there is nothing
                    // to protect and the zhuyin reading has to win — otherwise
                    // the syllable boundary right before the English word is
                    // lost (96safari -> ㄞˊ|safari, z0696boba -> ㄈㄢˊ|ㄞˊ|boba).
                    // A LETTER + tone key (i+6=ㄛˊ) does continue one (wifi6,
                    // 3gpt4), so that case stays expensive at 2.6.
                    const bool digitTone1 =
                        s.hasTone && s.syms == 1 && isDigit(keys[i]);
                    double c = s.hard
                                   ? ((s.syms >= 2 || digitTone1) ? 1.0 : 2.6)
                                   : (s.syms >= 2 ? 3.0 : 4.2);
                    if (s.typo) c += 1.5;
                    // A known English word (segmentWords()) followed by a valid
                    // non-typo Zhuyin syllable (e.g. check + u = check + ㄧ)
                    // should split instead of forming an unknown token ("checku").
                    if (dp[i].endedWithDict && !s.typo) {
                        c = std::min(c, 2.7);
                    }
                    const bool nextIsSpace =
                        (i + s.len < n && keys[i + s.len] == ' ');
                    const bool anyTone =
                        !s.hasTone &&
                        ((i + s.len < n && !nextIsSpace) ||
                         (i + s.len == n && !explicitSpace));
                    relax(i + s.len, dp[i].cost + c,
                          {true, s.v, anyTone, false}, i);
                }
            } else {
                // digit.digit (e.g. v2.4, 3.14): keep . + digit literal instead
                // of Zhuyin ㄡˋ.
                relax(i + 2, dp[i].cost + 0.5, {false, keys.substr(i, 2)}, i);
            }
            if (isAlnum(keys[i])) {
                for (int j = i + 1; j <= n && isAlnum(keys[j - 1]); j++) {
                    std::string seg = keys.substr(i, j - i);
                    const int L = j - i;
                    std::string lower = seg;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char ch) { return std::tolower(ch); });
                    const bool protectedAlnum = isProtectedEnglishOrAlnum(lower);
                    // Stop English extension from swallowing a trailing Zhuyin
                    // tone digit (3/4/6/7) after a letter (e.g. deadlineg4 ->
                    // deadline + ㄕˋ), while preserving multi-digit tokens
                    // (h264, 2026, test123), single-digit merges (ipv + 6),
                    // and canonical alnum tokens (mp3, gpt4, usb4).
                    // Never allow a 1-letter + tone-digit valid Zhuyin syllable
                    // (e.g. m3=ㄩˇ, m4=ㄩˋ, u3=ㄧˇ, u4=ㄧˋ, j3=ㄨˇ, j4=ㄨˋ)
                    // to be stolen as an alphanumeric English token.
                    if (segToneMark(keys[j - 1]) && j - i >= 2 &&
                        !(keys[j - 2] >= '0' && keys[j - 2] <= '9') &&
                        (isValid1LetterZhuyinTone(keys[i], keys[j - 1], L) ||
                         !protectedAlnum)) {
                        break;
                    }
                    const bool isDict =
                        (L >= 3 && segmentWords().count(lower) > 0) ||
                        protectedAlnum;
                    const double disc = isDict ? 3.0 : 0.0;
                    const double cost =
                        dp[i].cost +
                        std::max(0.9, 1 + 0.6 * L + (L == 1 ? 1.5 : 0.0) - disc);
                    relax(j, cost, {false, seg}, i, isDict);
                }
            }
            if (!isAlnum(keys[i]) && !dachenMap().count(keys[i]) &&
                !segToneMark(keys[i])) {
                relax(i + 1, dp[i].cost + 1.5, {false, std::string(1, keys[i])},
                      i);
            }
            // A punctuation/symbol key flanked by English/number context is a
            // LITERAL character (7-11, a.b, 0912-345, C++), never zhuyin or a
            // fullwidth mark — "en punctuation inside en text". This is the
            // only path that lets a dachen-punct key ('-'=ㄦ, ','=ㄝ, '.'=ㄡ,
            // ';'=ㄤ, '/'=ㄥ) escape its zhuyin reading. A tone digit (3/4/6/7)
            // does NOT count as English context, so a genuine zhuyin final like
            // ㄦ (女兒 = "smu3-6", 這兒 = "5k4-") is preserved; and it is only
            // OFFERED (cheaply, so it merges into the English run) — the DP
            // still prefers a real zhuyin syllable when one parses (b.4=ㄖㄡˋ).
            const unsigned char pc = static_cast<unsigned char>(keys[i]);
            if (!isAlnum(keys[i]) && pc > 32 && pc < 127) {
                auto enCtx = [](char c) {
                    return isAlnum(c) && !segToneMark(c);
                };
                const bool prev = i > 0 && enCtx(keys[i - 1]);
                const bool next = i + 1 < n && enCtx(keys[i + 1]);
                if (prev || next) {
                    relax(i + 1, dp[i].cost + 0.4,
                          {false, std::string(1, keys[i])}, i);
                }
            }
        }
        // merge adjacent English tokens
        std::vector<SegTok> out;
        if (dp[n].set) {
            for (auto &t : dp[n].toks) {
                if (!t.zh && !out.empty() && !out.back().zh) {
                    out.back().v += t.v;
                } else {
                    out.push_back(t);
                }
            }
        }
        // Any English token that is NOT a dictionary word but parses cleanly
        // and completely into valid zhuyin syllables IS zhuyin: a zhuyin user
        // typed a pronounceable run, so the proactive code-switch to English
        // is wrong (e.g. "upgj" = ㄧㄣㄕㄨ = 音輸, "ek" = ㄍㄜ). Dictionary
        // words (do/model/web/app) and non-parseable runs (python, banana)
        // stay English. Generalizes the old lone-syllable rule to mid-stream
        // runs so "5j4upgjbj4z83" -> 注音輸入法 instead of "注 upgj 入法".
        auto symCount = [](const std::string &syl) {
            int n = 0;
            for (size_t i = 0; i < syl.size();) {
                unsigned char c = syl[i];
                i += (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
                n++;
            }
            return n;
        };
        // zhuyin-wins: any run that parses CLEANLY as zhuyin IS zhuyin, even a
        // dictionary word (up=ㄧㄣ=音, do=ㄎㄟ) — the zhuyin reading always
        // wins over the English one, matching 新注音/新酷音/自然. Type such a
        // word as English via the Shift English-mode toggle. "Clean" = a lone
        // single syllable (incl. single vowels ㄧ/ㄨ/ㄚ…) OR a multi-syllable
        // run where EVERY syllable is multi-symbol (2–3 keys). That keeps
        // genuine runs ("upgj"=ㄧㄣㄕㄨ=音輸) and short words (up/do) as zhuyin,
        // while unparseable runs (python, web) and English words that only tile
        // through single-letter syllables (hello=ㄘ|ㄍㄠ|ㄠ|ㄟ, app, api) stay
        // English.
        std::vector<SegTok> refined;
        auto hasToneSuffix = [](const std::string &syl) {
            static const char *const tones[] = {"ˊ", "ˇ", "ˋ", "˙"};
            for (const char *t : tones) {
                const size_t tl = std::char_traits<char>::length(t);
                if (syl.size() >= tl &&
                    syl.compare(syl.size() - tl, tl, t) == 0) {
                    return true;
                }
            }
            return false;
        };
        for (size_t idx = 0; idx < out.size(); idx++) {
            auto &t = out[idx];
            if (!t.zh) {
                std::string lowerTok = t.v;
                std::transform(lowerTok.begin(), lowerTok.end(),
                               lowerTok.begin(),
                               [](unsigned char ch) { return std::tolower(ch); });
                if (isProtectedEnglishOrAlnum(lowerTok)) {
                    refined.push_back(std::move(t));
                    continue;
                }
                if (auto w = wholeSyllable(t.v); !w.empty()) {
                    const bool isLast = (idx + 1 == out.size());
                    const bool at =
                        !hasToneSuffix(w) && (!isLast || !explicitSpace);
                    refined.push_back({true, std::move(w), at, false});
                    continue;
                }
                auto syls = fullZhParse(t.v);
                bool confident = syls.size() >= 2;
                bool hasMultiSym = false;
                int singleSym = 0;
                for (const auto &s : syls) {
                    int sc = symCount(s);
                    if (sc < 2) confident = false;
                    if (sc < 2) singleSym++;
                    if (sc >= 2) hasMultiSym = true;
                }
                bool adjZhParse = false;
                // At most ONE single-symbol syllable: a toneless zhuyin run
                // typed between CJK is made of real syllables (upgj=ㄨㄆ|ㄍㄧ,
                // xut=ㄌㄧ|ㄔ), while an English word only ever tiles through a
                // chain of single-symbol ones (laptop=ㄅㄚ|ㄠ|ㄇㄣ|ㄔ|ㄟ|ㄣ). Without
                // that limit the recovery swept up every out-of-dictionary word
                // typed right after a tone key (183laptop became
                // ㄅㄚˇ|ㄠ|ㄇㄣ|ㄔ|ㄟ|ㄣ).
                if (!confident && syls.size() >= 2 && hasMultiSym &&
                    t.v.size() <= 8 && singleSym <= 1) {
                    bool hasUpper = false;
                    std::string lower = t.v;
                    for (unsigned char ch : t.v) {
                        if (ch >= 'A' && ch <= 'Z') hasUpper = true;
                    }
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char ch) { return std::tolower(ch); });
                    const bool leftZh =
                        refined.empty() ? prevZh : refined.back().zh;
                    const bool rightEn =
                        (idx + 1 < out.size() && !out[idx + 1].zh);
                    if (!hasUpper && leftZh && !rightEn &&
                        !segmentWords().count(lower) &&
                        !isProtectedEnglishOrAlnum(lower)) {
                        adjZhParse = true;
                    }
                }
                if (confident || adjZhParse) {
                    for (size_t k = 0; k < syls.size(); k++) {
                        const bool isLast =
                            (k + 1 == syls.size() && idx + 1 == out.size());
                        const bool at = !isLast || !explicitSpace;
                        refined.push_back(
                            {true, std::move(syls[k]), at, false});
                    }
                    continue;
                }
            }
            refined.push_back(std::move(t));
        }
        return refined;
    }

    // Returns true if tone digit `c` (3/4/6/7) should be kept in `rawKeys`
    // as part of an active alphanumeric/decimal token (e.g. v2.4, h264, gpt4).
    bool isAlnumContinuation(const std::string &rawKeys, char c) const {
        if (rawKeys.empty() || !segToneMark(c)) return false;
        const size_t n = rawKeys.size();
        if (n >= 2 && rawKeys[n - 1] == '.' && rawKeys[n - 2] >= '0' &&
            rawKeys[n - 2] <= '9') {
            return true;
        }
        if (rawKeys.back() >= '0' && rawKeys.back() <= '9') {
            bool hasLetterOrDot = false;
            for (char ch : rawKeys) {
                if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                    ch == '.') {
                    hasLetterOrDot = true;
                    break;
                }
            }
            if (hasLetterOrDot) {
                for (int len = 1; len <= 3 && len <= static_cast<int>(n);
                     len++) {
                    std::string sub = rawKeys.substr(n - len, len);
                    std::string bopo;
                    bool ok = true;
                    for (char ch : sub) {
                        auto it = dachenMap().find(ch);
                        if (it == dachenMap().end()) {
                            ok = false;
                            break;
                        }
                        bopo += it->second.first;
                    }
                    if (ok && validBase_.count(bopo) &&
                        !(len == 1 && sub[0] >= '0' && sub[0] <= '9')) {
                        return false;
                    }
                }
                return true;
            }
        }
        if (rawKeys.size() == 1 &&
            isValid1LetterZhuyinTone(rawKeys[0], c, 2)) {
            return false;
        }
        std::string cand = rawKeys + c;
        std::transform(cand.begin(), cand.end(), cand.begin(),
                       [](unsigned char ch) { return std::tolower(ch); });
        return isProtectedEnglishOrAlnum(cand);
    }

private:
    struct ZhCand {
        int len, syms;
        std::string v;
        bool hard, typo, hasTone;
    };

    bool isValid1LetterZhuyinTone(char first, char tone, int len) const {
        if (len != 2 || !segToneMark(tone)) return false;
        auto it = dachenMap().find(first);
        return it != dachenMap().end() &&
               validBase_.count(it->second.first) > 0;
    }

    static bool isAlnum(char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
               (c >= 'A' && c <= 'Z');
    }

    std::vector<ZhCand> zhAt(const std::string &keys, int i) const {
        std::vector<ZhCand> res;
        std::string bopo;
        int lastSlot = -1;
        bool dig = false, letter = false;
        for (int L = 0; L < 3 && i + L < static_cast<int>(keys.size()); L++) {
            const char k = keys[i + L];
            auto it = dachenMap().find(k);
            if (it == dachenMap().end()) break;
            const int slot = static_cast<int>(it->second.second);
            if (slot <= lastSlot) break; // initial < medial < final, each once
            lastSlot = slot;
            bopo += it->second.first;
            if (k >= '0' && k <= '9') dig = true;
            else letter = true;
            const char *tk = (i + L + 1 < static_cast<int>(keys.size()))
                                 ? segToneMark(keys[i + L + 1])
                                 : nullptr;
            if (validBase_.count(bopo)) {
                // hard (a real, cheap zhuyin signal) requires a tone OR a digit
                // key typed ALONGSIDE a letter key. A PURE-digit toneless base
                // (20=ㄉㄢ, 19=ㄅㄞ, 5=ㄓ) is ambiguous with a NUMBER, so it is
                // soft (expensive) — otherwise it gets carved out of number
                // literals (2024-01-15, COVID-19, 3-5). A tone digit still
                // marks it hard (204=ㄉㄢˋ) via the toned variant below.
                res.push_back({L + 1, L + 1, bopo, dig && letter, false, false});
                if (tk) res.push_back({L + 2, L + 1, bopo + tk, true, false, true});
            } else if (tk) {
                // typo tolerance: unknown base + tone = zhuyin intent; the
                // decoder repairs it (model-scored edit-distance-1).
                res.push_back({L + 2, L + 1, bopo + tk, true, true, true});
            }
        }
        return res;
    }

    std::string wholeSyllable(const std::string &keys) const {
        for (const auto &s : zhAt(keys, 0)) {
            if (s.len == static_cast<int>(keys.size())) return s.v;
        }
        return {};
    }

    // If `keys` tiles COMPLETELY into valid (non-typo) zhuyin syllables,
    // return them; else empty. Reachability DP so a greedy dead-end doesn't
    // reject a run that actually parses.
    std::vector<std::string> fullZhParse(const std::string &keys) const {
        const int n = static_cast<int>(keys.size());
        std::vector<int> from(n + 1, -2); // -2 = unreached, -1 = start
        std::vector<std::string> tok(n + 1);
        from[0] = -1;
        for (int i = 0; i < n; i++) {
            if (from[i] == -2) continue;
            for (const auto &s : zhAt(keys, i)) {
                if (s.typo) continue;
                if (from[i + s.len] == -2) {
                    from[i + s.len] = i;
                    tok[i + s.len] = s.v;
                }
            }
        }
        if (from[n] == -2) return {};
        std::vector<std::string> syls;
        for (int i = n; i > 0; i = from[i]) syls.push_back(tok[i]);
        std::reverse(syls.begin(), syls.end());
        return syls;
    }

    std::set<std::string> validBase_;
};

} // namespace sloth

#endif
