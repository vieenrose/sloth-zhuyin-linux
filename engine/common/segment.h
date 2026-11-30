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
    bool operator==(const SegTok &o) const { return zh == o.zh && v == o.v; }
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
            "file find first for free from get go good google great group "
            "had happy has have he help her here hey hi him his hot hour how "
            "i if in info is issue it its just keyword know last let like "
            "line link list live login look mail make man many may me "
            "meeting more most my need new next no not note now number of "
            "off ok on one online only open or order other our out over page "
            "part people php play please post python read really right run "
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

    std::vector<SegTok> segment(const std::string &keys) const {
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
        for (int i = 0; i < n; i++) {
            if (!dp[i].set) continue;
            for (const auto &s : zhAt(keys, i)) {
                double c = s.hard ? (s.syms >= 2 ? 1.0 : 2.6)
                                  : (s.syms >= 2 ? 3.0 : 4.2);
                if (s.typo) c += 1.5;
                // A known English word (segmentWords()) followed by a valid
                // non-typo Zhuyin syllable (e.g. check + u = check + ㄧ)
                // should split instead of forming an unknown token ("checku").
                if (dp[i].endedWithDict && !s.typo) {
                    c = std::min(c, 2.7);
                }
                relax(i + s.len, dp[i].cost + c, {true, s.v}, i);
            }
            if (isAlnum(keys[i])) {
                for (int j = i + 1; j <= n && isAlnum(keys[j - 1]); j++) {
                    // Stop English extension from swallowing a trailing Zhuyin
                    // tone digit (3/4/6/7) after a letter (e.g. deadlineg4 ->
                    // deadline + ㄕˋ), while preserving multi-digit tokens
                    // (h264, 2026, test123) and single-digit merges (ipv + 6).
                    if (segToneMark(keys[j - 1]) && j - i >= 2 &&
                        !(keys[j - 2] >= '0' && keys[j - 2] <= '9')) {
                        break;
                    }
                    std::string seg = keys.substr(i, j - i);
                    const int L = j - i;
                    std::string lower = seg;
                    std::transform(lower.begin(), lower.end(), lower.begin(),
                                   [](unsigned char ch) { return std::tolower(ch); });
                    const bool isDict =
                        L >= 3 && segmentWords().count(lower) > 0;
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
        for (auto &t : out) {
            if (!t.zh) {
                if (auto w = wholeSyllable(t.v); !w.empty()) {
                    refined.push_back({true, std::move(w)});
                    continue;
                }
                auto syls = fullZhParse(t.v);
                bool confident = syls.size() >= 2;
                for (const auto &s : syls) {
                    if (symCount(s) < 2) confident = false;
                }
                if (confident) {
                    for (auto &s : syls) {
                        refined.push_back({true, std::move(s)});
                    }
                    continue;
                }
            }
            refined.push_back(std::move(t));
        }
        return refined;
    }

private:
    struct ZhCand {
        int len, syms;
        std::string v;
        bool hard, typo;
    };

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
                res.push_back({L + 1, L + 1, bopo, dig && letter, false});
                if (tk) res.push_back({L + 2, L + 1, bopo + tk, true, false});
            } else if (tk) {
                // typo tolerance: unknown base + tone = zhuyin intent; the
                // decoder repairs it (model-scored edit-distance-1).
                res.push_back({L + 2, L + 1, bopo + tk, true, true});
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
