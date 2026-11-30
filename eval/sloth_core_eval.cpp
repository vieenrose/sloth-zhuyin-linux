// Real Sloth IME engine evaluator: feeds raw Dachen keystreams through
// ComposingCore + Segmenter + queryDecoder (slothd_slothe) + joinDisplay,
// matching engine/ibus-sloth/src/main.cpp's live/commit decode path.
//
// Build:
//   g++ -std=c++17 -O2 -I engine/common eval/sloth_core_eval.cpp -o /tmp/sloth_core_eval
// Usage:
//   /tmp/sloth_core_eval <phonetic_table.tsv> < eval/zh_en_mix_keystrokes.tsv
#include "casing.h"
#include "core.h"
#include "daemon.h"
#include "display.h"
#include "segment.h"
#include "zhuyin.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace sloth;
using nlohmann::json;

static std::string stripTone(const std::string &syl) {
    static const std::vector<std::string> tones = {"ˊ", "ˇ", "ˋ", "˙"};
    for (const auto &t : tones) {
        if (syl.size() >= t.size() &&
            syl.compare(syl.size() - t.size(), t.size(), t) == 0) {
            return syl.substr(0, syl.size() - t.size());
        }
    }
    return syl;
}

static std::set<std::string> loadValidBase(const std::string &path) {
    std::set<std::string> validBase;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        validBase.insert(stripTone(line.substr(0, tab)));
    }
    return validBase;
}

static std::string evalKeys(const Segmenter &segmenter, const std::string &keys,
                            std::vector<SegTok> &outToks, double &latencyMs,
                            int nbest = 1,
                            std::vector<std::vector<std::string>> *outRunNbest = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    ComposingCore comp;
    std::string passthroughPrefix;

    for (char c : keys) {
        if (c == ' ') {
            if (!comp.rawKeys.empty()) {
                comp.commitRunKeepSpace(&segmenter, false);
            } else if (comp.toks.empty()) {
                passthroughPrefix += ' ';
            } else if (!comp.toks.back().zh && comp.toks.back().v != " ") {
                comp.insertToken({false, " "});
            }
            continue;
        }
        if (segToneMark(c) && !comp.rawKeys.empty() &&
            !segmenter.isAlnumContinuation(comp.rawKeys, c)) {
            comp.rawKeys += c;
            comp.commitRun(&segmenter, false, false);
            continue;
        }
        if (auto pit = punctMap().find(c); pit != punctMap().end()) {
            comp.commitRun(&segmenter, false, false);
            const int ins = comp.tokCursor < 0
                                ? static_cast<int>(comp.toks.size())
                                : comp.tokCursor;
            comp.insertToken({false, punctMark(c, pit->second, comp.toks, ins)});
            continue;
        }
        const bool feeds = dachenMap().count(c) ||
                           (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                           (c >= '0' && c <= '9') || c == '\'';
        if (feeds) {
            comp.rawKeys += c;
        }
    }
    comp.commitRun(&segmenter, false, false);
    ComposingCore::collapseInitialShorthand(comp.toks);
    outToks = comp.toks;

    std::vector<std::string> disp;
    std::string runCtx;
    std::string prevEnTok;
    std::atomic<int> inflightFd{-1};
    size_t i = 0;
    while (i < comp.toks.size()) {
        if (!comp.toks[i].zh) {
            std::string d = applyCanonicalCasing(
                comp.toks[i].v, runCtx, prevEnTok, comp.toks[i].forcedEn, false);
            disp.push_back(d);
            runCtx += d;
            if (d != " ") {
                bool hasAlnum = false;
                for (unsigned char ch : d) {
                    if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9')) {
                        hasAlnum = true;
                        break;
                    }
                }
                if (hasAlnum) prevEnTok = d;
                else prevEnTok.clear();
            }
            i++;
            continue;
        }
        prevEnTok.clear();
        std::vector<std::string> run;
        std::vector<int> toneless;
        size_t start = i;
        while (i < comp.toks.size() && comp.toks[i].zh) {
            if (comp.toks[i].anyTone) {
                toneless.push_back(static_cast<int>(run.size()));
            }
            run.push_back(comp.toks[i].v);
            i++;
        }
        std::string rightCtx;
        for (size_t k = i; k < comp.toks.size() && !comp.toks[k].zh; k++) {
            rightCtx += comp.toks[k].v;
        }
        DaemonError err = DaemonError::None;
        auto sentences = queryDecoder(run, nbest, runCtx, inflightFd, err, nullptr,
                                      rightCtx, toneless);
        if (outRunNbest) {
            outRunNbest->push_back(sentences);
        }
        std::vector<std::string> runDisp;
        if (!sentences.empty() && alignDecodedRun(sentences[0], run, runDisp)) {
            runCtx += sentences[0];
            disp.insert(disp.end(), runDisp.begin(), runDisp.end());
        } else {
            for (size_t k = start; k < start + run.size(); k++) {
                disp.push_back(comp.toks[k].v);
                runCtx += comp.toks[k].v;
            }
        }
    }

    std::string out =
        passthroughPrefix + joinDisplay(comp.toks, disp, -1, std::string()).text;
    auto t1 = std::chrono::steady_clock::now();
    latencyMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <phonetic_table.tsv>\n";
        return 2;
    }
    auto validBase = loadValidBase(argv[1]);
    if (validBase.empty()) {
        std::cerr << "Failed to load phonetic_table.tsv from " << argv[1] << "\n";
        return 2;
    }
    Segmenter segmenter(std::move(validBase));

    int nbest = 1;
    if (const char *nb = std::getenv("SLOTHD_NBEST")) {
        nbest = std::max(1, std::atoi(nb));
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string item;
        while (std::getline(ss, item, '\t')) cols.push_back(item);
        if (cols.size() < 4) continue;
        const std::string &cid = cols[0];
        const std::string &keys = cols[2];

        std::vector<SegTok> toks;
        double lat = 0;
        std::vector<std::vector<std::string>> runNbest;
        std::string out = evalKeys(segmenter, keys, toks, lat, nbest,
                                   nbest > 1 ? &runNbest : nullptr);

        json jtoks = json::array();
        for (const auto &t : toks) {
            jtoks.push_back({{"zh", t.zh}, {"v", t.v}});
        }
        json jout = {
            {"id", cid},
            {"output", out},
            {"latency_ms", lat},
            {"tokens", jtoks},
        };
        if (nbest > 1) {
            jout["run_nbest"] = runNbest;
        }
        std::cout << jout.dump() << "\n";
    }
    return 0;
}
