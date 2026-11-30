// slothd_slothe: a Unix-socket daemon that serves the validated ternary IME
// encoder (libslothe / ggml) over the same protocol as slothd, so the
// existing fcitx5 and IBus socket clients run on the 25M ternary model.
//
// Unlike slothd (which drove a *generative* llama.cpp model with a
// grammar-constrained sampler), this daemon runs the *bidirectional-encoder*
// forward pass from slothe.{h,cpp} and decodes with the legality-masked
// argmax scorer ported from slothe_score.cpp. The forward is already validated
// against the PyTorch golden reference (blk0 ~7e-5, argmax 67/68).
//
// Protocol (decode mode only): one JSON object per connection, one JSON object
// back, then the connection closes.
//
// Request:  {"syllables": ["ㄕㄣ","ㄊㄧˇ",...], "n": 1, "context": "..."}
//           Syllables may carry tones ("ㄊㄧˇ") or omit them ("ㄊㄧ"); a
//           toneless syllable's legality unions all tones of that base
//           syllable. A token that is not a bopomofo syllable (a code-switch
//           English word) passes through verbatim as a single literal
//           candidate.
// Response: {"sentences": ["身體總是在喪失水分", ...]}
//           (greedy/best first, deduped) or {"error": "message"}.
//
// NOTE on "context": the deployed GGUF was exported with char_hints=FALSE, so
// the encoder cannot consume preceding text via character hints. The "context"
// field is therefore accepted but IGNORED here (a known capability gap versus
// the older 11.6M hinted ONNX model). Sending it is not an error.

#include "slothe.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <fstream>
#include <unordered_map>
#include <unordered_set>

#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

using json = nlohmann::json;

namespace {

// A client that connects but never sends a complete request must not be able
// to wedge the single-threaded accept loop; bound each read with this.
constexpr int kClientReadTimeoutSec = 5;

void print_usage(const char * argv0) {
    fprintf(stderr,
            "usage: %s -m model.gguf -t phonetic_table.tsv -v syl_vocab.json\n"
            "          -j char2id.json [-s /path/to/socket] [-p predictor.gguf]\n",
            argv0);
}

// Default socket path: a per-user private location so that (a) another local
// user cannot connect and read what is being typed, and (b) it matches the
// path the fcitx5 engine derives. Falls back to /tmp only if XDG_RUNTIME_DIR
// is unset. Kept identical to slothd.cpp's derivation so the same clients
// connect unchanged.
std::string default_socket_path() {
    if (const char * env = std::getenv("SLOTHD_SOCKET")) {
        return env;
    }
    if (const char * xdg = std::getenv("XDG_RUNTIME_DIR")) {
        return std::string(xdg) + "/slothd.sock";
    }
    return "/tmp/slothd.sock";
}

// ---- Phonetic table + UTF-8 helpers (verbatim from slothd.cpp) ----
// bopomofo syllable -> the characters legal for that reading. `tonal` is keyed
// by the exact syllable; `toneless` unions every tone of a base syllable, in
// per-tone file order, deduped across tones.
struct PhoneticTable {
    std::unordered_map<std::string, std::vector<std::string>> tonal;
    std::unordered_map<std::string, std::vector<std::string>> toneless;
    bool loaded = false;
};

std::vector<std::string> utf8_chars(const std::string & s) {
    std::vector<std::string> out;
    for (size_t i = 0; i < s.size();) {
        size_t len = 1;
        unsigned char c = s[i];
        if ((c & 0xF8) == 0xF0) len = 4;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xE0) == 0xC0) len = 2;
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

bool is_tone_mark(const std::string & c) {
    return c == "ˊ" || c == "ˇ" || c == "ˋ" || c == "˙";
}

std::string strip_tones(const std::string & syl) {
    std::string out;
    for (const auto & c : utf8_chars(syl)) {
        if (!is_tone_mark(c)) {
            out += c;
        }
    }
    return out;
}

bool load_phonetic_table(const std::string & path, PhoneticTable & table) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    std::unordered_map<std::string, std::unordered_set<std::string>> seen;
    std::string line;
    while (std::getline(f, line)) {
        size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            continue;
        }
        std::string syl = line.substr(0, tab);
        std::vector<std::string> chars = utf8_chars(line.substr(tab + 1));
        table.tonal[syl] = chars;
        // toneless union preserves per-tone order, dedupes across tones
        std::string base = strip_tones(syl);
        auto & dst = table.toneless[base];
        auto & dup = seen[base];
        for (auto & ch : chars) {
            if (dup.insert(ch).second) {
                dst.push_back(ch);
            }
        }
    }
    table.loaded = !table.tonal.empty();
    return table.loaded;
}

bool has_tone_mark(const std::string & syl) {
    for (const auto & c : utf8_chars(syl)) {
        if (is_tone_mark(c)) {
            return true;
        }
    }
    return false;
}

// Candidate reading chars for one syllable. Tone-optional decoding was REMOVED:
// standard zhuyin — an UNMARKED syllable is tone-1 (陰平, its bare row), NOT a
// union across all tones. Users type the tone key for other tones. So we look
// the exact syllable up directly (bare -> tone-1; marked -> that tone).
//   * found     -> its exact candidate list;
//   * not found -> the token itself as a single literal candidate (this is how
//                  code-switch English tokens pass through verbatim).
const std::vector<std::string> & syllable_candidates(const PhoneticTable & table,
                                                     const std::string & syl,
                                                     std::vector<std::string> & literal_scratch,
                                                     bool allow_toneless = false) {
    if (allow_toneless && !has_tone_mark(syl)) {
        auto it = table.toneless.find(syl);
        if (it != table.toneless.end()) {
            return it->second;
        }
    }
    auto it = table.tonal.find(syl);
    if (it != table.tonal.end()) {
        return it->second;
    }
    literal_scratch.assign(1, syl);
    return literal_scratch;
}

using AssocMap = std::unordered_map<std::string, std::unordered_map<std::string, float>>;

AssocMap load_assoc_map(const std::string & table_path) {
    AssocMap out;
    auto slash = table_path.rfind('/');
    std::string assoc_path = (slash == std::string::npos)
                                 ? "assoc_tc.tsv"
                                 : table_path.substr(0, slash + 1) + "assoc_tc.tsv";
    std::ifstream f(assoc_path);
    if (!f) return out;
    std::string line;
    while (std::getline(f, line)) {
        auto tab = line.find('\t');
        if (tab == std::string::npos) continue;
        std::string head = line.substr(0, tab);
        std::istringstream ss(line.substr(tab + 1));
        std::string tail;
        int rank = 0;
        auto & dst = out[head];
        while (ss >> tail) {
            float bonus = 3.5f - 0.15f * (float) std::min(rank, 15);
            dst.emplace(tail, bonus);
            rank++;
        }
    }
    return out;
}

float max_log_prob_with_assoc(const float * row, int n_char,
                              const std::vector<std::string> & cands,
                              const std::unordered_map<std::string, int> & char2id,
                              const AssocMap & assoc,
                              const std::string & left_ch,
                              const std::string & right_ch,
                              bool & ok) {
    float row_max = -1e30f;
    for (int k = 0; k < n_char; k++) {
        if (row[k] > row_max) row_max = row[k];
    }
    double sum_exp = 0.0;
    for (int k = 0; k < n_char; k++) {
        sum_exp += std::exp((double)(row[k] - row_max));
    }
    const float lse = row_max + (float) std::log(sum_exp);
    const auto left_it = left_ch.empty() ? assoc.end() : assoc.find(left_ch);
    float mx = -1e30f;
    ok = false;
    for (const auto & ch : cands) {
        auto cit = char2id.find(ch);
        if (cit == char2id.end()) continue;
        float sc = row[cit->second] - lse;
        if (left_it != assoc.end()) {
            auto bit = left_it->second.find(ch);
            if (bit != left_it->second.end()) sc += bit->second;
        }
        if (!right_ch.empty()) {
            auto rit = assoc.find(ch);
            if (rit != assoc.end()) {
                auto bit = rit->second.find(right_ch);
                if (bit != rit->second.end()) sc += bit->second;
            }
        }
        mx = std::max(mx, sc);
        ok = true;
    }
    return mx;
}

bool dl_distance_le1(const std::vector<std::string> & a,
                     const std::vector<std::string> & b) {
    const int n = (int) a.size();
    const int m = (int) b.size();
    if (std::abs(n - m) > 1) return false;
    if (n == m) {
        int diff = -1;
        for (int i = 0; i < n; i++) {
            if (a[i] != b[i]) {
                if (diff == -1) {
                    diff = i;
                } else if (i == diff + 1 && a[diff] == b[i] && a[i] == b[diff]) {
                    // adjacent transposition: verify rest match
                    for (int k = i + 1; k < n; k++) {
                        if (a[k] != b[k]) return false;
                    }
                    return true;
                } else {
                    return false;
                }
            }
        }
        return true; // 0 or 1 substitution
    }
    // n + 1 == m or m + 1 == n: at most 1 insertion/deletion
    const auto & sh = (n < m) ? a : b;
    const auto & lg = (n < m) ? b : a;
    size_t i = 0, j = 0;
    bool skipped = false;
    while (i < sh.size() && j < lg.size()) {
        if (sh[i] == lg[j]) {
            i++;
            j++;
        } else if (!skipped) {
            skipped = true;
            j++;
        } else {
            return false;
        }
    }
    return true;
}

// ---- syl_vocab.json / char2id.json: {"utf8key": int, ...} ----
bool load_int_map(const std::string & path, std::unordered_map<std::string, int> & out) {
    std::ifstream f(path);
    if (!f) {
        return false;
    }
    json j;
    try {
        f >> j;
    } catch (const std::exception &) {
        return false;
    }
    if (!j.is_object()) {
        return false;
    }
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.value().is_number_integer() || it.value().is_number_unsigned()) {
            out[it.key()] = it.value().get<int>();
        }
    }
    return !out.empty();
}

// ---- request read / response write (verbatim from slothd.cpp) ----
std::string read_request(int fd) {
    std::string data;
    char buf[4096];
    ssize_t n;
    while ((n = read(fd, buf, sizeof(buf))) > 0) {
        data.append(buf, n);
        if (!data.empty() && data.back() == '\n') {
            break;
        }
    }
    return data;
}

void write_all(int fd, const std::string & data) {
    size_t off = 0;
    while (off < data.size()) {
        // MSG_NOSIGNAL: a client that closed early (e.g. timed out) must yield
        // EPIPE here, never a process-killing SIGPIPE. (SIGPIPE is also
        // ignored globally in main() as a belt-and-braces measure.)
        ssize_t n = send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
        if (n <= 0) {
            break;
        }
        off += n;
    }
}

// Keep the last `max_bytes` of UTF-8 text without splitting a multi-byte char.
std::string utf8_tail(const std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t start = s.size() - max_bytes;
    while (start < s.size() && (static_cast<unsigned char>(s[start]) & 0xC0) == 0x80) {
        start++;
    }
    return s.substr(start);
}

// Keep the first `max_bytes` of UTF-8 text without splitting a multi-byte char.
std::string utf8_head(const std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t end = max_bytes;
    while (end > 0 && (static_cast<unsigned char>(s[end]) & 0xC0) == 0x80) {
        end--;
    }
    return s.substr(0, end);
}

double log_sum_exp(const float * logits, int n) {
    float mx = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += std::exp(static_cast<double>(logits[i] - mx));
    }
    return static_cast<double>(mx) + std::log(sum);
}

std::vector<llama_token> tokenize_text(const llama_vocab * vocab,
                                       const std::string & text,
                                       bool add_bos) {
    std::vector<llama_token> toks(text.size() + 8);
    int nt = llama_tokenize(vocab, text.c_str(), (int) text.size(),
                            toks.data(), (int) toks.size(), add_bos, true);
    if (nt < 0) {
        toks.resize((size_t)(-nt) + 8);
        nt = llama_tokenize(vocab, text.c_str(), (int) text.size(),
                            toks.data(), (int) toks.size(), add_bos, true);
    }
    if (nt < 0) return {};
    toks.resize((size_t) nt);
    return toks;
}

// Score candidate strings in context `left_ctx + cand + right_ctx` using
// `pred_ctx`, reusing the `left_ctx` KV prefix when supported by the model.
std::vector<double> score_candidates_with_predictor(
    llama_context * pred_ctx,
    const llama_vocab * pred_vocab,
    const std::string & left_ctx,
    const std::string & right_ctx,
    const std::vector<std::string> & cand_strs) {
    std::vector<double> scores(cand_strs.size(), 0.0);
    if (!pred_ctx || !pred_vocab || cand_strs.empty()) {
        return scores;
    }

    const int nv = llama_vocab_n_tokens(pred_vocab);
    std::string lctx = utf8_tail(left_ctx, 48);
    std::string rctx = utf8_head(right_ctx, 32);

    std::vector<llama_token> ctx_toks = tokenize_text(pred_vocab, lctx, /*add_bos=*/true);
    if (ctx_toks.size() > 48) {
        std::vector<llama_token> trimmed;
        trimmed.reserve(48);
        trimmed.push_back(ctx_toks[0]);
        trimmed.insert(trimmed.end(), ctx_toks.end() - 47, ctx_toks.end());
        ctx_toks = std::move(trimmed);
    }

    llama_memory_t mem = llama_get_memory(pred_ctx);
    bool have_prefix = false;
    std::vector<float> prefix_logits;
    double prefix_log_z = 0.0;

    if (!ctx_toks.empty()) {
        llama_memory_clear(mem, true);
        llama_batch batch = llama_batch_get_one(ctx_toks.data(), (int) ctx_toks.size());
        if (llama_decode(pred_ctx, batch) == 0) {
            const float * lg = llama_get_logits_ith(pred_ctx, -1);
            if (lg) {
                prefix_logits.assign(lg, lg + nv);
                prefix_log_z = log_sum_exp(prefix_logits.data(), nv);
                have_prefix = true;
            }
        }
    }

    bool can_reuse_prefix = have_prefix;

    for (size_t c = 0; c < cand_strs.size(); c++) {
        std::string tail_str = cand_strs[c] + rctx;
        std::vector<llama_token> tail_toks =
            tokenize_text(pred_vocab, tail_str, /*add_bos=*/false);
        if (tail_toks.empty()) {
            continue;
        }
        if (ctx_toks.size() + tail_toks.size() > 92) {
            size_t max_tail = 92 > ctx_toks.size() ? 92 - ctx_toks.size() : 1;
            tail_toks.resize(max_tail);
        }

        double total_lp = 0.0;
        bool scored = false;

        if (can_reuse_prefix) {
            llama_memory_seq_rm(mem, 1, -1, -1);
            llama_memory_seq_cp(mem, 0, 1, -1, -1);

            total_lp += static_cast<double>(prefix_logits[tail_toks[0]]) - prefix_log_z;
            if (tail_toks.size() == 1) {
                scored = true;
            } else {
                const int n_eval = (int) tail_toks.size() - 1;
                llama_batch batch = llama_batch_init(n_eval, 0, 1);
                batch.n_tokens = n_eval;
                for (int j = 0; j < n_eval; j++) {
                    batch.token[j] = tail_toks[j];
                    batch.pos[j] = (llama_pos)(ctx_toks.size() + j);
                    batch.n_seq_id[j] = 1;
                    batch.seq_id[j][0] = 1;
                    batch.logits[j] = 1;
                }
                if (llama_decode(pred_ctx, batch) == 0) {
                    for (int j = 0; j < n_eval; j++) {
                        const float * lg = llama_get_logits_ith(pred_ctx, j);
                        double lz = log_sum_exp(lg, nv);
                        total_lp += static_cast<double>(lg[tail_toks[j + 1]]) - lz;
                    }
                    scored = true;
                } else {
                    can_reuse_prefix = false;
                }
                llama_batch_free(batch);
            }
        }

        if (!scored) {
            // Fallback: full decode of ctx_toks + tail_toks on seq 0.
            std::vector<llama_token> full;
            full.reserve(ctx_toks.size() + tail_toks.size());
            full.insert(full.end(), ctx_toks.begin(), ctx_toks.end());
            full.insert(full.end(), tail_toks.begin(), tail_toks.end());
            if (full.size() <= 1) {
                continue;
            }
            llama_memory_clear(mem, true);
            const int n_full = (int) full.size();
            const int start_pred = ctx_toks.empty() ? 0 : (int) ctx_toks.size() - 1;
            llama_batch batch = llama_batch_init(n_full - 1, 0, 1);
            batch.n_tokens = n_full - 1;
            for (int j = 0; j < n_full - 1; j++) {
                batch.token[j] = full[j];
                batch.pos[j] = (llama_pos) j;
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = (j >= start_pred) ? 1 : 0;
            }
            total_lp = 0.0;
            if (llama_decode(pred_ctx, batch) == 0) {
                for (int j = start_pred; j < n_full - 1; j++) {
                    const float * lg = llama_get_logits_ith(pred_ctx, j);
                    double lz = log_sum_exp(lg, nv);
                    total_lp += static_cast<double>(lg[full[j + 1]]) - lz;
                }
            }
            llama_batch_free(batch);
        }

        scores[c] = total_lp;
    }

    return scores;
}

} // namespace

int main(int argc, char ** argv) {
    // Never let a write to a disconnected client kill the daemon.
    signal(SIGPIPE, SIG_IGN);

    std::string model_path;
    std::string socket_path = default_socket_path();
    std::string table_path;
    std::string vocab_path;
    std::string char2id_path;
    std::string predictor_path;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            socket_path = argv[++i];
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            table_path = argv[++i];
        } else if (strcmp(argv[i], "-v") == 0 && i + 1 < argc) {
            vocab_path = argv[++i];
        } else if (strcmp(argv[i], "-j") == 0 && i + 1 < argc) {
            char2id_path = argv[++i];
        } else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            predictor_path = argv[++i];
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }
    if (model_path.empty() || table_path.empty() || vocab_path.empty() ||
        char2id_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    PhoneticTable table;
    if (!load_phonetic_table(table_path, table)) {
        fprintf(stderr, "error: failed to load phonetic table '%s'\n", table_path.c_str());
        return 1;
    }
    AssocMap assoc = load_assoc_map(table_path);
    float tai_bonus = 10.0f;
    if (const char * env_tai = std::getenv("SLOTHD_TAI_PREF")) {
        if (strcmp(env_tai, "0") == 0 || strcmp(env_tai, "false") == 0) {
            tai_bonus = 0.0f;
        }
    }
    if (const char * env_tai_b = std::getenv("SLOTHD_TAI_BONUS")) {
        try {
            tai_bonus = std::stof(env_tai_b);
        } catch (const std::exception &) {
        }
    }
    std::unordered_map<std::string, int> syl_vocab;
    if (!load_int_map(vocab_path, syl_vocab)) {
        fprintf(stderr, "error: failed to load syl_vocab '%s'\n", vocab_path.c_str());
        return 1;
    }
    std::unordered_map<std::string, int> char2id;
    if (!load_int_map(char2id_path, char2id)) {
        fprintf(stderr, "error: failed to load char2id '%s'\n", char2id_path.c_str());
        return 1;
    }

    slothe_model * model = slothe_load(model_path.c_str());
    if (!model) {
        fprintf(stderr, "error: failed to load model '%s'\n", model_path.c_str());
        return 1;
    }
    const int n_char = slothe_n_char(model);
    fprintf(stderr,
            "slothd_slothe: loaded model (n_char=%d, %zu syllables, "
            "%zu toneless, syl_vocab=%zu, char2id=%zu)\n",
            n_char, table.tonal.size(), table.toneless.size(), syl_vocab.size(),
            char2id.size());

    // Optional next-word predictor (qwen35 GGUF via llama.cpp). Serves the
    // {"predict": "<context>"} op — top-n next words after a commit.
    llama_model * pred_model = nullptr;
    llama_context * pred_ctx = nullptr;
    const llama_vocab * pred_vocab = nullptr;
    if (!predictor_path.empty()) {
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        pred_model = llama_model_load_from_file(predictor_path.c_str(), mp);
        if (!pred_model) {
            fprintf(stderr, "warning: failed to load predictor '%s' — predict op disabled\n",
                    predictor_path.c_str());
        } else {
            pred_vocab = llama_model_get_vocab(pred_model);
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 96; cp.n_batch = 96; cp.n_seq_max = 2;
            pred_ctx = llama_init_from_model(pred_model, cp);
            fprintf(stderr, "slothd_slothe: predictor loaded (%s)\n", predictor_path.c_str());
        }
    }

    unlink(socket_path.c_str());
    int listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        fprintf(stderr, "error: socket() failed: %s\n", strerror(errno));
        return 1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
    if (bind(listen_fd, (struct sockaddr *) &addr, sizeof(addr)) != 0) {
        fprintf(stderr, "error: bind(%s) failed: %s\n", socket_path.c_str(), strerror(errno));
        return 1;
    }
    if (listen(listen_fd, 8) != 0) {
        fprintf(stderr, "error: listen() failed: %s\n", strerror(errno));
        return 1;
    }
    fprintf(stderr, "slothd_slothe: listening on %s\n", socket_path.c_str());

    while (true) {
        int fd = accept(listen_fd, nullptr, nullptr);
        if (fd < 0) {
            continue;
        }

        // Bound the read so a client that connects and stalls without sending
        // a full request cannot wedge this single-threaded loop forever.
        struct timeval rtv;
        rtv.tv_sec = kClientReadTimeoutSec;
        rtv.tv_usec = 0;
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));

        std::string req_str = read_request(fd);
        std::string resp_str;
        try {
            json req = json::parse(req_str);
            if (req.contains("predict")) {
                if (!pred_ctx) throw std::runtime_error("no predictor loaded (-p)");
                std::string ctx_text = req.at("predict").get<std::string>();
                int n_words = std::min(std::max(req.value("n", 5), 1), 16);
                // tokenize context (BOS + text), full re-decode each call: the
                // context is a committed IME sentence (short), ~10ms at 60M-Q4.
                std::vector<llama_token> toks(ctx_text.size() + 8);
                int nt = llama_tokenize(pred_vocab, ctx_text.c_str(), ctx_text.size(),
                                        toks.data(), toks.size(), /*add_bos=*/true, true);
                if (nt < 0) throw std::runtime_error("predict: tokenize failed");
                toks.resize(nt);
                llama_memory_clear(llama_get_memory(pred_ctx), true);
                llama_batch batch = llama_batch_get_one(toks.data(), (int) toks.size());
                if (llama_decode(pred_ctx, batch) != 0)
                    throw std::runtime_error("predict: decode failed");
                const float * lg = llama_get_logits_ith(pred_ctx, -1);
                const int nv = llama_vocab_n_tokens(pred_vocab);
                std::vector<int> idx(nv);
                for (int i2 = 0; i2 < nv; ++i2) idx[i2] = i2;
                std::partial_sort(idx.begin(), idx.begin() + std::min(nv, n_words * 4), idx.end(),
                                  [&](int a, int b) { return lg[a] > lg[b]; });
                json words = json::array();
                char piece[64];
                for (int r = 0; r < nv && (int) words.size() < n_words; ++r) {
                    int t = idx[r];
                    if (llama_vocab_is_eog(pred_vocab, t) || llama_vocab_is_control(pred_vocab, t))
                        continue;
                    int pl = llama_token_to_piece(pred_vocab, t, piece, sizeof(piece), 0, false);
                    if (pl <= 0) continue;
                    std::string w(piece, pl);
                    while (!w.empty() && (w[0] == ' ' || w[0] == '\n'))
                        w.erase(0, 1);   // BPE code-switch pieces lead with ' '
                    if (w.empty()) continue;
                    // byte-level BPE can split a multi-byte char across tokens;
                    // a partial UTF-8 piece would break the JSON reply — skip it.
                    {
                        bool ok = true;
                        for (size_t bi = 0; bi < w.size() && ok;) {
                            unsigned char c = w[bi];
                            size_t n2 = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2
                                        : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
                            if (n2 == 0 || bi + n2 > w.size()) { ok = false; break; }
                            for (size_t k = 1; k < n2; ++k)
                                if ((static_cast<unsigned char>(w[bi + k]) >> 6) != 0x2) { ok = false; break; }
                            bi += n2;
                        }
                        if (!ok) continue;
                    }
                    words.push_back(w);
                }
                resp_str = json{{"words", words}}.dump() + "\n";
                (void) write(fd, resp_str.data(), resp_str.size());
                close(fd);
                continue;
            }
            if (!req.contains("syllables")) {
                throw std::runtime_error("request needs a 'syllables' array");
            }
            std::vector<std::string> syllables =
                req.at("syllables").get<std::vector<std::string>>();
            if (syllables.empty()) {
                throw std::runtime_error("syllables must be non-empty");
            }

            // {"syllables":[...], "phrase_at": i, "n": k} — 2-char 詞 (phrase)
            // candidates for positions (i, i+1): per-position softmax over the
            // phonetically-legal chars, cross-ranked by joint probability.
            // Mirrors slothd_e.py phrases() and the web demo's buildPhrases.
            // (Powers fcitx5/IBus ⇧1-9 phrase selection; the older Python
            // daemon had this op but the ggml port had dropped it.)
            if (req.contains("phrase_at")) {
                const int at = req.at("phrase_at").get<int>();
                const int nph = std::min(std::max(req.value("n", 6), 1), 8);
                const int T = (int) syllables.size();
                json phrases = json::array(), scores = json::array();
                if (at >= 0 && at + 1 < T) {
                    std::vector<int32_t> syl_ids(T);
                    for (int i = 0; i < T; i++) {
                        auto it = syl_vocab.find(syllables[i]);
                        syl_ids[i] =
                            (int32_t)(it == syl_vocab.end() ? 1 : it->second);
                    }
                    std::vector<float> logits((size_t) T * n_char);
                    slothe_logits(model, syl_ids.data(), T, logits.data());
                    std::vector<std::string> scratch;
                    // top-5 (char, prob) at a position: softmax over legal cands
                    auto topk = [&](int pos) {
                        std::vector<std::pair<std::string, double>> r;
                        const std::vector<std::string> & cands =
                            syllable_candidates(table, syllables[pos], scratch);
                        const float * row = &logits[(size_t) pos * n_char];
                        std::vector<std::pair<double, std::string>> v;
                        for (const auto & ch : cands) {
                            auto it = char2id.find(ch);
                            if (it == char2id.end()) continue;
                            v.emplace_back(row[it->second], ch);
                        }
                        if (v.empty()) return r;
                        double mx = v[0].first;
                        for (auto & p : v) mx = std::max(mx, p.first);
                        double Z = 0;
                        for (auto & p : v) {
                            p.first = std::exp(p.first - mx);
                            Z += p.first;
                        }
                        for (auto & p : v) p.first /= Z;
                        std::stable_sort(v.begin(), v.end(),
                                         [](const std::pair<double, std::string> & a,
                                            const std::pair<double, std::string> & b) {
                                             return a.first > b.first;
                                         });
                        for (int j = 0; j < (int) v.size() && j < 5; j++)
                            r.emplace_back(v[j].second, v[j].first);
                        return r;
                    };
                    auto t0 = topk(at), t1 = topk(at + 1);
                    std::vector<std::pair<double, std::string>> scored;
                    for (auto & a : t0)
                        for (auto & b : t1)
                            scored.emplace_back(a.second * b.second,
                                                a.first + b.first);
                    std::sort(scored.begin(), scored.end(),
                              [](const std::pair<double, std::string> & a,
                                 const std::pair<double, std::string> & b) {
                                  return a.first > b.first;
                              });
                    const double cut = scored.empty()
                                           ? 0.0
                                           : std::max(0.06, 0.15 * scored[0].first);
                    std::unordered_set<std::string> seen;
                    for (auto & pr : scored) {
                        if (pr.first < cut || (int) phrases.size() >= nph) break;
                        if (!seen.insert(pr.second).second) continue;
                        phrases.push_back(pr.second);
                        scores.push_back(pr.first);
                    }
                }
                resp_str =
                    json{{"sentences", phrases}, {"scores", scores}}.dump() + "\n";
                (void) write(fd, resp_str.data(), resp_str.size());
                close(fd);
                continue;
            }

            int n_alternatives = req.value("n", 1);
            if (n_alternatives < 1) {
                n_alternatives = 1;
            }
            if (n_alternatives > 8) {
                n_alternatives = 8;
            }
            std::string left_ctx = req.value("context", std::string());
            std::string right_ctx = req.value("right_context", std::string());
            bool want_candidates = req.value("candidates", false);

            const int T = (int) syllables.size();

            std::vector<bool> is_toneless(T, false);
            if (req.contains("toneless") && req["toneless"].is_array()) {
                for (const auto & v : req["toneless"]) {
                    if (v.is_number_integer()) {
                        int idx = v.get<int>();
                        if (idx >= 0 && idx < T) {
                            is_toneless[idx] = true;
                        }
                    }
                }
            }
            const std::vector<bool> orig_toneless = is_toneless;

            std::unordered_map<int, std::string> hints;
            if (req.contains("hints") && req["hints"].is_object()) {
                for (auto it = req["hints"].begin(); it != req["hints"].end(); ++it) {
                    if (!it.value().is_string()) continue;
                    try {
                        int idx = std::stoi(it.key());
                        if (idx >= 0 && idx < T) {
                            hints[idx] = it.value().get<std::string>();
                        }
                    } catch (const std::exception &) {
                    }
                }
            }

            // syl_ids[i] = syl_vocab.get(syllable, 1)  (1 == <unk>)
            std::vector<int32_t> syl_ids(T);
            for (int i = 0; i < T; i++) {
                auto it = syl_vocab.find(syllables[i]);
                syl_ids[i] = (int32_t)(it == syl_vocab.end() ? 1 : it->second);
            }

            // Helper to get neighbor top-1 chars from current syl_ids (only
            // computed lazily if we have unknown syllables or <=2 toneless).
            bool has_unknown_or_toneless = false;
            int n_toneless_init = 0;
            for (int i = 0; i < T; i++) {
                if (table.tonal.find(syllables[i]) == table.tonal.end()) {
                    has_unknown_or_toneless = true;
                }
                if (is_toneless[i]) n_toneless_init++;
            }
            if (n_toneless_init >= 1 && n_toneless_init <= 2) {
                has_unknown_or_toneless = true;
            }
            std::vector<std::string> base_top1(T);
            if (has_unknown_or_toneless && !assoc.empty()) {
                std::vector<float> base_logits((size_t) T * n_char);
                slothe_logits(model, syl_ids.data(), T, base_logits.data());
                std::vector<std::string> scratch;
                for (int i = 0; i < T; i++) {
                    const auto & cands = syllable_candidates(table, syllables[i], scratch, is_toneless[i]);
                    const float * row = &base_logits[(size_t) i * n_char];
                    float best_l = -1e30f;
                    for (const auto & ch : cands) {
                        auto cit = char2id.find(ch);
                        if (cit != char2id.end() && row[cit->second] > best_l) {
                            best_l = row[cit->second];
                            base_top1[i] = ch;
                        }
                    }
                }
            }

            // Unknown-syllable repair:
            //   - base_syms.size() == 1: contextual initial-only shorthand (e.g. ㄉ -> 搭)
            //   - base_syms.size() >= 2: DL-1 typo repair for impossible syllables
            static const char *const kAllTones[] = {"", "ˊ", "ˇ", "ˋ", "˙"};
            auto greedy_from_logits = [&](const std::vector<float> & lg_buf,
                                          int override_pos,
                                          const std::string & override_ch) {
                std::string s;
                std::vector<std::string> scratch;
                for (int k = 0; k < T; k++) {
                    if (k == override_pos && !override_ch.empty()) {
                        s += override_ch;
                        continue;
                    }
                    const auto & kcands = syllable_candidates(
                        table, syllables[k], scratch, is_toneless[k]);
                    const float * krow = &lg_buf[(size_t) k * n_char];
                    float best_v = -1e30f;
                    std::string best_c;
                    for (const auto & ch : kcands) {
                        auto cit = char2id.find(ch);
                        if (cit == char2id.end()) continue;
                        float v = krow[cit->second];
                        if (tai_bonus > 0.0f && ch == "台" &&
                            strip_tones(syllables[k]) == "ㄊㄞ") {
                            v += tai_bonus;
                        }
                        if (v > best_v) {
                            best_v = v;
                            best_c = ch;
                        }
                    }
                    if (best_c == "臺" && tai_bonus > 0.0f &&
                        strip_tones(syllables[k]) == "ㄊㄞ") {
                        for (const auto & ch : kcands) {
                            if (ch == "台" && char2id.count(ch)) {
                                best_c = "台";
                                break;
                            }
                        }
                    }
                    if (best_c.empty()) {
                        best_c = kcands.empty() ? "?" : kcands.front();
                    }
                    s += best_c;
                }
                return s;
            };

            for (int i = 0; i < T; i++) {
                if (table.tonal.find(syllables[i]) != table.tonal.end()) {
                    continue;
                }
                std::vector<std::string> base_syms;
                std::string tone;
                for (const auto & ch : utf8_chars(syllables[i])) {
                    if (is_tone_mark(ch)) tone += ch;
                    else base_syms.push_back(ch);
                }
                if (base_syms.empty()) continue;

                struct FixCand {
                    std::string syl;
                    int32_t sid;
                    int base_len;
                    const std::vector<std::string> * chars;
                };
                std::vector<FixCand> fixes;
                if (base_syms.size() == 1) {
                    const std::string & init_sym = base_syms[0];
                    for (const auto & [b, _] : table.toneless) {
                        std::vector<std::string> b_syms = utf8_chars(b);
                        if (b_syms.empty() || b_syms[0] != init_sym) continue;
                        if (!is_toneless[i] && !tone.empty()) {
                            std::string cand = b + tone;
                            auto tit = table.tonal.find(cand);
                            auto vit = syl_vocab.find(cand);
                            if (tit != table.tonal.end() && vit != syl_vocab.end()) {
                                fixes.push_back({cand, (int32_t) vit->second,
                                                 (int) b_syms.size(), &tit->second});
                            }
                        } else {
                            for (const char * tmark : kAllTones) {
                                std::string cand = b + tmark;
                                auto tit = table.tonal.find(cand);
                                auto vit = syl_vocab.find(cand);
                                if (tit != table.tonal.end() && vit != syl_vocab.end()) {
                                    fixes.push_back({cand, (int32_t) vit->second,
                                                     (int) b_syms.size(), &tit->second});
                                }
                            }
                        }
                    }
                } else {
                    for (const auto & [b, _] : table.toneless) {
                        std::vector<std::string> b_syms = utf8_chars(b);
                        if (!dl_distance_le1(b_syms, base_syms)) continue;
                        if (!is_toneless[i]) {
                            std::string cand = b + tone;
                            auto tit = table.tonal.find(cand);
                            auto vit = syl_vocab.find(cand);
                            if (tit != table.tonal.end() && vit != syl_vocab.end()) {
                                fixes.push_back({cand, (int32_t) vit->second,
                                                 (int) b_syms.size(), &tit->second});
                            }
                        } else {
                            for (const char * tmark : kAllTones) {
                                std::string cand = b + tmark;
                                auto tit = table.tonal.find(cand);
                                auto vit = syl_vocab.find(cand);
                                if (tit != table.tonal.end() && vit != syl_vocab.end()) {
                                    fixes.push_back({cand, (int32_t) vit->second,
                                                     (int) b_syms.size(), &tit->second});
                                }
                            }
                        }
                    }
                }
                if (!fixes.empty()) {
                    std::vector<float> tmp_logits((size_t) T * n_char);
                    const int typed_len = (int) base_syms.size();
                    const std::string left_ch = (i > 0) ? base_top1[i - 1] : "";
                    const std::string right_ch = (i + 1 < T) ? base_top1[i + 1] : "";

                    struct ScoredFix {
                        int j;
                        float assoc_score;
                        float pure_lp;
                        std::string best_ch;
                        std::string full_sent;
                    };
                    std::vector<ScoredFix> sfixes;
                    sfixes.reserve(fixes.size());
                    for (int j = 0; j < (int) fixes.size(); j++) {
                        syl_ids[i] = fixes[j].sid;
                        slothe_logits(model, syl_ids.data(), T, tmp_logits.data());
                        const float * row = &tmp_logits[(size_t) i * n_char];

                        float row_max = -1e30f;
                        for (int k = 0; k < n_char; k++) row_max = std::max(row_max, row[k]);
                        double sum_exp = 0.0;
                        for (int k = 0; k < n_char; k++) sum_exp += std::exp((double)(row[k] - row_max));
                        const float lse = row_max + (float) std::log(sum_exp);

                        bool has_char = false;
                        float best_assoc = -1e30f;
                        float best_pure = -1e30f;
                        std::string best_ch_assoc;
                        const auto left_it = left_ch.empty() ? assoc.end() : assoc.find(left_ch);
                        for (const auto & ch : *fixes[j].chars) {
                            auto cit = char2id.find(ch);
                            if (cit == char2id.end()) continue;
                            float lp = row[cit->second] - lse;
                            best_pure = std::max(best_pure, lp);
                            float sc = lp;
                            if (left_it != assoc.end()) {
                                auto bit = left_it->second.find(ch);
                                if (bit != left_it->second.end()) sc += bit->second;
                            }
                            if (!right_ch.empty()) {
                                auto rit = assoc.find(ch);
                                if (rit != assoc.end()) {
                                    auto bit = rit->second.find(right_ch);
                                    if (bit != rit->second.end()) sc += bit->second;
                                }
                            }
                            if (sc > best_assoc) {
                                best_assoc = sc;
                                best_ch_assoc = ch;
                            }
                            has_char = true;
                        }
                        if (!has_char) continue;
                        float ins_bonus = (typed_len >= 2)
                                              ? 0.4f * (float) std::max(0, fixes[j].base_len - typed_len)
                                              : 0.0f;
                        std::string sent_j = greedy_from_logits(tmp_logits, i, best_ch_assoc);
                        sfixes.push_back({j, best_assoc + ins_bonus, best_pure,
                                          std::move(best_ch_assoc), std::move(sent_j)});
                    }

                    int best_j = -1;
                    if (!sfixes.empty()) {
                        if (pred_ctx != nullptr && sfixes.size() > 1) {
                            std::vector<size_t> by_assoc(sfixes.size()), by_pure(sfixes.size());
                            for (size_t k = 0; k < sfixes.size(); k++) {
                                by_assoc[k] = k;
                                by_pure[k] = k;
                            }
                            std::sort(by_assoc.begin(), by_assoc.end(),
                                      [&](size_t a, size_t b) {
                                          return sfixes[a].assoc_score > sfixes[b].assoc_score;
                                      });
                            std::sort(by_pure.begin(), by_pure.end(),
                                      [&](size_t a, size_t b) {
                                          return sfixes[a].pure_lp > sfixes[b].pure_lp;
                                      });
                            std::vector<size_t> shortlist;
                            std::unordered_set<std::string> seen_sents;
                            for (size_t k = 0; k < by_assoc.size() && shortlist.size() < 6; k++) {
                                size_t idx = by_assoc[k];
                                if (seen_sents.insert(sfixes[idx].full_sent).second) {
                                    shortlist.push_back(idx);
                                }
                            }
                            const size_t max_short = 12;
                            for (size_t k = 0; k < by_pure.size() && shortlist.size() < max_short; k++) {
                                size_t idx = by_pure[k];
                                if (seen_sents.insert(sfixes[idx].full_sent).second) {
                                    shortlist.push_back(idx);
                                }
                            }
                            std::vector<std::string> cand_strs;
                            cand_strs.reserve(shortlist.size());
                            for (size_t idx : shortlist) {
                                cand_strs.push_back(sfixes[idx].full_sent);
                            }
                            std::vector<double> pred_lp = score_candidates_with_predictor(
                                pred_ctx, pred_vocab, left_ctx, right_ctx, cand_strs);
                            double best_comb = -1e30;
                            for (size_t c = 0; c < shortlist.size(); c++) {
                                size_t idx = shortlist[c];
                                float ins_b = (typed_len >= 2)
                                                  ? 0.25f * (float) std::max(0, fixes[sfixes[idx].j].base_len - typed_len)
                                                  : 0.0f;
                                double comb = (double) sfixes[idx].pure_lp + 0.85 * pred_lp[c] + ins_b;
                                if (comb > best_comb) {
                                    best_comb = comb;
                                    best_j = sfixes[idx].j;
                                }
                            }
                        } else {
                            float best_sc = -1e30f;
                            for (const auto & sf : sfixes) {
                                if (sf.assoc_score > best_sc) {
                                    best_sc = sf.assoc_score;
                                    best_j = sf.j;
                                }
                            }
                        }
                    }

                    if (best_j >= 0) {
                        syllables[i] = fixes[best_j].syl;
                        syl_ids[i] = fixes[best_j].sid;
                        is_toneless[i] = false;
                    } else {
                        auto it = syl_vocab.find(syllables[i]);
                        syl_ids[i] = (int32_t)(it == syl_vocab.end() ? 1 : it->second);
                    }
                }
            }

            // Dropped-tone recovery: for <=2 anyTone positions per run, probe
            // valid tone IDs of that base using log_softmax + assoc bigram
            // context. For >=3 anyTone positions, fall back to table.toneless.
            int n_toneless = 0;
            for (bool tl : is_toneless) {
                if (tl) n_toneless++;
            }
            if (n_toneless >= 1 && n_toneless <= 2) {
                std::vector<float> tmp_logits((size_t) T * n_char);
                for (int i = 0; i < T; i++) {
                    if (!is_toneless[i]) continue;
                    std::string base = strip_tones(syllables[i]);
                    struct ToneCand {
                        std::string syl;
                        int32_t sid;
                        const std::vector<std::string> * chars;
                    };
                    std::vector<ToneCand> cands;
                    for (const char * tmark : kAllTones) {
                        std::string cand = base + tmark;
                        auto tit = table.tonal.find(cand);
                        auto vit = syl_vocab.find(cand);
                        if (tit != table.tonal.end() && vit != syl_vocab.end()) {
                            cands.push_back({cand, (int32_t) vit->second, &tit->second});
                        }
                    }
                    if (cands.size() >= 2) {
                        int best_j = -1;
                        float best_score = -1e30f;
                        const std::string left_ch = (i > 0) ? base_top1[i - 1] : "";
                        const std::string right_ch = (i + 1 < T) ? base_top1[i + 1] : "";
                        for (int j = 0; j < (int) cands.size(); j++) {
                            syl_ids[i] = cands[j].sid;
                            slothe_logits(model, syl_ids.data(), T, tmp_logits.data());
                            const float * row = &tmp_logits[(size_t) i * n_char];
                            bool has_char = false;
                            float mx = max_log_prob_with_assoc(
                                row, n_char, *cands[j].chars, char2id, assoc,
                                left_ch, right_ch, has_char);
                            if (has_char && mx > best_score) {
                                best_score = mx;
                                best_j = j;
                            }
                        }
                        if (best_j >= 0) {
                            syllables[i] = cands[best_j].syl;
                            syl_ids[i] = cands[best_j].sid;
                            is_toneless[i] = false;
                        }
                    }
                }
            }

            // encoder forward + ranking (wrapped in lambda so Lever 3B can re-rank after repair)
            std::vector<float> logits((size_t) T * n_char);
            struct Ranked {
                std::vector<std::string> chars; // sorted by logit desc
                std::vector<float> vals;         // parallel logits
            };
            std::vector<Ranked> ranked(T);
            std::vector<bool> fixed(T, false);
            std::vector<size_t> pick(T, 0);

            auto compute_ranked_and_pick = [&]() {
                slothe_logits(model, syl_ids.data(), T, logits.data());
                ranked.assign(T, {});
                std::vector<std::string> literal_scratch;
                for (int i = 0; i < T; i++) {
                    const std::vector<std::string> & cands =
                        syllable_candidates(table, syllables[i], literal_scratch,
                                            is_toneless[i]);
                    const float * row = &logits[(size_t) i * n_char];
                    const bool is_tai = (tai_bonus > 0.0f && strip_tones(syllables[i]) == "ㄊㄞ");
                    std::vector<std::pair<float, std::string>> scored;
                    for (const auto & ch : cands) {
                        auto it = char2id.find(ch);
                        if (it == char2id.end()) {
                            continue; // char absent from char2id: skip (mirror gate)
                        }
                        float sc = row[it->second];
                        if (is_tai && ch == "台") {
                            sc += tai_bonus;
                        }
                        scored.emplace_back(sc, ch);
                    }
                    if (scored.empty()) {
                        if (!cands.empty()) {
                            ranked[i].chars.push_back(cands.front());
                            ranked[i].vals.push_back(0.0f);
                        } else {
                            ranked[i].chars.push_back("?");
                            ranked[i].vals.push_back(0.0f);
                        }
                        continue;
                    }
                    std::stable_sort(scored.begin(), scored.end(),
                                     [](const std::pair<float, std::string> & a,
                                        const std::pair<float, std::string> & b) {
                                         return a.first > b.first;
                                     });
                    for (auto & p : scored) {
                        ranked[i].chars.push_back(p.second);
                        ranked[i].vals.push_back(p.first);
                    }
                    if (is_tai && !ranked[i].chars.empty() && ranked[i].chars[0] == "臺") {
                        for (size_t k = 1; k < ranked[i].chars.size(); k++) {
                            if (ranked[i].chars[k] == "台") {
                                std::string tai_ch = ranked[i].chars[k];
                                float tai_val = ranked[i].vals[k];
                                for (size_t m = k; m > 0; m--) {
                                    ranked[i].chars[m] = ranked[i].chars[m - 1];
                                    ranked[i].vals[m] = ranked[i].vals[m - 1];
                                }
                                ranked[i].chars[0] = tai_ch;
                                ranked[i].vals[0] = tai_val;
                                break;
                            }
                        }
                    }
                }
                fixed.assign(T, false);
                pick.assign(T, 0);
                for (const auto & [idx, ch] : hints) {
                    for (size_t k = 0; k < ranked[idx].chars.size(); k++) {
                        if (ranked[idx].chars[k] == ch) {
                            pick[idx] = k;
                            fixed[idx] = true;
                            break;
                        }
                    }
                }
            };

            compute_ranked_and_pick();

            // Lever 3B: Strictly-gated anomaly-triggered missing-final insertion
            // repair for legal syllables (e.g. ㄊㄧ->ㄊㄧㄢ 金體->今天, ㄑㄧˇ->ㄑㄧㄥˇ 起問->請問).
            // Only fires when a position has zero assoc_tc.tsv bigram support on BOTH
            // sides, an is_ins candidate has assoc_tc.tsv support (top 3), AND
            // pred_q35_60m-q4.gguf scores a repair > 6.0 nats higher.
            if (pred_ctx != nullptr && T >= 2 && !assoc.empty()) {
                constexpr double kRepairPredMargin = 6.0;
                int global_best_pos = -1;
                std::string global_best_syl;
                int32_t global_best_sid = 1;
                double global_best_delta = kRepairPredMargin;

                std::string orig_sent;
                for (int k = 0; k < T; k++) orig_sent += ranked[k].chars[pick[k]];

                for (int i = 0; i < T; i++) {
                    if (fixed[i]) continue;
                    if (table.tonal.find(syllables[i]) == table.tonal.end()) continue;
                    const std::string cur_ch = ranked[i].chars[pick[i]];
                    const std::string left_ch = (i > 0) ? ranked[i - 1].chars[pick[i - 1]] : "";
                    const std::string right_ch = (i + 1 < T) ? ranked[i + 1].chars[pick[i + 1]] : "";
                    bool left_ok = (!left_ch.empty() && assoc.count(left_ch) &&
                                    assoc.at(left_ch).count(cur_ch));
                    bool right_ok = (!right_ch.empty() && assoc.count(cur_ch) &&
                                     assoc.at(cur_ch).count(right_ch));
                    if (left_ok || right_ok) continue;

                    std::vector<std::string> base_syms;
                    std::string tone;
                    for (const auto & ch : utf8_chars(syllables[i])) {
                        if (is_tone_mark(ch)) tone += ch;
                        else base_syms.push_back(ch);
                    }
                    if (base_syms.empty()) continue;

                    struct AssocCand {
                        std::string syl;
                        int32_t sid;
                        const std::vector<std::string> * chars;
                        float pre_assoc_sc;
                    };
                    std::vector<AssocCand> assoc_cands;
                    const auto lit = left_ch.empty() ? assoc.end() : assoc.find(left_ch);

                    auto collect_syl = [&](const std::string & cand_syl) {
                        auto tit = table.tonal.find(cand_syl);
                        auto vit = syl_vocab.find(cand_syl);
                        if (tit == table.tonal.end() || vit == syl_vocab.end()) return;
                        bool has_assoc_cand = false;
                        float best_pre_sc = -1e30f;
                        for (const auto & ch : tit->second) {
                            if (char2id.find(ch) == char2id.end()) continue;
                            float sc = 0.0f;
                            bool hit = false;
                            if (lit != assoc.end()) {
                                auto bit = lit->second.find(ch);
                                if (bit != lit->second.end()) {
                                    sc += bit->second;
                                    hit = true;
                                }
                            }
                            if (!right_ch.empty()) {
                                auto rit = assoc.find(ch);
                                if (rit != assoc.end()) {
                                    auto bit = rit->second.find(right_ch);
                                    if (bit != rit->second.end()) {
                                        sc += bit->second;
                                        hit = true;
                                    }
                                }
                            }
                            if (hit) {
                                has_assoc_cand = true;
                                if (sc > best_pre_sc) best_pre_sc = sc;
                            }
                        }
                        if (!has_assoc_cand) return;
                        assoc_cands.push_back({cand_syl, (int32_t) vit->second, &tit->second, best_pre_sc});
                    };

                    for (const auto & [b, _] : table.toneless) {
                        std::vector<std::string> b_syms = utf8_chars(b);
                        if (b_syms == base_syms) continue;
                        if (!dl_distance_le1(b_syms, base_syms)) continue;
                        const bool is_ins = (b_syms.size() == base_syms.size() + 1);
                        if (!is_ins) continue;
                        if (!orig_toneless[i]) {
                            collect_syl(b + tone);
                        } else {
                            for (const char * tmark : kAllTones) {
                                collect_syl(std::string(b) + tmark);
                            }
                        }
                    }
                    if (assoc_cands.empty()) continue;

                    std::sort(assoc_cands.begin(), assoc_cands.end(),
                              [](const AssocCand & a, const AssocCand & b) {
                                  return a.pre_assoc_sc > b.pre_assoc_sc;
                              });
                    if (assoc_cands.size() > 3) {
                        assoc_cands.resize(3);
                    }

                    struct RepCand {
                        std::string syl;
                        int32_t sid;
                        float assoc_sc;
                        std::string sent;
                    };
                    std::vector<RepCand> rep_cands;
                    std::vector<float> tmp_logits((size_t) T * n_char);
                    const int32_t orig_sid = syl_ids[i];

                    for (const auto & ac : assoc_cands) {
                        syl_ids[i] = ac.sid;
                        slothe_logits(model, syl_ids.data(), T, tmp_logits.data());
                        const float * row = &tmp_logits[(size_t) i * n_char];
                        bool ok = false;
                        float mx = max_log_prob_with_assoc(
                            row, n_char, *ac.chars, char2id, assoc,
                            left_ch, right_ch, ok);
                        if (!ok) continue;
                        std::string best_c;
                        float best_v = -1e30f;
                        for (const auto & ch : *ac.chars) {
                            auto cit = char2id.find(ch);
                            if (cit == char2id.end()) continue;
                            float v = row[cit->second];
                            if (lit != assoc.end()) {
                                auto bit = lit->second.find(ch);
                                if (bit != lit->second.end()) v += bit->second;
                            }
                            if (!right_ch.empty()) {
                                auto rit = assoc.find(ch);
                                if (rit != assoc.end()) {
                                    auto bit = rit->second.find(right_ch);
                                    if (bit != rit->second.end()) v += bit->second;
                                }
                            }
                            if (v > best_v) {
                                best_v = v;
                                best_c = ch;
                            }
                        }
                        if (best_c.empty()) continue;
                        std::string s = greedy_from_logits(tmp_logits, i, best_c);
                        rep_cands.push_back({ac.syl, ac.sid, mx, std::move(s)});
                    }
                    syl_ids[i] = orig_sid;

                    if (!rep_cands.empty()) {
                        std::sort(rep_cands.begin(), rep_cands.end(),
                                  [](const RepCand & a, const RepCand & b) {
                                      return a.assoc_sc > b.assoc_sc;
                                  });
                        std::vector<std::string> cand_strs = {orig_sent};
                        std::vector<size_t> cand_idx;
                        std::unordered_set<std::string> seen = {orig_sent};
                        for (size_t r = 0; r < rep_cands.size() && cand_strs.size() < 6; r++) {
                            if (seen.insert(rep_cands[r].sent).second) {
                                cand_strs.push_back(rep_cands[r].sent);
                                cand_idx.push_back(r);
                            }
                        }
                        if (cand_strs.size() > 1) {
                            std::vector<double> pred_lp = score_candidates_with_predictor(
                                pred_ctx, pred_vocab, left_ctx, right_ctx, cand_strs);
                            if (std::getenv("SLOTHD_DEBUG")) {
                                fprintf(stderr, "[L3B pos=%d syl=%s] orig=%s (%.2f)\n",
                                        i, syllables[i].c_str(), cand_strs[0].c_str(), pred_lp[0]);
                                for (size_t c = 1; c < cand_strs.size(); c++) {
                                    fprintf(stderr, "  cand=%s -> %s (pred=%.2f, delta=%.2f)\n",
                                            rep_cands[cand_idx[c - 1]].syl.c_str(),
                                            cand_strs[c].c_str(), pred_lp[c], pred_lp[c] - pred_lp[0]);
                                }
                            }
                            for (size_t c = 1; c < cand_strs.size(); c++) {
                                double delta = pred_lp[c] - pred_lp[0];
                                if (delta > global_best_delta) {
                                    global_best_delta = delta;
                                    global_best_pos = i;
                                    const auto & win = rep_cands[cand_idx[c - 1]];
                                    global_best_syl = win.syl;
                                    global_best_sid = win.sid;
                                }
                            }
                        }
                    }
                }
                if (global_best_pos >= 0) {
                    syllables[global_best_pos] = global_best_syl;
                    syl_ids[global_best_pos] = global_best_sid;
                    is_toneless[global_best_pos] = false;
                    compute_ranked_and_pick();
                }
            }

            auto join_pick = [&](const std::vector<size_t> & sel) {
                std::string s;
                for (int i = 0; i < T; i++) {
                    s += ranked[i].chars[sel[i]];
                }
                return s;
            };

            // Unfixed positions with >= 2 candidates, ranked by smallest logit margin.
            constexpr float kMarginThreshold = 1.5f;
            std::vector<std::pair<float, int>> margins;
            bool has_tight_margin = false;
            for (int i = 0; i < T; i++) {
                if (!fixed[i] && ranked[i].chars.size() >= 2) {
                    float m = ranked[i].vals[0] - ranked[i].vals[1];
                    margins.emplace_back(m, i);
                    if (m < kMarginThreshold) {
                        has_tight_margin = true;
                    }
                }
            }
            std::stable_sort(margins.begin(), margins.end(),
                             [](const std::pair<float, int> & a,
                                const std::pair<float, int> & b) {
                                 return a.first < b.first;
                             });

            std::vector<size_t> best_pick = pick;
            std::vector<std::string> sentences;

            const bool is_hinted = !hints.empty();
            const bool should_rerank = (pred_ctx != nullptr) && is_hinted &&
                                       !margins.empty();

            if (should_rerank) {
                const size_t max_rerank = is_hinted ? 8 : 4;
                const double pred_weight = is_hinted ? 0.85 : 0.20;
                std::vector<std::vector<size_t>> cand_sels;
                std::vector<std::string> cand_strs;
                auto try_add = [&](const std::vector<size_t> & sel) {
                    if (cand_sels.size() >= max_rerank) return;
                    std::string s = join_pick(sel);
                    if (std::find(cand_strs.begin(), cand_strs.end(), s) == cand_strs.end()) {
                        cand_sels.push_back(sel);
                        cand_strs.push_back(std::move(s));
                    }
                };

                try_add(pick);
                // Single flips on the lowest-margin unfixed positions.
                for (size_t j = 0; j < margins.size() && j < 5 && cand_sels.size() < max_rerank; j++) {
                    std::vector<size_t> alt = pick;
                    alt[margins[j].second] = 1;
                    try_add(alt);
                }
                // Pair flips on the top 3 lowest-margin unfixed positions.
                const size_t n_pair = std::min<size_t>(margins.size(), 3);
                for (size_t a = 0; a < n_pair && cand_sels.size() < max_rerank; a++) {
                    for (size_t b = a + 1; b < n_pair && cand_sels.size() < max_rerank; b++) {
                        std::vector<size_t> alt = pick;
                        alt[margins[a].second] = 1;
                        alt[margins[b].second] = 1;
                        try_add(alt);
                    }
                }
                // 3rd-best flip on the tightest positions if budget remains.
                for (size_t j = 0; j < margins.size() && j < 2 && cand_sels.size() < max_rerank; j++) {
                    int pos = margins[j].second;
                    if (ranked[pos].chars.size() >= 3) {
                        std::vector<size_t> alt = pick;
                        alt[pos] = 2;
                        try_add(alt);
                    }
                }

                if (cand_strs.size() > 1) {
                    // Precompute slothe log-softmax per position.
                    std::vector<std::vector<double>> slothe_lp(T);
                    for (int i = 0; i < T; i++) {
                        const auto & v = ranked[i].vals;
                        slothe_lp[i].resize(v.size(), 0.0);
                        if (v.size() > 1) {
                            double lz = log_sum_exp(v.data(), (int) v.size());
                            for (size_t k = 0; k < v.size(); k++) {
                                slothe_lp[i][k] = static_cast<double>(v[k]) - lz;
                            }
                        }
                    }

                    std::vector<double> pred_lp = score_candidates_with_predictor(
                        pred_ctx, pred_vocab, left_ctx, right_ctx, cand_strs);

                    std::vector<std::pair<double, size_t>> total_scores;
                    total_scores.reserve(cand_sels.size());
                    for (size_t c = 0; c < cand_sels.size(); c++) {
                        double s_lp = 0.0;
                        for (int i = 0; i < T; i++) {
                            s_lp += slothe_lp[i][cand_sels[c][i]];
                        }
                        total_scores.emplace_back(s_lp + pred_weight * pred_lp[c], c);
                    }
                    std::stable_sort(total_scores.begin(), total_scores.end(),
                                     [](const std::pair<double, size_t> & a,
                                        const std::pair<double, size_t> & b) {
                                         return a.first > b.first;
                                     });
                    best_pick = cand_sels[total_scores[0].second];
                    for (const auto & ts : total_scores) {
                        if ((int) sentences.size() >= n_alternatives) break;
                        sentences.push_back(cand_strs[ts.second]);
                    }
                }
            }

            if (sentences.empty()) {
                sentences.push_back(join_pick(best_pick));
            }

            if (n_alternatives > 1 && (int) sentences.size() < n_alternatives) {
                for (const auto & mp : margins) {
                    if ((int) sentences.size() >= n_alternatives) {
                        break;
                    }
                    std::vector<size_t> alt = best_pick;
                    alt[mp.second] = (best_pick[mp.second] == 0) ? 1 : 0;
                    std::string s = join_pick(alt);
                    if (std::find(sentences.begin(), sentences.end(), s) ==
                        sentences.end()) {
                        sentences.push_back(std::move(s));
                    }
                }
            }

            json resp;
            resp["sentences"] = sentences;
            if (want_candidates) {
                json cands_json = json::array();
                for (int i = 0; i < T; i++) {
                    json pos_cands = json::array();
                    pos_cands.push_back(ranked[i].chars[best_pick[i]]);
                    for (size_t k = 0; k < ranked[i].chars.size(); k++) {
                        if (k != best_pick[i]) {
                            pos_cands.push_back(ranked[i].chars[k]);
                        }
                    }
                    cands_json.push_back(std::move(pos_cands));
                }
                resp["candidates"] = std::move(cands_json);
            }
            resp_str = resp.dump();
        } catch (const std::exception & e) {
            json resp;
            resp["error"] = e.what();
            resp_str = resp.dump();
        }

        resp_str += "\n";
        write_all(fd, resp_str);
        close(fd);
    }

    slothe_free(model);
    close(listen_fd);
    return 0;
}
