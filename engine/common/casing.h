// Scoped canonical casing for auto-switched inline English runs.
// Applied ONLY to unshifted auto-switched English tokens (never Shift-toggled
// passthrough, never tokens with explicit user uppercase, never technical
// input purposes like password/URL/email/terminal).
// Keeps the JS mirror (space-static/casing.js) in lock-step.
#ifndef _SLOTHING_COMMON_CASING_H_
#define _SLOTHING_COMMON_CASING_H_

#include <algorithm>
#include <cctype>
#include <set>
#include <string>
#include <unordered_map>

namespace sloth {

inline const std::unordered_map<std::string, std::string> &canonicalLexicon() {
    static const std::unordered_map<std::string, std::string> lex = {
        // ---- Acronyms & protocols ----
        {"ai", "AI"},       {"ml", "ML"},       {"llm", "LLM"},
        {"api", "API"},     {"sdk", "SDK"},     {"cli", "CLI"},
        {"ide", "IDE"},     {"ui", "UI"},       {"ux", "UX"},
        {"os", "OS"},       {"cpu", "CPU"},     {"gpu", "GPU"},
        {"ram", "RAM"},     {"ssd", "SSD"},     {"hdd", "HDD"},
        {"usb", "USB"},     {"usb4", "USB4"},   {"pdf", "PDF"},
        {"url", "URL"},     {"uri", "URI"},     {"html", "HTML"},
        {"css", "CSS"},     {"json", "JSON"},   {"yaml", "YAML"},
        {"xml", "XML"},     {"csv", "CSV"},     {"tsv", "TSV"},
        {"sql", "SQL"},     {"ssh", "SSH"},     {"vpn", "VPN"},
        {"http", "HTTP"},   {"https", "HTTPS"}, {"http2", "HTTP2"},
        {"ipv4", "IPv4"},   {"ipv6", "IPv6"},   {"dns", "DNS"},
        {"tcp", "TCP"},     {"udp", "UDP"},     {"tls", "TLS"},
        {"ssl", "SSL"},     {"jwt", "JWT"},     {"rest", "REST"},
        {"grpc", "gRPC"},   {"orm", "ORM"},     {"crud", "CRUD"},
        {"pr", "PR"},       {"ci", "CI"},       {"cd", "CD"},
        {"qa", "QA"},       {"pm", "PM"},       {"hr", "HR"},
        {"ok", "OK"},       {"ptt", "PTT"},     {"faq", "FAQ"},
        {"sop", "SOP"},     {"kpi", "KPI"},     {"okr", "OKR"},
        {"roi", "ROI"},     {"mvp", "MVP"},     {"sla", "SLA"},
        {"mp3", "MP3"},     {"mp4", "MP4"},     {"gpt4", "GPT4"},
        {"b2b", "B2B"},     {"b2c", "B2C"},     {"wifi", "WiFi"},
        {"readme", "README"}, {"jdk", "JDK"},   {"jvm", "JVM"},
        {"gcc", "GCC"},     {"gdb", "GDB"},     {"bios", "BIOS"},
        {"uefi", "UEFI"},   {"hdmi", "HDMI"},   {"oled", "OLED"},
        {"lcd", "LCD"},     {"led", "LED"},     {"nfc", "NFC"},
        {"gps", "GPS"},     {"qr", "QR"},       {"vr", "VR"},
        {"ar", "AR"},       {"5g", "5G"},       {"4g", "4G"},
        {"lte", "LTE"},     {"iot", "IoT"},     {"saas", "SaaS"},
        {"paas", "PaaS"},   {"iaas", "IaaS"},   {"aws", "AWS"},
        {"gcp", "GCP"},     {"cuda", "CUDA"},   {"cuda13", "CUDA13"},
        {"ddr4", "DDR4"},   {"ddr5", "DDR5"},   {"h264", "H264"},
        {"png", "PNG"},     {"jpg", "JPG"},     {"jpeg", "JPEG"},
        {"gif", "GIF"},     {"svg", "SVG"},     {"zip", "ZIP"},
        {"iso", "ISO"},     {"sha256", "SHA256"}, {"utf8", "UTF8"},
        {"ascii", "ASCII"}, {"pc", "PC"},       {"tv", "TV"},
        {"vip", "VIP"},     {"ceo", "CEO"},     {"cto", "CTO"},
        {"cfo", "CFO"},     {"coo", "COO"},     {"rd", "RD"},
        {"sre", "SRE"},     {"dba", "DBA"},     {"devops", "DevOps"},
        {"erp", "ERP"},     {"crm", "CRM"},     {"pos", "POS"},
        {"atm", "ATM"},     {"mrt", "MRT"},     {"thsr", "THSR"},
        {"ubike", "UBike"}, {"diy", "DIY"},     {"wfh", "WFH"},
        {"fyi", "FYI"},     {"asap", "ASAP"},   {"eta", "ETA"},
        {"btw", "BTW"},     {"ps5", "PS5"},     {"rtx", "RTX"},
        {"amd", "AMD"},     {"arm", "ARM"},     {"php", "PHP"},
        {"tsmc", "TSMC"},   {"asus", "ASUS"},   {"msi", "MSI"},
        {"line", "LINE"},
        // ---- Brands, languages & proper nouns ----
        {"python", "Python"},         {"docker", "Docker"},
        {"linux", "Linux"},           {"ubuntu", "Ubuntu"},
        {"debian", "Debian"},         {"fedora", "Fedora"},
        {"centos", "CentOS"},         {"github", "GitHub"},
        {"gitlab", "GitLab"},         {"bitbucket", "Bitbucket"},
        {"react", "React"},           {"vue", "Vue"},
        {"angular", "Angular"},       {"svelte", "Svelte"},
        {"typescript", "TypeScript"}, {"javascript", "JavaScript"},
        {"java", "Java"},             {"kotlin", "Kotlin"},
        {"swift", "Swift"},           {"rust", "Rust"},
        {"golang", "Golang"},         {"ruby", "Ruby"},
        {"perl", "Perl"},             {"scala", "Scala"},
        {"google", "Google"},         {"chrome", "Chrome"},
        {"firefox", "Firefox"},       {"safari", "Safari"},
        {"android", "Android"},       {"apple", "Apple"},
        {"iphone", "iPhone"},         {"iphone16", "iPhone16"},
        {"ipad", "iPad"},             {"mac", "Mac"},
        {"macos", "macOS"},           {"ios", "iOS"},
        {"ipados", "iPadOS"},         {"watchos", "watchOS"},
        {"windows", "Windows"},       {"microsoft", "Microsoft"},
        {"claude", "Claude"},         {"chatgpt", "ChatGPT"},
        {"openai", "OpenAI"},         {"anthropic", "Anthropic"},
        {"gemini", "Gemini"},         {"deepmind", "DeepMind"},
        {"nvidia", "NVIDIA"},         {"intel", "Intel"},
        {"qualcomm", "Qualcomm"},     {"acer", "Acer"},
        {"lenovo", "Lenovo"},         {"dell", "Dell"},
        {"sony", "Sony"},             {"samsung", "Samsung"},
        {"vscode", "VSCode"},         {"vim", "Vim"},
        {"neovim", "Neovim"},         {"jetbrains", "JetBrains"},
        {"intellij", "IntelliJ"},     {"pycharm", "PyCharm"},
        {"xcode", "Xcode"},           {"slack", "Slack"},
        {"zoom", "Zoom"},             {"teams", "Teams"},
        {"discord", "Discord"},       {"telegram", "Telegram"},
        {"whatsapp", "WhatsApp"},     {"wechat", "WeChat"},
        {"messenger", "Messenger"},   {"notion", "Notion"},
        {"figma", "Figma"},           {"canva", "Canva"},
        {"miro", "Miro"},             {"jira", "Jira"},
        {"trello", "Trello"},         {"asana", "Asana"},
        {"linear", "Linear"},         {"confluence", "Confluence"},
        {"kubernetes", "Kubernetes"}, {"terraform", "Terraform"},
        {"ansible", "Ansible"},       {"jenkins", "Jenkins"},
        {"grafana", "Grafana"},       {"prometheus", "Prometheus"},
        {"datadog", "Datadog"},       {"sentry", "Sentry"},
        {"redis", "Redis"},           {"mysql", "MySQL"},
        {"postgresql", "PostgreSQL"}, {"mongodb", "MongoDB"},
        {"sqlite", "SQLite"},         {"kafka", "Kafka"},
        {"rabbitmq", "RabbitMQ"},     {"nginx", "Nginx"},
        {"apache", "Apache"},         {"caddy", "Caddy"},
        {"cloudflare", "Cloudflare"}, {"vercel", "Vercel"},
        {"netlify", "Netlify"},       {"heroku", "Heroku"},
        {"supabase", "Supabase"},     {"firebase", "Firebase"},
        {"stripe", "Stripe"},         {"paypal", "PayPal"},
        {"netflix", "Netflix"},       {"youtube", "YouTube"},
        {"spotify", "Spotify"},       {"twitch", "Twitch"},
        {"tiktok", "TikTok"},         {"instagram", "Instagram"},
        {"facebook", "Facebook"},     {"threads", "Threads"},
        {"twitter", "Twitter"},       {"reddit", "Reddit"},
        {"linkedin", "LinkedIn"},     {"starbucks", "Starbucks"},
        {"ikea", "IKEA"},             {"costco", "Costco"},
        {"shopee", "Shopee"},         {"momo", "Momo"},
        {"pchome", "PChome"},         {"uber", "Uber"},
        {"airbnb", "Airbnb"},         {"tesla", "Tesla"},
        {"garmin", "Garmin"},         {"waydroid", "Waydroid"},
        {"orca", "Orca"},             {"sloth", "Sloth"},
    };
    return lex;
}

// Common lowercase English/tech words that should NOT be falsely converted to
// Zhuyin even if they coincidentally tile in fullZhParse, and standard
// acronym+digit tokens (mp3, gpt4, usb4, etc.) that should stay whole alnum.
inline bool isProtectedEnglishOrAlnum(const std::string &lower) {
    if (lower == "mp4") return false; // ㄩㄣˋ (運/捷運) is a common Zhuyin syllable
    if (canonicalLexicon().count(lower) > 0) return true;
    static const std::set<std::string> extra = {
        "bug", "log", "git", "sum", "fun", "map", "app", "web", "dev", "ops",
        "net", "sys", "src", "dst", "out", "err", "ret", "val", "key", "set",
        "arr", "vec", "ptr", "ref", "ctx", "req", "res", "http", "https",
        "pop3", "tls1", "sha1", "md5", "base64", "l2", "l3", "s24", "m1",
        "m2", "v1", "v2", "v3", "v4", "x86", "arm64",
    };
    return extra.count(lower) > 0;
}

inline bool isSentenceStart(const std::string &leftCtx) {
    size_t end = leftCtx.size();
    while (end > 0 && (leftCtx[end - 1] == ' ' || leftCtx[end - 1] == '\t' ||
                       leftCtx[end - 1] == '\r')) {
        end--;
    }
    if (end == 0) return true;
    char last = leftCtx[end - 1];
    if (last == '.' || last == '?' || last == '!' || last == '\n') return true;
    // UTF-8 fullwidth terminators: 。 (E3 80 82), ？ (EF BC 9F), ！ (EF BC 81)
    if (end >= 3) {
        std::string tail = leftCtx.substr(end - 3, 3);
        if (tail == "。" || tail == "？" || tail == "！") return true;
    }
    return false;
}

inline std::string applyCanonicalCasing(const std::string &tok,
                                        const std::string &leftCtx,
                                        const std::string &prevEnTok = "",
                                        bool forcedEn = false,
                                        bool suppress = false) {
    if (forcedEn || suppress || tok.empty()) return tok;
    bool hasAlpha = false;
    for (unsigned char ch : tok) {
        if (ch >= 'A' && ch <= 'Z') return tok; // preserve explicit user casing
        if (ch >= 'a' && ch <= 'z') hasAlpha = true;
    }
    if (!hasAlpha) return tok;

    std::string lower = tok;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char ch) { return std::tolower(ch); });

    // Context-dependent product/brand pairs
    if (!prevEnTok.empty()) {
        std::string prevLower = prevEnTok;
        std::transform(prevLower.begin(), prevLower.end(), prevLower.begin(),
                       [](unsigned char ch) { return std::tolower(ch); });
        if (prevLower == "apple" && lower == "watch") return "Watch";
        if (prevLower == "google" && lower == "map") return "Map";
        if (prevLower == "google" && lower == "maps") return "Maps";
        if (prevLower == "google" && lower == "drive") return "Drive";
        if (prevLower == "google" && lower == "docs") return "Docs";
        if ((prevLower == "apple" || prevLower == "google" ||
             prevLower == "line") &&
            lower == "pay") {
            return "Pay";
        }
    }

    // Layer 1: canonical acronym / brand lexicon
    auto it = canonicalLexicon().find(lower);
    if (it != canonicalLexicon().end()) {
        return it->second;
    }

    // Layer 2: sentence-initial capitalization
    if (isSentenceStart(leftCtx) && tok[0] >= 'a' && tok[0] <= 'z') {
        std::string out = tok;
        out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
        return out;
    }
    return tok;
}

} // namespace sloth

#endif // _SLOTHING_COMMON_CASING_H_
