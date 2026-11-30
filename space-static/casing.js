// Scoped canonical casing for auto-switched inline English runs (JS mirror of
// engine/common/casing.h).
(function (root) {
  const CANONICAL_LEXICON = new Map([
    ['ai','AI'],['ml','ML'],['llm','LLM'],['api','API'],['sdk','SDK'],['cli','CLI'],
    ['ide','IDE'],['ui','UI'],['ux','UX'],['os','OS'],['cpu','CPU'],['gpu','GPU'],
    ['ram','RAM'],['ssd','SSD'],['hdd','HDD'],['usb','USB'],['usb4','USB4'],['pdf','PDF'],
    ['url','URL'],['uri','URI'],['html','HTML'],['css','CSS'],['json','JSON'],['yaml','YAML'],
    ['xml','XML'],['csv','CSV'],['tsv','TSV'],['sql','SQL'],['ssh','SSH'],['vpn','VPN'],
    ['http','HTTP'],['https','HTTPS'],['http2','HTTP2'],['ipv4','IPv4'],['ipv6','IPv6'],
    ['dns','DNS'],['tcp','TCP'],['udp','UDP'],['tls','TLS'],['ssl','SSL'],['jwt','JWT'],
    ['rest','REST'],['grpc','gRPC'],['orm','ORM'],['crud','CRUD'],['pr','PR'],['ci','CI'],
    ['cd','CD'],['qa','QA'],['pm','PM'],['hr','HR'],['ok','OK'],['ptt','PTT'],['faq','FAQ'],
    ['sop','SOP'],['kpi','KPI'],['okr','OKR'],['roi','ROI'],['mvp','MVP'],['sla','SLA'],
    ['mp3','MP3'],['mp4','MP4'],['gpt4','GPT4'],['b2b','B2B'],['b2c','B2C'],['wifi','WiFi'],
    ['readme','README'],['jdk','JDK'],['jvm','JVM'],['gcc','GCC'],['gdb','GDB'],
    ['bios','BIOS'],['uefi','UEFI'],['hdmi','HDMI'],['oled','OLED'],['lcd','LCD'],['led','LED'],
    ['nfc','NFC'],['gps','GPS'],['qr','QR'],['vr','VR'],['ar','AR'],['5g','5G'],['4g','4G'],
    ['lte','LTE'],['iot','IoT'],['saas','SaaS'],['paas','PaaS'],['iaas','IaaS'],
    ['aws','AWS'],['gcp','GCP'],['cuda','CUDA'],['cuda13','CUDA13'],['ddr4','DDR4'],['ddr5','DDR5'],
    ['h264','H264'],['png','PNG'],['jpg','JPG'],['jpeg','JPEG'],['gif','GIF'],['svg','SVG'],
    ['zip','ZIP'],['iso','ISO'],['sha256','SHA256'],['utf8','UTF8'],['ascii','ASCII'],
    ['pc','PC'],['tv','TV'],['vip','VIP'],['ceo','CEO'],['cto','CTO'],['cfo','CFO'],['coo','COO'],
    ['rd','RD'],['sre','SRE'],['dba','DBA'],['devops','DevOps'],['erp','ERP'],['crm','CRM'],
    ['pos','POS'],['atm','ATM'],['mrt','MRT'],['thsr','THSR'],['ubike','UBike'],['diy','DIY'],
    ['wfh','WFH'],['fyi','FYI'],['asap','ASAP'],['eta','ETA'],['btw','BTW'],['ps5','PS5'],
    ['rtx','RTX'],['amd','AMD'],['arm','ARM'],['php','PHP'],['tsmc','TSMC'],['asus','ASUS'],
    ['msi','MSI'],['line','LINE'],
    ['python','Python'],['docker','Docker'],['linux','Linux'],['ubuntu','Ubuntu'],
    ['debian','Debian'],['fedora','Fedora'],['centos','CentOS'],['github','GitHub'],
    ['gitlab','GitLab'],['bitbucket','Bitbucket'],['react','React'],['vue','Vue'],
    ['angular','Angular'],['svelte','Svelte'],['typescript','TypeScript'],['javascript','JavaScript'],
    ['java','Java'],['kotlin','Kotlin'],['swift','Swift'],['rust','Rust'],['golang','Golang'],
    ['ruby','Ruby'],['perl','Perl'],['scala','Scala'],['google','Google'],['chrome','Chrome'],
    ['firefox','Firefox'],['safari','Safari'],['android','Android'],['apple','Apple'],
    ['iphone','iPhone'],['iphone16','iPhone16'],['ipad','iPad'],['mac','Mac'],['macos','macOS'],
    ['ios','iOS'],['ipados','iPadOS'],['watchos','watchOS'],['windows','Windows'],
    ['microsoft','Microsoft'],['claude','Claude'],['chatgpt','ChatGPT'],['openai','OpenAI'],
    ['anthropic','Anthropic'],['gemini','Gemini'],['deepmind','DeepMind'],['nvidia','NVIDIA'],
    ['intel','Intel'],['qualcomm','Qualcomm'],['acer','Acer'],['lenovo','Lenovo'],['dell','Dell'],
    ['sony','Sony'],['samsung','Samsung'],['vscode','VSCode'],['vim','Vim'],['neovim','Neovim'],
    ['jetbrains','JetBrains'],['intellij','IntelliJ'],['pycharm','PyCharm'],['xcode','Xcode'],
    ['slack','Slack'],['zoom','Zoom'],['teams','Teams'],['discord','Discord'],
    ['telegram','Telegram'],['whatsapp','WhatsApp'],['wechat','WeChat'],['messenger','Messenger'],
    ['notion','Notion'],['figma','Figma'],['canva','Canva'],['miro','Miro'],['jira','Jira'],
    ['trello','Trello'],['asana','Asana'],['linear','Linear'],['confluence','Confluence'],
    ['kubernetes','Kubernetes'],['terraform','Terraform'],['ansible','Ansible'],['jenkins','Jenkins'],
    ['grafana','Grafana'],['prometheus','Prometheus'],['datadog','Datadog'],['sentry','Sentry'],
    ['redis','Redis'],['mysql','MySQL'],['postgresql','PostgreSQL'],['mongodb','MongoDB'],
    ['sqlite','SQLite'],['kafka','Kafka'],['rabbitmq','RabbitMQ'],['nginx','Nginx'],
    ['apache','Apache'],['caddy','Caddy'],['cloudflare','Cloudflare'],['vercel','Vercel'],
    ['netlify','Netlify'],['heroku','Heroku'],['supabase','Supabase'],['firebase','Firebase'],
    ['stripe','Stripe'],['paypal','PayPal'],['netflix','Netflix'],['youtube','YouTube'],
    ['spotify','Spotify'],['twitch','Twitch'],['tiktok','TikTok'],['instagram','Instagram'],
    ['facebook','Facebook'],['threads','Threads'],['twitter','Twitter'],['reddit','Reddit'],
    ['linkedin','LinkedIn'],['starbucks','Starbucks'],['ikea','IKEA'],['costco','Costco'],
    ['shopee','Shopee'],['momo','Momo'],['pchome','PChome'],['uber','Uber'],['airbnb','Airbnb'],
    ['tesla','Tesla'],['garmin','Garmin'],['waydroid','Waydroid'],['orca','Orca'],['sloth','Sloth'],
  ]);

  const EXTRA_PROTECTED = new Set([
    'bug','log','git','sum','fun','map','app','web','dev','ops','net','sys',
    'src','dst','out','err','ret','val','key','set','arr','vec','ptr','ref',
    'ctx','req','res','http','https','pop3','tls1','sha1','md5','base64',
    'l2','l3','s24','m1','m2','v1','v2','v3','v4','x86','arm64',
  ]);

  function isProtectedEnglishOrAlnum(lower) {
    if (lower === 'mp4') return false;
    return CANONICAL_LEXICON.has(lower) || EXTRA_PROTECTED.has(lower);
  }

  function isSentenceStart(leftCtx) {
    const trimmed = leftCtx.replace(/[ \t\r]+$/, '');
    if (!trimmed) return true;
    const last = trimmed[trimmed.length - 1];
    return last === '.' || last === '?' || last === '!' || last === '\n' ||
           last === '。' || last === '？' || last === '！';
  }

  function applyCanonicalCasing(tok, leftCtx, prevEnTok = '', forcedEn = false, suppress = false) {
    if (forcedEn || suppress || !tok) return tok;
    if (/[A-Z]/.test(tok)) return tok;
    if (!/[a-z]/.test(tok)) return tok;
    const lower = tok.toLowerCase();
    if (prevEnTok) {
      const pl = prevEnTok.toLowerCase();
      if (pl === 'apple' && lower === 'watch') return 'Watch';
      if (pl === 'google' && lower === 'map') return 'Map';
      if (pl === 'google' && lower === 'maps') return 'Maps';
      if (pl === 'google' && lower === 'drive') return 'Drive';
      if (pl === 'google' && lower === 'docs') return 'Docs';
      if ((pl === 'apple' || pl === 'google' || pl === 'line') && lower === 'pay') return 'Pay';
    }
    if (CANONICAL_LEXICON.has(lower)) return CANONICAL_LEXICON.get(lower);
    if (isSentenceStart(leftCtx) && tok[0] >= 'a' && tok[0] <= 'z') {
      return tok[0].toUpperCase() + tok.slice(1);
    }
    return tok;
  }

  const api = { CANONICAL_LEXICON, isProtectedEnglishOrAlnum, isSentenceStart, applyCanonicalCasing };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.SlothCasing = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
