"""Kullanıcıya görünen mesajlar (hata, uyarı, durum): anahtar -> {dil: metin}. Modele giden metinler prompts.py'dedir.
Yer tutucular str.format biçimindedir ({ad})."""

MESSAGES: dict[str, dict[str, str]] = {
    'api.astream_args': {
        'en': 'astream: use iteration instead of on_event',
        'tr': 'astream: on_event yerine yinelemeyi kullanın',
    },
    'api.async_arg': {
        'en': "'{name}' is not accepted in async calls: cancel the task to stop, queueing is automatic",
        'tr': "async çağrılarda '{name}' verilmez: iptal için görevi iptal edin, sıra otomatiktir",
    },
    'api.bad_action': {
        'en': 'Invalid on_error action: {action}. Expected: {expected}',
        'tr': 'Geçersiz on_error eylemi: {action}. Beklenen: {expected}',
    },
    'api.batch_factory_args': {
        'en': 'session_factory builds the session itself; these arguments cannot be combined with it: {names}',
        'tr': 'session_factory oturumu kendisi kurar; şu argümanlar onunla birlikte verilemez: {names}',
    },
    'api.batch_memory': {
        'en': 'batch needs a memory class or factory (memory=MyMemory), not a single object: sessions run in parallel',
        'tr': 'batch tek bir hafıza nesnesi değil, sınıf ya da kurucu ister (memory=BenimHafizam): oturumlar paralel çalışır',
    },
    'api.concurrency': {
        'en': 'concurrency must be at least 1',
        'tr': 'concurrency en az 1 olmalı',
    },
    'api.max_turns': {
        'en': 'max_turns cannot be negative',
        'tr': 'max_turns negatif olamaz',
    },
    'api.model_conflict': {
        'en': 'model and model_name cannot be given with different values',
        'tr': 'model ve model_name birlikte farklı değerlerle verilemez',
    },
    'api.stream_args': {
        'en': 'send_stream: use TurnStream.cancel() and iteration instead of cancel/on_event',
        'tr': 'send_stream: cancel/on_event yerine TurnStream.cancel() ve yinelemeyi kullanın',
    },
    'bm25.stale_cache': {
        'en': 'Old BM25 cache (tokenization changed); it will be rebuilt',
        'tr': 'Eski BM25 önbelleği (tokenizasyon değişti); yeniden kurulacak',
    },
    'check.allowed': {
        'en': 'Allowed modules: {modules}.',
        'tr': 'İzinli modüller: {modules}.',
    },
    'check.async': {
        'en': 'async code cannot be run',
        'tr': 'async kod çalıştırılamaz',
    },
    'check.dunder_name': {
        'en': "the name '{name}' cannot be used",
        'tr': "'{name}' adı kullanılamaz",
    },
    'check.dynamic_getattr': {
        'en': '{name}() can only be used with a constant attribute name',
        'tr': '{name}() yalnızca sabit bir öznitelik adıyla kullanılabilir',
    },
    'check.forbidden_call': {
        'en': "'{name}()' cannot be used",
        'tr': "'{name}()' kullanılamaz",
    },
    'check.helpers': {
        'en': 'Ready helper functions (use without importing): {helpers}.',
        'tr': 'Hazır yardımcı fonksiyonlar (import etmeden kullan): {helpers}.',
    },
    'check.import': {
        'en': "module '{module}' is not allowed",
        'tr': "'{module}' modülü izinli değil",
    },
    'check.line': {
        'en': 'line {line}: {message}',
        'tr': 'satır {line}: {message}',
    },
    'check.private_attr': {
        'en': "attributes starting with '_' cannot be accessed ('{name}')",
        'tr': "'_' ile başlayan özniteliğe erişilemez ('{name}')",
    },
    'check.rejected': {
        'en': 'The code was rejected before running (security check):',
        'tr': 'Kod çalıştırılmadan reddedildi (güvenlik denetimi):',
    },
    'check.relative_import': {
        'en': 'relative imports are not allowed',
        'tr': 'göreli import kullanılamaz',
    },
    'check.rewrite': {
        'en': 'Rewrite the code to follow these rules.',
        'tr': 'Kodu bu kurallara uyacak şekilde yeniden yaz.',
    },
    'check.syntax': {
        'en': 'syntax error: {error}',
        'tr': 'sözdizimi hatası: {error}',
    },
    'cli.ask': {
        'en': 'Ask: ',
        'tr': 'Sor: ',
    },
    'cli.env_loaded': {
        'en': 'Read from .env: {names}',
        'tr': '.env dosyasından okundu: {names}',
    },
    'cli.input_ended': {
        'en': '\nInput stream ended.',
        'tr': '\nGiriş akışı sonlandı.',
    },
    'cli.multiline': {
        'en': '(Multi-line mode — type {marker} on its own line to finish)',
        'tr': '(Çok satırlı mod — bitirmek için ayrı satırda {marker} yazın)',
    },
    'cli.prompt': {
        'en': 'You: ',
        'tr': 'Siz: ',
    },
    'cli.ready': {
        'en': '\nAssistant ready! You can start chatting.\n',
        'tr': '\nAsistan hazır! Sohbeti başlatabilirsiniz.\n',
    },
    'cli.stopped': {
        'en': '\n\nProgram stopped by the user.',
        'tr': '\n\nProgram kullanıcı tarafından sonlandırıldı.',
    },
    'evals.check_failed': {
        'en': 'check error: {error}',
        'tr': 'kontrol hatası: {error}',
    },
    'evals.judge_failed': {
        'en': 'judge error: {error}',
        'tr': 'judge hatası: {error}',
    },
    'evals.table_header': {
        'en': '| id | passed | checks | cost | time |',
        'tr': '| id | geçti | kontroller | maliyet | süre |',
    },
    'status.answering': {
        'en': 'Writing the answer...',
        'tr': 'Cevap yazılıyor...',
    },
    'status.fixing': {
        'en': 'Asking for a fix...',
        'tr': 'Düzeltme isteniyor...',
    },
    'status.retrieving': {
        'en': 'Searching documents...',
        'tr': 'Belgeler aranıyor...',
    },
    'status.running_code': {
        'en': 'Running code...',
        'tr': 'Kod çalışıyor...',
    },
    'status.summarizing': {
        'en': 'Summarizing the conversation...',
        'tr': 'Konuşma özetleniyor...',
    },
    'status.thinking': {
        'en': 'Thinking...',
        'tr': 'Düşünüyor...',
    },
    'status.tool': {
        'en': 'Running tool: {detail}',
        'tr': 'Araç çalışıyor: {detail}',
    },
    'status.waiting': {
        'en': 'Waiting for the model...',
        'tr': 'Model bekleniyor...',
    },
    'console.tool_header': {
        'en': '\n--- Tool call: {name} ---\n{arguments}',
        'tr': '\n--- Araç çağrısı: {name} ---\n{arguments}',
    },
    'console.tool_prompt': {
        'en': 'Run it? (y = yes, n = no, a = always for this tool): ',
        'tr': 'Çalıştırılsın mı? (e = evet, h = hayır, t = bu araç için hep): ',
    },
    'cli.tools_loaded': {
        'en': 'Tools: {names}\n',
        'tr': 'Araçlar: {names}\n',
    },
    'tool.bad_decorator': {
        'en': 'Use @tool or @tool(name=..., description=...)',
        'tr': '@tool ya da @tool(name=..., description=...) biçiminde kullanın',
    },
    'tool.file_missing': {
        'en': 'Tool file not found: {path}',
        'tr': 'Araç dosyası bulunamadı: {path}',
    },
    'tool.file_not_python': {
        'en': 'Not a Python (.py) tool file: {path}',
        'tr': 'Python (.py) araç dosyası değil: {path}',
    },
    'tool.file_failed': {
        'en': 'Could not load tool file {path}: {error}',
        'tr': 'Araç dosyası yüklenemedi {path}: {error}',
    },
    'tool.file_empty': {
        'en': 'No tools in {path}; mark the functions with @tool (from zincir import tool)',
        'tr': '{path} içinde araç yok; işlevleri @tool ile işaretleyin (from zincir import tool)',
    },
    'tool.unknown_name': {
        'en': "No built-in tool named '{name}' (available: {available}). For a tool file give its .py path",
        'tr': "'{name}' adında hazır araç yok (olanlar: {available}). Araç dosyası için .py yolunu verin",
    },
    'tool.needs_approval': {
        'en': "Tool '{name}' was not run: it is marked approve=True; pass an approve=... function",
        'tr': "'{name}' aracı çalıştırılmadı: approve=True ile işaretli; bir approve=... işlevi verin",
    },
    'tool.no_folder': {
        'en': 'No folder is shared with file tools; set tools={{"folder": "..."}} in make_config or ZINCIR_TOOLS_FOLDER',
        'tr': 'Dosya araçlarına klasör verilmedi; make_config içinde tools={{"folder": "..."}} ya da ZINCIR_TOOLS_FOLDER ayarlayın',
    },
    'tool.outside_folder': {
        'en': 'Not allowed: {path} (hidden or outside the shared folder)',
        'tr': 'İzin yok: {path} (gizli ya da paylaşılan klasörün dışında)',
    },
    'tool.file_too_big': {
        'en': 'File is too large: {path}',
        'tr': 'Dosya çok büyük: {path}',
    },
    'tool.not_text': {
        'en': 'Not a text file: {path}',
        'tr': 'Metin dosyası değil: {path}',
    },
    'ui.provider': {
        'en': "Provider",
        'tr': "Sağlayıcı",
    },
    'ui.model': {
        'en': "Model name",
        'tr': "Model adı",
    },
    'ui.message': {
        'en': "Write a message",
        'tr': "Mesaj yazın",
    },
    'ui.get_code': {
        'en': "Get code",
        'tr': "Kodu al",
    },
    'ui.new_chat': {
        'en': "New chat",
        'tr': "Yeni sohbet",
    },
    'ui.attach': {
        'en': "Add file",
        'tr': "Dosya ekle",
    },
    'ui.tools': {
        'en': "Tools",
        'tr': "Araçlar",
    },
    'ui.send': {
        'en': "Send",
        'tr': "Gönder",
    },
    'ui.stop': {
        'en': "Stop",
        'tr': "Durdur",
    },
    'ui.close': {
        'en': "Close",
        'tr': "Kapat",
    },
    'ui.copy': {
        'en': "Copy",
        'tr': "Kopyala",
    },
    'ui.copied': {
        'en': "Copied",
        'tr': "Kopyalandı",
    },
    'ui.download': {
        'en': "Download main.py",
        'tr': "main.py indir",
    },
    'ui.remove': {
        'en': "Remove",
        'tr': "Kaldır",
    },
    'ui.empty_title': {
        'en': "Pick a model and ask something.",
        'tr': "Modeli seçin ve bir şey sorun.",
    },
    'ui.empty_text': {
        'en': "Each step the model takes and what it costs appears here. When it works, get it as a main.py.",
        'tr': "Modelin attığı her adım ve maliyeti burada görünür. Beğendiğiniz sohbeti main.py olarak alabilirsiniz.",
    },
    'ui.code_note': {
        'en': "Repeats this chat with the same model and tools. Continue in your own editor.",
        'tr': "Bu sohbeti aynı model ve araçlarla yineler. Devamını kendi editörünüzde yazın.",
    },
    'ui.tools_note': {
        'en': "You are asked before every tool call.",
        'tr': "Her araç çağrısından önce size sorulur.",
    },
    'ui.ask_tool': {
        'en': "Run %s?",
        'tr': "%s çalıştırılsın mı?",
    },
    'ui.run': {
        'en': "Run",
        'tr': "Çalıştır",
    },
    'ui.deny': {
        'en': "Don't run",
        'tr': "Çalıştırma",
    },
    'ui.always': {
        'en': "Always run in this chat",
        'tr': "Bu sohbette hep çalıştır",
    },
    'ui.blocked': {
        'en': "not run",
        'tr': "çalıştırılmadı",
    },
    'ui.failed': {
        'en': "failed",
        'tr': "hata verdi",
    },
    'ui.show_thinking': {
        'en': "Show thoughts",
        'tr': "Düşünceyi göster",
    },
    'ui.stopped': {
        'en': "Stopped before the answer was complete.",
        'tr': "Cevap tamamlanmadan durduruldu.",
    },
    'ui.seconds': {
        'en': "s",
        'tr': "sn",
    },
    'ui.total': {
        'en': "Chat total",
        'tr': "Sohbet toplamı",
    },
    'ui.total_unknown': {
        'en': "Some turns have no known price.",
        'tr': "Bazı turların fiyatı bilinmiyor.",
    },
    'ui.unmeasured': {
        'en': "The provider did not report usage, so the cost is unknown.",
        'tr': "Sağlayıcı kullanım bildirmedi, maliyet bilinmiyor.",
    },
    'ui.unknown_price': {
        'en': "unknown price",
        'tr': "fiyat bilinmiyor",
    },
    'ui.estimated': {
        'en': "estimated",
        'tr': "tahmini",
    },
    'ui.missing': {
        'en': "set %s",
        'tr': "%s ayarlı değil",
    },
    'ui.offline': {
        'en': "Lost the connection to zincir. Check that it is still running in the terminal.",
        'tr': "zincir ile bağlantı koptu. Terminalde hâlâ çalıştığını denetleyin.",
    },
    'ui.part_answer': {
        'en': "Answer",
        'tr': "Cevap",
    },
    'ui.part_recovery': {
        'en': "Second try after an empty answer",
        'tr': "Boş cevap sonrası deneme",
    },
    'ui.part_repair': {
        'en': "Schema fix",
        'tr': "Şema düzeltme",
    },
    'ui.part_code_fix': {
        'en': "Code fix",
        'tr': "Kod düzeltme",
    },
    'ui.part_summary': {
        'en': "Summary",
        'tr': "Özetleme",
    },
    'ui.part_retry': {
        'en': "Failed tries",
        'tr': "Başarısız denemeler",
    },
    'ui.local_only': {
        'en': "On this device only",
        'tr': "Yalnızca bu cihazda",
    },
    'ui.leave_title': {
        'en': "Send this chat off your device?",
        'tr': "Sohbet cihazınızın dışına gönderilsin mi?",
    },
    'ui.leave_yes': {
        'en': "Send",
        'tr': "Gönder",
    },
    'ui.leave_no': {
        'en': "Don't send",
        'tr': "Gönderme",
    },
    'ui_error.leaves_device': {
        'en': "{target} does not run on this device. The earlier messages and attached files in this chat will be sent "
              "along with your new message.",
        'tr': "{target} bu cihazda çalışmıyor. Bu sohbetteki önceki mesajlar ve eklediğiniz dosyalar, yeni mesajınızla "
              "birlikte oraya gidecek.",
    },
    'ui_error.busy': {
        'en': "The previous message is still being answered.",
        'tr': "Önceki mesaj hâlâ cevaplanıyor.",
    },
    'ui_error.no_list': {
        'en': 'The model list could not be loaded; you can type the model name. {error}',
        'tr': 'Model listesi alınamadı; model adını yazabilirsiniz. {error}',
    },
    'ui_error.forbidden': {
        'en': "This request did not come from the zincir page.",
        'tr': "Bu istek zincir sayfasından gelmedi.",
    },
    'ui_error.too_big': {
        'en': "Files are too large (limit about {limit} MB).",
        'tr': "Dosyalar çok büyük (sınır yaklaşık {limit} MB).",
    },
    'ui_error.document_cut': {
        'en': "{name} is long; only the first {limit} characters were sent.",
        'tr': "{name} uzun; yalnızca ilk {limit} karakteri gönderildi.",
    },
    'ui_error.document_failed': {
        'en': "Could not read {name}: {error}",
        'tr': "{name} okunamadı: {error}",
    },
    'ui_error.not_text': {
        'en': "{name} is not a supported file (text, PDF, Word or PNG/JPEG/WebP/GIF image).",
        'tr': "{name} desteklenmiyor (metin, PDF, Word ya da PNG/JPEG/WebP/GIF görsel olmalı).",
    },
    'ui_error.no_text': {
        'en': "No text found in {name}.",
        'tr': "{name} içinde metin bulunamadı.",
    },
    'ui_code.title': {
        'en': "Created with zincir ui.",
        'tr': "zincir ui ile oluşturuldu.",
    },
    'ui_code.own_tools': {
        'en': "Import your own functions here: {names}",
        'tr': "Kendi işlevlerinizi burada import edin: {names}",
    },
    'ui_code.files': {
        'en': "Put the files next to main.py or edit the paths",
        'tr': "Dosyaları main.py'nin yanına koyun ya da yolları düzeltin",
    },
    'ui_code.sample': {
        'en': "Hello",
        'tr': "Merhaba",
    },
    'ui_cli.ready': {
        'en': "zincir ui is running:\n\n  {url}\n\nIf the page asks for a code: {code}\nOnly this device can open it. Press Ctrl+C to stop.",
        'tr': "zincir ui çalışıyor:\n\n  {url}\n\nSayfa kod isterse: {code}\nYalnızca bu cihazdan açılır. Durdurmak için Ctrl+C.",
    },
    'ui_cli.stopped': {
        'en': "\nStopped.",
        'tr': "\nDurduruldu.",
    },
    'ui_error.key': {
        'en': 'Type the code shown in the terminal, or open the full link printed there. The code changes each time zincir ui starts.',
        'tr': 'Terminalde yazan kodu girin ya da oradaki bağlantının tamamını açın. Kod, zincir ui her başladığında değişir.',
    },
    'ui_error.key_title': {
        'en': 'Enter the code to open zincir',
        'tr': "zincir'i açmak için kodu girin",
    },
    'ui_error.key_label': {
        'en': 'Code',
        'tr': 'Kod',
    },
    'ui_error.key_button': {
        'en': 'Open',
        'tr': 'Aç',
    },
    'ui.other_model': {
        'en': 'Another model...',
        'tr': 'Başka model yaz...',
    },
    'ui.choose_model': {
        'en': 'Choose or type a model',
        'tr': 'Model seçin ya da yazın',
    },
    'ui.finding_models': {
        'en': 'Looking for models...',
        'tr': 'Modeller aranıyor...',
    },
    'ui.no_models': {
        'en': 'Ollama has no models yet. Download one first, for example: ollama pull gemma3:1b',
        'tr': "Ollama'da model yok. Önce bir model indirin, örneğin: ollama pull gemma3:1b",
    },
    'ollama.no_models': {
        'en': 'Could not read the model list from Ollama: {error}',
        'tr': "Ollama'dan model listesi okunamadı: {error}",
    },
    'cli.turn_cancelled': {
        'en': '\n[Turn cancelled]',
        'tr': '\n[Tur iptal edildi]',
    },
    'cmd.bad_option': {
        'en': "Invalid option: '{choice}'. Expected: {expected}",
        'tr': "Geçersiz seçenek: '{choice}'. Beklenen: {expected}",
    },
    'cmd.cleared': {
        'en': 'Chat history cleared, system prompt kept.',
        'tr': 'Sohbet geçmişi temizlendi, sistem promptu korundu.',
    },
    'cmd.default': {
        'en': 'default',
        'tr': 'varsayılan',
    },
    'cmd.folder': {
        'en': 'folder: {path}',
        'tr': 'klasör: {path}',
    },
    'cmd.key': {
        'en': 'key',
        'tr': 'anahtar',
    },
    'cmd.key_missing': {
        'en': 'MISSING',
        'tr': 'YOK',
    },
    'cmd.key_not_needed': {
        'en': 'not needed',
        'tr': 'gerekmiyor',
    },
    'cmd.key_present': {
        'en': 'set',
        'tr': 'var',
    },
    'cmd.model_active': {
        'en': 'Active model: {model}',
        'tr': 'Aktif model: {model}',
    },
    'cmd.model_prompt': {
        'en': 'Model name: ',
        'tr': 'Model adı: ',
    },
    'cmd.model_unchanged': {
        'en': 'Model not changed. Current model: {model}',
        'tr': 'Model değiştirilmedi. Mevcut model: {model}',
    },
    'cmd.no_option': {
        'en': 'No option given. Expected: {expected}',
        'tr': 'Seçenek verilmedi. Beklenen: {expected}',
    },
    'cmd.no_title': {
        'en': 'No title given. Usage: /title <title>',
        'tr': 'Başlık verilmedi. Kullanım: /title <başlık>',
    },
    'cmd.previous': {
        'en': 'previous',
        'tr': 'önceki',
    },
    'cmd.price': {
        'en': 'Price',
        'tr': 'Fiyat',
    },
    'cmd.provider_active': {
        'en': 'Active provider: {provider} | model: {model}',
        'tr': 'Aktif sağlayıcı: {provider} | model: {model}',
    },
    'cmd.provider_failed': {
        'en': 'Provider not changed: {error}',
        'tr': 'Sağlayıcı değiştirilmedi: {error}',
    },
    'cmd.provider_usage': {
        'en': 'Active provider: {provider} | model: {model}. Usage: /provider <name> [model]. Available: {available}',
        'tr': 'Aktif sağlayıcı: {provider} | model: {model}. Kullanım: /provider <ad> [model]. Mevcut: {available}',
    },
    'cmd.rec_unchanged': {
        'en': 'Recording/stream setting not updated.',
        'tr': 'Kayıt/akış ayarı güncellenmedi.',
    },
    'cmd.recording_empty': {
        'en': 'recording on, no messages written yet',
        'tr': 'kayıt açık, henüz mesaj yazılmadı',
    },
    'cmd.recording_off': {
        'en': 'recording off (turn on with /rec disk_on)',
        'tr': 'kayıt kapalı (/rec disk_on ile açılır)',
    },
    'cmd.session': {
        'en': 'Session={id} | Title={title} | {note}',
        'tr': 'Oturum={id} | Başlık={title} | {note}',
    },
    'cmd.think_unchanged': {
        'en': 'Thinking setting not updated.',
        'tr': 'Düşünme ayarı güncellenmedi.',
    },
    'cmd.title': {
        'en': 'Title: {title}',
        'tr': 'Başlık: {title}',
    },
    'cmd.unknown': {
        'en': 'Unknown command: {cmd}. Available: /clear, {available}',
        'tr': 'Bilinmeyen komut: {cmd}. Mevcut: /clear, {available}',
    },
    'code.approval_error': {
        'en': 'Could not get code approval ({error}); code was not run.',
        'tr': 'Kod onayı alınamadı ({error}); kod çalıştırılmadı.',
    },
    'code.check_failed': {
        'en': 'Code failed the check: {details}',
        'tr': 'Kod denetimden geçmedi: {details}',
    },
    'code.confirm_error': {
        'en': 'confirm_code raised an error ({error}); code was not run.',
        'tr': 'confirm_code hata verdi ({error}); kod çalıştırılmadı.',
    },
    'code.fix_without_code': {
        'en': 'No runnable code block (```python or ```tool_code) found in the fix response.',
        'tr': 'Düzeltme yanıtında çalıştırılabilir kod bloğu (```python veya ```tool_code) bulunamadı.',
    },
    'code.input_too_large': {
        'en': 'Error: input file exceeds the size limit ({limit} MB): {name}',
        'tr': 'Hata: Girdi dosyası boyut sınırını ({limit} MB) aşıyor: {name}',
    },
    'code.needs_approval': {
        'en': 'Code uses capabilities that require approval ({capabilities}); no approver, not run.',
        'tr': 'Kod onay gerektiren yetenek içeriyor ({capabilities}); onay işlevi yok, çalıştırılmadı.',
    },
    'code.no_approver': {
        'en': 'No approver: model code was not run (code.policy={policy}).',
        'tr': 'Onay işlevi yok: model kodu çalıştırılmadı (code.policy={policy}).',
    },
    'code.no_block': {
        'en': 'No runnable code block (```python or ```tool_code) found in the answer.',
        'tr': 'Yanıt içinde çalıştırılabilir bir kod bloğu (```python veya ```tool_code) bulunamadı.',
    },
    'code.non_interactive': {
        'en': 'Non-interactive environment: model code was not run (code.policy=auto).',
        'tr': 'Etkileşimsiz ortam: model kodu çalıştırılmadı (code.policy=auto).',
    },
    'code.not_run': {
        'en': 'Code was not run.',
        'tr': 'Kod çalıştırılmadı.',
    },
    'code.output': {
        'en': 'Output:\n {output} \n',
        'tr': 'Çıktı:\n {output} \n',
    },
    'code.run_error': {
        'en': 'Error while running code: {error}',
        'tr': 'Kod çalıştırılırken hata oluştu: {error}',
    },
    'code.syntax': {
        'en': 'SyntaxError: {error} (line {line})',
        'tr': 'SyntaxError: {error} (satır {line})',
    },
    'code.system_error': {
        'en': 'System error: {error}',
        'tr': 'Sistem Hatası: {error}',
    },
    'code.timeout': {
        'en': 'Error: execution timed out ({seconds} s).',
        'tr': 'Hata: Çalıştırma süresi zaman aşımına uğradı ({seconds} sn).',
    },
    'code.unknown_executor': {
        'en': "Unknown code.executor: '{kind}' (expected: local, docker, auto)",
        'tr': "Bilinmeyen code.executor: '{kind}' (beklenen: local, docker, auto)",
    },
    'code.unknown_policy': {
        'en': "Unknown code.policy: '{policy}' (expected: {expected}); code will not run.",
        'tr': "Bilinmeyen code.policy: '{policy}' (beklenen: {expected}); kod çalıştırılmayacak.",
    },
    'code.untrusted_needs_docker': {
        'en': 'In turns with untrusted input, model code runs only in Docker (code.executor=auto), but Docker was not found; code was not run.',
        'tr': "Güvenilmeyen girdi içeren turda model kodu yalnızca Docker'da çalıştırılır (code.executor=auto), ancak Docker bulunamadı; kod çalıştırılmadı.",
    },
    'console.code_header': {
        'en': '\n--- Code to run (attempt {attempt}) ---\n{code}\n--------------------------------',
        'tr': '\n--- Çalıştırılacak kod (deneme {attempt}) ---\n{code}\n--------------------------------',
    },
    'console.code_prompt': {
        'en': 'Run this code? (y/n): ',
        'tr': 'Bu kod çalıştırılsın mı? (e/h): ',
    },
    'console.error': {
        'en': '[Error] ',
        'tr': '[Hata] ',
    },
    'console.log': {
        'en': '[LOG] ',
        'tr': '[LOG] ',
    },
    'console.model_error': {
        'en': 'Error in model {provider}/{model}:\n{error}',
        'tr': '{provider}/{model} modelinde hata oluştu:\n{error}',
    },
    'console.thinking_end': {
        'en': '\n\n[Thinking done. Writing the answer...]\n',
        'tr': '\n\n[Düşünme Tamamlandı. Cevap üretiliyor...]\n',
    },
    'console.thinking_start': {
        'en': '\n[Thinking...]\n',
        'tr': '\n[Düşünce Süreci Başladı...]\n',
    },
    'console.warn': {
        'en': '[Warning] ',
        'tr': '[Uyarı] ',
    },
    'docker.failed': {
        'en': 'Could not run Docker: {error}',
        'tr': 'Docker çalıştırılamadı: {error}',
    },
    'docker.missing': {
        'en': "Docker not found ('{docker}'). Install it or use LocalExecutor.",
        'tr': "Docker bulunamadı ('{docker}'). Kurun ya da LocalExecutor kullanın.",
    },
    'docker.missing_not_run': {
        'en': "Docker not found ('{docker}'); code was not run. Install Docker or use LocalExecutor.",
        'tr': "Docker bulunamadı ('{docker}'); kod çalıştırılmadı. Docker'ı kurun ya da LocalExecutor kullanın.",
    },
    'docker.no_image': {
        'en': 'Docker image not found: {image}. Run `docker pull {image}` or executor.prepare().',
        'tr': 'Docker imajı yok: {image}. `docker pull {image}` ya da executor.prepare() çalıştırın.',
    },
    'docker.oom': {
        'en': 'The container exceeded its memory limit or was killed (exit 137, limit {limit}).',
        'tr': 'Container bellek sınırını aştı ya da öldürüldü (çıkış 137, sınır {limit}).',
    },
    'docs.chunk_size': {
        'en': 'chunk_size must be at least 50 characters',
        'tr': 'chunk_size en az 50 karakter olmalı',
    },
    'docs.needs_package': {
        'en': "Reading {format} requires '{package}': pip install zincir[docs]",
        'tr': "{format} okumak için '{package}' gerekli: pip install zincir[docs]",
    },
    'docs.not_found': {
        'en': 'Not found: {path}',
        'tr': 'Bulunamadı: {path}',
    },
    'docs.overlap': {
        'en': 'overlap must be between 0 and chunk_size/2',
        'tr': 'overlap 0 ile chunk_size/2 arasında olmalı',
    },
    'embed.needs_package': {
        'en': "{cls} requires '{package}': pip install zincir[{extra}]",
        'tr': "{cls} için '{package}' gerekli: pip install zincir[{extra}]",
    },
    'embed.no_key': {
        'en': 'No API key for {cls} (pass api_key=... or set {env})',
        'tr': '{cls} için API anahtarı yok (api_key=... ya da {env})',
    },
    'config.unknown_field': {
        'en': "Unknown setting: '{path}' (fields are written with dots, e.g. rag.k, code.timeout)",
        'tr': "Bilinmeyen ayar: '{path}' (alanlar noktayla yazılır, ör. rag.k, code.timeout)",
    },
    'embed.not_local': {
        'en': 'Local-only mode is on (local_only): the embedder {name} would send texts off this device. Use OllamaEmbedder.',
        'tr': 'Yalnızca yerel mod açık (local_only): {name} gömücüsü metinleri bu cihazın dışına gönderir. OllamaEmbedder kullanın.',
    },
    'embed.unknown': {
        'en': "Unknown rag.embedder: '{name}'. Expected: {expected}",
        'tr': "Bilinmeyen rag.embedder: '{name}'. Beklenen: {expected}",
    },
    'engine.bad_token_limit': {
        'en': 'Invalid memory.summarize_at ({value}); using 70%.',
        'tr': 'Geçersiz memory.summarize_at ({value}); %70 kullanılıyor.',
    },
    'engine.effort_ignored': {
        'en': '{error}; level ignored.',
        'tr': '{error}; seviye yok sayıldı.',
    },
    'engine.model_unloaded': {
        'en': 'Previous model unloaded from memory: {model}',
        'tr': 'Önceki model bellekten kaldırıldı: {model}',
    },
    'engine.recovery_failed': {
        'en': 'Empty-answer recovery failed: {error}',
        'tr': 'Boş cevap kurtarma başarısız: {error}',
    },
    'engine.recovery_start': {
        'en': 'Starting empty-answer recovery attempt (think=False)...',
        'tr': 'Boş cevap kurtarma denemesi başlatılıyor (think=False)...',
    },
    'engine.unload_failed': {
        'en': 'Warning while unloading model ({model}): {error}',
        'tr': 'Model bellekten kaldırılırken uyarı ({model}): {error}',
    },
    'gemini.blocked': {
        'en': '[gemini] the request was blocked by the safety filter: {reason}',
        'tr': '[gemini] istek güvenlik filtresine takıldı: {reason}',
    },
    'gen.bad_effort': {
        'en': "Invalid thinking level: '{effort}'. Expected: {expected}",
        'tr': "Geçersiz düşünme seviyesi: '{effort}'. Beklenen: {expected}",
    },
    'gen.bad_think': {
        'en': 'Unsupported think value: {value}',
        'tr': 'Desteklenmeyen think değeri: {value}',
    },
    'http.401': {
        'en': '{tag} API key was rejected (HTTP 401): {detail}',
        'tr': '{tag} API anahtarı reddedildi (HTTP 401): {detail}',
    },
    'http.401_key': {
        'en': 'key sent: {sent} characters, to: {url}',
        'tr': 'gönderilen anahtar: {sent} karakter, adres: {url}',
    },
    'http.403': {
        'en': '{tag} access denied (HTTP 403): {detail}',
        'tr': '{tag} erişim reddedildi (HTTP 403): {detail}',
    },
    'http.404': {
        'en': '{tag} model or endpoint not found: {model} (HTTP 404): {detail}',
        'tr': '{tag} model veya uç nokta bulunamadı: {model} (HTTP 404): {detail}',
    },
    'http.408': {
        'en': '{tag} server-side timeout (HTTP 408)',
        'tr': '{tag} sunucu tarafında zaman aşımı (HTTP 408)',
    },
    'http.429': {
        'en': '{tag} rate limit or quota exceeded (HTTP 429): {detail}',
        'tr': '{tag} hız sınırı veya kota aşıldı (HTTP 429): {detail}',
    },
    'http.rejected': {
        'en': '{tag} request rejected (HTTP {status}): {detail}',
        'tr': '{tag} istek reddedildi (HTTP {status}): {detail}',
    },
    'http.server': {
        'en': '{tag} provider error (HTTP {status}): {detail}',
        'tr': '{tag} sağlayıcı hatası (HTTP {status}): {detail}',
    },
    'kb.embedder_mismatch': {
        'en': "The knowledge base was embedded with '{saved}'; it cannot be opened with '{current}' (re-embed or pass allow_different_embedder=True)",
        'tr': "Bilgi bankası '{saved}' ile gömülmüş; '{current}' ile açılamaz (yeniden gömün ya da allow_different_embedder=True)",
    },
    'kb.unknown_setting': {
        'en': 'Unknown setting: {name}',
        'tr': 'Bilinmeyen ayar: {name}',
    },
    'kb.vector_count': {
        'en': 'The embedder returned {vectors} vectors for {texts} texts',
        'tr': 'Gömücü {texts} metin için {vectors} vektör döndürdü',
    },
    'log.answer': {
        'en': 'Answer: {value}\n',
        'tr': 'Cevap: {value}\n',
    },
    'log.full_history': {
        'en': 'Full history: {value}',
        'tr': 'Kalıcı Geçmiş: {value}',
    },
    'log.history': {
        'en': 'History: {value}',
        'tr': 'Geçmiş: {value}',
    },
    'memory.bad_object': {
        'en': '{type} cannot be used as memory; missing: {names} (see zincir.interfaces.Memory)',
        'tr': '{type} hafıza olarak kullanılamaz; eksik: {names} (bkz. zincir.interfaces.Memory)',
    },
    'memory.event_failed': {
        'en': 'Could not record history event: {error}',
        'tr': 'Geçmiş olayı kaydedilemedi: {error}',
    },
    'memory.summarized': {
        'en': '[System: summarization done, memory refreshed.]',
        'tr': '[Sistem: Özetleme tamamlandı, hafıza tazelendi.]',
    },
    'memory.summarizing': {
        'en': '\n[System: conversation history is long, summarizing...]\n',
        'tr': '\n[Sistem: Sohbet geçmişi çok uzadı, özetleniyor...]\n',
    },
    'memory.summary_failed': {
        'en': 'Error while summarizing history: {error}',
        'tr': 'Geçmiş özetlenirken hata oluştu: {error}',
    },
    'msg.bad_message': {
        'en': 'Cannot be converted to a message: {type}',
        'tr': 'Mesaja çevrilemez: {type}',
    },
    'msg.bad_part': {
        'en': 'Cannot be used as a message part: {type}',
        'tr': 'Mesaj parçası olarak kullanılamaz: {type}',
    },
    'msg.bad_role': {
        'en': 'Invalid role: {role}. Expected: {expected}',
        'tr': 'Geçersiz rol: {role}. Beklenen: {expected}',
    },
    'msg.image_placeholder': {
        'en': '[image]',
        'tr': '[görsel]',
    },
    'msg.image_source': {
        'en': 'ImagePart needs exactly one of data or url',
        'tr': "ImagePart için data ya da url'den yalnızca biri verilmeli",
    },
    'msg.not_image': {
        'en': 'Not an image MIME type: {mime}',
        'tr': 'Görsel olmayan MIME türü: {mime}',
    },
    'msg.tool_call': {
        'en': '[tool call {name}({args}) id={id}]',
        'tr': '[araç çağrısı {name}({args}) id={id}]',
    },
    'msg.tool_error': {
        'en': '[tool result {name} (error)]: {content}',
        'tr': '[araç sonucu {name} (hata)]: {content}',
    },
    'msg.tool_result': {
        'en': '[tool result {name}]: {content}',
        'tr': '[araç sonucu {name}]: {content}',
    },
    'msg.unknown_part': {
        'en': 'Unknown part: {part}',
        'tr': 'Bilinmeyen parça: {part}',
    },
    'msg.unknown_part_type': {
        'en': 'Unknown part type: {kind}',
        'tr': 'Bilinmeyen parça türü: {kind}',
    },
    'msg.url_no_bytes': {
        'en': 'An image given by URL has no bytes',
        'tr': 'URL ile verilen görselin baytı yok',
    },
    'ollama.model_chosen': {
        'en': 'No model given; using the installed one: {model} (to choose another: ZINCIR_MODEL)',
        'tr': 'Model verilmedi, yüklü olan kullanılıyor: {model} (başkasını seçmek için: ZINCIR_MODEL)',
    },
    'ollama.model_missing': {
        'en': '[ollama] model not installed: {model}. To download it: ollama pull {model}',
        'tr': '[ollama] model yüklü değil: {model}. İndirmek için: ollama pull {model}',
    },
    'ollama.model_missing_others': {
        'en': '[ollama] model not installed: {model}. Installed: {installed}. To download it: ollama pull {model}',
        'tr': '[ollama] model yüklü değil: {model}. Yüklü olanlar: {installed}. İndirmek için: ollama pull {model}',
    },
    'ollama.no_default': {
        'en': '{error}\nTo use another provider, set ZINCIR_PROVIDER and ZINCIR_MODEL.',
        'tr': '{error}\nBaşka bir sağlayıcı kullanmak için ZINCIR_PROVIDER ve ZINCIR_MODEL ayarlayın.',
    },
    'ollama.none_installed': {
        'en': '[ollama] no chat model is installed on this device. Pick one at https://ollama.com/library and download it: '
              'ollama pull <model>',
        'tr': '[ollama] bu cihazda yüklü sohbet modeli bulunamadı. https://ollama.com/library adresinden seçip indirin: '
              'ollama pull <model>',
    },
    'ollama.not_installed': {
        'en': '[ollama] not running, and the ollama program was not found to start it (https://ollama.com/download)',
        'tr': '[ollama] çalışmıyor; başlatmak için ollama programı da bulunamadı (https://ollama.com/download)',
    },
    'ollama.port_busy': {
        'en': '[ollama] port {port} is open but the reply is not from Ollama; another program may be using it',
        'tr': '[ollama] {port} portu açık ama Ollama yanıtı gelmiyor; portu başka bir program kullanıyor olabilir',
    },
    'ollama.remote': {
        'en': '[ollama] could not connect to {host} (servers on other machines are not started automatically)',
        'tr': '[ollama] {host} adresine bağlanılamadı (başka makinedeki sunucu otomatik başlatılmaz)',
    },
    'ollama.service': {
        'en': '[ollama] not running, and starting the service needs permission: sudo systemctl start ollama',
        'tr': '[ollama] çalışmıyor; servisi başlatmak yetki istiyor: sudo systemctl start ollama',
    },
    'ollama.start_failed': {
        'en': '[ollama] could not be started ({code}); run "ollama serve" in a terminal to see why',
        'tr': '[ollama] başlatılamadı ({code}); nedenini görmek için terminalde "ollama serve" çalıştırın',
    },
    'ollama.start_timeout': {
        'en': '[ollama] was started but did not reply within {seconds} seconds',
        'tr': '[ollama] başlatıldı ama {seconds} saniye içinde yanıt vermedi',
    },
    'ollama.connection': {
        'en': '[ollama] could not connect: is Ollama running? (ollama serve)',
        'tr': '[ollama] bağlantı kurulamadı: Ollama çalışıyor mu? (ollama serve)',
    },
    'ollama.image_url': {
        'en': '[ollama] image URLs are not supported; use ImagePart.from_path/from_bytes',
        'tr': "[ollama] görsel URL'si desteklenmiyor; ImagePart.from_path/from_bytes kullanın",
    },
    'price.format': {
        'en': 'input={input}, output={output} USD/1M',
        'tr': 'girdi={input}, çıktı={output} USD/1M',
    },
    'price.undefined': {
        'en': 'undefined',
        'tr': 'tanımsız',
    },
    'provider.connection': {
        'en': '{tag} could not connect: {target}',
        'tr': '{tag} bağlantı kurulamadı: {target}',
    },
    'provider.empty_name': {
        'en': 'Provider name cannot be empty',
        'tr': 'Sağlayıcı adı boş olamaz',
    },
    'provider.no_default_model': {
        'en': "No default model defined for '{provider}' (provider.models); pass a model name too.",
        'tr': "'{provider}' için varsayılan model tanımlı değil (provider.models); model adını da verin.",
    },
    'provider.no_default_model_cli': {
        'en': "No default model defined for '{provider}'; type /provider {provider} <model>",
        'tr': "'{provider}' için varsayılan model tanımlı değil; /provider {provider} <model> yazın",
    },
    'provider.no_key': {
        'en': "No API key for '{provider}' (pass api_key=... or set {env})",
        'tr': "'{provider}' için API anahtarı tanımlı değil (api_key=... verin ya da {env} ortam değişkenini ayarlayın)",
    },
    'provider.no_model': {
        'en': "No model given for '{provider}' and no default model defined (provider.models).",
        'tr': "'{provider}' için model belirtilmedi ve varsayılan model tanımlı değil (provider.models).",
    },
    'provider.no_user_message': {
        'en': 'There is no user message to send',
        'tr': 'Gönderilecek kullanıcı mesajı yok',
    },
    'provider.not_local': {
        'en': 'Local-only mode is on (local_only): {target} does not run on this device, so nothing was sent.',
        'tr': 'Yalnızca yerel mod açık (local_only): {target} bu cihazda çalışmıyor, hiçbir şey gönderilmedi.',
    },
    'provider.package_missing': {
        'en': "The '{package}' package is not installed (pip install zincir[{extra}])",
        'tr': "'{package}' paketi yüklü değil (pip install zincir[{extra}])",
    },
    'provider.timeout': {
        'en': '{tag} timeout',
        'tr': '{tag} zaman aşımı',
    },
    'provider.timeout_detail': {
        'en': '{tag} timeout: {error}',
        'tr': '{tag} zaman aşımı: {error}',
    },
    'provider.unexpected': {
        'en': '{tag} unexpected error: {error}',
        'tr': '{tag} beklenmeyen hata: {error}',
    },
    'provider.unsupported': {
        'en': "Unsupported provider: '{provider}'. Available: {available}",
        'tr': "Desteklenmeyen sağlayıcı: '{provider}'. Kullanılabilir: {available}",
    },
    'rag.bad_knowledge': {
        'en': 'knowledge must be an object offering hybrid_search(query, top_k) or retrieve(query, k)',
        'tr': 'knowledge: hybrid_search(query, top_k) ya da retrieve(query, k) sunan bir nesne olmalı',
    },
    'rag.debug_balanced_mode': {
        'en': 'Balanced mode',
        'tr': 'Dengeli Mod',
    },
    'rag.debug_header': {
        'en': '\n[{mode} | BM25: {bm25}, Vector: {vector}]',
        'tr': '\n[{mode} | BM25: {bm25}, Vektör: {vector}]',
    },
    'rag.debug_no_results': {
        'en': '\n[No search results.]',
        'tr': '\n[Arama sonucu bulunamadı.]',
    },
    'rag.debug_none_relevant': {
        'en': '[Info: no result passed min_vector ({min_vector}) and min_coverage ({min_coverage}).]',
        'tr': '[Bilgi: Hiçbir sonuç min_vector ({min_vector}) ve min_coverage ({min_coverage}) ölçütlerini geçmedi.]',
    },
    'rag.debug_phrase_mode': {
        'en': 'Phrase mode',
        'tr': 'İfade Modu',
    },
    'rag.debug_row': {
        'en': 'relevant: {relevant}\n   Document: {text}\n   Phrases: {phrases}',
        'tr': 'alakalı: {relevant}\n   Doküman: {text}\n   İfadeler: {phrases}',
    },
    'rag.disabled': {
        'en': 'RAG disabled: {error}',
        'tr': 'RAG devre dışı: {error}',
    },
    'rag.doc_missing': {
        'en': 'RAG document file not found: {path}',
        'tr': 'RAG belge dosyası yok: {path}',
    },
    'kb.file_failed': {
        'en': 'File could not be read, skipped: {path} ({error})',
        'tr': 'Dosya okunamadı, atlandı: {path} ({error})',
    },
    'rag.list_missing': {
        'en': 'RAG file listed in {list} not found: {path}',
        'tr': '{list} içinde listelenen RAG dosyası bulunamadı: {path}',
    },
    'rag.off': {
        'en': 'RAG off: {error}',
        'tr': 'RAG kapalı: {error}',
    },
    'rag.retry_later': {
        'en': 'Could not set up the RAG engine now ({error}); will retry on the next question.',
        'tr': 'RAG motoru şimdi kurulamadı ({error}); sonraki soruda yeniden denenecek.',
    },
    'rag.search_failed': {
        'en': 'RAG search failed ({error}); continuing without context.',
        'tr': 'RAG araması başarısız ({error}); bağlamsız devam ediliyor.',
    },
    'report.history_header': {
        'en': '\n--- HISTORY ---',
        'tr': '\n--- GEÇMİŞ AÇILIMI ---',
    },
    'report.no_price': {
        'en': 'price not defined',
        'tr': 'fiyat tanımlı değil',
    },
    'report.performance': {
        'en': '\nMODEL PERFORMANCE REPORT: {provider}/{model} (session)\n\nTotal time (turn)       : {m.total_sec} s\nPrompt tokens (turn)    : {m.prompt_tokens}\nPrompt tokens (session) : {m.session_prompt_tokens}\nOutput tokens (turn)    : {m.generation_tokens}\nOutput tokens (session) : {m.session_generation_tokens}\nTotal context           : {m.session_total_tokens} tokens\n\nCost (turn)             : {cost}\n',
        'tr': '\nMODEL PERFORMANS RAPORU: {provider}/{model} (Oturum Geneli)\n\nToplam Süre (Bu tur)   : {m.total_sec} saniye\nOkunan Token(Bu tur)   : {m.prompt_tokens}\nOkunan Toplam Token    : {m.session_prompt_tokens}\nÜretilen Token (Bu tur): {m.generation_tokens}\nÜretilen Toplam Token  : {m.session_generation_tokens}\nGenel Toplam Bağlam    : {m.session_total_tokens} token\n\nÇıkan Ücret (Bu tur)   : {cost}\n',
    },
    'report.speed': {
        'en': ' | Speed: {value} tok/s',
        'tr': ' | Üretim Hızı: {value} token/s',
    },
    'report.turn_line': {
        'en': 'Time: {m.total_sec} s | {m.total_tokens} tokens this turn{speed}\n{m.session_total_tokens} tokens in session | Time to first token: {m.time_to_first_token} s | Session cost: {cost} USD{unpriced}\n',
        'tr': 'Toplam Süre: {m.total_sec} saniye | Bu Mesajda {m.total_tokens} Token Yakıldı{speed}\nToplam {m.session_total_tokens} Token Yakıldı. | İlk Token Süresi: {m.time_to_first_token} saniye | Toplam Çıkan Ücret: {cost} USD{unpriced}\n',
    },
    'report.unpriced_turns': {
        'en': ' (+{count} unpriced turns)',
        'tr': ' (+{count} tur fiyatsız)',
    },
    'sandbox.blocked': {
        'en': "Security violation: operation '{event}' was blocked.",
        'tr': "Güvenlik İhlali: '{event}' işlemi engellendi.",
    },
    'sandbox.dir_access': {
        'en': 'Security violation: unauthorized directory/file access ({path})',
        'tr': 'Güvenlik İhlali: Yetkisiz dizin/dosya erişimi ({path})',
    },
    'sandbox.file_access': {
        'en': 'Security violation: unauthorized file access ({path})',
        'tr': 'Güvenlik İhlali: Yetkisiz dosya erişimi ({path})',
    },
    'sandbox.module': {
        'en': "Security violation: module '{module}' is forbidden.",
        'tr': "Güvenlik İhlali: '{module}' modülü yasaklı.",
    },
    'sandbox.output_limit': {
        'en': 'Output size limit (50 KB) exceeded.',
        'tr': 'Çıktı boyutu sınırı (50 KB) aşıldı.',
    },
    'sandbox.outside_workdir': {
        'en': 'Security violation: operation outside the working directory ({event})',
        'tr': 'Güvenlik İhlali: Çalışma dizini dışında işlem ({event})',
    },
    'sandbox.private_attr': {
        'en': "Security violation: access to private attribute '{name}' was blocked.",
        'tr': "Güvenlik İhlali: '{name}' özel özniteliğine erişim engellendi.",
    },
    'sandbox.write_code_mode': {
        'en': 'Security violation: writing files is not allowed in code mode ({event})',
        'tr': 'Güvenlik İhlali: Kod modunda dosya yazma yasak ({event})',
    },
    'schema.enum': {
        'en': '{path}: must be one of {options}',
        'tr': '{path}: {options} değerlerinden biri olmalı',
    },
    'schema.enum_got': {
        'en': '{path}: must be one of {options}, got {got}',
        'tr': '{path}: {options} değerlerinden biri olmalı, {got} geldi',
    },
    'schema.expected': {
        'en': '{path}: expected {expected}, got {got}',
        'tr': '{path}: {expected} bekleniyordu, {got} geldi',
    },
    'schema.expected_value': {
        'en': '{path}: expected {expected}, got {got} ({value})',
        'tr': '{path}: {expected} bekleniyordu, {got} geldi ({value})',
    },
    'schema.invalid_json': {
        'en': 'Not valid JSON: {error} (position {pos})',
        'tr': 'Geçerli JSON değil: {error} (konum {pos})',
    },
    'schema.missing_field': {
        'en': "{path}: field '{field}' is missing",
        'tr': "{path}: '{field}' alanı eksik",
    },
    'schema.native_rejected': {
        'en': 'The provider rejected native structured output ({error}); continuing with schema instructions and validation.',
        'tr': 'Sağlayıcı yerel yapılandırılmış çıktıyı reddetti ({error}); şema talimatı ve doğrulamayla devam ediliyor.',
    },
    'schema.no_option': {
        'en': '{path}: matched none of the options ({options})',
        'tr': '{path}: hiçbir seçeneğe uymadı ({options})',
    },
    'schema.recursive': {
        'en': 'Recursive dataclass schemas are not supported: {name}',
        'tr': 'Özyinelemeli dataclass şeması desteklenmiyor: {name}',
    },
    'schema.repairing': {
        'en': 'Output did not match the schema ({error}); requesting a fix ({attempt}/{retries}).',
        'tr': 'Çıktı şemaya uymadı ({error}); düzeltme isteniyor ({attempt}/{retries}).',
    },
    'schema.tuple_length': {
        'en': '{path}: expected an array of {expected} items, got {got}',
        'tr': '{path}: {expected} elemanlı dizi bekleniyordu, {got} geldi',
    },
    'schema.unknown_fields': {
        'en': '{path}: unknown field(s): {fields}',
        'tr': '{path}: bilinmeyen alan(lar): {fields}',
    },
    'schema.unsupported': {
        'en': 'Unsupported schema: {schema} (pass a dataclass, a pydantic model, a JSON schema or a type)',
        'tr': 'Desteklenmeyen şema: {schema} (dataclass, pydantic modeli, JSON şeması ya da tip verin)',
    },
    'schema.unsupported_type': {
        'en': '{path}: unsupported type {type}',
        'tr': '{path}: desteklenmeyen tip {type}',
    },
    'schema.untranslatable': {
        'en': 'Type cannot be converted to a schema: {type}',
        'tr': 'Şemaya çevrilemeyen tip: {type}',
    },
    'schema.wrapped_value': {
        'en': 'The JSON object must have the form {{"value": ...}}',
        'tr': 'JSON nesnesi {{"value": ...}} biçiminde olmalı',
    },
    'session.ambiguous': {
        'en': "'{id}' matches more than one session: {matches}",
        'tr': "'{id}' birden çok oturumla eşleşiyor: {matches}",
    },
    'trace.write_failed': {
        'en': 'Could not write the trace file ({error}).',
        'tr': 'İzleme dosyasına yazılamadı ({error}).',
    },
    'session.busy': {
        'en': 'This session is in use in another thread right now (one session = one turn at a time). Use wait=True or asend to wait.',
        'tr': "Bu oturum şu anda başka bir thread'de kullanılıyor (bir oturum = aynı anda bir tur). Beklemek için wait=True ya da asend kullanın.",
    },
    'session.no_model': {
        'en': "No model given for '{provider}': pass model=... or set the ZINCIR_MODEL environment variable.",
        'tr': "'{provider}' için model belirtilmedi: model=... verin ya da ZINCIR_MODEL ortam değişkenini ayarlayın.",
    },
    'session.not_found': {
        'en': "Session not found: '{id}' ({root})",
        'tr': "Oturum bulunamadı: '{id}' ({root})",
    },
    'session.save_failed': {
        'en': 'Failed to save history: {error}',
        'tr': 'Geçmiş kaydedilirken hata oluştu: {error}',
    },
    'session.unknown_setting': {
        'en': 'Unknown session setting: {names}. Valid: {valid}',
        'tr': 'Bilinmeyen oturum ayarı: {names}. Geçerli: {valid}',
    },
    'store.dim_mismatch': {
        'en': "Vector dimension {got} does not match the store's {expected}",
        'tr': 'Vektör boyutu {got}, depodaki {expected} ile uyuşmuyor',
    },
    'store.length_mismatch': {
        'en': 'chunks and vectors must have the same length',
        'tr': 'chunks ve vectors aynı uzunlukta olmalı',
    },
    'store.needs_numpy': {
        'en': 'This store was saved with numpy; loading it requires numpy (pip install zincir[rag])',
        'tr': 'Bu depo numpy ile kaydedilmiş; yüklemek için numpy gerekli (pip install zincir[rag])',
    },
    'stream.cancelled_cost': {
        'en': 'Cancelled after the request was sent: the provider may still charge for it. The amount is unknown and not in the cost.',
        'tr': 'İstek gönderildikten sonra iptal edildi: sağlayıcı ücret yazmış olabilir. Tutar bilinmiyor, maliyete katılmadı.',
    },
    'stream.cancelled_cost_estimated': {
        'en': 'Cancelled midway: the cost is an estimate. Input tokens were reported by the provider, output tokens are estimated from the text received.',
        'tr': 'Yarıda iptal edildi: maliyet tahminidir. Girdi token sayısını sağlayıcı bildirdi, çıktı gelen metinden tahmin edildi.',
    },
    'stream.interrupted': {
        'en': 'Stream interrupted ({kind}: {error}); the received part was kept.',
        'tr': 'Akış yarıda kesildi ({kind}: {error}); alınan kısım korundu.',
    },
    'stream.interrupted_marker': {
        'en': '[Response interrupted]',
        'tr': '[Yanıt yarıda kesildi]',
    },
    'stream.truncated': {
        'en': 'The output was cut off at the token limit ({phase}). Raise gen.max_output_tokens or ask for less.',
        'tr': 'Çıktı token sınırında kesildi ({phase}). gen.max_output_tokens değerini artırın ya da daha kısa çıktı isteyin.',
    },
    'stream.thinking_without_answer': {
        'en': 'The model finished thinking but produced no final answer text.',
        'tr': 'Model düşünme sürecini tamamladı ancak nihai cevap metni üretmedi.',
    },
    'tool.not_callable': {
        'en': 'Tools must be functions, Tool objects or tool file paths, got: {value}',
        'tr': 'Araçlar işlev, Tool nesnesi ya da araç dosyası yolu olmalı, gelen: {value}',
    },
    'tool.bad_name': {
        'en': "Invalid tool name '{name}' (letters, digits, _ and -, at most 64); pass Tool(function, name=...)",
        'tr': "Geçersiz araç adı '{name}' (harf, rakam, _ ve -, en fazla 64); Tool(işlev, name=...) verin",
    },
    'tool.bad_signature': {
        'en': "Tool '{name}': parameter '{param}' is not supported (no *args, **kwargs or positional-only)",
        'tr': "'{name}' aracı: '{param}' parametresi desteklenmiyor (*args, **kwargs ve yalnızca-konumsal olmaz)",
    },
    'tool.duplicate': {
        'en': 'Two tools have the same name: {name}',
        'tr': 'Aynı adda iki araç var: {name}',
    },
    'tool.invalid_json': {
        'en': 'arguments are not valid JSON: {raw}',
        'tr': 'argümanlar geçerli JSON değil: {raw}',
    },
    'tool.unknown_args': {
        'en': 'unknown arguments: {names} (expected: {expected})',
        'tr': 'bilinmeyen argümanlar: {names} (beklenen: {expected})',
    },
    'tool.missing_args': {
        'en': 'missing arguments: {names}',
        'tr': 'eksik argümanlar: {names}',
    },
    'tool.failed': {
        'en': "Tool '{name}' failed: {error}",
        'tr': "'{name}' aracı hata verdi: {error}",
    },
    'tool.untrusted': {
        'en': "Tool '{name}' was not run: the turn contains untrusted content; pass approve=... to decide per call (see SECURITY.md)",
        'tr': "'{name}' aracı çalıştırılmadı: turda güvenilmeyen içerik var; çağrı bazında karar vermek için approve=... verin (bkz. SECURITY.md)",
    },
    'tool.approve_failed': {
        'en': "Approval function failed for '{name}', the tool was not run: {error}",
        'tr': "'{name}' için onay işlevi hata verdi, araç çalıştırılmadı: {error}",
    },
    'tool.max_rounds': {
        'en': 'Tool round limit reached ({limit}); the model was asked to answer without tools',
        'tr': 'Araç döngüsü sınırına ulaşıldı ({limit}); modelden araçsız cevap istendi',
    },
    'turn.cancelled': {
        'en': 'The turn was cancelled.',
        'tr': 'Tur iptal edildi.',
    },
    'turn.empty': {
        'en': 'The model returned an empty answer (the recovery attempt was empty too).',
        'tr': 'Model boş yanıt döndürdü (kurtarma denemesi de boş).',
    },
    'turn.empty_request': {
        'en': 'Empty request.',
        'tr': 'Boş istek.',
    },
    'turn.post_failed': {
        'en': 'Post-turn processing failed ({error}); the answer was kept.',
        'tr': 'Tur sonrası işlem başarısız ({error}); cevap korundu.',
    },
    'turn.summary_failed': {
        'en': 'Summarization/saving failed ({error}); the answer was kept.',
        'tr': 'Özetleme/kayıt başarısız ({error}); cevap korundu.',
    },
    'type.array': {
        'en': 'an array',
        'tr': 'dizi',
    },
    'type.boolean': {
        'en': 'true/false',
        'tr': 'true/false',
    },
    'type.integer': {
        'en': 'an integer',
        'tr': 'tam sayı',
    },
    'type.named_object': {
        'en': 'a {name} object',
        'tr': '{name} nesnesi',
    },
    'type.number': {
        'en': 'a number',
        'tr': 'sayı',
    },
    'type.object': {
        'en': 'an object',
        'tr': 'nesne',
    },
    'type.string': {
        'en': 'a string',
        'tr': 'metin',
    },
}
