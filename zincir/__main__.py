"""zincir (ya da python -m zincir) -> terminalde sohbet;  zincir --tools araclar.py --tools current_time -> araçlarla sohbet;
zincir ui [--tools ...] [--port N] [--no-browser] -> tarayıcıda yerel deneme arayüzü;
--context N (ikisinde de) -> Ollama bağlam penceresi; küçük değer daha az bellek kullanır;
--local-only (ikisinde de) -> yalnızca bu cihazda çalışan modeller; buluta geçilemez;
zincir trace DOSYA [N] -> izleme dosyasındaki son turlar.
Sohbet ve ui, çalışılan klasördeki .env dosyasını okur; kütüphane (import zincir) hiçbir zaman okumaz."""
import argparse
import os
import re
import sys

from .api import chat
from .i18n import t

# Başkasının klasöründe de çalıştırılabilir: adres (*_BASE_URL) gibi değişkenler alınmaz, yoksa oradaki bir .env
# kullanıcının anahtarını başka bir sunucuya yönlendirebilirdi.
_ENV_NAMES = re.compile(r"[A-Z][A-Z0-9_]*_API_KEY|ZINCIR_(PROVIDER|MODEL|LANG|NUM_CTX|LOCAL_ONLY)")
_ENV_LINE = re.compile(r"""\s*(?:export\s+)?(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|(.*?))\s*(?:(?:^|\s)#.*)?""")


def load_env_file(path: str = ".env") -> list[str]:
    """.env'deki anahtar ve model ayarlarını ortama ekler, eklenen adları döndürür. Zaten ayarlı olanı değiştirmez."""
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as file:
            lines = file.read().splitlines()
    except OSError:
        return []
    added = []
    for line in lines:
        match = _ENV_LINE.fullmatch(line)
        if not match or not _ENV_NAMES.fullmatch(match[1]):
            continue
        value = next((v for v in match.groups()[1:] if v is not None), "")
        if value and not os.environ.get(match[1]):
            os.environ[match[1]] = value
            added.append(match[1])
    return added


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Türkçe harfleri yazamayan terminal programı düşürmesin
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if sys.argv[1:2] == ["trace"]:
        from . import trace_log

        sys.exit(trace_log.main(sys.argv[2:]))
    ui = sys.argv[1:2] == ["ui"]
    parser = argparse.ArgumentParser(prog="zincir ui" if ui else "zincir",
                                     epilog=None if ui else "zincir ui: web page on this computer; zincir trace FILE: recent turns")
    parser.add_argument("--tools", action="append", metavar="NAME|FILE.py",
                        help="built-in tool name or a file with @tool functions; repeatable")
    parser.add_argument("--context", type=int, metavar="N",
                        help="Ollama context window in tokens; smaller uses less memory, e.g. 4096 on a phone")
    parser.add_argument("--local-only", action="store_true", help="only models running on this computer; cloud providers are refused")
    if ui:
        parser.add_argument("--port", type=int, default=8765, help="default: 8765; a free port is used if it is taken")
        parser.add_argument("--no-browser", action="store_true", help="only print the link")
    args = parser.parse_args(sys.argv[2:] if ui else None)
    loaded = load_env_file()
    if loaded:
        print(t("cli.env_loaded", names=", ".join(loaded)))
    if args.context:
        os.environ["ZINCIR_NUM_CTX"] = str(args.context)  # make_config okur
    if args.local_only:
        os.environ["ZINCIR_LOCAL_ONLY"] = "1"
    try:
        if ui:
            from .ui import run_ui

            return run_ui(args.tools, port=args.port, open_browser=not args.no_browser)
        chat(tools=args.tools)
    except (TypeError, ValueError, ImportError) as err:  # yüklenemeyen araç dosyası, eksik anahtar ya da paket...
        sys.exit(f"zincir: {err}")


if __name__ == "__main__":
    main()
