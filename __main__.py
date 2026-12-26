"""zincir (ya da python -m zincir) -> terminalde sohbet;  zincir --tools araclar.py --tools current_time -> araçlarla sohbet;
zincir ui [--tools ...] [--port N] [--no-browser] -> tarayıcıda yerel deneme arayüzü;
--context N (ikisinde de) -> Ollama bağlam penceresi; küçük değer daha az bellek kullanır;
zincir trace DOSYA [N] -> izleme dosyasındaki son turlar."""
import argparse
import os
import sys

from .api import chat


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
    if ui:
        parser.add_argument("--port", type=int, default=8765, help="default: 8765; a free port is used if it is taken")
        parser.add_argument("--no-browser", action="store_true", help="only print the link")
    args = parser.parse_args(sys.argv[2:] if ui else None)
    if args.context:
        os.environ["ZINCIR_NUM_CTX"] = str(args.context)  # make_config okur
    try:
        if ui:
            from .ui import run_ui

            return run_ui(args.tools, port=args.port, open_browser=not args.no_browser)
        chat(tools=args.tools)
    except (TypeError, ValueError) as err:  # yüklenemeyen araç dosyası, eksik anahtar...
        sys.exit(f"zincir: {err}")


if __name__ == "__main__":
    main()
