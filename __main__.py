"""zincir (ya da python -m zincir) -> terminalde sohbet;  zincir --tools araclar.py --tools current_time -> araçlarla sohbet;
zincir trace DOSYA [N] -> izleme dosyasındaki son turlar."""
import argparse
import sys

from .api import chat


def main() -> None:
    if sys.argv[1:2] == ["trace"]:
        from . import trace_log

        sys.exit(trace_log.main(sys.argv[2:]))
    parser = argparse.ArgumentParser(prog="zincir")
    parser.add_argument("--tools", action="append", metavar="NAME|FILE.py",
                        help="built-in tool name or a file with @tool functions; repeatable")
    args = parser.parse_args()
    try:
        chat(tools=args.tools)
    except (TypeError, ValueError) as err:  # yüklenemeyen araç dosyası, eksik anahtar...
        sys.exit(f"zincir: {err}")


if __name__ == "__main__":
    main()
