"""zincir (ya da python -m zincir) -> terminalde sohbet;  zincir trace DOSYA [N] -> izleme dosyasındaki son turlar."""
import sys

from .api import chat


def main() -> None:
    if sys.argv[1:2] == ["trace"]:
        from . import trace_log

        sys.exit(trace_log.main(sys.argv[2:]))
    chat()


if __name__ == "__main__":
    main()

