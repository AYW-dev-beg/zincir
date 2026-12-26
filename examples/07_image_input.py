"""Görsel girdi: metin + görsel parçaları. Görme destekli bir model gerekir."""
import struct
import sys
import zlib
from pathlib import Path

from zincir import ImagePart, TextPart, new_session, send


def tiny_png(width=8, height=8, rgb=(220, 30, 30)) -> bytes:
    """Örnek için düz renkli küçük bir PNG üretir (gerçek kullanımda ImagePart.from_path("foto.jpg"))."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


image = ImagePart.from_path(sys.argv[1]) if len(sys.argv) > 1 and Path(sys.argv[1]).exists() \
    else ImagePart.from_bytes(tiny_png(), "image/png")

s = new_session()
r = send(s, [TextPart("Bu görselde baskın renk ne? Tek sözcükle cevap ver."), image])
print(r.text if r.ok else f"Hata ({r.error_kind}): {r.error}")
