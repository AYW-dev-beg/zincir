"""Reads a folder of invoices with a local model and flags the ones that don't add up (the GIF in the README).

    python examples/check_invoices.py                    # an Ollama model installed on this computer
    python examples/check_invoices.py gemma4:31b-mlx

The model only copies the values; Python does the math. local_only=True: no invoice leaves this computer.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

from zincir import batch


@dataclass
class Item:
    name: str
    quantity: float
    unit_price: float


@dataclass
class Invoice:
    items: list[Item]
    vat: float
    total: float


def check(inv: Invoice) -> str:
    expected = sum(i.quantity * i.unit_price for i in inv.items) + inv.vat
    return "ok" if abs(expected - inv.total) < 0.01 else f"CHECK: adds up to {expected:.2f}"


model = sys.argv[1] if len(sys.argv) > 1 else None
files = sorted((Path(__file__).parent / "data" / "invoices").glob("*.txt"))
results = batch([f"Copy the values as written:\n\n{f.read_text(encoding='utf-8')}" for f in files],
                "ollama", model, schema=Invoice, local_only=True)

for file, r in zip(files, results):
    print(f"{file.name:<20} {check(r.data) if r.ok else r.error_kind}")
