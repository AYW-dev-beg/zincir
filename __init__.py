"""zincir: sohbet, oturum ve sağlayıcı yönetimini üstlenen, iş akışı odaklı LLM kütüphanesi.

    from zincir import new_session, send, send_all

    s = new_session("openai", "gpt-5-mini")
    r = send(s, "Merhaba")
    print(r.text if r.ok else r.error)
"""
from .aio import abatch, asend, asend_all, astream
from .api import (
    batch,
    ChatSession,
    Metrics,
    TurnResult,
    chat,
    list_sessions,
    new_session,
    open_session,
    prompt,
    send_all,
    send_all_iter,
    send,
    send_stream,
    TurnStream,
)

from . import events
from .structured import SchemaValidationError
from .knowledge import KnowledgeBase
from . import tracing
from .tool_runner import Tool, ToolRun, tool, tool_settings
from .messages import ImagePart, Message, TextPart, ThinkingPart, ToolCallPart, ToolResultPart

__version__ = "0.1.0.dev0"

__all__ = [
    "new_session", "open_session", "list_sessions", "send", "send_stream", "TurnStream", "events", "send_all", "batch",
    "asend", "astream", "asend_all", "abatch", "send_all_iter", "chat", "prompt",
    "TurnResult", "Metrics", "ChatSession", "__version__",
    "SchemaValidationError", "KnowledgeBase", "Message", "TextPart", "ImagePart", "ToolCallPart", "ToolResultPart", "ThinkingPart",
    "tool", "tool_settings", "Tool", "ToolRun",
]
