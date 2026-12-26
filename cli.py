"""Terminal sohbeti (CLI): input()/print() burada. Kütüphane yüzeyi için api.py.

Katmanlar: cli -> session -> engine.
"""
from __future__ import annotations

from typing import Any, Callable

from .i18n import t
from .session import ChatSession, looks_like_command


def send_to_ui(piece: str | None = None, session: ChatSession | None = None) -> str:
    """
    piece verilirse oturumun UI tamponuna parça ekler.
    piece verilmezse (send_to_ui()) birikmiş cevabı döndürüp tamponu sıfırlar.
    session verilmezse varsayılan (terminal) oturumu kullanılır; çok kullanıcılı arayüzde session verin.
    """
    session = session or _default_session
    if session is None:
        return ""
    if piece is not None:
        session.ui_buffer.append(piece)
        return ""
    return session.drain_ui()


def read_multiline_block(end_marker: str = '"""') -> str:
    lines: list[str] = []
    print(t("cli.multiline", marker=end_marker))
    while True:
        try:
            inner = input("... ")
        except EOFError:
            break
        if inner.strip() == end_marker:
            break
        lines.append(inner)
    return "\n".join(lines)


def expand_line_continuations(first_line: str) -> str:
    if first_line.strip() == '"""':
        return read_multiline_block('"""')

    lines: list[str] = []
    current = first_line
    while current.endswith("\\"):
        lines.append(current[:-1])
        try:
            current = input("... ")
        except EOFError:
            current = ""
            break
    lines.append(current)
    return "\n".join(lines)


def read_user_input(prompt: str | None = None) -> str | None:
    try:
        line = input(prompt if prompt is not None else t("cli.prompt"))
    except EOFError:
        return None
    return expand_line_continuations(line)


_default_session: ChatSession | None = None


def _get_default_session(model_name: str | None = None) -> ChatSession:
    global _default_session
    if _default_session is None:
        _default_session = ChatSession.create_default()
    if model_name:
        _default_session.set_model(model_name)
    return _default_session


def _build_content_callback(session: ChatSession, stream_output: bool) -> Callable[[str], None] | None:
    if stream_output:
        return None
    return session.ui_buffer.append


def dispatch_request(
    session: ChatSession,
    raw_input: str,
    use_rag: bool = True,
    stream_output: bool | None = None,
    print_model_prefix: bool = True,
    already_expanded: bool = False,
) -> str | None:
    """Gelen isteği işler: slash komutu ise commands'a, değilse RAG akışına yönlendirir."""
    expanded = raw_input if already_expanded else expand_line_continuations(raw_input)
    stripped = expanded.strip()
    if not stripped:
        return None

    if looks_like_command(stripped):
        session.handle_special_input(stripped)
        return None

    stream = session.resolve_stream_output(stream_output)
    if not stream:
        session.ui_buffer.clear()  # önceki hatalı/yarım turdan kalan parçalar bu cevaba karışmasın
    if print_model_prefix and stream:
        print(f"\n{session.cfg.model}: ", end="")

    return session.ask_with_rag(
        expanded,
        use_rag=use_rag,
        stream_output=stream,
        on_content=_build_content_callback(session, stream),
    )


def _execute_turn(session: ChatSession, raw_input: str, **kwargs) -> str | None:
    """Tek istek: satır devamlarını açıp dispatch_request'e devreder."""
    return dispatch_request(session, raw_input, already_expanded=False, **kwargs)


def run_chat_loop(
    single_prompt: str | None = None,
    model_name: str | None = None,
    use_rag: bool = True,
    stream_output: bool | None = None,
    print_model_prefix: bool = True,
    once: bool = False,
    tools: Any = None,
    approve: Callable[[Any], bool] | None = None,
) -> str | None:
    session = _get_default_session(model_name=model_name)
    if tools is not None:
        names = session.set_tools(tools, approve)
        if names and single_prompt is None:
            print(t("cli.tools_loaded", names=", ".join(names)))
    turn_kwargs = dict(
        use_rag=use_rag,
        stream_output=stream_output,
        print_model_prefix=print_model_prefix,
    )

    if single_prompt is not None:
        return _execute_turn(session, single_prompt, **turn_kwargs)

    print(t("cli.ready"))
    last_response: str | None = None

    while True:
        try:
            user_input = read_user_input()
            if user_input is None:
                print(t("cli.input_ended"))
                break

            stripped = user_input.strip()
            if not stripped:
                if once:
                    return None
                continue

            # Slash komutları dispatch_request içinde tek yerde işlenir.
            is_command = looks_like_command(stripped)
            try:
                response = dispatch_request(
                    session, user_input, already_expanded=True, **turn_kwargs
                )
            except KeyboardInterrupt:
                print(t("cli.turn_cancelled"))
                if once:
                    return None
                continue
            if not is_command:
                last_response = response

            if once:
                return None if is_command else last_response

        except KeyboardInterrupt:
            print(t("cli.stopped"))
            break
        except Exception as e:
            print(f"\n{t('console.error')}{e}")
            if once:
                return None

    return last_response
