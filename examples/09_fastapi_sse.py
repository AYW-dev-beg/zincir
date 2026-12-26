"""Web: FastAPI + Server-Sent Events. Kullanıcı mesajları güvenilmez (trusted_input=False).

    pip install fastapi uvicorn
    uvicorn examples.09_fastapi_sse:app --reload      # (modül adı rakamla başladığı için dosyayı yeniden adlandırın)
    curl -N "http://127.0.0.1:8000/chat?session_id=a&q=Merhaba"
"""
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from zincir import astream, new_session
from zincir.events import Status, TextDelta, TurnDone

app = FastAPI()
sessions = {}  # gerçek uygulamada: kullanıcıya bağlı, süreli bir depo


def get_session(session_id: str):
    if session_id not in sessions:
        # web girdisi güvenilmez; kod çalıştırma kapalı (varsayılan code_policy="never")
        sessions[session_id] = new_session(trusted_input=False, language="tr")
    return sessions[session_id]


@app.get("/chat")
async def chat(session_id: str, q: str):
    session = get_session(session_id)

    async def events():
        # Aynı oturuma eşzamanlı istekler sıraya girer; istemci bağlantıyı koparırsa tur durdurulur.
        async with astream(session, q) as stream:
            async for event in stream:
                if isinstance(event, TextDelta):
                    yield f"data: {json.dumps({'text': event.text}, ensure_ascii=False)}\n\n"
                elif isinstance(event, Status):  # "Belgeler aranıyor...", "Model bekleniyor..."
                    yield f"data: {json.dumps({'status': event.state, 'label': event.text}, ensure_ascii=False)}\n\n"
                elif isinstance(event, TurnDone):
                    r = event.result
                    yield f"data: {json.dumps({'done': True, 'ok': r.ok, 'error': r.error_kind})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
