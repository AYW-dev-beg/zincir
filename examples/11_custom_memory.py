"""Kendi hafızan: yalnızca son N mesajı tutar, özetleme yapmaz. Arayüz: zincir.interfaces.Memory."""
from zincir import Message, new_session, send_all


class SonMesajlar:
    def __init__(self, adet=4):
        self.adet = adet
        self.messages_history = []

    def set_system_prompt(self, system_prompt):  # her turda çağrılır: eskisinin yerine geçer
        gerisi = [m for m in self.messages_history if m.meta.get("kind") != "prompt"]
        self.messages_history = [Message.of("system", system_prompt, meta={"kind": "prompt"})] + gerisi

    def add(self, message):
        self.messages_history.append(message)
        self.messages_history = self.messages_history[:1] + self.messages_history[1:][-self.adet:]

    def clear_history(self):
        self.messages_history = self.messages_history[:1]


hafiza = SonMesajlar(adet=4)
s = new_session(memory=hafiza)
for r in send_all(s, ["Adım Deniz.", "Kedimin adı Pati.", "Kedimin adı neydi?"], use_rag=False):
    print(r.text if r.ok else r.error_kind)
print("Hafızadaki mesaj sayısı (sistem prompt'u dahil):", len(hafiza.messages_history))
