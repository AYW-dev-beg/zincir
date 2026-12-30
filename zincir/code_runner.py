"""Model kodunu çalıştırma: kod bloğunu ayıkla -> AST denetimi -> çalıştırıcı seçimi (güvene göre) -> onay
(politika) -> çalıştır -> hata varsa modelden düzeltme iste. Ayarlar: cfg.code. Güvenlik: SECURITY.md.

Alt modüller (yalnızca bu modül ve executors kullanır): sandbox, executors, code_check.
Engine yalnızca CodeRunner.run'ı çağırır; modelden düzeltme istemek için ask_fix geri çağırmasını verir.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Callable

from . import sandbox
from . import tracing
from .code_check import check_code
from .context import CallContext, taint
from .events import CodeProposed, CodeResult
from .executors import DockerExecutor, ExecutionResult, LocalExecutor, executor_from_config
from .i18n import t
from .interfaces import Executor, Memory
from .messages import Message, now_str
from .prompts import get_prompt
from .settings import Config


@dataclass
class CodeRun:
    """Modelin ürettiği kodla ilgili tek deneme.

    attempt     : 1 = cevaptaki kod, 2+ = hata sonrası modelin düzeltmesi
    approved    : kod politikası / onay çalıştırmaya izin verdi mi
    success     : None = çalıştırılmadı (onay yok ya da düzeltme yanıtında kod yok)
    source_text : attempt >= 2 için modelin düzeltme yanıtının tamamı (yoksa None)
    """
    attempt: int
    code: str
    approved: bool
    success: bool | None = None
    output: str = ""
    files: list[str] = field(default_factory=list)
    source_text: str | None = None
    executor: str = ""  # kodu çalıştıran çalıştırıcı ("local", "docker"...)
    capabilities: list[str] = field(default_factory=list)  # denetimin çıkardığı yetenekler (file_read, file_write, network)
    blocked_by: str | None = None  # çalıştırılmadıysa neden: "check" | "policy" | "executor"



CODE_POLICIES = ("auto", "ask", "never", "always")


class CodeRunner:
    """Bir oturumun model kodu çalıştırıcısı.

    confirm_code: callable(kod, deneme) -> bool ya da politika adı; None -> cfg.code.policy
    approver    : "ask"/"auto" için onay soran işlev (CLI: console.terminal_approver); yoksa çalıştırılmaz
    executor    : açıkça verilen çalıştırıcı (her zaman kullanılır); None -> cfg.code.executor
    ask_fix     : callable(ctx, mesajlar) -> düzeltme yanıtı (engine verir: modeli "code_fix" akışıyla çağırır)
    """

    def __init__(self, cfg: Config, memory: Memory, emit: Callable[[str, str], None], *,
                 ask_fix: Callable[[CallContext, list], str], confirm_code=None, approver=None,
                 executor: Executor | None = None):
        self.cfg = cfg
        self.memory = memory
        self._emit = emit
        self._ask_fix = ask_fix
        self.confirm_code = confirm_code
        self.approver = approver
        self._executor_obj: Executor | None = executor

    def run(
        self, ctx: CallContext, full_response: str, max_retries: int = 2, _attempt: int = 0, _source=None
    ):
        """Cevaptaki kodu denetim, politika/onay ve çalıştırıcı seçiminden geçirip çalıştırır; her deneme
        ctx.code_runs'a CodeRun olarak eklenir. Denetimden geçmezse ya da çalışırken hata verirse modelden
        düzeltme ister (en fazla max_retries kez). Son çıktıyı (ya da None) döndürür."""
        if not isinstance(full_response, str):
            return None

        blocks = sandbox.python_blocks(full_response)
        if not blocks:
            if _attempt > 0:
                self._emit("warn", t("code.fix_without_code"))
                empty_run = CodeRun(attempt=_attempt + 1, code="", approved=False, source_text=_source)
                ctx.code_runs.append(empty_run)
                ctx.send(CodeResult(empty_run))
            return None

        code = "\n\n".join(blocks)
        run = CodeRun(attempt=_attempt + 1, code=code, approved=False, source_text=_source)
        ctx.code_runs.append(run)
        try:
            report = self._check_code(code)
            run.capabilities = sorted(report.capabilities) if report is not None else []
            ctx.send(CodeProposed(code, _attempt + 1, tuple(run.capabilities)))

            if report is not None and not report.ok:
                helpers = sandbox.PRELUDE_HELPERS if "code_helpers" in (self.cfg.code.prelude or "") else ()
                feedback = report.feedback(self._allowed_imports(), helpers)
                run.blocked_by, run.success, run.output = "check", False, feedback
                self._emit("info", t("code.check_failed", details="; ".join(str(v) for v in report.violations)))
                ctx.send(CodeResult(run))
                self.memory.add(Message.of("system", feedback, time=now_str(), meta={"kind": "code_check", **taint(ctx)}))
                return self._request_code_fix(ctx, max_retries, _attempt)

            executor, reason = self._select_executor(ctx)
            if executor is None:
                run.blocked_by, run.success, run.output = "executor", False, reason
                self._emit("warn", reason)
                ctx.send(CodeResult(run))
                return None

            if not self._confirm_code(code, _attempt + 1, report):
                self._emit("info", t("code.not_run"))
                run.blocked_by = "policy"
                ctx.send(CodeResult(run))
                return None
            run.approved = True

            with tracing.span("zincir.code.execute", {
                "zincir.code.executor": getattr(executor, "name", type(executor).__name__),
                "zincir.code.attempt": _attempt + 1,
                "zincir.code.capabilities": list(run.capabilities),
                "zincir.trusted": ctx.trusted,
            }) as code_span:
                ctx.status("running_code")
                sonuc = self._execute(full_response, executor)
                tracing.set_attributes(code_span, {"zincir.code.success": bool(sonuc.success),
                                                   "zincir.code.duration": sonuc.duration})
            output = sonuc.output
            run.output = str(output)
            run.files = list(sonuc.files)
            run.executor = sonuc.executor
            self._emit("info", t("code.output", output=output))

            self.memory.add(Message.of("system", get_prompt("code_result", output=output), time=now_str(),
                                       meta={"kind": "code_result", **taint(ctx)}))

            # Başarıyı çalıştırıcı bildirir. Hatayı yakalayıp basan kod da düzeltilsin, ama çıktıda geçen "exception:" ya da
            # "Error rate" gibi sözler hata sayılmasın.
            out_lower = str(output).lower()
            has_error = (
                not sonuc.success
                or bool(sonuc.error)
                or "traceback (most recent call last)" in out_lower
                or out_lower.startswith("error:")
            )
            run.success = not has_error
            ctx.send(CodeResult(run))

            if has_error and _attempt < max_retries:
                return self._request_code_fix(ctx, max_retries, _attempt)
            return output
        except Exception as e:
            first_failure = run.success is None
            run.success = False
            run.output = run.output or repr(e)
            self._emit("warn", t("code.run_error", error=repr(e)))
            if first_failure:
                ctx.send(CodeResult(run))
            return None

    def _request_code_fix(self, ctx: CallContext, max_retries: int, _attempt: int):
        """Hata/ret sonrası modelden düzeltilmiş kod ister ve onu da run'dan geçirir."""
        if _attempt >= max_retries or ctx.cancelled():
            return None
        configured_retry = self.cfg.prompts.code_retry
        retry_prompt_text = (
            configured_retry.strip()
            if isinstance(configured_retry, str) and configured_retry.strip()
            else get_prompt("code_retry")
        )
        retry_messages = list(self.memory.messages_history) + [Message.of("system", retry_prompt_text)]
        fix_response = self._ask_fix(ctx, retry_messages)
        if not fix_response:
            return None
        self.memory.add(Message.of("assistant", fix_response, time=now_str(), meta=taint(ctx)))
        return self.run(ctx, fix_response, max_retries=max_retries, _attempt=_attempt + 1, _source=fix_response)

    def _allowed_imports(self) -> frozenset:
        return frozenset(self.cfg.code.allowed_imports)

    def _check_code(self, code: str):
        """AST denetimi (cfg.code.check=False ise None). Güvenlik sınırı değildir; yalnızca reddeder/korumayı artırır."""
        if not self.cfg.code.check:
            return None
        return check_code(code, self._allowed_imports(), self.cfg.code.forbidden_calls)

    def _select_executor(self, ctx: CallContext):
        """(çalıştırıcı, ret_nedeni). Seçim kodun görünüşüne değil, turun güvenilirliğine göre yapılır:
        cfg.code.executor="auto" iken güvenilir tur -> local, güvenilmeyen girdi içeren tur -> docker (yoksa çalıştırma)."""
        if self._executor_obj is not None:
            return self._executor_obj, ""
        kind = str(self.cfg.code.executor or "local").strip().lower()
        if kind != "auto":
            return self._get_executor(), ""
        cache = self.__dict__.setdefault("_auto_executors", {})
        if ctx.trusted:
            if "local" not in cache:
                cache["local"] = LocalExecutor(project_dir=self.cfg.code.project_dir,
                                               allowed_imports=self._allowed_imports())
            return cache["local"], ""
        if "docker" not in cache:
            cache["docker"] = DockerExecutor(image=self.cfg.code.docker_image,
                                             project_dir=self.cfg.code.project_dir)
        docker = cache["docker"]
        if docker.docker_path():
            return docker, ""
        return None, t("code.untrusted_needs_docker")

    def _get_executor(self) -> Executor:
        if self._executor_obj is not None:
            return self._executor_obj
        cache = self.__dict__.setdefault("_auto_executors", {})
        if "configured" not in cache:
            cache["configured"] = executor_from_config(self.cfg.code)
        return cache["configured"]

    def _execute(self, response_text: str, executor: Executor | None = None) -> ExecutionResult:
        """Cevaptaki kodu ayıklar ve (hazırlık koduyla birlikte) çalıştırıcıya verir."""
        prepared = sandbox.extract_and_prepare_code(response_text, prelude=self.cfg.code.prelude)
        if not prepared.get("success"):
            message = str(prepared.get("output", ""))
            return ExecutionResult(False, message, error=message)
        executor = executor or self._get_executor()
        return executor.run(prepared["code"], timeout=float(self.cfg.code.timeout or 10),
                            prelude=prepared.get("prelude", ""))

    def _code_policy(self):
        """Etkin politika: kurucudaki confirm_code (callable ya da ad) > cfg.code.policy."""
        policy = self.confirm_code if self.confirm_code is not None else self.cfg.code.policy
        if callable(policy):
            return policy
        name = str(policy or "auto").strip().lower()
        if name not in CODE_POLICIES:
            self._emit("warn", t("code.unknown_policy", policy=policy, expected=", ".join(CODE_POLICIES)))
            return "never"
        return name

    def _confirm_code(self, code: str, attempt: int, report=None) -> bool:
        """Kodu çalıştırma kararı.

        callable : callable(kod, deneme) -> bool
        "never"  : hiç çalıştırma (kütüphane/arka plan için güvenli varsayılan)
        "always" : sormadan çalıştır (yalnızca güvendiğiniz ortamda; kod yine sandbox'ta çalışır)
        "ask"    : onay işlevine sor (CLI: terminalde gösterip sorar); onay işlevi yoksa çalıştırma
        "auto"   : onay işlevi varsa ve terminal etkileşimliyse "ask", değilse "never"
        Bu modül ekrana bir şey basmaz/girdi okumaz; onay işlevi (approver) dışarıdan verilir.
        """
        policy = self._code_policy()
        if callable(policy):
            try:
                return bool(policy(code, attempt))
            except Exception as err:
                self._emit("warn", t("code.confirm_error", error=repr(err)))
                return False
        if policy == "always":
            needs = set(self.cfg.code.require_approval or ()) & set(report.capabilities if report else ())
            if not needs:
                return True
            if self.approver is None:  # yetenek onay gerektiriyor ama soracak kimse yok
                self._emit("info", t("code.needs_approval", capabilities=", ".join(sorted(needs))))
                return False
            policy = "ask"
        if policy == "never":
            return False
        if self.approver is None:
            self._emit("info", t("code.no_approver", policy=policy))
            return False
        if policy == "auto" and not (sys.stdin and sys.stdin.isatty()):
            self._emit("info", t("code.non_interactive"))
            return False
        try:
            return bool(self.approver(code, attempt))
        except Exception as err:
            self._emit("warn", t("code.approval_error", error=repr(err)))
            return False


__all__ = ["CodeRunner", "CodeRun", "CODE_POLICIES"]
