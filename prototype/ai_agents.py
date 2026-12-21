import os
import re
import json
import time
import sqlite3
import threading
from typing import List, Literal, Optional
import httpx
from dotenv import load_dotenv
from pydantic import BaseModel

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)
load_dotenv(os.path.join(os.path.dirname(BASE_DIR), ".env"), override=False)

GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]
VIDEO_GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]
WEAPON_GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]
PDF_GEMINI_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"]
VALID_RULE_TYPES = ("hse_rule", "sop_rule", "sec_rule", "exception")
VALID_ACTION_POLICIES = ("telegram_escalate", "pending_review", "log_only")
ACTION_LABELS_AR = {
    "telegram_escalate": "تصعيد فوري لتليجرام + تقرير رسمي",
    "pending_review": "تحويل لمراجعة المشرف أولاً",
    "log_only": "توثيق في السجل فقط بدون إنذار",
}
RULE_TYPE_LABELS_AR = {
    "hse_rule": "قانون سلامة مهنية (HSE)",
    "sop_rule": "إجراء تشغيلي قياسي (SOP)",
    "sec_rule": "أمن ومنشآت (SEC)",
    "exception": "استثناء / ذاكرة ذاتية",
}
SEVERITY_AR = {
    "Critical": "حرجة",
    "High": "عالية",
    "Medium": "متوسطة",
    "Low": "منخفضة",
}
REVIEW_STATUS_AR = {
    "auto_dispatched": "تصعيد تلقائي مؤكد",
    "approved": "معتمدة من المشرف",
    "pending_review": "بانتظار مراجعة المشرف",
    "logged_only": "موثّقة في السجل (بدون تصعيد)",
    "dismissed_ai": "مستبعدة (مطابقة للائحة / الذاكرة)",
    "dismissed_human": "مستبعدة بقرار المشرف",
    "none": "قيد المتابعة",
}
_GENAI_CLIENT = None
_TELEGRAM_COOLDOWN_LOCK = threading.Lock()
_TELEGRAM_LAST_SENT = {}
TELEGRAM_COOLDOWN_SEC = 60.0

_AI_STATUS_LOCK = threading.Lock()
LAST_AI_STATUS = {
    "gemini_model_used": "",
    "active_key_label": "",
    "active_keys_count": 0,
    "quota_exhausted": False,
    "last_error": "",
    "last_agent": "",
}


def reset_ai_runtime_status():
    with _AI_STATUS_LOCK:
        LAST_AI_STATUS["gemini_model_used"] = ""
        LAST_AI_STATUS["active_key_label"] = ""
        LAST_AI_STATUS["quota_exhausted"] = False
        LAST_AI_STATUS["last_error"] = ""
        LAST_AI_STATUS["last_agent"] = ""


def get_ai_runtime_status() -> dict:
    with _AI_STATUS_LOCK:
        out = dict(LAST_AI_STATUS)
    out["active_keys_count"] = GEMINI_FAILOVER_MANAGER.key_count()
    return out


class GeminiFailoverManager:
    """Thread-safe multi-key and multi-model round-robin failover manager with per-(key, model) cooldown."""

    def __init__(self, cooldown_sec: float = 20.0, daily_cooldown_sec: float = 120.0, min_key_interval_sec: float = 0.6):
        self.cooldown_sec = float(cooldown_sec)
        self.daily_cooldown_sec = float(daily_cooldown_sec)
        self.min_key_interval_sec = float(min_key_interval_sec)
        self._lock = threading.Lock()
        self._keys: List[str] = []
        self._source_vars_detected: List[str] = []
        self._clients: dict = {}
        self._cooldown_until: dict = {}
        self._last_call_ts_by_key: dict = {}
        self._unavailable_pairs: set = set()
        self._invalid_keys: set = set()
        self._active_key_idx: int = 0
        self.reload_keys()

    def reload_keys(self) -> int:
        parsed: List[str] = []
        sources_found: List[str] = []

        def _add_key(raw_tok: str) -> bool:
            k = (raw_tok or "").strip().strip('"').strip("'").strip()
            if k and k not in parsed:
                parsed.append(k)
                return True
            return False

        raw_list = os.getenv("GEMINI_API_KEYS", "").strip()
        if raw_list:
            added_any = False
            for tok in re.split(r"[,;\r\n]+", raw_list):
                if _add_key(tok):
                    added_any = True
            if added_any:
                sources_found.append("GEMINI_API_KEYS")

        for i in range(1, 11):
            env_name = f"GEMINI_API_KEY_{i}"
            val = os.getenv(env_name, "").strip()
            if val:
                if _add_key(val) or env_name not in sources_found:
                    sources_found.append(env_name)

        single = os.getenv("GEMINI_API_KEY", "").strip()
        if single:
            _add_key(single)
            sources_found.append("GEMINI_API_KEY")

        with self._lock:
            self._source_vars_detected = sources_found
            if parsed != self._keys:
                self._keys = parsed
                self._clients = {}
                self._cooldown_until = {}
                self._last_call_ts_by_key = {}
                self._unavailable_pairs = set()
                self._invalid_keys = set()
                self._active_key_idx = 0
            return len(self._keys)

    def get_diagnostics(self) -> dict:
        now = time.monotonic()
        with self._lock:
            active_cooldowns = sum(1 for until in self._cooldown_until.values() if now < until)
            masked_keys = [
                {
                    "index": i + 1,
                    "masked": (f"****{k[-4:]}" if len(k) >= 4 else "****"),
                    "length": len(k),
                    "invalid": (i in self._invalid_keys),
                }
                for i, k in enumerate(self._keys)
            ]
            return {
                "active_keys_count": len(self._keys),
                "all_unique": (len(self._keys) == len(set(self._keys))),
                "masked_keys": masked_keys,
                "models": list(GEMINI_MODELS),
                "source_vars_detected": list(self._source_vars_detected),
                "cooldown_pairs_count": active_cooldowns,
                "unavailable_pairs_count": len(self._unavailable_pairs),
                "active_key_next_index": ((self._active_key_idx + 1) if self._keys else 0),
            }

    def has_keys(self) -> bool:
        with self._lock:
            return len(self._keys) > 0

    def key_count(self) -> int:
        with self._lock:
            return len(self._keys)

    def owns_client(self, client) -> bool:
        if client is None:
            return False
        with self._lock:
            return any(c is client for c in self._clients.values())

    def _get_client_locked(self, key_idx: int, timeout_ms: int = 20000):
        if genai is None or types is None:
            return None
        if key_idx < 0 or key_idx >= len(self._keys):
            return None
        t_ms = max(5000, int(timeout_ms or 20000))
        cache_key = (key_idx, t_ms)
        c = self._clients.get(cache_key)
        if c is None:
            try:
                http_opts = types.HttpOptions(
                    api_version="v1beta",
                    timeout=t_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),
                )
            except Exception:
                http_opts = types.HttpOptions(api_version="v1beta")
            c = genai.Client(
                api_key=self._keys[key_idx],
                http_options=http_opts,
            )
            self._clients[cache_key] = c
        return c

    def get_active_client(self):
        with self._lock:
            if not self._keys:
                return None
            n = len(self._keys)
            for off in range(n):
                idx = (self._active_key_idx + off) % n
                if idx not in self._invalid_keys:
                    return self._get_client_locked(idx)
            return self._get_client_locked(0)

    def sanitize_error(self, raw_str: str) -> str:
        msg = str(raw_str or "")
        with self._lock:
            keys_copy = list(self._keys)
        for k in keys_copy:
            if k:
                msg = msg.replace(k, "[REDACTED_KEY]")
        msg = re.sub(r"AIza[0-9A-Za-z_\-]{8,}", "[REDACTED_KEY]", msg)
        msg = re.sub(r"AQ\.[0-9A-Za-z_\-\.]{12,}", "[REDACTED_KEY]", msg)
        msg = re.sub(r"(api[_-]?key\s*[=:]\s*)[^\s&\"']+", r"\1[REDACTED_KEY]", msg, flags=re.IGNORECASE)
        return msg

    @staticmethod
    def classify_error(raw_str: str) -> str:
        low = str(raw_str or "").lower()
        if (
            "404" in low
            or "not_found" in low
            or "is not found" in low
            or "not supported for generatecontent" in low
        ):
            return "not_found"
        if (
            "api_key_invalid" in low
            or "api key not valid" in low
            or "401" in low
            or "403" in low
            or "permission_denied" in low
        ):
            return "invalid_key"
        if (
            "429" in low
            or "resource_exhausted" in low
            or "quota" in low
            or "rate limit" in low
            or "503" in low
            or "504" in low
            or "unavailable" in low
            or "high demand" in low
            or "service unavailable" in low
            or "overloaded" in low
            or "timeout" in low
            or "timed out" in low
            or "deadline_exceeded" in low
        ):
            return "quota_or_busy"
        return "other"

    def _get_candidates(self, model_list: List[str], timeout_ms: int = 20000) -> list:
        now = time.monotonic()
        candidates = []
        cooldown_candidates = []
        with self._lock:
            n = len(self._keys)
            if n == 0:
                return []
            expired = [pair for pair, until in self._cooldown_until.items() if now >= until]
            for pair in expired:
                self._cooldown_until.pop(pair, None)

            key_order = [(self._active_key_idx + off) % n for off in range(n)]
            for model_name in model_list:
                for key_idx in key_order:
                    if key_idx in self._invalid_keys:
                        continue
                    pair = (key_idx, model_name)
                    if pair in self._unavailable_pairs:
                        continue
                    client = self._get_client_locked(key_idx, timeout_ms=timeout_ms)
                    if client is None:
                        continue
                    until_ts = self._cooldown_until.get(pair, 0.0)
                    if now < until_ts:
                        cooldown_candidates.append((until_ts, key_idx, model_name, client))
                    else:
                        candidates.append((key_idx, model_name, client))
            if not candidates and cooldown_candidates:
                cooldown_candidates.sort(key=lambda item: item[0])
                candidates = [(k, m, c) for _, k, m, c in cooldown_candidates]
        return candidates

    def _mark_success(self, key_idx: int, model_name: str, agent_name: str):
        with self._lock:
            n = max(1, len(self._keys))
            self._active_key_idx = (key_idx + 1) % n
            self._cooldown_until.pop((key_idx, model_name), None)
            total_k = len(self._keys)
        with _AI_STATUS_LOCK:
            LAST_AI_STATUS["gemini_model_used"] = model_name
            LAST_AI_STATUS["active_key_label"] = f"Key #{key_idx + 1}"
            LAST_AI_STATUS["active_keys_count"] = total_k
            LAST_AI_STATUS["quota_exhausted"] = False
            LAST_AI_STATUS["last_error"] = ""
            LAST_AI_STATUS["last_agent"] = agent_name

    def _mark_failure(self, key_idx: int, model_name: str, err_kind: str, raw_err: str = "") -> float:
        with self._lock:
            pair = (key_idx, model_name)
            applied_cd = 0.0
            if err_kind == "quota_or_busy":
                low_e = str(raw_err or "").lower()
                is_daily = any(
                    tok in low_e
                    for tok in ("per day", "daily", "requestsperday", "limit: 0")
                )
                applied_cd = self.daily_cooldown_sec if is_daily else self.cooldown_sec
                self._cooldown_until[pair] = time.monotonic() + applied_cd
            elif err_kind == "not_found":
                self._unavailable_pairs.add(pair)
            elif err_kind == "invalid_key":
                self._invalid_keys.add(key_idx)
            return applied_cd

    def generate_with_failover(
        self,
        contents,
        config,
        agent_name: str = "Agent",
        models: Optional[List[str]] = None,
        contents_builder=None,
        timeout_ms: int = 20000,
    ):
        model_list = list(models or GEMINI_MODELS)
        candidates = self._get_candidates(model_list, timeout_ms=timeout_ms)
        if not candidates:
            err_msg = "All Gemini API keys and models are currently in cooldown or unavailable."
            with _AI_STATUS_LOCK:
                LAST_AI_STATUS["quota_exhausted"] = True
                LAST_AI_STATUS["last_error"] = err_msg
                LAST_AI_STATUS["last_agent"] = agent_name
            raise RuntimeError(err_msg)

        last_err = None
        saw_quota = False
        last_err_str = ""
        tried_pairs = set()

        for key_idx, model_name, client in candidates:
            pair = (key_idx, model_name)
            if pair in tried_pairs:
                continue
            tried_pairs.add(pair)
            try:
                sleep_needed = 0.0
                with self._lock:
                    prev_ts = self._last_call_ts_by_key.get(key_idx)
                    now_ts = time.monotonic()
                    if prev_ts is not None and (now_ts - prev_ts) < self.min_key_interval_sec:
                        sleep_needed = self.min_key_interval_sec - (now_ts - prev_ts)
                if sleep_needed > 0.0:
                    time.sleep(sleep_needed)
                with self._lock:
                    self._last_call_ts_by_key[key_idx] = time.monotonic()
                payload = contents_builder(key_idx, client) if contents_builder is not None else contents
                resp = client.models.generate_content(
                    model=model_name,
                    contents=payload,
                    config=config,
                )
                self._mark_success(key_idx, model_name, agent_name)
                if len(tried_pairs) > 1:
                    print(f"[{agent_name}] Failover succeeded -> Key #{key_idx + 1} | model={model_name}")
                return resp, model_name
            except Exception as e:
                last_err = e
                safe_raw = self.sanitize_error(str(e))
                err_kind = self.classify_error(safe_raw)
                if err_kind == "quota_or_busy":
                    saw_quota = True
                applied_cd = self._mark_failure(key_idx, model_name, err_kind, raw_err=safe_raw)
                err_line = safe_raw.splitlines()[0][:160] if safe_raw else ""
                last_err_str = f"{type(e).__name__}: {err_line}"
                action_note = (
                    f"cooldown {int(applied_cd)}s"
                    if err_kind == "quota_or_busy"
                    else ("model excluded (404)" if err_kind == "not_found" else "failing over")
                )
                print(
                    f"[{agent_name}] Key #{key_idx + 1} | model={model_name} failed ({action_note}: {last_err_str}), trying next..."
                )

        with _AI_STATUS_LOCK:
            LAST_AI_STATUS["quota_exhausted"] = saw_quota
            LAST_AI_STATUS["last_error"] = last_err_str or "Failover exhausted"
            LAST_AI_STATUS["last_agent"] = agent_name
        if last_err is not None:
            raise last_err
        raise RuntimeError("No available Gemini key/model pair succeeded.")


GEMINI_FAILOVER_MANAGER = GeminiFailoverManager(cooldown_sec=20.0, daily_cooldown_sec=120.0, min_key_interval_sec=0.6)


def get_gemini_keys_diagnostics() -> dict:
    return GEMINI_FAILOVER_MANAGER.get_diagnostics()


def classify_escalation_tier(
    is_real_threat: bool,
    confidence_score: int,
    severity: str,
    is_friendly_or_joking: bool = False,
    is_critical_zone: bool = False,
) -> str:
    if is_critical_zone and is_real_threat:
        return "auto_dispatched"
    if (not is_real_threat) or confidence_score < 60:
        return "dismissed_ai"
    if (60 <= confidence_score < 85) or is_friendly_or_joking:
        return "pending_review"
    if confidence_score >= 85 and is_real_threat and severity in ("High", "Critical"):
        return "auto_dispatched"
    return "pending_review"


def _generate_with_fallback(client, contents, config, agent_name="Agent", models=None, contents_builder=None, timeout_ms: int = 20000):
    model_list = models or GEMINI_MODELS
    if GEMINI_FAILOVER_MANAGER.has_keys() and (client is None or GEMINI_FAILOVER_MANAGER.owns_client(client)):
        return GEMINI_FAILOVER_MANAGER.generate_with_failover(
            contents=contents,
            config=config,
            agent_name=agent_name,
            models=model_list,
            contents_builder=contents_builder,
            timeout_ms=timeout_ms,
        )

    # Direct single-client path (used when tests inject a custom mock client)
    last_err = None
    saw_quota = False
    last_err_str = ""
    for model_name in model_list:
        try:
            payload = contents_builder(0, client) if contents_builder is not None else contents
            resp = client.models.generate_content(
                model=model_name,
                contents=payload,
                config=config,
            )
            with _AI_STATUS_LOCK:
                LAST_AI_STATUS["gemini_model_used"] = model_name
                LAST_AI_STATUS["quota_exhausted"] = False
                LAST_AI_STATUS["last_error"] = ""
                LAST_AI_STATUS["last_agent"] = agent_name
            return resp, model_name
        except Exception as e:
            last_err = e
            safe_raw = GEMINI_FAILOVER_MANAGER.sanitize_error(str(e))
            err_kind = GEMINI_FAILOVER_MANAGER.classify_error(safe_raw)
            if err_kind == "quota_or_busy":
                saw_quota = True
            err_msg = safe_raw.splitlines()[0][:180]
            last_err_str = f"{type(e).__name__}: {err_msg}"
            print(f"[{agent_name}] Model '{model_name}' failed ({last_err_str}), trying next...")
    with _AI_STATUS_LOCK:
        LAST_AI_STATUS["quota_exhausted"] = saw_quota
        LAST_AI_STATUS["last_error"] = last_err_str
        LAST_AI_STATUS["last_agent"] = agent_name
    if last_err is not None:
        raise last_err
    return None, None


class VisionVerificationResult(BaseModel):
    is_real_threat: bool
    confidence_score: int
    is_friendly_or_joking: bool
    is_critical_emergency: bool = False
    emergency_category: Literal["none", "fire_smoke", "workplace_accident", "weapon"] = "none"
    severity: Literal["Low", "Medium", "High", "Critical"]
    incident_type_ar: str
    arabic_summary: str
    recommended_action: str
    matched_rule_id: int = 0
    violated_policy_ar: str = ""
    requested_action_policy: Literal["telegram_escalate", "pending_review", "log_only"] = "telegram_escalate"
    violated_clause_ids: List[int] = []
    violation_title: str = ""
    visual_evidence: str = ""


class InvestigationResult(BaseModel):
    answer: str
    referenced_violation_ids: List[int]


class BehaviorSequenceResult(BaseModel):
    is_real_threat: bool
    confidence_score: int
    is_friendly_or_joking: bool
    crime_category: Literal["shoplifting", "snatch_theft", "violence", "weapon", "crash", "fire", "normal"]
    severity: Literal["Low", "Medium", "High", "Critical"]
    suspect_track_ids: List[int]
    incident_type_ar: str
    arabic_summary: str
    recommended_action: str


class VideoIncidentItem(BaseModel):
    is_real_threat: bool
    is_critical_emergency: bool = False
    crime_category: Literal[
        "fire_smoke",
        "workplace_accident",
        "shoplifting",
        "weapon",
        "violence",
        "snatch_theft",
        "crash",
        "fire",
        "sop_violation",
        "ppe_violation",
        "normal",
    ]
    severity: Literal["Low", "Medium", "High", "Critical"]
    confidence_score: int
    is_friendly_or_joking: bool
    timestamp_sec: float
    suspect_description_ar: str
    incident_type_ar: str
    arabic_summary: str
    recommended_action: str
    matched_rule_id: int = 0
    violated_policy_ar: str = ""
    requested_action_policy: Literal["telegram_escalate", "pending_review", "log_only"] = "telegram_escalate"


class VideoBehaviorAnalysisResult(BaseModel):
    incidents: List[VideoIncidentItem]


class ExtractedRuleItem(BaseModel):
    rule_type: Literal["hse_rule", "sop_rule", "sec_rule", "exception"]
    zone_name: str
    rule_text: str
    action_on_violation: Literal["telegram_escalate", "pending_review", "log_only"]


class ExtractedRulebookResult(BaseModel):
    rules: List[ExtractedRuleItem]


def get_genai_client():
    if genai is None or types is None:
        return None
    if not GEMINI_FAILOVER_MANAGER.has_keys():
        GEMINI_FAILOVER_MANAGER.reload_keys()
    return GEMINI_FAILOVER_MANAGER.get_active_client()


def resolve_abs_path(path_str: str) -> Optional[str]:
    if not path_str:
        return None
    clean = path_str.split("?")[0].strip()
    if not clean:
        return None
    if os.path.isabs(clean) and os.path.exists(clean):
        return clean
    rel = clean.lstrip("/\\")
    candidate = os.path.join(BASE_DIR, rel)
    if os.path.exists(candidate):
        return candidate
    return None


def load_agent_memory_rules(db_path: str = "") -> list:
    target_db = (db_path or "").strip() or os.path.join(BASE_DIR, "security_events.db")
    if not os.path.exists(target_db):
        return []
    try:
        conn = sqlite3.connect(target_db, timeout=15.0)
        conn.row_factory = sqlite3.Row
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='agent_memory'"
        ).fetchone()
        if not tbl:
            conn.close()
            return []
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM agent_memory ORDER BY id DESC"
            ).fetchall()
        ]
        for r in rows:
            r["ref_image_path"] = (r.get("ref_image_path") or "").strip()
            rt = (r.get("rule_type") or "exception").strip()
            r["rule_type"] = rt if rt in VALID_RULE_TYPES else "exception"
            act = (r.get("action_on_violation") or "telegram_escalate").strip()
            r["action_on_violation"] = act if act in VALID_ACTION_POLICIES else "telegram_escalate"
            r["zone_name"] = (r.get("zone_name") or "عام").strip() or "عام"
            r["rule_text"] = (r.get("rule_text") or "").strip()
        conn.close()
        return rows
    except Exception:
        return []


def _format_rulebook_sections(rules: list) -> tuple[str, str]:
    active_rules = [r for r in (rules or []) if r.get("rule_type") in ("hse_rule", "sop_rule", "sec_rule") and r.get("rule_text")]
    exception_rules = [r for r in (rules or []) if r.get("rule_type") == "exception" and r.get("rule_text")]

    if not active_rules:
        active_block = "كتالوج القوانين وإجراءات التشغيل والأمن الملزمة (Active HSE, SOP & SEC Rules):\nلا توجد قواعد إضافية مسجلة في كتالوج القوانين حالياً."
    else:
        a_lines = ["كتالوج القوانين وإجراءات التشغيل والأمن الملزمة (Active HSE, SOP & SEC Rules):"]
        for r in active_rules:
            rid = r.get("id", 0)
            rt_lbl = RULE_TYPE_LABELS_AR.get(r.get("rule_type"), "قانون")
            zname = r.get("zone_name") or "عام"
            rtxt = r.get("rule_text") or ""
            act = r.get("action_on_violation") or "telegram_escalate"
            act_lbl = ACTION_LABELS_AR.get(act, act)
            has_img = " (مرفق صورة مرجعية)" if r.get("ref_image_path") else ""
            a_lines.append(
                f"- [Rule ID #{rid}] ({rt_lbl}) [نطاق: {zname}] {rtxt}{has_img} | الإجراء عند المخالفة: {act} ({act_lbl})"
            )
        active_block = "\n".join(a_lines)

    if not exception_rules:
        exception_block = "ذاكرة الاستثناءات المتعلّمة (Learned Exceptions / Site Memory):\nلا توجد استثناءات متعلّمة مسجلة حالياً."
    else:
        e_lines = ["ذاكرة الاستثناءات المتعلّمة (Learned Exceptions / Site Memory):"]
        for idx, r in enumerate(exception_rules, start=1):
            zname = r.get("zone_name") or "عام"
            rtxt = r.get("rule_text") or ""
            has_img = " (مرفق صورة مرجعية للمقارنة البصرية)" if r.get("ref_image_path") else ""
            e_lines.append(f"{idx}. [نطاق: {zname}] {rtxt}{has_img}")
        exception_block = "\n".join(e_lines)

    return active_block, exception_block


def _format_memory_block(rules: list) -> str:
    active_block, exception_block = _format_rulebook_sections(rules)
    return f"{active_block}\n\n{exception_block}"


def extract_rules_from_pdf(pdf_bytes: bytes) -> dict:
    """Extracts actionable HSE, SOP, and exception rules in Arabic from an uploaded PDF policy manual."""
    if not pdf_bytes:
        return {
            "ok": False,
            "quota_exhausted": False,
            "error_ar": "ملف PDF فارغ.",
            "rules": [],
            "model_used": "",
        }
    if len(pdf_bytes) > 10 * 1024 * 1024:
        return {
            "ok": False,
            "quota_exhausted": False,
            "error_ar": "حجم ملف PDF يتجاوز الحد الأقصى المسموح (10 ميجابايت).",
            "rules": [],
            "model_used": "",
        }

    client = get_genai_client()
    if client is None or types is None:
        return {
            "ok": False,
            "quota_exhausted": False,
            "error_ar": "تعذر الاتصال بمحرك Gemini — تحقق من إعدادات GEMINI_API_KEYS أو GEMINI_API_KEY.",
            "rules": [],
            "model_used": "",
        }

    try:
        prompt = (
            "أنت خبير أنظمة السلامة المهنية وإجراءات التشغيل القياسية الصناعية (HSE & SOP Policy Architect).\n"
            "اقرأ مستند السياسات/اللوائح المرفق (PDF) واستخرج منه جميع القواعد القابلة للمراقبة البصرية أو التشغيلية عبر الكاميرات فقط (أمثلة: ارتداء الخوذة/الفيست/القفازات، خطوات تموين أو فحص المركبات مثل فتح الصندوق الخلفي للسيارة قبل التموين، منع التدخين أو الهاتف بجوار الوقود، حظر دخول مناطق معينة، أو استثناءات التصريح لفرق معينة).\n\n"
            "صنّف كل قاعدة بدقة إلى:\n"
            "1. rule_type:\n"
            "   - 'hse_rule': قوانين السلامة المهنية ومعدات الوقاية والحماية من الحريق والخطر.\n"
            "   - 'sop_rule': إجراءات تشغيلية قياسية (خطوات عمل متسلسلة مثل فحص المركبة/فتح الشنطة قبل التموين، التحقق من الإجراءات).\n"
            "   - 'sec_rule': قواعد الأمن والمنشآت (منع التسلل، السرقة، العبث بالبضائع أو البوابات، حمل الأسلحة أو الدخول غير المصرح).\n"
            "   - 'exception': استثناءات وتصاريح لفرق أو مركبات محددة.\n"
            "2. zone_name: اسم المنطقة أو القسم بالعربية (مثل: منطقة الإنتاج، طلمبات الوقود، المخزن، عام).\n"
            "3. rule_text: نص عربي واضح ومباشر وقابل للتدقيق بالكاميرا.\n"
            "4. action_on_violation:\n"
            "   - 'telegram_escalate': للمخالفات الجسيمة أو خطوات السلامة/التشغيل الحرجة.\n"
            "   - 'pending_review': للمخالفات المتوسطة التي تحتاج مراجعة المشرف.\n"
            "   - 'log_only': للملاحظات التوثيقية فقط.\n\n"
            "أجب بصيغة JSON مطابقة للمخطط فقط وباللغة العربية الفصحى الواضحة."
        )

        response, used_model = _generate_with_fallback(
            client,
            contents=[
                prompt,
                types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExtractedRulebookResult,
                temperature=0.1,
            ),
            agent_name="PDF Policy Importer",
            models=PDF_GEMINI_MODELS,
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            data = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
        else:
            data = json.loads(response.text)

        cleaned = []
        for item in (data.get("rules") or []):
            if not isinstance(item, dict):
                continue
            r_txt = str(item.get("rule_text") or "").strip()
            if not r_txt:
                continue
            r_type = str(item.get("rule_type") or "hse_rule").strip()
            if r_type not in VALID_RULE_TYPES:
                r_type = "hse_rule"
            z_name = str(item.get("zone_name") or "عام").strip() or "عام"
            act = str(item.get("action_on_violation") or "telegram_escalate").strip()
            if act not in VALID_ACTION_POLICIES:
                act = "telegram_escalate"
            cleaned.append({
                "rule_type": r_type,
                "zone_name": z_name,
                "rule_text": r_txt,
                "action_on_violation": act,
            })

        return {
            "ok": True,
            "quota_exhausted": False,
            "error_ar": "",
            "rules": cleaned,
            "model_used": used_model or "",
        }
    except Exception as e:
        raw_err = str(e)
        st = get_ai_runtime_status()
        is_quota = bool(st.get("quota_exhausted")) or ("429" in raw_err) or ("RESOURCE_EXHAUSTED" in raw_err)
        err_msg = (
            "تم بلوغ الحد المجاني لحصة Gemini API (429 RESOURCE_EXHAUSTED) أثناء تحليل ملف PDF — يرجى المحاولة لاحقاً أو استخدام قوالب القطاعات الجاهزة."
            if is_quota
            else f"تعذر استخراج القواعد من ملف PDF: {type(e).__name__}"
        )
        safe_raw_err = GEMINI_FAILOVER_MANAGER.sanitize_error(raw_err)
        print(f"[PDF Policy Importer Error] {type(e).__name__}: {safe_raw_err.splitlines()[0][:180]}")
        return {
            "ok": False,
            "quota_exhausted": is_quota,
            "error_ar": err_msg,
            "rules": [],
            "model_used": "",
        }


def make_short_clause_title(rule_text: str, max_len: int = 52) -> str:
    """Extract a concise Arabic short title from a rulebook clause."""
    txt = str(rule_text or "").strip()
    txt = re.sub(r"^\[Rule\s*ID\s*#\d+\]\s*", "", txt, flags=re.IGNORECASE).strip()
    if not txt:
        return "بند من لائحة السلامة"
    for sep in (":", "—", "–", " - ", "،", "."):
        if sep in txt:
            head = txt.split(sep, 1)[0].strip()
            if 6 <= len(head) <= max_len:
                return head
    if len(txt) <= max_len:
        return txt
    cut = txt[:max_len].rsplit(" ", 1)[0].strip()
    return (cut or txt[:max_len]).rstrip("،.-:") + "…"


def strip_internal_tracking_ids(text: str) -> str:
    """Remove internal tracker & zone ID tokens (e.g. ID_4447, (Z1_4447), [Rule ID #3]) from user-facing Arabic text."""
    txt = str(text or "")
    if not txt:
        return ""
    txt = re.sub(r"\[Rule\s*ID\s*#\d+\]\s*", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*[\(\[]\s*(?:Z\d+(?:_\d+)?|zone[_-]?\d+)\s*[\)\]]", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bZ\d+_\d+\b", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"(?:الشخص|شخص|المعني|العامل)?\s*\(?\s*(?:SUSPECT\s*)?\bID\s*[_#:\-]?\s*\d+\b\s*\)?", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bID_\d+\b", " ", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*[—–\-|]\s*(?=[—–\-|]|$)", " ", txt)
    txt = re.sub(r"^[—–\-|:،\s]+", "", txt)
    txt = re.sub(r"\s{2,}", " ", txt)
    return txt.strip()


_NON_HUMAN_FALSE_POS_TOKENS = (
    "لا يوجد شخص",
    "لا يوجد إنسان",
    "لا يوجد عامل",
    "لا يظهر أي شخص",
    "مجرد ظل",
    "خطأ كشف",
    "صندوق فارغ",
    "عمود",
    "no person",
    "no human",
    "false positive",
    "shadow",
    "empty",
)
_EXCEPTION_MENTION_TOKENS = ("استثناء", "مستثنى", "مسموح", "مصرح", "صورة مرجعية", "زي إداري", "استراحة")
_ZONE_ENTRY_CLAUSE_HINTS = ("مسار", "دخول", "محظور", "رافعات", "وقوف", "نطاق", "ممر", "ممرات", "منطقة", "تقييد")


def _apply_zone_breach_guard(
    is_zone_breach: bool,
    is_threat: bool,
    is_joking: bool,
    conf_score: int,
    sev: str,
    valid_clause_ids: list,
    m_rule_id: int,
    rules_by_id: dict,
    zone_clause_map: dict,
    evidence_text: str = "",
):
    """Ensure geometrically verified human zone breaches are never dropped because secondary clauses were absent."""
    if not is_zone_breach:
        return is_threat, conf_score, sev, valid_clause_ids, m_rule_id

    ev_low = str(evidence_text or "").lower()
    matched_exception = any(
        cid in rules_by_id and rules_by_id[cid].get("rule_type") == "exception"
        for cid in (list(valid_clause_ids or []) + ([m_rule_id] if m_rule_id else []))
    )
    mentions_exception = any(k in ev_low for k in _EXCEPTION_MENTION_TOKENS)
    non_human = any(tok in ev_low for tok in _NON_HUMAN_FALSE_POS_TOKENS)

    if (not is_threat) and (not is_joking) and (not matched_exception) and (not mentions_exception) and (not non_human):
        is_threat = True
        conf_score = max(int(conf_score or 0), 78)
        if sev not in ("High", "Critical"):
            sev = "High"

    if is_threat and zone_clause_map and (not valid_clause_ids):
        chosen_cid = 0
        for cid, meta in zone_clause_map.items():
            txt = f"{meta.get('clause_title', '')} {meta.get('clause_text', '')}"
            if any(h in txt for h in _ZONE_ENTRY_CLAUSE_HINTS):
                chosen_cid = int(cid)
                break
        if chosen_cid <= 0:
            chosen_cid = int(next(iter(zone_clause_map.keys())))
        if chosen_cid > 0:
            valid_clause_ids = [chosen_cid]
            if m_rule_id <= 0 and chosen_cid in rules_by_id:
                m_rule_id = chosen_cid

    return is_threat, conf_score, sev, valid_clause_ids, m_rule_id


def verify_incident_with_vision(
    image_path: str,
    initial_trigger: str,
    context: str = "",
    policy_ar: str = "",
    db_path: str = "",
    is_weapon_check: bool = False,
    zone_clauses: Optional[List[dict]] = None,
    is_zone_breach: bool = False,
) -> dict:
    """Agent 1: Verifies a CCTV incident snapshot against zone-linked clauses, HSE/SOP catalog rules, and exceptions."""
    clean_init_title = strip_internal_tracking_ids(initial_trigger) or "اشتباه مخالفة سلامة مهنية"
    clean_fallback_action = _specific_action_for_violation(clean_init_title, policy_ar)
    fallback = {
        "ai_verified": False,
        "is_real_threat": True,
        "confidence_score": 70,
        "confidence": 70,
        "is_friendly_or_joking": False,
        "is_critical_emergency": False,
        "emergency_category": "none",
        "severity": "Medium",
        "incident_type_ar": clean_init_title,
        "arabic_summary": f"بلاغ مبدئي: {clean_init_title} — تعذر التحقق السحابي حالياً، بانتظار مراجعة المشرف.",
        "recommended_action": clean_fallback_action,
        "matched_rule_id": 0,
        "violated_policy_ar": (policy_ar or "").strip(),
        "requested_action_policy": "telegram_escalate",
        "violated_clause_ids": [],
        "violated_clauses": [],
        "violation_title": clean_init_title,
        "visual_evidence": f"بلاغ مبدئي: {clean_init_title} — بانتظار مراجعة اللقطة.",
    }

    abs_path = resolve_abs_path(image_path)
    client = get_genai_client()
    if not abs_path or client is None or types is None:
        return fallback

    memory_rules = load_agent_memory_rules(db_path)
    rules_by_id = {int(r["id"]): r for r in memory_rules if r.get("id") is not None}
    active_block, exception_block = _format_rulebook_sections(memory_rules)

    normalized_zone_clauses = []
    zone_clause_map = {}
    for idx_zc, zc in enumerate(zone_clauses or [], start=1):
        if not isinstance(zc, dict):
            continue
        raw_cid = zc.get("clause_id")
        try:
            cid = int(raw_cid) if raw_cid is not None else (90000 + idx_zc)
        except Exception:
            cid = 90000 + idx_zc
        ctext = str(zc.get("clause_text") or "").strip()
        if not ctext:
            continue
        ctitle = str(zc.get("clause_title") or "").strip() or make_short_clause_title(ctext)
        cact = str(zc.get("action_on_violation") or "").strip()
        if cact not in VALID_ACTION_POLICIES:
            cact = ""
        entry = {
            "clause_id": cid,
            "clause_title": ctitle,
            "clause_text": ctext,
            "action_on_violation": cact,
        }
        if cid not in zone_clause_map:
            zone_clause_map[cid] = entry
            normalized_zone_clauses.append(entry)

    zone_clauses_block = ""
    if normalized_zone_clauses:
        zc_lines = [
            f"- clause_id={c['clause_id']} | العنوان المختصر: {c['clause_title']} | النص الكامل: {c['clause_text']}"
            for c in normalized_zone_clauses
        ]
        zone_clauses_block = (
            "=== البنود المربوطة بهذه المنطقة فقط (Zone-Linked Clauses) ===\n"
            + "\n".join(zc_lines)
            + "\n"
        )

    policy_text = (policy_ar or "").strip() or "غير محددة — طبق معايير السلامة والأمن القياسية وكتالوج القوانين النشط."
    low_trig = (initial_trigger or "").lower()
    weapon_mode = bool(is_weapon_check) or any(k in low_trig for k in ("سلاح", "weapon", "gun", "pistol", "rifle", "knife", "سكين", "مسدس"))
    models_to_use = WEAPON_GEMINI_MODELS if weapon_mode else GEMINI_MODELS

    weapon_audit_block = ""
    if weapon_mode:
        weapon_audit_block = (
            "=== فحص متشكك وصارم لاشتباه الأسلحة (SKEPTICAL WEAPON AUDIT — ANTI-CONFIRMATION-BIAS) ===\n"
            "Do NOT trust the local detector blindly — it frequently mistakes dark bags, backpacks, purses, phones, wallets, umbrellas, or shadows for firearms.\n"
            "Inspect the person's hands and carried items carefully yourself:\n"
            "- Only set is_real_threat: true (and emergency_category: 'weapon', is_critical_emergency: true) if you can unmistakably identify a REAL firearm (gun/pistol/rifle) or dangerous weapon/knife.\n"
            "- If you see a bag, backpack, handbag/purse, phone, keys, folded clothing, or CANNOT clearly identify an actual firearm/knife, you MUST return is_real_threat: false, confidence_score < 40 (e.g. 15–35), severity: 'Low', violated_clause_ids: [], and clearly explain in visual_evidence and arabic_summary what harmless object the person is actually holding.\n\n"
        )

    zone_breach_audit_block = ""
    if is_zone_breach:
        zone_breach_audit_block = (
            "=== قاعدة حاسمة لمخالفات دخول المناطق المحظورة (GEOMETRICALLY VERIFIED ZONE BREACH) ===\n"
            "- التموقع الهندسي للشخص داخل حدود المضلع المحظور وتجاوز زمن البقاء (`dwell_time`) **مُثبتان مسبقاً حسابياً من إحداثيات الكاميرا**، سواءً ظهرت خطوط المضلع المرسومة في الصورة أو لم تظهر (أو في حال إرسال لقطة قريبة).\n"
            "- دورك هنا محصور في التحقق من الآتي فقط:\n"
            "  1) هل الجسم المرصود هو **إنسان / عامل حقيقي** (وليس ظلاً أو صندوقاً أو عموداً أو خطأ كشف)؟\n"
            "  2) هل ينطبق عليه استثناء صريح من القسم 2 (ذاكرة الموقع / الزي الموحد المصرح به)؟\n"
            "  3) ما هي المخالفات الإضافية المرئية (مثل عدم ارتداء الخوذة أو الفيست العاكس)؟\n"
            "- مهم جداً عند ربط المنطقة بأكثر من بند (مثل بند دخول ممرات الرافعات + بند الهاتف المحمول + بند الخوذة/الفيست): عدم مخالفة البند الثانوي (كعدم وجود هاتف أو عدم وجود عائق) **لا يُبطل أبداً** مخالفة دخول المنطقة! تحقق الشرط الهندسي لدخول المنطقة + وجود إنسان حقيقي يكفي تماماً لتأكيد `is_real_threat: true`.\n"
            "- **تحذير صارم:** يُمنع تماماً رفض مخالفة دخول المنطقة (`is_real_threat: false`) لمجرد عدم وضوح حدود المنطقة المرسومة أو لأن العامل يبدو واقفاً بشكل طبيعي. طالما ظهر إنسان حقيقي ولم ينطبق استثناء موثّق، أعد `is_real_threat: true` وأدرج رقم بند دخول/تقييد المنطقة من (Zone-Linked Clauses) إن وُجد.\n\n"
        )

    try:
        with open(abs_path, "rb") as f:
            img_bytes = f.read()

        prioritized_refs = [r for r in memory_rules if r.get("rule_type") == "exception"] + [
            r for r in memory_rules if r.get("rule_type") != "exception"
        ]
        ref_parts = []
        ref_notes = []
        for r in prioritized_refs:
            if len(ref_parts) >= 2:
                break
            ref_p = resolve_abs_path(r.get("ref_image_path") or "")
            if not ref_p:
                continue
            ext_r = os.path.splitext(ref_p)[1].lower()
            mime_r = {
                ".png": "image/png",
                ".webp": "image/webp",
            }.get(ext_r, "image/jpeg")
            try:
                with open(ref_p, "rb") as rf:
                    r_bytes = rf.read()
                ref_idx = len(ref_parts) + 1
                ref_parts.append(types.Part.from_bytes(data=r_bytes, mime_type=mime_r))
                ref_notes.append(
                    f"الصورة المرجعية رقم {ref_idx} خاصة بـ ({RULE_TYPE_LABELS_AR.get(r.get('rule_type'), 'بند')}): [{r.get('zone_name') or 'عام'}] {r.get('rule_text')}"
                )
            except Exception:
                pass

        visual_ref_block = ""
        if ref_notes:
            visual_ref_block = (
                "\n=== الصور المرجعية المرفقة من ذاكرة الموقع (Visual Reference Memory) ===\n"
                + "\n".join(ref_notes)
                + "\nقارن اللقطة الحية بالصور المرجعية المرفقة؛ إذا تطابق الشخص أو الزي الموحد أو المعدة مع الاستثناء المرجعي المصرح به، عيّن is_real_threat: false و confidence_score < 50 و violated_clause_ids: [] واذكر القاعدة المرجعية في visual_evidence و arabic_summary.\n"
            )

        clean_context = strip_internal_tracking_ids(context or "") or "لا يوجد"
        prompt = (
            "أنت مدقق امتثال السلامة المهنية والتشغيل خبير (Industrial HSE & SOP Compliance Inspector — SafeGuard HSE | رقيب السلامة). "
            "افحص هذه اللقطة بدقة وموضوعية لتقييم الالتزام بمعدات الوقاية الشخصية (خوذة الأمان Hardhat، الفيست العاكس Safety Vest، القفازات)، "
            "ومناطق الآلات والرافعات الشوكية الخطرة، ومؤشرات الحريق/الدخان، والحوادث الحرجة، ولائحة المنطقة.\n"
            f"السبب المبدئي للفحص: {clean_init_title}\n"
            f"السياق الإضافي: {clean_context}\n\n"
            f"{weapon_audit_block}"
            f"{zone_breach_audit_block}"
            f"{zone_clauses_block}"
            "=== ملخص سياسة المنطقة العامة (عند عدم وجود بنود مرقمة) ===\n"
            f"{policy_text}\n\n"
            "قواعد الحكم الصارمة على البنود (STRICT CLAUSE-BY-CLAUSE EVALUATION):\n"
            "- قيّم الصورة بصرامة مقابل البنود المرقمة في قسم (Zone-Linked Clauses) أعلاه.\n"
            "- مهم جداً: لا ترصّ أو تُدرج كل بنود المنطقة! أدرج في `violated_clause_ids` فقط أرقام `clause_id` للبنود التي خالفها الشخص فعلياً وبشكل واضح داخل هذه الصورة.\n"
            "- مثال: إذا كانت المنطقة مربوطة ببندين (بند للخوذة وبند للفيست) والشخص يرتدي الخوذة ولا يرتدي الفيست، أدرج في `violated_clause_ids` رقم بند الفيست فقط!\n"
            "- قاعدة الرفض الصارم: إذا كانت هناك بنود مربوطة بالمنطقة ولم يخالف الشخص أياً منها فعلياً في الصورة (وما لم تكن الحالة دخولاً مُثبتاً لمنطقة محظورة وفق القاعدة الحاسمة أعلاه)، فاجعل `is_real_threat: false` و `violated_clause_ids: []` و `confidence_score < 40` لكي لا تُسجل كمخالفة.\n"
            "- استثناء إلزامي للطوارئ الحرجة (`fire_smoke`, `workplace_accident`, `weapon`): لا ترفض أبداً أي حريق/دخان حقيقي، أو حادث عمل جسدي حرج (سقوط/إغماء/تصادم/إصابة/شجار عنيف)، أو سلاح حقيقي لمجرد عدم ربط بند خاص به في المنطقة — سجله فوراً كطارئ حرج (`is_real_threat: true`, `is_critical_emergency: true`).\n\n"
            f"=== القسم 1 (كتالوج الكل عند الحاجة): {active_block} ===\n\n"
            f"=== القسم 2: {exception_block} ===\n"
            f"{visual_ref_block}"
            "تعليمات الحقول الجديدة والحفاظ على التوافق:\n"
            "- `violated_clause_ids`: قائمة أرقام `clause_id` التي تمت مخالفتها فعلياً في الصورة فقط (أو `[]` إذا لا توجد مخالفة).\n"
            "- `matched_rule_id`: أول رقم بند مخالف فعلياً من القائمة أو `0`.\n"
            "- `violated_policy_ar`: نص البند المخالَف فعلياً فقط (وليس كل بنود المنطقة).\n"
            "- `violation_title`: عنوان قصير وواضح للمخالفة بالعربية (3 إلى 7 كلمات، مثل: «عدم ارتداء السترة العاكسة» أو «دخول ممر الرافعات الشوكية»).\n"
            "- `visual_evidence`: جملة واحدة دقيقة ومباشرة تصف الإثبات المرئي داخل الصورة فقط بدون مقدمات.\n"
            "- `arabic_summary`: نفس الإثبات المرئي الدقيق أو ملخص مختصر في جملة واحدة.\n"
            "- `incident_type_ar`: نفس `violation_title` المختصر.\n"
            "- `recommended_action`: إجراء تصحيحي محدد ومختصر في سطر واحد يناسب المخالفة الفعلية، ويُمنع تماماً تكرار عبارات عامة مثل «مراجعة اللقطة واتخاذ الإجراء التصحيحي فوراً».\n"
            "- يُمنع تماماً كتابة أي رموز تتبع برمجية داخلية مثل `ID_4447` أو `ID #12` أو `[Rule ID #5]` داخل النصوص العربية.\n\n"
            "=== التمييز الحاسم بين الطوارئ الحرجة والمخالفات الروتينية ===\n"
            "- `is_critical_emergency: true` و `emergency_category: 'fire_smoke'` فقط عند حريق/لهب/دخان كثيف/شرر خطير حقيقي.\n"
            "- `is_critical_emergency: true` و `emergency_category: 'workplace_accident'` فقط عند سقوط عامل، إغماء، تصادم مركبة/رافعة، سقوط حمولة ثقيلة، إصابة خطيرة، أو شجار عنيف.\n"
            "- `is_critical_emergency: true` و `emergency_category: 'weapon'` فقط عند وجود سلاح ناري أو أبيض حقيقي واضح.\n"
            "- مخالفات معدات الوقاية (الخوذة/الفيست) أو دخول مناطق التشغيل بدون حادث أو حريق تكون `is_critical_emergency: false` و `emergency_category: 'none'`.\n"
            "- أجب بصيغة JSON مطابقة للمخطط فقط."
        )

        contents_list = [
            prompt,
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
        ] + ref_parts

        response, used_model = _generate_with_fallback(
            client,
            contents=contents_list,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VisionVerificationResult,
                temperature=0.1,
            ),
            agent_name="Vision Agent",
            models=models_to_use,
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            data = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
        else:
            data = json.loads(response.text)

        sev = data.get("severity", "Medium")
        if sev not in ("Low", "Medium", "High", "Critical"):
            sev = "Medium"

        try:
            conf_score = max(0, min(100, int(data.get("confidence_score", 80))))
        except Exception:
            conf_score = 80

        try:
            m_rule_id = int(data.get("matched_rule_id") or 0)
        except Exception:
            m_rule_id = 0

        raw_clause_ids = data.get("violated_clause_ids") or []
        valid_clause_ids = []
        seen_cids = set()
        for raw_cid in raw_clause_ids:
            try:
                cid = int(raw_cid)
            except Exception:
                continue
            if cid <= 0 or cid in seen_cids:
                continue
            if zone_clause_map:
                if cid in zone_clause_map:
                    seen_cids.add(cid)
                    valid_clause_ids.append(cid)
            elif cid in rules_by_id:
                seen_cids.add(cid)
                valid_clause_ids.append(cid)

        if not valid_clause_ids and m_rule_id > 0:
            if (zone_clause_map and m_rule_id in zone_clause_map) or (not zone_clause_map and m_rule_id in rules_by_id):
                valid_clause_ids = [m_rule_id]

        if valid_clause_ids:
            for cid in valid_clause_ids:
                if cid in rules_by_id:
                    m_rule_id = cid
                    break
            else:
                if m_rule_id not in zone_clause_map and m_rule_id not in rules_by_id:
                    m_rule_id = 0
        elif m_rule_id not in rules_by_id:
            m_rule_id = 0

        req_act = str(data.get("requested_action_policy") or "telegram_escalate").strip()
        if req_act not in VALID_ACTION_POLICIES:
            req_act = "telegram_escalate"

        is_threat = bool(data.get("is_real_threat", True))
        is_joking = bool(data.get("is_friendly_or_joking", False))
        em_cat = str(data.get("emergency_category") or "none").strip()
        if em_cat not in ("none", "fire_smoke", "workplace_accident", "weapon"):
            em_cat = "none"
        is_crit = bool(data.get("is_critical_emergency", False))

        v_title = strip_internal_tracking_ids(data.get("violation_title") or data.get("incident_type_ar") or clean_init_title) or clean_init_title
        v_evidence = strip_internal_tracking_ids(data.get("visual_evidence") or data.get("arabic_summary") or fallback["arabic_summary"]) or fallback["arabic_summary"]
        ar_sum_txt = strip_internal_tracking_ids(data.get("arabic_summary") or v_evidence) or v_evidence
        inc_type_txt = strip_internal_tracking_ids(data.get("incident_type_ar") or v_title) or v_title

        is_threat, conf_score, sev, valid_clause_ids, m_rule_id = _apply_zone_breach_guard(
            is_zone_breach=is_zone_breach,
            is_threat=is_threat,
            is_joking=is_joking,
            conf_score=conf_score,
            sev=sev,
            valid_clause_ids=valid_clause_ids,
            m_rule_id=m_rule_id,
            rules_by_id=rules_by_id,
            zone_clause_map=zone_clause_map,
            evidence_text=f"{v_title} {v_evidence} {ar_sum_txt}",
        )

        if not is_threat:
            is_crit = False
            em_cat = "none"
            valid_clause_ids = []
        else:
            if weapon_mode or em_cat == "weapon":
                em_cat = "weapon"
                is_crit = True
            elif em_cat in ("fire_smoke", "workplace_accident"):
                is_crit = True
            elif is_crit and em_cat == "none":
                combined_low = f"{clean_init_title} {v_title} {ar_sum_txt}".lower()
                if any(k in combined_low for k in ("حريق", "دخان", "لهب", "fire", "smoke")):
                    em_cat = "fire_smoke"
                elif any(k in combined_low for k in ("سلاح", "مسدس", "بندقية", "سكين", "weapon", "gun", "knife")):
                    em_cat = "weapon"
                else:
                    em_cat = "workplace_accident"
            elif conf_score >= 85 and any(k in low_trig for k in ("حريق", "لهب", "fire")):
                is_crit = True
                em_cat = "fire_smoke"

        is_emergency_exception = is_crit or (em_cat in ("fire_smoke", "workplace_accident", "weapon"))

        # Strict zone-clause compliance guard: reject if zone clauses exist and NONE were violated (except emergencies & verified zone breaches)
        if zone_clause_map and is_threat and (not valid_clause_ids) and (not is_emergency_exception) and (not is_zone_breach):
            is_threat = False
            conf_score = min(conf_score, 35)
            sev = "Low"
            is_crit = False
            em_cat = "none"

        violated_clauses_meta = []
        viol_pol_parts = []
        if is_threat:
            esc_rank = {"telegram_escalate": 3, "pending_review": 2, "log_only": 1}
            matched_actions = []
            for cid in valid_clause_ids:
                c_obj = zone_clause_map.get(cid)
                if not c_obj and cid in rules_by_id:
                    r_db = rules_by_id[cid]
                    c_obj = {
                        "clause_id": cid,
                        "clause_title": make_short_clause_title(r_db.get("rule_text") or ""),
                        "clause_text": str(r_db.get("rule_text") or "").strip(),
                        "action_on_violation": r_db.get("action_on_violation") or "telegram_escalate",
                    }
                if c_obj:
                    violated_clauses_meta.append({
                        "clause_id": int(c_obj["clause_id"]),
                        "clause_title": c_obj["clause_title"],
                        "clause_text": c_obj["clause_text"],
                    })
                    viol_pol_parts.append(c_obj["clause_text"])
                    if c_obj.get("action_on_violation") in VALID_ACTION_POLICIES:
                        matched_actions.append(c_obj["action_on_violation"])
            if matched_actions:
                req_act = max(matched_actions, key=lambda x: esc_rank.get(x, 0))
            elif m_rule_id in rules_by_id and rules_by_id[m_rule_id].get("rule_type") in ("hse_rule", "sop_rule", "sec_rule"):
                req_act = rules_by_id[m_rule_id]["action_on_violation"]

        if not is_threat:
            viol_pol = ""
            violated_clauses_meta = []
            valid_clause_ids = []
        elif viol_pol_parts:
            viol_pol = " | ".join(viol_pol_parts)
        else:
            raw_pol = strip_internal_tracking_ids(data.get("violated_policy_ar") or "")
            if is_emergency_exception:
                viol_pol = raw_pol or (policy_ar or "").strip() or v_title
            else:
                viol_pol = raw_pol or ((policy_ar or "").strip() if not zone_clause_map else "")

        raw_rec_act = strip_internal_tracking_ids(data.get("recommended_action") or "")
        if is_threat:
            rec_action_clean = _specific_action_for_violation(
                f"{v_title} {v_evidence}",
                viol_pol,
                "",
                raw_rec_act,
                category=em_cat,
            )
        else:
            rec_action_clean = raw_rec_act or "لا يلزم إجراء — الحالة مطابقة لاشتراطات المنطقة."

        return {
            "ai_verified": True,
            "is_real_threat": is_threat,
            "confidence_score": conf_score,
            "confidence": conf_score,
            "is_friendly_or_joking": is_joking,
            "is_critical_emergency": is_crit,
            "emergency_category": em_cat,
            "severity": sev,
            "incident_type_ar": inc_type_txt,
            "arabic_summary": ar_sum_txt,
            "recommended_action": rec_action_clean,
            "matched_rule_id": m_rule_id,
            "violated_policy_ar": viol_pol,
            "requested_action_policy": req_act,
            "violated_clause_ids": valid_clause_ids,
            "violated_clauses": violated_clauses_meta,
            "violation_title": v_title,
            "visual_evidence": v_evidence,
        }
    except Exception as e:
        print(f"[Vision Agent Error] {type(e).__name__}: {e}")
        return fallback


def dispatch_telegram_alert(
    image_path: str,
    severity: str,
    incident_type_ar: str,
    arabic_summary: str,
    recommended_action: str,
    time_sec: float,
    camera_id: str = "Cam_01_Main",
    force: bool = False,
    violated_policy_ar: str = "",
    source_type: str = "",
    item_id: str = "",
    zone_name: str = "",
    review_status: str = "auto_dispatched",
    is_critical_emergency: bool = False,
) -> bool:
    """Agent 2: Dispatches formatted HSE/SOP compliance violation reports with snapshot and inline buttons to Telegram."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[Telegram Dispatch] Skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not configured.")
        return False

    cooldown_key = (str(camera_id), str(incident_type_ar).strip())
    if not force:
        with _TELEGRAM_COOLDOWN_LOCK:
            last_ts = _TELEGRAM_LAST_SENT.get(cooldown_key)
            if last_ts is not None and (time.monotonic() - last_ts) < TELEGRAM_COOLDOWN_SEC:
                print(f"[Telegram Cooldown Skipped] ({camera_id}, {incident_type_ar})")
                return False

    sev_ar = SEVERITY_AR.get(severity, "عالية")
    rev_ar = REVIEW_STATUS_AR.get(review_status or "auto_dispatched", "تصعيد تلقائي مؤكد")
    zone_disp = (zone_name or "").strip() or camera_id
    report_id = f"#{item_id}" if str(item_id or "").strip() else f"#{int(time.time()) % 10000}"
    policy_disp = (violated_policy_ar or "").strip() or (incident_type_ar or "مخالفة لائحة السلامة المهنية")
    hdr_title = (
        "🚨 بلاغ طوارئ وحادث عمل حرج — SafeGuard HSE"
        if is_critical_emergency
        else "📋 تقرير مخالفة سلامة وتشغيل — SafeGuard HSE"
    )

    caption = (
        f"{hdr_title}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🆔 رقم البلاغ: {report_id}\n"
        f"🕒 التوقيت: {time_sec} ثانية (الكاميرا: {camera_id})\n"
        f"📍 المنطقة: {zone_disp} (مستوى الخطورة: {sev_ar})\n"
        f"📜 البند المخالف من اللائحة: {policy_disp}\n"
        f"🔍 ملخص المعاينة البصرية (AI): {arabic_summary}\n"
        f"⚖️ الإجراء المتخذ / التوصية: {recommended_action}\n"
        f"📌 حالة المراجعة: {rev_ar}\n"
        f"━━━━━━━━━━━━━━━━━━━━"
    )[:1000]

    reply_markup_json = None
    src_clean = (source_type or "").strip()
    id_clean = str(item_id or "").strip()
    if src_clean and id_clean:
        reply_markup_json = json.dumps({
            "inline_keyboard": [
                [
                    {"text": "✅ تأكيد وتصعيد المخالفة", "callback_data": f"confirm:{src_clean}:{id_clean}"},
                    {"text": "❌ استبعاد (تعلّم في الذاكرة)", "callback_data": f"dismiss:{src_clean}:{id_clean}"},
                ],
                [
                    {"text": "📋 تقرير المخالفة الرسمي", "callback_data": f"report:{src_clean}:{id_clean}"},
                ],
            ]
        }, ensure_ascii=False)

    abs_path = resolve_abs_path(image_path)
    base_url = f"https://api.telegram.org/bot{token}"

    try:
        with httpx.Client(timeout=20.0) as client:
            if abs_path:
                data_form = {"chat_id": chat_id, "caption": caption}
                if reply_markup_json:
                    data_form["reply_markup"] = reply_markup_json
                with open(abs_path, "rb") as img_file:
                    resp = client.post(
                        f"{base_url}/sendPhoto",
                        data=data_form,
                        files={"photo": ("incident.jpg", img_file, "image/jpeg")},
                    )
            else:
                data_form = {"chat_id": chat_id, "text": caption}
                if reply_markup_json:
                    data_form["reply_markup"] = reply_markup_json
                resp = client.post(
                    f"{base_url}/sendMessage",
                    data=data_form,
                )
            if resp.status_code == 200:
                payload = resp.json()
                if payload.get("ok"):
                    with _TELEGRAM_COOLDOWN_LOCK:
                        _TELEGRAM_LAST_SENT[cooldown_key] = time.monotonic()
                    print(f"[Telegram Dispatch] Sent alert ({severity}) for {camera_id} at {time_sec}s.")
                    return True
                err_desc = payload.get("description", "Unknown Telegram error")
                print(f"[Telegram Dispatch Error] HTTP 200 ok=false: {err_desc}")
                return False
            try:
                err_desc = resp.json().get("description", resp.text[:200])
            except Exception:
                err_desc = resp.text[:200]
            print(f"[Telegram Dispatch Error] HTTP {resp.status_code}: {err_desc}")
            return False
    except Exception as e:
        print(f"[Telegram Dispatch Exception] {type(e).__name__}")
        return False


def send_telegram_system_notice(text: str) -> bool:
    """Sends a text-only emergency/IoT notification to the configured Telegram chat."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return False
    base_url = f"https://api.telegram.org/bot{token}"
    return _tg_send_message(base_url, chat_id, text)


def analyze_behavior_sequence(
    grid_image_path: str,
    track_ids_present: List[int],
    scene_context: str = ""
) -> dict:
    """Agent 4 (Temporal Vision): Inspects a 2x2 sequential storyboard grid to detect shoplifting & actions."""
    fallback = {
        "ai_verified": False,
        "is_real_threat": False,
        "confidence_score": 0,
        "is_friendly_or_joking": False,
        "crime_category": "normal",
        "severity": "Low",
        "suspect_track_ids": [],
        "incident_type_ar": "سلوك طبيعي",
        "arabic_summary": "لم يتم التحقق من وجود سلوك إجرامي مؤكد.",
        "recommended_action": "استمرار المراقبة الاعتيادية."
    }

    abs_path = resolve_abs_path(grid_image_path)
    client = get_genai_client()
    if not abs_path or client is None or types is None:
        return fallback

    ids_str = ", ".join(str(x) for x in track_ids_present) if track_ids_present else "غير محدد"

    try:
        with open(abs_path, "rb") as f:
            img_bytes = f.read()

        prompt = (
            "أنت محلل أمني خبير في قراءة تسلسل الحركة عبر الزمن لكاميرات المراقبة (CCTV Behavioral Analyst).\n"
            "هذه الصورة عبارة عن شبكة متسلسلة زمنياً (2x2 Storyboard): الإطار 1 (أعلى اليسار) -> الإطار 2 (أعلى اليمين) -> الإطار 3 (أسفل اليسار) -> الإطار 4 (أسفل اليمين).\n"
            f"معرفات الأشخاص الظاهرين فوق رؤوسهم (ID:<number>): [{ids_str}]\n"
            f"سياق المشهد: {scene_context or 'كاميرا مراقبة عامة'}\n\n"
            "التعليمات الصارمة:\n"
            "Inspect the 4 sequential CCTV frames in order (Frame 1 -> 2 -> 3 -> 4). "
            "Look specifically for shoplifting (taking an item from a shelf and concealing it in a pocket, bag, or under clothing), "
            "bag snatching, physical fights/violence, visible weapons, real vehicle crashes, or fire.\n"
            "POST-ACTION CONTEXT CHECK (especially Frames 3 & 4): Carefully inspect the reaction after any contact or item exchange. "
            "If participants appear calm, smiling, walking together normally afterward, or playfully interacting (joking between friends) with no distress, flight, or struggle, "
            "you MUST set is_friendly_or_joking=true and set confidence_score below 70 (< 70) so playful interactions never trigger false emergency dispatches.\n"
            "Do NOT accuse normal shoppers browsing shelves, normal pedestrians walking, or normal motorcycle riders/vehicles passing by.\n"
            "If a real high-certainty crime is visible, set is_real_threat=true, is_friendly_or_joking=false, confidence_score >= 85, choose the exact crime_category, and identify the exact ID:<number> label(s) in suspect_track_ids.\n"
            "If nothing criminal happens across the 4 frames, set is_real_threat=false, crime_category='normal', confidence_score < 50, and suspect_track_ids=[].\n"
            "أجب بصيغة JSON مطابقة للمخطط فقط وبأسلوب عربي واضح ودقيق."
        )

        response, used_model = _generate_with_fallback(
            client,
            contents=[
                prompt,
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=BehaviorSequenceResult,
                temperature=0.1,
            ),
            agent_name="Behavior Sequence Agent",
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            data = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
        else:
            data = json.loads(response.text)

        cat = data.get("crime_category", "normal")
        if cat not in ("shoplifting", "snatch_theft", "violence", "weapon", "crash", "fire", "normal"):
            cat = "normal"

        sev = data.get("severity", "Medium")
        if sev not in ("Low", "Medium", "High", "Critical"):
            sev = "Medium"

        try:
            conf_score = max(0, min(100, int(data.get("confidence_score", 70))))
        except Exception:
            conf_score = 70

        friendly = bool(data.get("is_friendly_or_joking", False))
        if friendly and conf_score >= 70:
            conf_score = 65

        is_threat = bool(data.get("is_real_threat", False)) and (cat != "normal")

        valid_id_set = set(int(x) for x in track_ids_present) if track_ids_present else None
        suspects = []
        for raw_id in data.get("suspect_track_ids", []):
            try:
                tid = int(raw_id)
                if valid_id_set is None or tid in valid_id_set:
                    if tid not in suspects:
                        suspects.append(tid)
            except Exception:
                pass

        return {
            "ai_verified": True,
            "is_real_threat": is_threat,
            "confidence_score": conf_score,
            "is_friendly_or_joking": friendly,
            "crime_category": cat,
            "severity": sev,
            "suspect_track_ids": suspects,
            "incident_type_ar": str(data.get("incident_type_ar") or ("اشتباه سلوكي" if is_threat else "سلوك طبيعي")),
            "arabic_summary": str(data.get("arabic_summary") or fallback["arabic_summary"]),
            "recommended_action": str(data.get("recommended_action") or fallback["recommended_action"]),
        }
    except Exception as e:
        print(f"[Behavior Sequence Error] {type(e).__name__}: {str(e).splitlines()[0][:180]}")
        return fallback


GLOBAL_SCOPE_ZONE_NAMES = (
    "",
    "عام",
    "كافة المناطق",
    "جميع المناطق",
    "الكل",
    "الموقع العام",
    "نطاق الكاميرا العام",
    "المشهد العام",
    "global",
    "all",
    "all zones",
)
GLOBAL_LIFE_SAFETY_KEYWORDS = (
    "حريق",
    "دخان",
    "نار",
    "لهب",
    "سقوط",
    "إغماء",
    "اغماء",
    "تصادم",
    "حمولة ثقيلة",
    "طوارئ",
    "إخلاء",
    "اخلاء",
    "fire",
    "smoke",
    "fall",
    "faint",
    "collision",
    "emergency",
)


def is_global_zone_scope(zone_name: str) -> bool:
    """Return True when a rule targets the general/all-camera scope without specific zones."""
    z_norm = (zone_name or "").strip().lower()
    if z_norm in GLOBAL_SCOPE_ZONE_NAMES:
        return True
    return ("كافة المناطق" in z_norm) or ("جميع المناطق" in z_norm)


def is_global_life_safety_rule(rule: dict) -> bool:
    """Return True if rule is an active non-exception global emergency life-safety clause."""
    if not isinstance(rule, dict):
        return False
    if rule.get("rule_type") == "exception":
        return False
    if not is_global_zone_scope(rule.get("zone_name") or ""):
        return False
    r_text = (rule.get("rule_text") or "").lower()
    return any(kw in r_text for kw in GLOBAL_LIFE_SAFETY_KEYWORDS)


def extract_global_life_safety_rules(rules_source) -> list:
    """Collect active global life-safety rules from a list of rules or a rules_map dict."""
    if isinstance(rules_source, dict):
        items = list(rules_source.values())
    elif isinstance(rules_source, (list, tuple)):
        items = list(rules_source)
    else:
        items = []
    matched = [r for r in items if is_global_life_safety_rule(r)]
    return sorted(matched, key=lambda r: int(r.get("id") or 0))


def _match_global_life_safety_rule(incident_text: str, crime_category: str, global_rules: list) -> Optional[dict]:
    """Match an emergency incident to the closest global life-safety rule when matched_rule_id is unset."""
    if not global_rules:
        return None
    low = f"{incident_text or ''} {crime_category or ''}".lower()
    is_fire = crime_category in ("fire_smoke", "fire") or any(k in low for k in ("حريق", "دخان", "نار", "لهب", "fire", "smoke"))
    is_fall = any(k in low for k in ("سقوط", "إغماء", "اغماء", "انهيار", "fall", "faint", "collaps"))
    is_collision = any(k in low for k in ("تصادم", "اصطدام", "حمولة ثقيلة", "رافعة", "collision", "forklift", "cargo"))

    best_rule = None
    best_score = 0
    for r in global_rules:
        rt = (r.get("rule_text") or "").lower()
        score = 0
        if is_fire and any(k in rt for k in ("حريق", "دخان", "نار", "لهب", "fire", "smoke")):
            score += 4
        if is_fall and any(k in rt for k in ("سقوط", "إغماء", "اغماء", "fall", "faint")):
            score += 4
        if is_collision and any(k in rt for k in ("تصادم", "حمولة ثقيلة", "collision")):
            score += 4
        if score == 0 and any(k in rt for k in ("طوارئ", "إخلاء", "اخلاء", "emergency")):
            score += 1
        if score > best_score:
            best_score = score
            best_rule = r
    return best_rule or global_rules[0]


def analyze_video_behavior(
    video_path: str,
    duration_sec: float,
    scene_context: str = "",
    db_path: str = "",
    global_emergency_rules: Optional[list] = None,
) -> dict:
    """Agent 4 (Full Video API): Uploads/passes the full CCTV video to Gemini Video API to detect crimes and timestamps."""
    abs_path = video_path if (video_path and os.path.exists(video_path)) else resolve_abs_path(video_path)
    client = get_genai_client()
    if not abs_path or client is None or types is None:
        return {
            "ai_verified": False,
            "model_used": "",
            "quota_exhausted": False,
            "error": "Gemini client or video file unavailable",
            "incidents": [],
        }

    ext = os.path.splitext(abs_path)[1].lower()
    mime_map = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
        ".mkv": "video/x-matroska",
    }
    mime_type = mime_map.get(ext, "video/mp4")
    file_size = os.path.getsize(abs_path)
    dur_val = max(0.0, float(duration_sec or 0.0))
    memory_rules = load_agent_memory_rules(db_path)
    rules_by_id = {int(r["id"]): r for r in memory_rules if r.get("id") is not None}
    global_ls_rules = (
        list(global_emergency_rules)
        if global_emergency_rules is not None
        else extract_global_life_safety_rules(memory_rules)
    )
    for gr in global_ls_rules:
        if isinstance(gr, dict) and gr.get("id") is not None:
            rules_by_id.setdefault(int(gr["id"]), gr)
    global_ls_ids = {int(r["id"]) for r in global_ls_rules if isinstance(r, dict) and r.get("id") is not None}

    if global_ls_rules:
        gls_lines = [
            f"- [بند طوارئ عام #{int(r.get('id') or 0)} | النطاق: عام | الإجراء: {r.get('action_on_violation', 'telegram_escalate')}] {r.get('rule_text', '')}"
            for r in global_ls_rules
        ]
        global_ls_block = (
            "طبقة الطوارئ الحرجة الشاملة 24/7 (تُفحص إلزامياً على كامل الكادر حتى لو لم تُرسم أي مناطق):\n"
            + "\n".join(gls_lines)
        )
    else:
        global_ls_block = (
            "طبقة الطوارئ الحرجة الشاملة 24/7 (تُفحص إلزامياً على كامل الكادر حتى لو لم تُرسم أي مناطق):\n"
            "- راقب كامل الكادر دائماً لرصد أي حريق، دخان، نار، لهب، سقوط عامل، إغماء، تصادم مركبات/رافعات، سقوط حمولة ثقيلة، أو حالة طوارئ وإخلاء."
        )
    active_block, exception_block = _format_rulebook_sections(memory_rules)

    uploaded_files_by_key = {}
    try:
        video_part = None
        if file_size <= 15 * 1024 * 1024:
            with open(abs_path, "rb") as f:
                video_bytes = f.read()
            video_part = types.Part.from_bytes(data=video_bytes, mime_type=mime_type)

        def _upload_video_for_client(key_idx: int, key_client):
            if key_idx in uploaded_files_by_key:
                return uploaded_files_by_key[key_idx]
            uf = key_client.files.upload(file=abs_path)
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                state_obj = getattr(uf, "state", None)
                state_name = getattr(state_obj, "name", str(state_obj or "")).upper()
                if state_name == "ACTIVE":
                    break
                if state_name == "FAILED":
                    raise RuntimeError("Gemini Files API failed to process uploaded video.")
                time.sleep(2.0)
                uf = key_client.files.get(name=uf.name)
            state_obj = getattr(uf, "state", None)
            state_name = getattr(state_obj, "name", str(state_obj or "")).upper()
            if state_name != "ACTIVE":
                raise TimeoutError("Timed out waiting for Gemini Files API video processing.")
            uploaded_files_by_key[key_idx] = (key_client, uf)
            return key_client, uf

        prompt = (
            "أنت مدقق امتثال السلامة المهنية والتشغيل (Industrial HSE & SOP Compliance Inspector — SafeGuard HSE | رقيب السلامة).\n"
            f"مدة الفيديو الكاملة: {dur_val:.2f} ثانية.\n"
            f"سياق المشهد: {scene_context or 'كاميرا مراقبة صناعية / مستودع / محطة وقود'}\n\n"
            f"=== القسم 0: {global_ls_block} ===\n\n"
            f"=== القسم 1: {active_block} ===\n\n"
            f"=== القسم 2: {exception_block} ===\n\n"
            "شاهد الفيديو الكامل من البداية إلى النهاية بدقة وزمنياً عبر تسلسل الأحداث وحدد أي طوارئ وحوادث عمل حرجة (القسم 0) أو مخالفات للسلامة المهنية (PPE/HSE) أو مخالفات لإجراءات التشغيل القياسية (SOP) وتوقيتها بالثانية (timestamp_sec).\n"
            "عند رصد أي حالة طوارئ حرجة من القسم 0 (حريق، دخان، نار، لهب، سقوط، إغماء، تصادم، حمولة ثقيلة، طوارئ، إخلاء) في أي مكان من الكادر حتى مع عدم وجود مناطق مرسومة، يجب ضبط is_critical_emergency: true و severity: 'Critical' وربط matched_rule_id برقم البند العام المطابق.\n"
            "Watch the full video timeline for real workplace accidents & physical emergencies (worker falling/collapsing, forklift or vehicle collision, falling heavy cargo/racks, visible fire/smoke, severe injury or physical assault). If detected, set is_critical_emergency: true, crime_category to 'fire_smoke' or 'workplace_accident', record the exact timestamp_sec, and write a precise chronological Arabic forensic summary suitable for immediate official investigation without manual CCTV scrubbing.\n"
            "Routine PPE/vest/helmet/zone violations (ppe_violation, sop_violation) MUST have is_critical_emergency: false.\n\n"
            "ابحث تحديداً عن:\n"
            "1. طوارئ الحريق والدخان (fire_smoke): حريق أو لهب أو دخان كثيف أو شرر خطير (is_critical_emergency: true).\n"
            "2. حوادث العمل الحرجة (workplace_accident): سقوط عامل أو إغماء/انهيار، تصادم رافعة شوكية أو مركبة، سقوط حمولة ثقيلة أو رفوف، إصابة خطيرة، أو شجار/اعتداء عنيف (is_critical_emergency: true).\n"
            "3. مخالفات إجراءات التشغيل القياسية متعددة الخطوات (sop_violation) المذكورة في القسم 1 أعلاه — مثل بدء عامل محطة الوقود/الغاز بتموين المركبة دون فحص وفتح صندوق السيارة الخلفي (الشنطة) أولاً، أو تجاوز خطوة فحص/سلامة إلزامية (is_critical_emergency: false).\n"
            "4. مخالفات معدات السلامة الروتينية (ppe_violation): عدم ارتداء خوذة أمان أو فيست عاكس في مناطق العمل، أو التدخين/استخدام الهاتف بجوار طلمبات الوقود، أو الاقتراب من الماكينات بدون حادث فعلي (is_critical_emergency: false).\n"
            "5. اختلاس بضائع/معدات من المخزن (shoplifting)، خطف (snatch_theft)، أو حيازة أداة خطرة/سلاح ظاهر (weapon).\n\n"
            "قواعد حاسمة للمطابقة وأسلوب الصياغة:\n"
            "- اكتب incident_type_ar و arabic_summary و recommended_action بأسلوب مدقق سلامة وتشغيل رسمي مستخدماً مصطلحات مثل: «مخالفة لائحة السلامة»، «مخالفة إجراء تشغيلي»، «عدم الالتزام بمعدات الوقاية»، و«إجراء تصحيحي».\n"
            "- عند رصد أي مخالفة لبند محدد في القسم 1 أعلاه، ضع رقمه الصحيح في matched_rule_id، وانسخ نص البند المخالف في violated_policy_ar، وضع action_on_violation المطابق له في requested_action_policy، واختر crime_category='sop_violation' لمخالفات إجراءات التشغيل أو 'ppe_violation' لمخالفات السلامة.\n"
            "- راجع القسم 2 (ذاكرة الاستثناءات المتعلّمة) قبل تسجيل أي مخالفة — إذا تطابق المشهد مع استثناء مصرح به فلا تسجّل مخالفة.\n"
            "- صف العامل أو الشخص المعني بدقة بالعربية في suspect_description_ar (مثلاً: عامل يرتدي زي المحطة بجانب طلمبة الغاز).\n"
            "- فحص ما بعد الفعل (Post-Action Context): إذا بدا الأشخاص هادئين أو يبتسمون أو يتفاعلون بشكل ودي طبيعي (ولم يخالفوا بند SOP/HSE في القسم 1)، اجعل is_friendly_or_joking=true واجعل confidence_score أقل من 70 (< 70).\n"
            "- لا تسجّل مخالفة ضد العاملين الملتزمين أو المارة والمركبات العابرة ما لم يرتكبوا مخالفة حقيقية.\n"
            "- إذا كان الفيديو متوافقاً مع اللوائح ولا يحتوي على أي مخالفة، أرجع قائمة فارغة: incidents = [].\n"
            "- تأكد أن timestamp_sec يقع بين 0 ومدة الفيديو، وأجب بصيغة JSON مطابقة للمخطط فقط وباللغة العربية الرسمية الواضحة."
        )

        contents_builder_fn = None
        contents_arg = [prompt, video_part] if video_part is not None else None
        if video_part is None:
            def _build_video_contents(key_idx, key_client):
                _, uf = _upload_video_for_client(key_idx, key_client)
                return [prompt, uf]
            contents_builder_fn = _build_video_contents

        response, used_model = _generate_with_fallback(
            client,
            contents=contents_arg,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VideoBehaviorAnalysisResult,
                temperature=0.1,
            ),
            agent_name="Video Behavior Agent",
            models=VIDEO_GEMINI_MODELS,
            contents_builder=contents_builder_fn,
            timeout_ms=45000,
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            data = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
        else:
            data = json.loads(response.text)

        valid_cats = (
            "fire_smoke",
            "workplace_accident",
            "shoplifting",
            "weapon",
            "violence",
            "snatch_theft",
            "crash",
            "fire",
            "sop_violation",
            "ppe_violation",
            "normal",
        )
        valid_sevs = ("Low", "Medium", "High", "Critical")
        norm_incidents = []
        for item in (data.get("incidents") or []):
            if not isinstance(item, dict):
                continue
            cat = item.get("crime_category", "normal")
            if cat not in valid_cats:
                cat = "normal"
            sev = item.get("severity", "Medium")
            if sev not in valid_sevs:
                sev = "Medium"
            try:
                conf_score = max(0, min(100, int(item.get("confidence_score", 70))))
            except Exception:
                conf_score = 70
            friendly = bool(item.get("is_friendly_or_joking", False))
            if friendly and conf_score >= 70:
                conf_score = 65
            try:
                ts_sec = float(item.get("timestamp_sec", 0.0))
            except Exception:
                ts_sec = 0.0
            if dur_val > 0.0:
                ts_sec = max(0.0, min(dur_val, ts_sec))
            else:
                ts_sec = max(0.0, ts_sec)
            ts_sec = round(ts_sec, 2)
            is_threat = bool(item.get("is_real_threat", False)) and (cat != "normal")

            if is_threat and cat == "fire":
                cat = "fire_smoke"
            is_crit = bool(item.get("is_critical_emergency", False)) or (
                is_threat and cat in ("fire_smoke", "workplace_accident")
            )
            if (not is_threat) or cat in ("ppe_violation", "sop_violation", "normal"):
                is_crit = False
            inc_type_str = str(item.get("incident_type_ar") or ("مخالفة مرصودة" if is_threat else "سلوك طبيعي"))
            ar_sum_str = str(item.get("arabic_summary") or "")
            if is_crit and cat not in ("fire_smoke", "workplace_accident"):
                low_combo = f"{inc_type_str} {ar_sum_str}".lower()
                if any(k in low_combo for k in ("حريق", "دخان", "لهب", "fire", "smoke")):
                    cat = "fire_smoke"
                else:
                    cat = "workplace_accident"

            try:
                m_rule_id = int(item.get("matched_rule_id") or 0)
            except Exception:
                m_rule_id = 0
            req_act = str(item.get("requested_action_policy") or "telegram_escalate").strip()
            if req_act not in VALID_ACTION_POLICIES:
                req_act = "telegram_escalate"
            viol_pol = str(item.get("violated_policy_ar") or "").strip()

            if m_rule_id in rules_by_id and rules_by_id[m_rule_id].get("rule_type") in ("hse_rule", "sop_rule", "sec_rule"):
                db_rule = rules_by_id[m_rule_id]
                req_act = db_rule["action_on_violation"]
                if not viol_pol:
                    viol_pol = db_rule["rule_text"]
            elif m_rule_id not in rules_by_id:
                m_rule_id = 0

            if is_threat and m_rule_id in global_ls_ids:
                is_crit = True
                sev = "Critical"
                if cat not in ("fire_smoke", "workplace_accident"):
                    low_ls = f"{inc_type_str} {ar_sum_str}".lower()
                    cat = "fire_smoke" if any(k in low_ls for k in ("حريق", "دخان", "نار", "لهب", "fire", "smoke")) else "workplace_accident"

            if is_crit and is_threat and m_rule_id == 0 and global_ls_rules:
                matched_gl = _match_global_life_safety_rule(f"{inc_type_str} {ar_sum_str}", cat, global_ls_rules)
                if matched_gl and matched_gl.get("id") is not None:
                    m_rule_id = int(matched_gl["id"])
                    req_act = matched_gl.get("action_on_violation") or "telegram_escalate"
                    if not viol_pol:
                        viol_pol = matched_gl.get("rule_text") or ""

            clean_title = strip_internal_tracking_ids(inc_type_str) or "مخالفة سلامة مهنية"
            clean_ev = strip_internal_tracking_ids(ar_sum_str)
            clean_pol = strip_internal_tracking_ids(viol_pol)
            v_cids = [m_rule_id] if m_rule_id > 0 else []
            clean_act = _specific_action_for_violation(
                f"{clean_title} {clean_ev}",
                clean_pol,
                "",
                strip_internal_tracking_ids(item.get("recommended_action") or ""),
                category=cat,
            )

            norm_incidents.append({
                "is_real_threat": is_threat,
                "is_critical_emergency": is_crit,
                "is_global_life_safety": bool(is_threat and (m_rule_id in global_ls_ids or is_crit)),
                "crime_category": cat,
                "severity": sev,
                "confidence_score": conf_score,
                "is_friendly_or_joking": friendly,
                "timestamp_sec": ts_sec,
                "suspect_description_ar": strip_internal_tracking_ids(item.get("suspect_description_ar") or ""),
                "incident_type_ar": clean_title,
                "violation_title": clean_title,
                "visual_evidence": clean_ev,
                "arabic_summary": clean_ev,
                "recommended_action": clean_act,
                "matched_rule_id": m_rule_id,
                "violated_clause_ids": v_cids,
                "violated_policy_ar": clean_pol,
                "requested_action_policy": req_act,
            })

        return {
            "ai_verified": True,
            "model_used": used_model or "",
            "quota_exhausted": False,
            "error": "",
            "incidents": norm_incidents,
        }
    except Exception as e:
        err_line = str(e).splitlines()[0][:180]
        print(f"[Video Behavior Agent Error] {type(e).__name__}: {err_line}")
        st = get_ai_runtime_status()
        return {
            "ai_verified": False,
            "model_used": "",
            "quota_exhausted": bool(st.get("quota_exhausted")),
            "error": st.get("last_error") or f"{type(e).__name__}: {err_line}",
            "incidents": [],
        }
    finally:
        for key_client, uf in uploaded_files_by_key.values():
            try:
                key_client.files.delete(name=uf.name)
            except Exception:
                pass


def _load_db_events(db_path: str) -> list:
    if not db_path or not os.path.exists(db_path):
        return []
    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM person_events WHERE NOT (zone_breach = 0 AND status_label LIKE '%حركة طبيعية%') "
                "ORDER BY zone_breach DESC, first_seen_sec ASC"
            ).fetchall()
        ]
        return rows
    except Exception:
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


_GENERIC_ACTION_PHRASES = (
    "مراجعة اللقطة",
    "اتخاذ الإجراء التصحيحي فوراً",
    "اتخاذ الإجراء التصحيحي فورا",
    "اعتماد الإجراء التصحيحي يدوياً",
    "اعتماد الإجراء التصحيحي يدويا",
    "تحويل لمراجعة المشرف",
    "إجراء تصحيحي فوري",
)


def _specific_action_for_violation(
    summary_text: str,
    policy_text: str = "",
    zones_text: str = "",
    raw_action: str = "",
    category: str = "",
) -> str:
    """Return a concrete violation-specific corrective action, replacing generic boilerplate."""
    cleaned_raw = (raw_action or "").strip()
    if cleaned_raw and not any(p in cleaned_raw for p in _GENERIC_ACTION_PHRASES):
        return cleaned_raw

    blob = " ".join([summary_text or "", policy_text or "", zones_text or "", category or ""]).lower()
    zone_lbl = (zones_text or "").strip() or "منطقة الرصد"

    if any(k in blob for k in ("حريق", "نار", "دخان", "لهب", "شرر", "fire")):
        return "تفعيل نظام الإطفاء والإنذار الصوتي فوراً وإخلاء العاملين من القطاع المتأثر."
    if any(k in blob for k in ("سلاح", "مسدس", "بندقية", "سكين", "سرقة", "اختلاس", "شجار", "اعتداء", "weapon")):
        return "استدعاء فريق الأمن الصناعي فوراً لتأمين الموقع والتحفظ على الأطراف المعنية."
    if any(k in blob for k in ("حجب", "طمس", "تلاعب بالكاميرا", "عطل الكاميرا", "tamper")):
        return "إرسال فني الصيانة والأمن فوراً لفحص عدسة الكاميرا والتحقق من سلامة البث."
    if any(k in blob for k in ("سقوط", "إغماء", "اغماء", "إصابة", "اصابة", "تصادم", "حادث عمل", "accident")):
        return "إيقاف المعدات المحيطة فوراً واستدعاء فريق الإسعاف والسلامة المهنية للموقع."

    has_helmet = any(k in blob for k in ("خوذة", "خوذه", "helmet"))
    has_vest = any(k in blob for k in ("فيست", "سترة", "ستره", "عاكس", "عاكسة", "vest"))
    if has_helmet and has_vest:
        return "إيقاف العامل مؤقتاً وإلزامه بارتداء خوذة الأمان والسترة العاكسة قبل استئناف العمل."
    if has_vest:
        return "إلزام العامل بارتداء السترة العاكسة فوراً قبل التواجد في منطقة التشغيل."
    if has_helmet:
        return "إلزام العامل بارتداء خوذة الأمان الواقية فوراً قبل دخول منطقة العمل."
    if any(k in blob for k in ("رافعة", "رافعه", "رافعات", "فوركلفت", "forklift", "مركبة")):
        return "إخلاء ممر الرافعات الشوكية فوراً وتوجيه العامل للالتزام بمسار المشاة الآمن."
    if any(k in blob for k in ("بضاعة", "بضاعه", "مخزن", "تخزين", "محظور", "غير مصرح")):
        return f"إخراج الشخص غير المصرح له من ({zone_lbl}) والتحقق من تصريح العمل الميداني."
    if any(k in blob for k in ("مكوث", "تجمع", "توقف", "انتظار")):
        return f"تنبيه العامل لعدم التوقف المطول في ({zone_lbl}) وإخلاء الممر لضمان سلامة الحركة."
    if any(k in blob for k in ("وقاية", "معدات السلامة", "ppe")):
        return "التحقق الميداني من استكمال العامل لمعدات الوقاية الشخصية المقررة لهذا القطاع."

    return f"توجيه مشرف الموقع لمعالجة المخالفة ميدانياً في ({zone_lbl}) والتأكد من تطبيق لائحة السلامة."


def compute_unified_incident_summary(
    db_path: str,
    scene_incidents: list,
    fire_status: dict,
    extra_dismissed: int = 0,
    total_detected_persons: int = 0,
    person_events_override: Optional[list] = None,
    deduplicated_count: int = 0,
) -> dict:
    """Single Source of Truth combining person_events, scene_incidents, and fire_status (excluding dismissed_ai/dismissed_human)."""
    events = list(person_events_override) if person_events_override is not None else _load_db_events(db_path)

    active_catalog = []
    by_id = {}
    seen_snapshots = set()
    confirmed_count = 0
    pending_review_count = 0
    logged_only_count = 0
    scene_total_raw = 0
    dismissed_count = max(0, int(extra_dismissed or 0))

    for ev in (events or []):
        rev = (ev.get("review_status") or "none").strip()
        is_dismissed = (
            rev in ("dismissed_ai", "dismissed_human")
            or (ev.get("ai_verified") == 1 and ev.get("ai_is_threat") == 0)
        )
        snap = (ev.get("incident_snapshot") or "").strip()
        crop = (ev.get("evidence_image") or "").strip()

        if is_dismissed:
            dismissed_count += 1
            if snap:
                seen_snapshots.add(snap)
            continue

        is_pending = (rev == "pending_review")
        is_logged = (rev == "logged_only")
        is_confirmed = (not is_pending and not is_logged) and (
            int(ev.get("zone_breach") or 0) == 1 or rev in ("auto_dispatched", "approved", "none", "")
        )
        if not (is_confirmed or is_pending or is_logged):
            continue

        if is_confirmed:
            confirmed_count += 1
        elif is_pending:
            pending_review_count += 1
        elif is_logged:
            logged_only_count += 1

        raw_tid = ev.get("track_id")
        if raw_tid is None:
            continue
        vid = int(raw_tid)
        primary_img = snap or crop
        if snap:
            seen_snapshots.add(snap)
        if crop:
            seen_snapshots.add(crop)

        summary_txt = strip_internal_tracking_ids(
            ev.get("visual_evidence") or ev.get("ai_summary") or ev.get("evidence_notes") or ev.get("status_label") or "مخالفة سلامة مهنية"
        )
        title_txt = strip_internal_tracking_ids(ev.get("violation_title") or ev.get("status_label") or "مخالفة سلامة مهنية")
        policy_txt = strip_internal_tracking_ids(ev.get("violated_policy_ar") or "")
        zones_txt = (ev.get("breached_zones") or "").strip()
        spec_action = _specific_action_for_violation(
            f"{title_txt} {summary_txt}",
            policy_txt,
            zones_txt,
            ev.get("ai_action") or "",
        )
        item = {
            "violation_id": vid,
            "source": "person_event",
            "is_zone_breach": bool(ev.get("zone_breach") == 1 or (zones_txt and zones_txt != "—")),
            "violation_title": title_txt,
            "time_sec": ev.get("breach_time_sec") if ev.get("breach_time_sec") is not None else ev.get("first_seen_sec"),
            "zone_name": zones_txt or "نطاق العمل العام",
            "person_clothing": (ev.get("clothing_color") or "").strip(),
            "status_label": title_txt,
            "severity": (ev.get("ai_severity") or "Medium").strip(),
            "review_status": rev,
            "is_confirmed": is_confirmed,
            "is_pending": is_pending,
            "is_logged_only": is_logged,
            "summary_ar": summary_txt,
            "violated_policy_ar": policy_txt,
            "recommended_action": spec_action,
            "evidence_image": primary_img,
        }
        active_catalog.append(item)
        by_id[vid] = item

    next_scene_id = 5001
    for sc in (scene_incidents or []):
        s_rev = (sc.get("review_status") or "none").strip()
        is_sc_dismissed = (s_rev in ("dismissed_ai", "dismissed_human") or sc.get("ai_is_threat") is False)
        snap = (sc.get("snapshot") or "").strip()
        suspect_ids = []
        for sid in (sc.get("suspect_track_ids") or []):
            try:
                suspect_ids.append(int(sid))
            except Exception:
                pass
        already_counted = bool(snap and snap in seen_snapshots)
        if already_counted:
            continue
        scene_total_raw += 1
        if is_sc_dismissed:
            dismissed_count += 1
            if snap:
                seen_snapshots.add(snap)
            continue

        is_pending = (s_rev == "pending_review")
        is_logged = (s_rev == "logged_only")
        is_confirmed = s_rev in ("auto_dispatched", "approved", "none", "")
        if is_confirmed:
            confirmed_count += 1
        elif is_pending:
            pending_review_count += 1
        elif is_logged:
            logged_only_count += 1

        while next_scene_id in by_id:
            next_scene_id += 1
        vid = next_scene_id
        next_scene_id += 1
        if snap:
            seen_snapshots.add(snap)

        sc_type = strip_internal_tracking_ids(sc.get("violation_title") or sc.get("incident_type_ar") or sc.get("type") or "حادثة ميدانية")
        sc_sum = strip_internal_tracking_ids(sc.get("visual_evidence") or sc.get("ai_summary") or sc.get("details") or sc_type)
        sc_pol = strip_internal_tracking_ids(sc.get("violated_policy_ar") or "")
        sc_zone = (sc.get("zone_name") or "الموقع العام").strip()
        spec_action = _specific_action_for_violation(
            f"{sc_type} {sc_sum}",
            sc_pol,
            sc_zone,
            sc.get("ai_action") or "",
            category=str(sc.get("emergency_category") or sc.get("crime_category") or ""),
        )
        item = {
            "violation_id": vid,
            "source": "scene_incident",
            "incident_type": sc_type,
            "violation_title": sc_type,
            "is_critical_emergency": bool(sc.get("is_critical_emergency")),
            "time_sec": sc.get("time_sec"),
            "zone_name": sc_zone,
            "person_clothing": strip_internal_tracking_ids(sc.get("suspect_description_ar") or ""),
            "severity": (sc.get("ai_severity") or "High").strip(),
            "review_status": s_rev,
            "is_confirmed": is_confirmed,
            "is_pending": is_pending,
            "is_logged_only": is_logged,
            "summary_ar": sc_sum,
            "violated_policy_ar": sc_pol,
            "recommended_action": spec_action,
            "evidence_image": snap,
        }
        active_catalog.append(item)
        by_id[vid] = item

    f_stat = fire_status or {}
    f_rev = (f_stat.get("review_status") or "").strip()
    f_snap = (f_stat.get("snapshot") or "").strip()
    if f_rev in ("dismissed_ai", "dismissed_human") or (f_snap and f_stat.get("ai_is_threat") is False):
        if not (f_snap and f_snap in seen_snapshots):
            dismissed_count += 1
            scene_total_raw += 1
    elif f_stat.get("detected") or f_rev in ("pending_review", "logged_only"):
        if not (f_snap and f_snap in seen_snapshots):
            scene_total_raw += 1
            is_pending = (f_rev == "pending_review")
            is_logged = (f_rev == "logged_only")
            is_confirmed = bool(f_stat.get("detected")) and not is_pending and not is_logged
            if is_confirmed:
                confirmed_count += 1
            elif is_pending:
                pending_review_count += 1
            elif is_logged:
                logged_only_count += 1

            vid = 9001
            while vid in by_id:
                vid += 1
            f_sum = strip_internal_tracking_ids(f_stat.get("visual_evidence") or f_stat.get("ai_summary") or "رصد مؤشر لهب أو حريق في الموقع")
            item = {
                "violation_id": vid,
                "source": "fire_alert",
                "incident_type": "حريق / دخان",
                "violation_title": "طوارئ حريق ودخان",
                "is_critical_emergency": is_confirmed,
                "time_sec": f_stat.get("first_sec"),
                "zone_name": (f_stat.get("zone_name") or "عام").strip(),
                "severity": "Critical",
                "review_status": f_rev or "auto_dispatched",
                "is_confirmed": is_confirmed,
                "is_pending": is_pending,
                "is_logged_only": is_logged,
                "summary_ar": f_sum,
                "violated_policy_ar": "طوارئ الحريق والإخلاء الفوري",
                "recommended_action": _specific_action_for_violation(f_sum, category="fire"),
                "evidence_image": f_snap,
            }
            active_catalog.append(item)
            by_id[vid] = item

    active_total_count = confirmed_count + pending_review_count + logged_only_count
    recorded_total = active_total_count
    raw_person_base = max(0, int(total_detected_persons or 0), len(events or []))
    dedup_val = max(0, int(deduplicated_count or 0))
    raw_total = max(raw_person_base + scene_total_raw, recorded_total + dedup_val + dismissed_count)
    storage_saved_pct = (
        round(max(0.0, min(100.0, ((raw_total - recorded_total) / float(raw_total)) * 100.0)), 1)
        if raw_total > 0
        else 0.0
    )
    denom = max(raw_total, active_total_count, confirmed_count)
    compliance_rate_pct = 100.0 if confirmed_count == 0 else round(max(0.0, (1.0 - (confirmed_count / float(max(1, denom)))) * 100.0), 1)

    return {
        "active_catalog": active_catalog,
        "by_id": by_id,
        "all_person_events": events,
        "counts": {
            "active_total_count": active_total_count,
            "recorded_total": recorded_total,
            "raw_total": raw_total,
            "total_detected_count": raw_total,
            "saved_event_count": recorded_total,
            "storage_saved_pct": storage_saved_pct,
            "confirmed_count": confirmed_count,
            "pending_review_count": pending_review_count,
            "logged_only_count": logged_only_count,
            "dismissed_count": dismissed_count,
            "compliance_rate_pct": compliance_rate_pct,
        },
    }


def _build_violations_catalog(events: list, scene_incidents: list, fire_status: dict) -> tuple:
    """Build unified violation catalog via the single-source-of-truth aggregator."""
    summary = compute_unified_incident_summary(
        "",
        scene_incidents,
        fire_status,
        person_events_override=events,
    )
    return summary["active_catalog"], summary["by_id"]


def _finalize_investigation_response(answer_text: str, candidate_ids: list, by_id: dict) -> dict:
    """Filter referenced_violation_ids to valid, text-aligned violations and build evidence payload."""
    ans = (answer_text or "").strip() or "تمت مراجعة السجلات."
    stripped_ans = re.sub(r"^[\s#*>\-•]+", "", ans)
    is_negative_opening = stripped_ans.startswith(("لا،", "لا ", "لا توجد", "لا يوجد", "لم يتم رصد"))

    valid_ids = []
    seen_ids = set()
    for raw_id in (candidate_ids or []):
        try:
            vid = int(raw_id)
        except Exception:
            continue
        if vid in seen_ids or vid not in by_id:
            continue
        # Never attach unrelated images when answering negatively ("لا، لم يتم رصد...")
        if is_negative_opening:
            if not re.search(rf"#\s*{vid}\b", ans):
                continue
        else:
            # Ensure the violation ID is actually discussed in the answer text
            id_pattern = rf"(?:#\s*{vid}\b|(?:مخالفة|المخالفة|بلاغ|حادثة|الحادثة|شخص|الشخص|عامل|العامل|رقم|ID)\s*#?\s*{vid}\b)"
            if not re.search(id_pattern, ans, flags=re.IGNORECASE):
                continue
        seen_ids.add(vid)
        valid_ids.append(vid)

    referenced_evidence = []
    evidence_images = []
    seen_imgs = set()
    for vid in valid_ids:
        ev_item = by_id.get(vid) or {}
        img = (ev_item.get("evidence_image") or "").strip()
        if img:
            referenced_evidence.append({
                "violation_id": vid,
                "image": img,
                "label": f"دليل #{vid}",
            })
            if img not in seen_imgs:
                seen_imgs.add(img)
                evidence_images.append(img)

    return {
        "answer": ans,
        "answer_ar": ans,
        "referenced_violation_ids": valid_ids,
        "referenced_evidence": referenced_evidence,
        "matched_track_ids": valid_ids,
        "evidence_images": evidence_images,
    }


def investigate_security_db(
    user_query: str,
    db_path: str,
    scene_incidents: list,
    fire_status: dict
) -> dict:
    """Agent 3: Answers natural Arabic security queries over SQLite events and live incident state."""
    unified = compute_unified_incident_summary(db_path, scene_incidents, fire_status)
    events = unified["all_person_events"]
    violations_catalog = unified["active_catalog"]
    violations_by_id = unified["by_id"]
    u_counts = unified["counts"]

    compliant_persons = [
        {
            "person_id": ev.get("track_id"),
            "first_seen_sec": ev.get("first_seen_sec"),
            "last_seen_sec": ev.get("last_seen_sec"),
            "clothing_color": ev.get("clothing_color"),
            "status_label": ev.get("status_label"),
        }
        for ev in events
        if ev.get("zone_breach") != 1 and (ev.get("review_status") in ("dismissed_ai", "dismissed_human"))
    ]

    memory_rules = load_agent_memory_rules(db_path)
    PromptCatalog = [
        {k: v for k, v in item.items() if k != "evidence_image"}
        for item in violations_catalog
    ]
    context_payload = {
        "active_violations_count": u_counts["active_total_count"],
        "confirmed_violations_count": u_counts["confirmed_count"],
        "pending_review_count": u_counts["pending_review_count"],
        "compliance_rate_pct": u_counts["compliance_rate_pct"],
        "total_persons_seen": len(events),
        "compliant_persons_count": len(compliant_persons),
        "violations_catalog": PromptCatalog,
        "compliant_persons": compliant_persons[:15],
        "rulebook_memory": memory_rules,
    }

    client = get_genai_client()
    if client is not None and types is not None:
        try:
            prompt = (
                "أنت مساعد مراجعة المخالفات وامتثال السلامة المهنية (SafeGuard HSE — رقيب السلامة).\n"
                "أجب على سؤال المستخدم بناءً على البيانات الفعلية في JSON فقط دون أي اختلاق أو افتراض.\n\n"
                "قواعد صارمة للإجابة (يجب الالتزام بها حرفياً):\n"
                "1. الإجابة المباشرة أولاً (نعم / لا): إذا كان سؤال المستخدم استفهامياً (مثل: هل في...؟ هل يوجد...؟ هل حدث...؟)، ابدأ ردك فوراً وبشكل مباشر بـ **نعم** أو **لا** وفقاً لنية السؤال.\n"
                "2. عند السؤال عن حادثة أو مخالفة غير موجودة في السجل (مثل: سرقة، حريق، سلاح، شجار، إصابة، تلاعب بالكاميرا، إلخ):\n"
                "   - رد بوضوح في السطر الأول: \"**لا**، لم يتم رصد أي حالات [نوع الحادثة المسؤول عنها] حتى الآن.\"\n"
                "   - ثم اذكر في سطر واحد مختصر فقط إجمالي ما هو مسجل حالياً دون سرد تفاصيل أي مخالفات أخرى غير مطلوبة (مثال: \"المسجل حالياً: X مخالفة سلامة مهنية وتشغيل.\").\n"
                "   - في هذه الحالة اجعل `referenced_violation_ids` قائمة فارغة تماماً `[]`.\n"
                "3. توحيد رقم المخالفة (#ID): لكل مخالفة في `violations_catalog` حقل رقمي موحد اسمه `violation_id`. عند ذكر أي مخالفة في النص، اكتب رقمها دائماً بالصيغة `#<violation_id>` (مثال: `مخالفة #1` أو `مخالفة #1002`)، وضع نفس الأرقام فقط في `referenced_violation_ids`.\n"
                "4. منع الجمل العامة المكررة في الإجراءات: يُمنع تماماً كتابة جمل عامة مثل \"مراجعة اللقطة واتخاذ الإجراء التصحيحي فوراً\" أو \"اعتماد الإجراء التصحيحي يدوياً\". عند عرض تفاصيل مخالفة، اكتب إجراءً تصحيحياً محدداً يناسب نوعها الفعلي (مثل: إلزام العامل بارتداء السترة العاكسة، إخلاء ممر الرافعات الشوكية، التحقق من تصريح دخول منطقة البضاعة).\n"
                "5. تنسيق Markdown نظيف ومنظم: استخدم العناوين الفرعية أو الخط العريض `**...**` والقوائم النقطية `- ` عند سرد تفاصيل المخالفات المطلوبة فقط.\n"
                "6. في `referenced_violation_ids`: أدرج فقط أرقام `violation_id` للمخالفات التي ذكرتها صراحةً في نص `answer`. إذا كان السؤال عاماً عن القواعد أو الإحصائيات بدون ذكر مخالفات بعينها، أو كانت الإجابة بـ \"لا\"، أرجع `[]`.\n\n"
                f"سؤال المستخدم: {user_query}\n\n"
                "البيانات المتاحة من النظام (JSON):\n"
                f"{json.dumps(context_payload, ensure_ascii=False)}"
            )

            response, used_model = _generate_with_fallback(
                client,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=InvestigationResult,
                    temperature=0.1,
                ),
                agent_name="HSE Assistant Agent",
                timeout_ms=18000,
            )
            parsed = getattr(response, "parsed", None)
            if parsed is not None:
                data = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
            else:
                data = json.loads(response.text)

            ans_text = str(data.get("answer") or data.get("answer_ar") or "تمت مراجعة السجلات.")
            cand_ids = data.get("referenced_violation_ids")
            if cand_ids is None:
                cand_ids = data.get("matched_track_ids", [])

            return _finalize_investigation_response(ans_text, cand_ids, violations_by_id)
        except Exception as e:
            print(f"[HSE Assistant Fallback] {type(e).__name__}: {str(e).splitlines()[0][:180]}")

    # Deterministic fallback if Gemini API is unavailable
    q = (user_query or "").strip()
    q_low = q.lower()
    total_v = len(violations_catalog)

    intent_categories = [
        ("سرقة", ("سرقة", "سرقه", "سرق", "اختلاس", "سطو", "خطف", "نشل", "theft", "shoplifting")),
        ("حريق أو دخان", ("حريق", "نار", "دخان", "لهب", "اشتعال", "شرر", "fire", "smoke")),
        ("أسلحة أو أدوات حادة", ("سلاح", "مسدس", "بندقية", "سكين", "ذخيرة", "weapon", "gun", "knife")),
        ("شجار أو اعتداء", ("شجار", "عنف", "اعتداء", "ضرب", "مشاجرة", "violence", "fight")),
        ("حوادث عمل أو إصابات", ("حادث عمل", "سقوط عامل", "إغماء", "اغماء", "إصابة", "اصابة", "تصادم", "accident")),
        ("تلاعب أو حجب للكاميرا", ("تلاعب بالكاميرا", "حجب الكاميرا", "طمس", "تعطيل الكاميرا", "tamper")),
        ("عدم ارتداء السترة العاكسة", ("فيست", "سترة", "ستره", "عاكس", "عاكسة", "vest")),
        ("عدم ارتداء خوذة الأمان", ("خوذة", "خوذه", "helmet")),
        ("مخالفات ممر الرافعات الشوكية", ("رافعة", "رافعه", "رافعات", "فوركلفت", "forklift")),
    ]

    for cat_label, keywords in intent_categories:
        if any(k in q_low for k in keywords):
            matched_items = []
            for v in violations_catalog:
                hay = " ".join([
                    str(v.get("incident_type") or ""),
                    str(v.get("summary_ar") or ""),
                    str(v.get("violated_policy_ar") or ""),
                    str(v.get("zone_name") or ""),
                    str(v.get("status_label") or ""),
                ]).lower()
                if any(k in hay for k in keywords):
                    matched_items.append(v)

            if not matched_items:
                summary_line = (
                    f"المسجل حالياً: **{total_v}** مخالفة سلامة مهنية وتشغيل."
                    if total_v > 0
                    else "لا توجد أي مخالفات مسجلة حالياً في النظام."
                )
                neg_ans = f"**لا**، لم يتم رصد أي حالات {cat_label} حتى الآن.\n{summary_line}"
                return _finalize_investigation_response(neg_ans, [], violations_by_id)

            lines = [f"**نعم**، تم رصد **{len(matched_items)}** حالة مرتبطة بـ{cat_label}:"]
            ref_ids = []
            for v in matched_items[:8]:
                vid = v["violation_id"]
                ref_ids.append(vid)
                t_part = f" (الثانية {v['time_sec']}ث)" if v.get("time_sec") is not None else ""
                z_part = f" — المنطقة: **{v['zone_name']}**" if v.get("zone_name") else ""
                lines.append(
                    f"- **مخالفة #{vid}**{t_part}{z_part}: {v['summary_ar']}\n"
                    f"  - **الإجراء المطلوب:** {v['recommended_action']}"
                )
            return _finalize_investigation_response("\n".join(lines), ref_ids, violations_by_id)

    if total_v == 0:
        empty_ans = "**لا**، لا توجد مخالفات أو حوادث مسجلة حالياً في قاعدة البيانات."
        return _finalize_investigation_response(empty_ans, [], violations_by_id)

    is_yes_no = any(q.startswith(prefix) for prefix in ("هل ", "هل\t", "أفي ", "في "))
    header = (
        f"**نعم**، يوجد حالياً **{total_v}** مخالفة سلامة مهنية وتشغيل مسجلة:"
        if is_yes_no
        else f"### ملخص مخالفات السلامة والتشغيل المسجلة ({total_v}):"
    )
    lines = [header]
    ref_ids = []
    for v in violations_catalog[:8]:
        vid = v["violation_id"]
        ref_ids.append(vid)
        t_part = f" (الثانية {v['time_sec']}ث)" if v.get("time_sec") is not None else ""
        z_part = f" — المنطقة: **{v['zone_name']}**" if v.get("zone_name") else ""
        lines.append(
            f"- **مخالفة #{vid}**{t_part}{z_part}: {v['summary_ar']}\n"
            f"  - **الإجراء المطلوب:** {v['recommended_action']}"
        )

    return _finalize_investigation_response("\n".join(lines), ref_ids, violations_by_id)


_TG_BOT_LOCK = threading.Lock()
_TG_BOT_STATE = {
    "running": False,
    "started": False,
    "bot_username": "",
    "last_error": "",
}


def get_telegram_bot_status() -> dict:
    with _TG_BOT_LOCK:
        return dict(_TG_BOT_STATE)


def _tg_send_message(base_url: str, chat_id: str, text: str, reply_to_message_id: Optional[int] = None) -> bool:
    try:
        payload = {"chat_id": str(chat_id), "text": (text or "")[:4000]}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = int(reply_to_message_id)
        with httpx.Client(timeout=15.0) as client:
            r = client.post(f"{base_url}/sendMessage", data=payload)
            return r.status_code == 200 and bool(r.json().get("ok"))
    except Exception as e:
        print(f"[Telegram SendMessage Exception] {type(e).__name__}")
        return False


def _tg_send_photo(
    base_url: str,
    chat_id: str,
    image_path: str,
    caption: str,
    reply_to_message_id: Optional[int] = None,
) -> bool:
    abs_p = resolve_abs_path(image_path)
    if not abs_p:
        return _tg_send_message(base_url, chat_id, caption, reply_to_message_id=reply_to_message_id)
    try:
        data_form = {"chat_id": str(chat_id), "caption": (caption or "")[:1000]}
        if reply_to_message_id is not None:
            data_form["reply_to_message_id"] = int(reply_to_message_id)
        with httpx.Client(timeout=20.0) as client:
            with open(abs_p, "rb") as img_f:
                r = client.post(
                    f"{base_url}/sendPhoto",
                    data=data_form,
                    files={"photo": ("evidence.jpg", img_f, "image/jpeg")},
                )
            if r.status_code == 200 and r.json().get("ok"):
                if len(caption or "") > 1000:
                    _tg_send_message(base_url, chat_id, (caption or "")[1000:], reply_to_message_id=reply_to_message_id)
                return True
        return _tg_send_message(base_url, chat_id, caption, reply_to_message_id=reply_to_message_id)
    except Exception:
        return _tg_send_message(base_url, chat_id, caption, reply_to_message_id=reply_to_message_id)


def _tg_answer_callback_query(base_url: str, callback_query_id: str, text: str = "تم الاستلام") -> None:
    try:
        with httpx.Client(timeout=10.0) as client:
            client.post(
                f"{base_url}/answerCallbackQuery",
                data={"callback_query_id": str(callback_query_id), "text": (text or "")[:180]},
            )
    except Exception:
        pass


def _is_telegram_security_question(text: str, bot_username: str = "") -> Optional[str]:
    clean = (text or "").strip()
    if not clean:
        return None
    lower = clean.lower()
    if lower.startswith("/report"):
        return "لخصلي أخطر مخالفات السلامة والتشغيل المؤكدة وتقرير الامتثال الحالي"
    if lower.startswith("/ask"):
        q = clean[4:].strip()
        if bot_username:
            q = q.replace(f"@{bot_username}", "").strip()
        return q or "لخصلي أخطر مخالفات السلامة والتشغيل المؤكدة"
    if clean.startswith("سؤال:"):
        return clean[5:].strip() or "لخصلي أخطر مخالفات السلامة والتشغيل المؤكدة"
    if bot_username and f"@{bot_username.lower()}" in lower:
        q = clean.replace(f"@{bot_username}", "").replace(f"@{bot_username.lower()}", "").strip()
        return q or "لخصلي أخطر مخالفات السلامة والتشغيل المؤكدة"
    if "؟" in clean or "?" in clean:
        return clean
    starters = ("هل ", "مين ", "كم ", "ما ", "إيه ", "ايه ", "لخص", "تقرير", "اعرض", "فين ", "متى ")
    if any(clean.startswith(s) for s in starters):
        return clean
    return None


def telegram_bot_polling_loop(action_handler, report_handler, query_handler):
    """Background long-polling loop making Telegram a two-way interactive operations agent."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        with _TG_BOT_LOCK:
            _TG_BOT_STATE["running"] = False
            _TG_BOT_STATE["last_error"] = "TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing"
        print("[Telegram Bot] Polling skipped: credentials missing.")
        return

    base_url = f"https://api.telegram.org/bot{token}"
    bot_username = ""
    try:
        with httpx.Client(timeout=15.0) as client:
            me_r = client.get(f"{base_url}/getMe")
            if me_r.status_code == 200 and me_r.json().get("ok"):
                bot_username = str(me_r.json().get("result", {}).get("username") or "")
    except Exception as e:
        print(f"[Telegram Bot getMe Warning] {type(e).__name__}")

    with _TG_BOT_LOCK:
        _TG_BOT_STATE["running"] = True
        _TG_BOT_STATE["bot_username"] = bot_username
        _TG_BOT_STATE["last_error"] = ""

    print(f"[Telegram Bot] Interactive polling active (@{bot_username or 'bot'})")

    offset = 0
    try:
        with httpx.Client(timeout=10.0) as client:
            flush_r = client.post(
                f"{base_url}/getUpdates",
                json={"offset": -1, "timeout": 0, "allowed_updates": ["message", "callback_query"]},
            )
            if flush_r.status_code == 200 and flush_r.json().get("ok"):
                ups = flush_r.json().get("result") or []
                if ups:
                    offset = int(ups[-1]["update_id"]) + 1
    except Exception:
        pass

    while True:
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    f"{base_url}/getUpdates",
                    json={
                        "offset": offset,
                        "timeout": 20,
                        "allowed_updates": ["message", "callback_query"],
                    },
                )
            if resp.status_code != 200:
                with _TG_BOT_LOCK:
                    _TG_BOT_STATE["last_error"] = f"HTTP {resp.status_code}"
                time.sleep(5.0)
                continue

            payload = resp.json()
            if not payload.get("ok"):
                with _TG_BOT_LOCK:
                    _TG_BOT_STATE["last_error"] = str(payload.get("description") or "Telegram API error")[:120]
                time.sleep(5.0)
                continue

            with _TG_BOT_LOCK:
                _TG_BOT_STATE["running"] = True
                _TG_BOT_STATE["last_error"] = ""

            for upd in payload.get("result") or []:
                offset = max(offset, int(upd["update_id"]) + 1)

                cb = upd.get("callback_query")
                if cb:
                    cb_id = cb.get("id", "")
                    cb_msg = cb.get("message") or {}
                    cb_chat = str((cb_msg.get("chat") or {}).get("id") or "")
                    cb_msg_id = cb_msg.get("message_id")
                    _tg_answer_callback_query(base_url, cb_id, "تم استلام القرار...")
                    if cb_chat != str(chat_id):
                        continue

                    data_str = str(cb.get("data") or "")
                    parts = data_str.split(":", 2)
                    if len(parts) != 3:
                        continue
                    act, src_type, item_id = parts
                    actor_info = cb.get("from") or {}
                    actor_name = str(actor_info.get("first_name") or actor_info.get("username") or "المشرف")

                    if act in ("confirm", "dismiss"):
                        res = action_handler(act, src_type, item_id, actor_name)
                        msg_reply = res.get("message") or "تم تحديث حالة الحادث."
                        _tg_send_message(base_url, chat_id, msg_reply, reply_to_message_id=cb_msg_id)
                    elif act == "report":
                        rep_txt = report_handler(src_type, item_id)
                        _tg_send_message(base_url, chat_id, rep_txt, reply_to_message_id=cb_msg_id)
                    continue

                msg = upd.get("message")
                if msg:
                    from_u = msg.get("from") or {}
                    if from_u.get("is_bot"):
                        continue
                    msg_chat = str((msg.get("chat") or {}).get("id") or "")
                    if msg_chat != str(chat_id):
                        continue
                    txt = str(msg.get("text") or "").strip()
                    q_clean = _is_telegram_security_question(txt, bot_username=bot_username)
                    if not q_clean:
                        continue
                    msg_id = msg.get("message_id")
                    q_res = query_handler(q_clean)
                    ans = str(q_res.get("answer_ar") or "لم يتم العثور على نتائج.")
                    ev_imgs = q_res.get("evidence_images") or []
                    if ev_imgs:
                        _tg_send_photo(base_url, chat_id, ev_imgs[0], ans, reply_to_message_id=msg_id)
                    else:
                        _tg_send_message(base_url, chat_id, ans, reply_to_message_id=msg_id)
        except Exception as e:
            with _TG_BOT_LOCK:
                _TG_BOT_STATE["last_error"] = type(e).__name__
            time.sleep(5.0)


def start_telegram_bot_polling(action_handler, report_handler, query_handler) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        with _TG_BOT_LOCK:
            _TG_BOT_STATE["running"] = False
            _TG_BOT_STATE["last_error"] = "Credentials not configured"
        return False
    with _TG_BOT_LOCK:
        if _TG_BOT_STATE["started"]:
            return _TG_BOT_STATE["running"]
        _TG_BOT_STATE["started"] = True
    t = threading.Thread(
        target=telegram_bot_polling_loop,
        args=(action_handler, report_handler, query_handler),
        daemon=True,
    )
    t.start()
    return True
