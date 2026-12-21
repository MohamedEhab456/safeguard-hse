import os
import gc
import re
import time
import math
import json
import asyncio
import sqlite3
import queue
import threading
import urllib.request
from datetime import datetime
import cv2
import httpx
import numpy as np
import uvicorn
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ULTRALYTICS_CONFIG_DIR", os.environ["YOLO_CONFIG_DIR"])
try:
    from ultralytics import YOLO, YOLOWorld
except Exception:
    from ultralytics import YOLO
    YOLOWorld = None
from pydantic import BaseModel
from typing import List, Optional
from fastapi import FastAPI, Query, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ai_agents import (
    verify_incident_with_vision,
    dispatch_telegram_alert,
    send_telegram_system_notice,
    investigate_security_db,
    analyze_behavior_sequence,
    analyze_video_behavior,
    extract_rules_from_pdf,
    classify_escalation_tier,
    get_ai_runtime_status,
    get_gemini_keys_diagnostics,
    reset_ai_runtime_status,
    start_telegram_bot_polling,
    get_telegram_bot_status,
    make_short_clause_title,
    strip_internal_tracking_ids,
    _specific_action_for_violation,
    compute_unified_incident_summary,
    extract_global_life_safety_rules,
    is_global_zone_scope,
    _match_global_life_safety_rule,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "security_events.db")
ZONES_FILE = os.path.join(BASE_DIR, "zones_config.json")
EVIDENCE_DIR = os.path.join(BASE_DIR, "evidence_crops")
INCIDENTS_DIR = os.path.join(BASE_DIR, "incident_snapshots")
TEST_VIDS_DIR = os.path.join(BASE_DIR, "test_videos")
DEMO_VIDS_DIR = os.path.join(BASE_DIR, "demo_videos")
SAMPLE_POLICIES_DIR = os.path.join(BASE_DIR, "sample_policies")
REF_IMG_PATH = os.path.join(TEST_VIDS_DIR, "camera_reference.jpg")
TRACKER_CFG = os.path.join(BASE_DIR, "botsort_reid.yaml")
_YOLO_S_PATH = os.path.join(BASE_DIR, "yolo11s.pt")
_YOLO_N_PATH = os.path.join(BASE_DIR, "yolo11n.pt")
MODEL_PATH = _YOLO_S_PATH if os.path.exists(_YOLO_S_PATH) else _YOLO_N_PATH
WEAPON_MODEL_PATH = os.path.join(BASE_DIR, "weapon_model.pt")
PPE_MODEL_PATH = os.path.join(BASE_DIR, "ppe_model.pt")
INDUSTRIAL_MODEL_PATH = os.path.join(BASE_DIR, "yolov8s-worldv2.pt")
INDUSTRIAL_WORLD_CLASSES = [
    "forklift",
    "pallet jack",
    "cardboard box",
    "wooden pallet",
    "industrial machine",
    "gas cylinder",
    "fire extinguisher",
    "truck",
    "car",
]
MEMORY_REFS_DIR = os.path.join(BASE_DIR, "memory_refs")
CAMERA_ID = "Cam_01_Main"
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VALID_RULE_TYPES = {"hse_rule", "sop_rule", "sec_rule", "exception"}
VALID_ACTION_POLICIES = {"telegram_escalate", "pending_review", "log_only"}
VALID_ZONE_MODES = {"safe", "warning", "restricted"}
VALID_ZONE_ESCALATIONS = {"telegram_escalate", "pending_review", "log_only", "no_alert"}
MAX_PDF_BYTES = 10 * 1024 * 1024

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
    "dismissed_ai": "مستبعدة (التزام باللائحة / الذاكرة)",
    "dismissed_human": "مستبعدة بقرار المشرف",
    "none": "قيد المتابعة",
}

def hex_to_bgr(hex_str, fallback=(0, 0, 255)):
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except Exception:
        return fallback

def normalize_hex_color(hex_str, fallback="#ef4444"):
    s = str(hex_str or "").strip().lower()
    if re.fullmatch(r"#[0-9a-f]{6}", s):
        return s
    if re.fullmatch(r"#[0-9a-f]{3}", s):
        return "#" + "".join(ch * 2 for ch in s[1:])
    return fallback

def normalize_zone_mode(zone_mode, legacy_severity="critical"):
    zm = str(zone_mode or "").strip().lower()
    if zm in VALID_ZONE_MODES:
        return zm
    sev = str(legacy_severity or "").strip().lower()
    if sev == "safe":
        return "safe"
    if sev == "warning":
        return "warning"
    return "restricted"

def default_color_for_mode(mode):
    return {"safe": "#3b82f6", "warning": "#f59e0b", "restricted": "#ef4444"}.get(mode, "#ef4444")

def default_escalation_for_mode(mode):
    return {"safe": "no_alert", "warning": "pending_review", "restricted": "telegram_escalate"}.get(mode, "telegram_escalate")

def severity_from_mode(mode):
    return {"safe": "safe", "warning": "warning", "restricted": "critical"}.get(mode, "critical")

def normalize_rule_type(val, default="exception"):
    clean = str(val or "").strip()
    low = clean.lower()
    if low in ("sec", "security", "sec_rule"):
        return "sec_rule"
    return clean if clean in VALID_RULE_TYPES else default

def normalize_action_policy(val, default="telegram_escalate"):
    clean = str(val or "").strip()
    return clean if clean in VALID_ACTION_POLICIES else default

def load_rulebook_map():
    if not os.path.exists(DB_PATH):
        return {}
    try:
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM agent_memory ORDER BY id DESC").fetchall()
        conn.close()
        out = {}
        for r in rows:
            d = dict(r)
            d["rule_type"] = normalize_rule_type(d.get("rule_type"), "exception")
            d["action_on_violation"] = normalize_action_policy(d.get("action_on_violation"), "telegram_escalate")
            d["zone_name"] = (d.get("zone_name") or "عام").strip() or "عام"
            d["rule_text"] = (d.get("rule_text") or "").strip()
            out[int(d["id"])] = d
        return out
    except Exception:
        return {}


_PPE_POLICY_KEYWORDS = (
    "خوذة", "الخوذة", "فيست", "الفيست", "سترة", "السترة",
    "معدات الوقاية", "معدات السلامة", "الوقاية الشخصية",
    "hardhat", "helmet", "safety vest", "vest", "ppe",
)


def is_ppe_rule_text(text: str) -> bool:
    low = str(text or "").strip().lower()
    if not low:
        return False
    return any(kw in low for kw in _PPE_POLICY_KEYWORDS)


def zone_has_ppe_policy(pz: dict, rules_map: dict) -> bool:
    if not isinstance(pz, dict):
        return False
    if pz.get("zone_mode") == "safe" or pz.get("escalation_action") == "no_alert":
        return False
    for rid in (pz.get("linked_rule_ids") or []):
        try:
            r_obj = (rules_map or {}).get(int(rid))
        except Exception:
            r_obj = None
        if r_obj and r_obj.get("rule_type") != "exception" and is_ppe_rule_text(r_obj.get("rule_text") or ""):
            return True
    if is_ppe_rule_text(pz.get("policy_ar") or ""):
        return True
    return False


def evaluate_ppe_policy_gate(prepared_zones: list, rules_map: dict) -> dict:
    """Enable PPE (helmet/vest) violations only when an active PPE rule or PPE-linked zone exists."""
    active_zones = [pz for pz in (prepared_zones or []) if pz.get("active")]
    catalog_has_ppe = any(
        r.get("rule_type") != "exception" and is_ppe_rule_text(r.get("rule_text") or "")
        for r in (rules_map or {}).values()
    )
    zones_custom_ppe = any(
        pz.get("zone_mode") != "safe" and pz.get("escalation_action") != "no_alert" and is_ppe_rule_text(pz.get("policy_ar") or "")
        for pz in active_zones
    )
    if (not catalog_has_ppe) and (not zones_custom_ppe):
        return {"enabled": False, "mode": "disabled_no_catalog_ppe", "ppe_zone_ids": set()}
    if active_zones:
        ppe_zone_ids = {str(pz["id"]) for pz in active_zones if zone_has_ppe_policy(pz, rules_map)}
        if not ppe_zone_ids:
            return {"enabled": False, "mode": "disabled_no_zone_ppe", "ppe_zone_ids": set()}
        return {"enabled": True, "mode": "zones_only", "ppe_zone_ids": ppe_zone_ids}
    return {"enabled": True, "mode": "global_catalog", "ppe_zone_ids": set()}


def _ppe_box_allowed_by_gate(box, ppe_gate: dict, prepared_zones: list) -> bool:
    if not (ppe_gate or {}).get("enabled"):
        return False
    if ppe_gate.get("mode") != "zones_only":
        return True
    if not box or len(box) != 4:
        return False
    bx1, by1, bx2, by2 = box
    cx = int((bx1 + bx2) / 2)
    cy = int((by1 + by2) / 2)
    fy = int(by2)
    allowed_ids = ppe_gate.get("ppe_zone_ids") or set()
    for pz in (prepared_zones or []):
        if not pz.get("active") or str(pz.get("id")) not in allowed_ids:
            continue
        if cv2.pointPolygonTest(pz["poly"], (cx, cy), False) >= 0 or cv2.pointPolygonTest(pz["poly"], (cx, fy), False) >= 0:
            return True
    return False


def parse_clause_ids_json(raw_val) -> list:
    if isinstance(raw_val, list):
        items = raw_val
    elif isinstance(raw_val, str):
        s = raw_val.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            items = parsed if isinstance(parsed, list) else []
        except Exception:
            items = [x.strip() for x in re.findall(r"\d+", s)]
    else:
        return []
    out = []
    seen = set()
    for x in items:
        try:
            cid = int(x)
        except Exception:
            continue
        if cid > 0 and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def build_zone_clauses(zone_infos, rules_map: dict) -> list:
    """Build numbered clause descriptors strictly for rules linked to the given zone(s)."""
    clauses = []
    seen_ids = set()
    seen_texts = set()
    synth_id = 90001
    for z in (zone_infos or []):
        if not isinstance(z, dict):
            continue
        for raw_rid in (z.get("linked_rule_ids") or []):
            try:
                rid = int(raw_rid)
            except Exception:
                continue
            r_obj = (rules_map or {}).get(rid)
            if not r_obj:
                continue
            r_txt = str(r_obj.get("rule_text") or "").strip()
            if not r_txt or rid in seen_ids:
                continue
            seen_ids.add(rid)
            seen_texts.add(r_txt)
            clauses.append({
                "clause_id": rid,
                "clause_title": make_short_clause_title(r_txt),
                "clause_text": r_txt,
                "action_on_violation": normalize_action_policy(r_obj.get("action_on_violation"), "telegram_escalate"),
            })
        z_pol = str(z.get("policy_ar") or "").strip()
        if z_pol:
            for raw_part in z_pol.split("|"):
                part = re.sub(r"^\[Rule\s*ID\s*#\d+\]\s*", "", raw_part.strip(), flags=re.IGNORECASE).strip()
                if not part or part in seen_texts:
                    continue
                while synth_id in seen_ids:
                    synth_id += 1
                seen_ids.add(synth_id)
                seen_texts.add(part)
                z_esc = str(z.get("escalation_action") or "").strip()
                act_pol = z_esc if z_esc in VALID_ACTION_POLICIES else "telegram_escalate"
                clauses.append({
                    "clause_id": synth_id,
                    "clause_title": make_short_clause_title(part),
                    "clause_text": part,
                    "action_on_violation": act_pol,
                })
                synth_id += 1
    return clauses


def resolve_clauses_metadata(clause_ids: list, violated_policy_ar: str, rules_map: dict) -> list:
    """Resolve violated_clause_ids to [{clause_id, clause_title, clause_text}], with safe legacy fallback."""
    out = []
    seen = set()
    clean_ids = parse_clause_ids_json(clause_ids)
    for cid in clean_ids:
        r_obj = (rules_map or {}).get(cid)
        if r_obj and r_obj.get("rule_text"):
            r_txt = strip_internal_tracking_ids(r_obj["rule_text"])
            out.append({
                "clause_id": cid,
                "clause_title": make_short_clause_title(r_txt),
                "clause_text": r_txt,
            })
            seen.add(cid)
    if not out:
        raw_pol = strip_internal_tracking_ids(violated_policy_ar or "")
        if raw_pol:
            parts = [p.strip() for p in raw_pol.split("|") if p.strip()]
            for idx, ptxt in enumerate(parts, start=1):
                matched_cid = None
                for r_id, r_obj in (rules_map or {}).items():
                    if strip_internal_tracking_ids(r_obj.get("rule_text") or "") == ptxt:
                        matched_cid = int(r_id)
                        break
                cid_val = matched_cid if matched_cid is not None else (clean_ids[idx - 1] if idx - 1 < len(clean_ids) else idx)
                if cid_val in seen and matched_cid is None:
                    cid_val = 95000 + idx
                seen.add(cid_val)
                out.append({
                    "clause_id": int(cid_val),
                    "clause_title": make_short_clause_title(ptxt),
                    "clause_text": ptxt,
                })
    return out


def enrich_violation_record(rec: dict, rules_map: dict, is_person: bool = True) -> dict:
    """Attach clean Arabic violation_title, visual_evidence, violated_clause_ids, and violated_clauses with legacy fallback."""
    out = dict(rec or {})
    if is_person:
        raw_title = out.get("violation_title") or out.get("status_label") or "مخالفة سلامة مهنية"
        raw_ev = out.get("visual_evidence") or out.get("ai_summary") or out.get("evidence_notes") or ""
        raw_pol = out.get("violated_policy_ar") or ""
        raw_act = out.get("ai_action") or ""
        raw_cids = out.get("violated_clause_ids")
    else:
        raw_title = out.get("violation_title") or out.get("incident_type_ar") or out.get("type") or "مخالفة سلامة مهنية"
        raw_ev = out.get("visual_evidence") or out.get("ai_summary") or out.get("details") or ""
        raw_pol = out.get("violated_policy_ar") or ""
        raw_act = out.get("ai_action") or ""
        raw_cids = out.get("violated_clause_ids")
        if not raw_cids and out.get("matched_rule_id"):
            raw_cids = [int(out["matched_rule_id"])]

    clean_title = strip_internal_tracking_ids(raw_title) or "مخالفة سلامة مهنية"
    clean_ev = strip_internal_tracking_ids(raw_ev) or clean_title
    clean_pol = strip_internal_tracking_ids(raw_pol)
    cids = parse_clause_ids_json(raw_cids)
    clauses_meta = out.get("violated_clauses")
    if not isinstance(clauses_meta, list) or not clauses_meta:
        clauses_meta = resolve_clauses_metadata(cids, clean_pol, rules_map)
    if not cids and clauses_meta:
        cids = [int(c["clause_id"]) for c in clauses_meta if str(c.get("clause_id", "")).isdigit()]

    clean_act = _specific_action_for_violation(
        f"{clean_title} {clean_ev}",
        clean_pol,
        str(out.get("breached_zones") or out.get("zone_name") or ""),
        strip_internal_tracking_ids(raw_act),
        category=str(out.get("crime_category") or ""),
    ) if strip_internal_tracking_ids(raw_act) else ""

    out["violation_title"] = clean_title
    out["visual_evidence"] = clean_ev
    out["violated_clause_ids"] = cids
    out["violated_clauses"] = clauses_meta
    if out.get("breached_zones"):
        cleaned_bz = strip_internal_tracking_ids(out.get("breached_zones"))
        out["breached_zones"] = cleaned_bz or "نطاق العمل العام"
    if out.get("zone_name"):
        cleaned_zn = strip_internal_tracking_ids(out.get("zone_name"))
        out["zone_name"] = cleaned_zn or "نطاق العمل العام"
    if clean_act:
        out["ai_action"] = clean_act
    if is_person:
        out["status_label"] = strip_internal_tracking_ids(out.get("status_label") or clean_title) or clean_title
        out["ai_summary"] = clean_ev
        out["evidence_notes"] = clean_ev
    else:
        out["type"] = clean_title
        out["incident_type_ar"] = clean_title
        out["ai_summary"] = clean_ev
        out["details"] = clean_ev
    out["violated_policy_ar"] = clean_pol
    return out

def apply_manager_action_to_tier(
    base_tier,
    manager_action,
    is_real_threat=True,
    is_friendly=False,
    confidence=0,
    matched_rule_id=0,
):
    if base_tier in ("dismissed_ai", "dismissed_human"):
        return base_tier, False
    act = normalize_action_policy(manager_action, "telegram_escalate")
    if act == "log_only":
        return "logged_only", False
    if act == "pending_review":
        return "pending_review", False
    if act == "telegram_escalate":
        if base_tier == "auto_dispatched":
            return "auto_dispatched", True
        if int(matched_rule_id or 0) > 0 and is_real_threat and (not is_friendly) and int(confidence or 0) >= 70:
            return "auto_dispatched", True
        return base_tier, False
    return base_tier, (base_tier == "auto_dispatched")

os.makedirs(EVIDENCE_DIR, exist_ok=True)
os.makedirs(INCIDENTS_DIR, exist_ok=True)
os.makedirs(TEST_VIDS_DIR, exist_ok=True)
os.makedirs(DEMO_VIDS_DIR, exist_ok=True)
os.makedirs(SAMPLE_POLICIES_DIR, exist_ok=True)
os.makedirs(MEMORY_REFS_DIR, exist_ok=True)

ANALYSIS_LOCK = threading.Lock()
MODEL_INFER_LOCK = threading.Lock()
MODEL_INSTANCE = None
WEAPON_MODEL_INSTANCE = None
WEAPON_MODEL_LOAD_FAILED = False
WEAPON_MODEL_CLASSES = []
PPE_MODEL_INSTANCE = None
PPE_MODEL_LOAD_FAILED = False
PPE_MODEL_CLASSES = []
INDUSTRIAL_MODEL_INSTANCE = None
INDUSTRIAL_MODEL_LOAD_FAILED = False
INDUSTRIAL_MODEL_BACKEND = "uninitialized"
INDUSTRIAL_MODEL_CLASSES = []

def get_yolo_model():
    global MODEL_INSTANCE
    if MODEL_INSTANCE is None:
        MODEL_INSTANCE = YOLO(MODEL_PATH)
    return MODEL_INSTANCE

IGNORED_WEAPON_CLASSES = {"explosion"}
ALLOWED_WEAPON_TOKENS = ("gun", "pistol", "rifle", "weapon", "knife", "grenade")

def is_allowed_weapon_class(cls_name):
    low = str(cls_name or "").strip().lower()
    if not low or any(ign in low for ign in IGNORED_WEAPON_CLASSES):
        return False
    return any(tok in low for tok in ALLOWED_WEAPON_TOKENS)

def weapon_class_ar(cls_name):
    low = str(cls_name or "").strip().lower()
    if "knife" in low:
        return "أداة حادة (سكين)"
    if "grenade" in low:
        return "قنبلة / جسم متفجر"
    return "سلاح ناري"

def get_weapon_model():
    global WEAPON_MODEL_INSTANCE, WEAPON_MODEL_LOAD_FAILED, WEAPON_MODEL_CLASSES
    if WEAPON_MODEL_INSTANCE is not None:
        return WEAPON_MODEL_INSTANCE
    if WEAPON_MODEL_LOAD_FAILED or not os.path.exists(WEAPON_MODEL_PATH):
        return None
    try:
        wm = YOLO(WEAPON_MODEL_PATH)
        names_obj = getattr(wm, "names", {})
        if isinstance(names_obj, dict):
            raw_classes = [str(v) for _, v in sorted(names_obj.items(), key=lambda kv: int(kv[0]))]
        elif isinstance(names_obj, (list, tuple)):
            raw_classes = [str(v) for v in names_obj]
        else:
            raw_classes = []
        WEAPON_MODEL_CLASSES = [c for c in raw_classes if is_allowed_weapon_class(c)]
        WEAPON_MODEL_INSTANCE = wm
        print(f"[Weapon Model] Loaded {WEAPON_MODEL_PATH} active_classes={WEAPON_MODEL_CLASSES} (ignored={list(IGNORED_WEAPON_CLASSES)})")
        return WEAPON_MODEL_INSTANCE
    except Exception as e:
        WEAPON_MODEL_LOAD_FAILED = True
        print(f"[Weapon Model Error] {type(e).__name__}: {e}")
        return None

def classify_ppe_label(cls_name):
    low = str(cls_name or "").strip().lower()
    if any(tok in low for tok in ("no-hardhat", "no_hardhat", "no-helmet", "no_helmet", "no-safety vest", "no_safety_vest", "no-vest", "no_vest")):
        return "violation"
    if any(tok in low for tok in ("hardhat", "helmet", "safety vest", "vest")):
        return "gear"
    if "machinery" in low or "forklift" in low:
        return "machinery"
    if "vehicle" in low:
        return "vehicle"
    return "other"

def ppe_label_ar(cls_name):
    low = str(cls_name or "").strip().lower()
    if "hardhat" in low or "helmet" in low:
        return "بدون خوذة أمان (NO-Hardhat)" if "no" in low else "خوذة أمان (Hardhat)"
    if "vest" in low:
        return "بدون فيست عاكس (NO-Safety Vest)" if "no" in low else "فيست سلامة (Safety Vest)"
    return str(cls_name)

def get_ppe_model():
    global PPE_MODEL_INSTANCE, PPE_MODEL_LOAD_FAILED, PPE_MODEL_CLASSES
    if PPE_MODEL_INSTANCE is not None:
        return PPE_MODEL_INSTANCE
    if PPE_MODEL_LOAD_FAILED or not os.path.exists(PPE_MODEL_PATH):
        return None
    try:
        pm = YOLO(PPE_MODEL_PATH)
        names_obj = getattr(pm, "names", {})
        if isinstance(names_obj, dict):
            PPE_MODEL_CLASSES = [str(v) for _, v in sorted(names_obj.items(), key=lambda kv: int(kv[0]))]
        elif isinstance(names_obj, (list, tuple)):
            PPE_MODEL_CLASSES = [str(v) for v in names_obj]
        else:
            PPE_MODEL_CLASSES = []
        PPE_MODEL_INSTANCE = pm
        print(f"[PPE Model] Loaded {PPE_MODEL_PATH} classes={PPE_MODEL_CLASSES}")
        return PPE_MODEL_INSTANCE
    except Exception as e:
        PPE_MODEL_LOAD_FAILED = True
        print(f"[PPE Model Error] {type(e).__name__}: {e}")
        return None

def classify_industrial_category(cls_name):
    low = str(cls_name or "").strip().lower()
    if any(tok in low for tok in ("forklift", "pallet jack", "truck", "car", "vehicle", "bus", "motorcycle", "bicycle")):
        return "forklift_vehicle"
    if any(tok in low for tok in ("cardboard box", "wooden pallet", "box", "pallet", "suitcase", "backpack", "handbag")):
        return "box_pallet"
    return "equipment"

def format_industrial_label(cls_name, idx_num=None):
    low = str(cls_name or "").strip().lower()
    if "forklift" in low:
        base = "Forklift"
    elif "pallet jack" in low:
        base = "Pallet Jack"
    elif "wooden pallet" in low or "pallet" in low:
        base = "Pallet"
    elif "cardboard box" in low or low == "box" or "suitcase" in low:
        base = "Box"
    elif "backpack" in low or "handbag" in low:
        base = "Bag"
    elif "cylinder" in low:
        base = "Cylinder"
    elif "extinguisher" in low:
        base = "Extinguisher"
    elif "truck" in low:
        base = "Truck"
    elif "car" in low:
        base = "Car"
    elif "machine" in low or "machinery" in low:
        base = "Machinery"
    else:
        base = str(cls_name).title()
    return f"{base} #{idx_num}" if (idx_num is not None and classify_industrial_category(cls_name) == "forklift_vehicle") else base

def get_industrial_object_model():
    global INDUSTRIAL_MODEL_INSTANCE, INDUSTRIAL_MODEL_LOAD_FAILED, INDUSTRIAL_MODEL_BACKEND, INDUSTRIAL_MODEL_CLASSES
    if INDUSTRIAL_MODEL_INSTANCE is not None:
        return INDUSTRIAL_MODEL_INSTANCE
    if INDUSTRIAL_MODEL_LOAD_FAILED:
        return None
    if YOLOWorld is None:
        INDUSTRIAL_MODEL_LOAD_FAILED = True
        INDUSTRIAL_MODEL_BACKEND = "fallback"
        INDUSTRIAL_MODEL_CLASSES = ["machinery", "vehicle", "backpack", "suitcase", "handbag", "bottle", "chair", "car", "truck", "bus", "motorcycle", "bicycle"]
        return None
    try:
        wm = YOLOWorld(INDUSTRIAL_MODEL_PATH)
        wm.set_classes(list(INDUSTRIAL_WORLD_CLASSES))
        INDUSTRIAL_MODEL_INSTANCE = wm
        INDUSTRIAL_MODEL_BACKEND = "yolo_world"
        INDUSTRIAL_MODEL_CLASSES = list(INDUSTRIAL_WORLD_CLASSES)
        print(f"[Industrial Model] Loaded YOLOWorld ({INDUSTRIAL_MODEL_PATH}) classes={INDUSTRIAL_MODEL_CLASSES}")
        return INDUSTRIAL_MODEL_INSTANCE
    except Exception as e:
        INDUSTRIAL_MODEL_LOAD_FAILED = True
        INDUSTRIAL_MODEL_BACKEND = "fallback"
        INDUSTRIAL_MODEL_CLASSES = ["machinery", "vehicle", "backpack", "suitcase", "handbag", "bottle", "chair", "car", "truck", "bus", "motorcycle", "bicycle"]
        print(f"[Industrial Model Fallback] YOLOWorld unavailable ({type(e).__name__}: {e}); using local PPE+COCO industrial fallback.")
        return None

def get_engine_ai_status():
    ai_st = get_ai_runtime_status()
    w_ready = (WEAPON_MODEL_INSTANCE is not None) or ((not WEAPON_MODEL_LOAD_FAILED) and os.path.exists(WEAPON_MODEL_PATH))
    p_ready = (PPE_MODEL_INSTANCE is not None) or ((not PPE_MODEL_LOAD_FAILED) and os.path.exists(PPE_MODEL_PATH))
    i_ready = (INDUSTRIAL_MODEL_INSTANCE is not None) or ((not INDUSTRIAL_MODEL_LOAD_FAILED) and os.path.exists(INDUSTRIAL_MODEL_PATH))
    return {
        "weapon_model_loaded": bool(w_ready),
        "weapon_model_classes": list(WEAPON_MODEL_CLASSES),
        "ppe_model_loaded": bool(p_ready),
        "ppe_model_classes": list(PPE_MODEL_CLASSES),
        "industrial_model_loaded": bool(i_ready),
        "industrial_model_backend": INDUSTRIAL_MODEL_BACKEND,
        "industrial_model_classes": list(INDUSTRIAL_MODEL_CLASSES),
        "gemini_model_used": ai_st.get("gemini_model_used", ""),
        "quota_exhausted": bool(ai_st.get("quota_exhausted", False)),
        "last_error": ai_st.get("last_error", ""),
    }

def clear_jpg_files(directory):
    if not os.path.exists(directory):
        return
    for fname in os.listdir(directory):
        if fname.lower().endswith(".jpg"):
            try:
                os.remove(os.path.join(directory, fname))
            except OSError:
                pass

def prune_evidence_dir(directory, max_files=150):
    if not os.path.exists(directory) or max_files < 1:
        return 0
    jpgs = []
    for fname in os.listdir(directory):
        if fname.lower().endswith(".jpg"):
            full_p = os.path.join(directory, fname)
            try:
                jpgs.append((os.path.getmtime(full_p), full_p))
            except OSError:
                pass
    if len(jpgs) <= max_files:
        return 0
    jpgs.sort(key=lambda item: item[0])
    removed = 0
    for _, old_path in jpgs[: len(jpgs) - max_files]:
        try:
            os.remove(old_path)
            removed += 1
        except OSError:
            pass
    return removed

def resolve_video_file_path(video_filename=None):
    vname = os.path.basename(video_filename or "")
    if vname:
        for base_dir in (DEMO_VIDS_DIR, TEST_VIDS_DIR):
            cand = os.path.join(base_dir, vname)
            if os.path.exists(cand):
                return cand
    for fallback_name in list_available_videos():
        for base_dir in (DEMO_VIDS_DIR, TEST_VIDS_DIR):
            cand = os.path.join(base_dir, fallback_name)
            if os.path.exists(cand):
                return cand
    return os.path.join(TEST_VIDS_DIR, vname or "test_6_people.mp4")

def extract_reference_frame(video_filename=None):
    cfg = load_zones_config()
    vname = os.path.basename(video_filename or cfg.get("video_source", "test_6_people.mp4")) or "test_6_people.mp4"
    target_path = resolve_video_file_path(vname)
    if not os.path.exists(target_path):
        return False
    cap = cv2.VideoCapture(target_path)
    if not cap.isOpened():
        return False
    try:
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_idx = 14 if total_f > 15 else 0
        if target_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ret, frm = cap.read()
        if (not ret or frm is None) and target_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frm = cap.read()
        if ret and frm is not None:
            cv2.imwrite(REF_IMG_PATH, frm, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            return True
        return False
    finally:
        cap.release()

# فئات الكائنات الشاملة (أشخاص، مركبات، دراجات نارية، حقائب، معدات مساعدة، وأدوات حادة/أسلحة افتراضية)
TARGET_CLASSES = [0, 1, 2, 3, 5, 7, 24, 26, 28, 39, 43, 56, 76]
VEHICLE_CLASSES = {1, 2, 3, 5, 7}
BAG_CLASSES = {24, 26, 28}
FALLBACK_IND_CLASSES = {24, 26, 28, 39, 56}
FALLBACK_IND_NAMES = {
    24: "backpack",
    26: "handbag",
    28: "suitcase",
    39: "bottle",
    56: "chair",
}
WEAPON_CLASSES = {43, 76}

CLASS_NAMES_AR = {
    0: "شخص",
    1: "دراجة",
    2: "سيارة",
    3: "دراجة نارية",
    5: "حافلة",
    7: "شاحنة",
    24: "حقيبة ظهر",
    26: "حقيبة يد",
    28: "حقيبة / طرد",
    43: "أداة حادة / سلاح",
    76: "أداة حادة / سلاح"
}

DEFAULT_SAFE_POLICY_AR = "منطقة آمنة / استراحة — مسموح بخلع الخوذة والفيست العاكس (بدون إنذار)"
DEFAULT_ZONE_POLICY_AR = "ممنوع دخول منطقة الإنتاج بدون خوذة أمان (Hardhat) وفيست عاكس (Safety Vest)"
DEFAULT_WARN_POLICY_AR = "ممر رافعات شوكية — مراقبة الالتزام بإجراءات السلامة والتشغيل"

app = FastAPI(title="SafeGuard HSE - رقيب السلامة")
PROCESSED_FRAMES = []
VIDEO_FPS = 24.0
LIVE_FRAME_LOCK = threading.Lock()
LAST_LIVE_RAW_FRAME_JPEG: bytes = b""
FIRE_ALERT_STATUS = {"detected": False, "first_sec": None, "max_intensity": 0.0, "snapshot": ""}
SCENE_INCIDENTS = []
LAST_RUN_STATS = {
    "raw_person_count": 0,
    "total_detected_count": 0,
    "saved_event_count": 0,
    "dismissed_ai_count": 0,
    "deduplicated_count": 0,
    "storage_saved_pct": 0.0,
    "video_source": "",
}
IOT_LOCK = threading.Lock()
IOT_STATE = {
    "pa_alarm_active": False,
    "suppression_status": "standby",
    "active_emergency_type": "",
    "active_emergency_zone": "",
    "active_emergency_time_sec": 0.0,
    "active_emergency_summary": "",
    "emergency_acknowledged": False,
    "webhook_configured": bool(os.getenv("IOT_EMERGENCY_WEBHOOK_URL", "").strip()),
    "last_iot_payload": {},
    "iot_logs": [],
}

def get_iot_state_snapshot() -> dict:
    webhook_url = os.getenv("IOT_EMERGENCY_WEBHOOK_URL", "").strip()
    with IOT_LOCK:
        IOT_STATE["webhook_configured"] = bool(webhook_url)
        return {
            "pa_alarm_active": bool(IOT_STATE["pa_alarm_active"]),
            "suppression_status": IOT_STATE["suppression_status"],
            "active_emergency_type": IOT_STATE["active_emergency_type"],
            "active_emergency_zone": IOT_STATE["active_emergency_zone"],
            "active_emergency_time_sec": float(IOT_STATE["active_emergency_time_sec"] or 0.0),
            "active_emergency_summary": IOT_STATE["active_emergency_summary"],
            "emergency_acknowledged": bool(IOT_STATE["emergency_acknowledged"]),
            "webhook_configured": bool(IOT_STATE["webhook_configured"]),
            "last_iot_payload": dict(IOT_STATE["last_iot_payload"] or {}),
            "iot_logs": list(IOT_STATE["iot_logs"] or []),
        }

def _post_iot_webhook_bg(url: str, payload: dict):
    try:
        with httpx.Client(timeout=5.0) as client:
            client.post(url, json=payload)
    except Exception as e:
        print(f"[IoT Webhook Notice] Delivery skipped/offline ({type(e).__name__})")

def _record_iot_dispatch_locked(
    command: str,
    topic: str,
    zone: str,
    fail_safe_verified: bool,
    label_ar: str,
    emergency_type: str = "",
) -> dict:
    webhook_url = os.getenv("IOT_EMERGENCY_WEBHOOK_URL", "").strip()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    payload = {
        "protocol": "MQTT/Webhook-Bridge-v1",
        "topic": topic,
        "command": command,
        "zone": (zone or "").strip() or "الموقع العام",
        "emergency_type": emergency_type or IOT_STATE.get("active_emergency_type") or "",
        "fail_safe_verified": bool(fail_safe_verified),
        "mode": "webhook" if webhook_url else "industrial_simulation",
        "timestamp": now_str,
    }
    IOT_STATE["webhook_configured"] = bool(webhook_url)
    IOT_STATE["last_iot_payload"] = payload
    IOT_STATE["iot_logs"].insert(0, {
        "timestamp": now_str,
        "command": command,
        "topic": topic,
        "zone": payload["zone"],
        "label_ar": label_ar,
        "fail_safe_verified": bool(fail_safe_verified),
    })
    IOT_STATE["iot_logs"] = IOT_STATE["iot_logs"][:10]
    if webhook_url:
        threading.Thread(target=_post_iot_webhook_bg, args=(webhook_url, payload), daemon=True).start()
    return payload

def reset_iot_state_standby(reason: str = "", log_action: bool = True, acknowledged: bool = True) -> dict:
    with IOT_LOCK:
        IOT_STATE["pa_alarm_active"] = False
        IOT_STATE["suppression_status"] = "standby"
        IOT_STATE["active_emergency_type"] = ""
        IOT_STATE["active_emergency_zone"] = ""
        IOT_STATE["active_emergency_time_sec"] = 0.0
        IOT_STATE["active_emergency_summary"] = ""
        IOT_STATE["emergency_acknowledged"] = bool(acknowledged)
        if log_action:
            lbl = reason.strip() or "إعادة ضبط أنظمة الطوارئ (PA والإطفاء) إلى وضع الاستعداد"
            _record_iot_dispatch_locked(
                "RESET_ALL_STANDBY",
                "safeguard/plc/reset",
                "الموقع العام",
                True,
                lbl,
                emergency_type="",
            )
    return get_iot_state_snapshot()

def trigger_emergency_iot_auto(emergency_type: str, zone: str = "الموقع العام", time_sec: float = 0.0, summary: str = "") -> dict:
    e_type = "fire_smoke" if emergency_type == "fire_smoke" else "workplace_accident"
    z_clean = (zone or "").strip() or "الموقع العام"
    with IOT_LOCK:
        IOT_STATE["emergency_acknowledged"] = False
        IOT_STATE["active_emergency_type"] = e_type
        IOT_STATE["active_emergency_zone"] = z_clean
        IOT_STATE["active_emergency_time_sec"] = float(time_sec or 0.0)
        IOT_STATE["active_emergency_summary"] = (summary or "").strip()
        IOT_STATE["pa_alarm_active"] = True
        if e_type == "fire_smoke":
            if IOT_STATE["suppression_status"] != "activated":
                IOT_STATE["suppression_status"] = "armed"
            _record_iot_dispatch_locked(
                "PA_EVACUATE_AND_ARM_SUPPRESSION",
                "safeguard/plc/fire_emergency",
                z_clean,
                False,
                f"تفعيل سماعات الإخلاء (PA) وتجهيز منظومة الإطفاء (Fail-Safe) — {z_clean}",
                emergency_type="fire_smoke",
            )
        else:
            _record_iot_dispatch_locked(
                "PA_MEDICAL_SAFETY_ALERT",
                "safeguard/plc/pa_audio",
                z_clean,
                False,
                f"تفعيل سماعات الطوارئ الطبية والسلامة (PA) — {z_clean}",
                emergency_type="workplace_accident",
            )
    return get_iot_state_snapshot()

LIVE_AGENT_PERSIST_SEC = 1.5
DEDUP_COOLDOWN_SEC = max(1.0, float(os.getenv("DEDUP_COOLDOWN_SEC", "25.0")))
LIVE_AGENT_COOLDOWN_SEC = max(DEDUP_COOLDOWN_SEC, 45.0)
LIVE_AGENT_MAX_CALLS_PER_SESSION = 12
LIVE_AGENT_QUEUE_MAXSIZE = 3

LIVE_AGENT_LOCK = threading.Lock()
LIVE_AGENT_QUEUE = queue.Queue(maxsize=LIVE_AGENT_QUEUE_MAXSIZE)
LIVE_AGENT_WORKER_STARTED = False
LIVE_AGENT_WORKER_THREAD = None
LIVE_AGENT_STATE = {
    "enabled": True,
    "calls_used": 0,
    "dismissed_count": 0,
    "dedup_skipped_count": 0,
    "max_calls": LIVE_AGENT_MAX_CALLS_PER_SESSION,
    "cooldown_sec": LIVE_AGENT_COOLDOWN_SEC,
    "dedup_cooldown_sec": DEDUP_COOLDOWN_SEC,
    "persist_sec": LIVE_AGENT_PERSIST_SEC,
    "cooldown_map": {},
    "touch_throttle_map": {},
    "last_result": "",
    "last_error": "",
    "last_ts": "",
}


def crop_clean_with_padding(clean_frame, bbox, pad_ratio: float = 0.25):
    """Crop bbox from an un-annotated clean frame with symmetrical padding clamped to frame bounds."""
    if clean_frame is None or getattr(clean_frame, "size", 0) == 0 or not bbox or len(bbox) != 4:
        return None
    fh, fw = clean_frame.shape[:2]
    try:
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    except Exception:
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    pad_x = int(round(bw * float(pad_ratio)))
    pad_y = int(round(bh * float(pad_ratio)))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(fw, x2 + pad_x)
    cy2 = min(fh, y2 + pad_y)
    if cx2 <= cx1 + 4 or cy2 <= cy1 + 4:
        return None
    crop = clean_frame[cy1:cy2, cx1:cx2]
    if crop is None or getattr(crop, "size", 0) == 0:
        return None
    return crop.copy()


def normalize_zone_group(zone_name: str) -> str:
    """Normalize a zone name to its logical base group (e.g. 'سير الرافعات 2' / 'ممر الرافعات - يمين' -> 'سير الرافعات' / 'ممر الرافعات')."""
    cleaned = strip_internal_tracking_ids(zone_name or "")
    if not cleaned or cleaned in ("—", "-"):
        return "general"
    parts = [p.strip() for p in re.split(r"[،,]+", cleaned) if p.strip() and p.strip() not in ("—", "-")]
    if not parts:
        return "general"
    norm_parts = []
    for raw_seg in parts:
        seg = raw_seg
        seg = re.sub(r"^(.{2,}?)\s*\([^)]{1,24}\)\s*$", r"\1", seg).strip()
        for _ in range(4):
            prev = seg
            seg = re.sub(r"[\s\-–—_#:/|]+$", "", seg)
            seg = re.sub(r"^(.{2,}?)\s*[-–—/|:]\s*[^-–—/|:]+$", r"\1", seg)
            seg = re.sub(r"^(.{2,}?)[\s_#-]*[0-9٠-٩]+$", r"\1", seg)
            seg = re.sub(
                r"^(.{2,}?)\s+(?:يمين|يسار|شمال|جنوب|شرق|غرب|أمام|امام|خلف|علوي|سفلي|داخلي|خارجي|فرعي|left|right|north|south|east|west|upper|lower|inner|outer|sub)$",
                r"\1",
                seg,
                flags=re.IGNORECASE,
            )
            seg = re.sub(r"^(.{2,}?)\s+[أابجدهـA-Za-z]$", r"\1", seg)
            seg = seg.strip()
            if seg == prev:
                break
        seg = re.sub(r"[أإآٱ]", "ا", seg)
        seg = re.sub(r"\s{2,}", " ", seg).strip().lower()
        if seg and seg not in norm_parts:
            norm_parts.append(seg)
    return " ، ".join(sorted(norm_parts)) if norm_parts else "general"


def merge_subzone_into_event_record(rec: dict, subzone_name: str) -> bool:
    """Quietly append a new sub-zone name to an existing event record without duplication."""
    if not isinstance(rec, dict):
        return False
    cleaned_in = strip_internal_tracking_ids(subzone_name or "")
    if not cleaned_in or cleaned_in in ("—", "-"):
        return False
    incoming_parts = [p.strip() for p in re.split(r"[،,]+", cleaned_in) if p.strip() and p.strip() not in ("—", "-")]
    if not incoming_parts:
        return False

    has_bz = "breached_zones" in rec
    has_zn = "zone_name" in rec
    cur_raw = str((rec.get("breached_zones") if has_bz else rec.get("zone_name")) or "")
    existing_parts = [p.strip() for p in re.split(r"[،,]+", strip_internal_tracking_ids(cur_raw)) if p.strip() and p.strip() not in ("—", "-")]
    existing_norm = {re.sub(r"\s{2,}", " ", p).strip().lower() for p in existing_parts}

    added = []
    for p in incoming_parts:
        pn = re.sub(r"\s{2,}", " ", p).strip().lower()
        if pn and pn not in existing_norm:
            existing_parts.append(p)
            existing_norm.add(pn)
            added.append(p)
    if not added:
        return False

    merged_zones = " ، ".join(existing_parts)
    if has_bz:
        rec["breached_zones"] = merged_zones
    if "zone_key" in rec:
        rec["zone_key"] = merged_zones
    if has_zn:
        rec["zone_name"] = merged_zones

    extra_tag = "شمل أيضاً: " + " ، ".join(added)
    for field in ("evidence_notes", "details", "ai_summary"):
        if field in rec:
            cur_txt = str(rec.get(field) or "").strip()
            if cur_txt and extra_tag not in cur_txt:
                rec[field] = f"{cur_txt} | {extra_tag}"
            elif not cur_txt and field != "ai_summary":
                rec[field] = extra_tag
    return True


def update_existing_event_duration(rec: dict, new_last_sec: float, extra_dwell: float = 0.0, subzone_name: str = ""):
    """Extend an existing active violation's end time, count, and optional sub-zone without creating a duplicate."""
    if not isinstance(rec, dict):
        return
    t_new = round(float(new_last_sec or 0.0), 2)
    cur_first = rec.get("first_seen_sec")
    if cur_first is None:
        cur_first = rec.get("time_sec") or t_new
        rec["first_seen_sec"] = round(float(cur_first), 2)
    cur_last = float(rec.get("last_seen_sec") if rec.get("last_seen_sec") is not None else cur_first)
    if t_new > cur_last:
        rec["last_seen_sec"] = t_new
    rec["occurrences_count"] = int(rec.get("occurrences_count") or 1) + 1
    if "max_dwell_sec" in rec:
        span_dwell = max(0.0, round(float(rec["last_seen_sec"]) - float(rec["first_seen_sec"]), 2))
        rec["max_dwell_sec"] = max(float(rec.get("max_dwell_sec") or 0.0), float(extra_dwell or 0.0), span_dwell)
    if subzone_name:
        merge_subzone_into_event_record(rec, subzone_name)


def find_active_dedup_match(
    dedup_store: dict,
    violation_type: str,
    event_sec: float,
    zone_name: str = "",
    track_id=None,
    cooldown_sec: Optional[float] = None,
    bbox=None,
    spatial_group_only: bool = False,
    torso_hist=None,
    same_person_only: bool = False,
    max_switch_gap_sec: float = 4.5,
):
    """Find an active incident within cooldown matching by track_id or logical zone_group.

    - spatial_group_only=True (for PPE): merges same track_id or nearby/overlapping bbox only (never swallows distant workers).
    - same_person_only=True (for recorded zone_breach): merges same track_id, or short-gap YOLO ID-switch
      of the same worker (gap <= max_switch_gap_sec, bounded anchor span <= cooldown_sec, and bbox/hist match).
    """
    if not isinstance(dedup_store, dict):
        return None
    eff_cd = float(DEDUP_COOLDOWN_SEC if cooldown_sec is None else cooldown_sec)
    vtype = str(violation_type or "general").strip().lower() or "general"
    t_val = float(event_sec or 0.0)
    by_track = dedup_store.setdefault("by_track", {})
    by_group = dedup_store.setdefault("by_group", {})
    by_group_list = dedup_store.setdefault("by_group_entries", {})

    tid_int = None
    try:
        if track_id is not None and str(track_id).strip() != "":
            cand_tid = int(track_id)
            if cand_tid > 0:
                tid_int = cand_tid
    except Exception:
        tid_int = None

    if tid_int is not None:
        t_entry = by_track.get((tid_int, vtype))
        if t_entry is not None and abs(t_val - float(t_entry.get("last_seen_sec") or 0.0)) <= eff_cd:
            return t_entry

    z_group = normalize_zone_group(zone_name)
    if same_person_only:
        entries = by_group_list.get((z_group, vtype), [])
        for entry in reversed(entries):
            anchor_t = float(entry.get("anchor_sec") if entry.get("anchor_sec") is not None else entry.get("last_seen_sec") or 0.0)
            last_t = float(entry.get("last_seen_sec") or 0.0)
            if abs(t_val - anchor_t) > eff_cd:
                continue
            if abs(t_val - last_t) > float(max_switch_gap_sec):
                continue
            ex_box = entry.get("bbox")
            ex_hist = entry.get("torso_hist")
            box_ok = (bbox is not None and ex_box is not None) and (
                boxes_overlap_or_close(bbox, ex_box, margin=65) or center_distance(bbox, ex_box) < 150.0
            )
            hist_ok = (torso_hist is not None and ex_hist is not None) and (hist_similarity(torso_hist, ex_hist) >= 0.50)
            if box_ok or hist_ok:
                return entry
        return None

    if spatial_group_only or vtype == "ppe_violation":
        entries = by_group_list.get((z_group, vtype), [])
        for entry in reversed(entries):
            anchor_t = float(entry.get("anchor_sec") if entry.get("anchor_sec") is not None else entry.get("last_seen_sec") or 0.0)
            if abs(t_val - anchor_t) > eff_cd:
                continue
            if abs(t_val - float(entry.get("last_seen_sec") or 0.0)) > eff_cd:
                continue
            ex_box = entry.get("bbox")
            if bbox is None or ex_box is None:
                if tid_int is None:
                    return entry
                continue
            if boxes_overlap_or_close(bbox, ex_box, margin=85) or center_distance(bbox, ex_box) < 155.0:
                return entry
        return None

    g_entry = by_group.get((z_group, vtype))
    if g_entry is not None and abs(t_val - float(g_entry.get("last_seen_sec") or 0.0)) <= eff_cd:
        return g_entry
    return None


def register_active_dedup_entry(
    dedup_store: dict,
    violation_type: str,
    last_seen_sec: float,
    record: dict,
    zone_name: str = "",
    track_id=None,
    existing_entry: Optional[dict] = None,
    bbox=None,
    torso_hist=None,
):
    """Index an active violation under its logical zone_group, spatial bbox, appearance hist, and track_id."""
    if not isinstance(dedup_store, dict):
        return None
    vtype = str(violation_type or "general").strip().lower() or "general"
    z_group = normalize_zone_group(zone_name)
    by_track = dedup_store.setdefault("by_track", {})
    by_group = dedup_store.setdefault("by_group", {})
    by_group_list = dedup_store.setdefault("by_group_entries", {})
    t_last = float(last_seen_sec or 0.0)
    if existing_entry is not None:
        entry = existing_entry
        entry["last_seen_sec"] = max(float(entry.get("last_seen_sec") or 0.0), t_last)
        if entry.get("anchor_sec") is None:
            entry["anchor_sec"] = t_last
        if bbox is not None:
            entry["bbox"] = bbox
        if torso_hist is not None and entry.get("torso_hist") is None:
            entry["torso_hist"] = torso_hist
    else:
        entry = {
            "anchor_sec": t_last,
            "last_seen_sec": t_last,
            "record": record,
            "bbox": bbox,
            "torso_hist": torso_hist,
        }
    by_group[(z_group, vtype)] = entry
    g_list = by_group_list.setdefault((z_group, vtype), [])
    if entry not in g_list:
        g_list.append(entry)
    try:
        if track_id is not None and str(track_id).strip() != "":
            tid_int = int(track_id)
            if tid_int > 0:
                by_track[(tid_int, vtype)] = entry
    except Exception:
        pass
    return entry


def _touch_live_existing_event(zone_name: str, inc_type: str, elapsed_sec: float, track_id=None):
    """Update the most recent matching active live incident (by track_id or zone_group) during cooldown."""
    z_clean = strip_internal_tracking_ids(zone_name or "")
    z_group = normalize_zone_group(z_clean)
    t_val = round(float(elapsed_sec or 0.0), 2)
    tid_int = None
    try:
        if track_id is not None and str(track_id).strip() != "":
            cand_tid = int(track_id)
            if cand_tid > 0:
                tid_int = cand_tid
    except Exception:
        tid_int = None

    matched_tids = []
    merged_zone_str = ""
    merged_notes_extra = False
    cat_target = "ppe_violation" if inc_type == "ppe_violation" else ("fire_smoke" if inc_type == "fire" else ("weapon" if inc_type == "weapon" else "zone_breach"))
    for sc in reversed(SCENE_INCIDENTS):
        if sc.get("source") != "live_webcam":
            continue
        if sc.get("review_status") in ("dismissed_ai", "dismissed_human"):
            continue
        sc_cat = sc.get("crime_category") or ""
        if sc_cat != cat_target:
            continue
        sc_zone = (sc.get("zone_name") or "").strip()
        sc_tids = [int(x) for x in (sc.get("suspect_track_ids") or []) if str(x).isdigit()]
        track_match = (tid_int is not None and tid_int in sc_tids)
        group_match = (not z_clean) or (normalize_zone_group(sc_zone) == z_group) or (cat_target != "zone_breach")
        if track_match or group_match:
            before_z = sc_zone
            update_existing_event_duration(sc, t_val, subzone_name=z_clean)
            if (sc.get("zone_name") or "").strip() != before_z:
                merged_zone_str = (sc.get("zone_name") or "").strip()
                merged_notes_extra = True
            matched_tids.extend(sc_tids)
            break
    if matched_tids:
        try:
            conn = sqlite3.connect(DB_PATH, timeout=15.0)
            c = conn.cursor()
            for tid in matched_tids:
                if merged_notes_extra and merged_zone_str:
                    c.execute(
                        """
                        UPDATE person_events
                        SET last_seen_sec = MAX(COALESCE(last_seen_sec, 0.0), ?),
                            occurrences_count = COALESCE(occurrences_count, 1) + 1,
                            max_dwell_sec = MAX(COALESCE(max_dwell_sec, 0.0), MAX(0.0, ? - COALESCE(first_seen_sec, ?))),
                            breached_zones = ?,
                            zone_key = ?
                        WHERE track_id = ?
                        """,
                        (t_val, t_val, t_val, merged_zone_str, merged_zone_str, tid),
                    )
                else:
                    c.execute(
                        """
                        UPDATE person_events
                        SET last_seen_sec = MAX(COALESCE(last_seen_sec, 0.0), ?),
                            occurrences_count = COALESCE(occurrences_count, 1) + 1,
                            max_dwell_sec = MAX(COALESCE(max_dwell_sec, 0.0), MAX(0.0, ? - COALESCE(first_seen_sec, ?)))
                        WHERE track_id = ?
                        """,
                        (t_val, t_val, t_val, tid),
                    )
            conn.commit()
            conn.close()
        except Exception:
            pass

def get_live_agent_status() -> dict:
    try:
        cfg_en = bool(load_zones_config().get("webcam_agent_enabled", True))
    except Exception:
        cfg_en = True
    with LIVE_AGENT_LOCK:
        LIVE_AGENT_STATE["enabled"] = cfg_en
        worker_alive = bool(LIVE_AGENT_WORKER_THREAD is not None and LIVE_AGENT_WORKER_THREAD.is_alive())
        return {
            "enabled": bool(LIVE_AGENT_STATE["enabled"]),
            "calls_used": int(LIVE_AGENT_STATE["calls_used"]),
            "max_calls": int(LIVE_AGENT_STATE["max_calls"]),
            "cooldown_sec": float(LIVE_AGENT_STATE["cooldown_sec"]),
            "persist_sec": float(LIVE_AGENT_STATE["persist_sec"]),
            "queue_size": int(LIVE_AGENT_QUEUE.qsize()),
            "worker_alive": worker_alive,
            "last_result": str(LIVE_AGENT_STATE.get("last_result") or ""),
            "last_error": str(LIVE_AGENT_STATE.get("last_error") or ""),
            "last_ts": str(LIVE_AGENT_STATE.get("last_ts") or ""),
        }

def reset_live_agent_session():
    with LIVE_AGENT_LOCK:
        LIVE_AGENT_STATE["calls_used"] = 0
        LIVE_AGENT_STATE["dismissed_count"] = 0
        LIVE_AGENT_STATE["dedup_skipped_count"] = 0
        LIVE_AGENT_STATE["cooldown_map"] = {}
        LIVE_AGENT_STATE["touch_throttle_map"] = {}
        LIVE_AGENT_STATE["last_error"] = ""
    while True:
        try:
            LIVE_AGENT_QUEUE.get_nowait()
            LIVE_AGENT_QUEUE.task_done()
        except queue.Empty:
            break
        except Exception:
            break

def evaluate_live_persistence_and_enqueue(
    persist_tracker: dict,
    active_candidates: dict,
    now_mono: float,
    enabled: bool = True,
) -> list:
    if not isinstance(persist_tracker, dict) or not isinstance(active_candidates, dict):
        return []
    for old_k in list(persist_tracker.keys()):
        if old_k not in active_candidates:
            persist_tracker.pop(old_k, None)
    if not enabled:
        return []

    enqueued = []
    for inc_type, cand in active_candidates.items():
        first_ts = persist_tracker.get(inc_type)
        if first_ts is None:
            persist_tracker[inc_type] = float(now_mono)
            continue
        if (float(now_mono) - float(first_ts)) < LIVE_AGENT_PERSIST_SEC:
            continue

        clean_frame = cand.get("clean_frame")
        if clean_frame is None:
            continue

        z_info_c = cand.get("zone_info") or {}
        zone_key_c = str(z_info_c.get("id") or z_info_c.get("name") or ("ppe_zone" if inc_type == "ppe_violation" else "general_camera"))
        zone_label_c = (z_info_c.get("name") or "").strip() or ("منطقة العمل والإنتاج (البث المباشر)" if inc_type == "ppe_violation" else "")
        cand_tid = cand.get("track_id")
        z_group_c = normalize_zone_group(zone_label_c or zone_key_c)
        should_touch_existing = False
        elapsed_c = round(float(cand.get("elapsed_sec") or 0.0), 2)

        with LIVE_AGENT_LOCK:
            if not bool(LIVE_AGENT_STATE.get("enabled", True)):
                continue
            track_cd_key = None
            try:
                if cand_tid is not None and int(cand_tid) > 0:
                    track_cd_key = (CAMERA_ID, "track", int(cand_tid), str(inc_type))
            except Exception:
                track_cd_key = None
            if str(inc_type) == "ppe_violation":
                pbox_c = cand.get("person_box") or cand.get("bbox")
                if track_cd_key is not None:
                    group_cd_key = track_cd_key
                elif pbox_c and len(pbox_c) == 4:
                    cx_cell = int(((pbox_c[0] + pbox_c[2]) * 0.5) // 160)
                    cy_cell = int(((pbox_c[1] + pbox_c[3]) * 0.5) // 160)
                    group_cd_key = (CAMERA_ID, "ppe_cell", cx_cell, cy_cell, z_group_c)
                else:
                    group_cd_key = (CAMERA_ID, "group", z_group_c, str(inc_type))
            else:
                group_cd_key = (CAMERA_ID, "group", z_group_c, str(inc_type))
            last_sent_group = LIVE_AGENT_STATE["cooldown_map"].get(group_cd_key, -1e9)
            last_sent_track = LIVE_AGENT_STATE["cooldown_map"].get(track_cd_key, -1e9) if track_cd_key else -1e9
            last_sent = max(float(last_sent_group), float(last_sent_track))
            eff_live_cd = max(DEDUP_COOLDOWN_SEC, LIVE_AGENT_COOLDOWN_SEC)
            if (float(now_mono) - float(last_sent)) < eff_live_cd:
                last_touch = LIVE_AGENT_STATE["touch_throttle_map"].get(group_cd_key, -1e9)
                if (float(now_mono) - float(last_touch)) >= 1.5:
                    LIVE_AGENT_STATE["touch_throttle_map"][group_cd_key] = float(now_mono)
                    LIVE_AGENT_STATE["dedup_skipped_count"] = int(LIVE_AGENT_STATE.get("dedup_skipped_count") or 0) + 1
                    should_touch_existing = True
            else:
                if int(LIVE_AGENT_STATE["calls_used"]) >= int(LIVE_AGENT_STATE["max_calls"]):
                    continue
                if LIVE_AGENT_QUEUE.full():
                    continue
                job = {
                    "inc_type": str(inc_type),
                    "clean_frame": clean_frame.copy(),
                    "elapsed_sec": elapsed_c,
                    "bbox": cand.get("bbox"),
                    "person_box": cand.get("person_box"),
                    "track_id": cand_tid,
                    "zone_info": dict(z_info_c) if z_info_c else None,
                    "label": str(cand.get("label") or inc_type),
                    "conf": float(cand.get("conf") or 0.0),
                    "fire_ratio": float(cand.get("fire_ratio") or 0.0),
                    "nearby_industrial": str(cand.get("nearby_industrial") or ""),
                }
                try:
                    LIVE_AGENT_QUEUE.put_nowait(job)
                    LIVE_AGENT_STATE["cooldown_map"][group_cd_key] = float(now_mono)
                    if track_cd_key:
                        LIVE_AGENT_STATE["cooldown_map"][track_cd_key] = float(now_mono)
                    LIVE_AGENT_STATE["calls_used"] = int(LIVE_AGENT_STATE["calls_used"]) + 1
                    persist_tracker.pop(inc_type, None)
                    enqueued.append(str(inc_type))
                except queue.Full:
                    pass

        if should_touch_existing:
            _touch_live_existing_event(zone_label_c, str(inc_type), elapsed_c, track_id=cand_tid)
    return enqueued

def _process_live_agent_job(job: dict):
    try:
        inc_type = str(job.get("inc_type") or "zone_breach")
        clean_frame = job.get("clean_frame")
        if clean_frame is None or getattr(clean_frame, "size", 0) == 0:
            return
        elapsed_sec = round(float(job.get("elapsed_sec") or 0.0), 2)
        ts_ms = int(time.time() * 1000)

        clean_fname = f"live_clean_{inc_type}_{ts_ms}.jpg"
        clean_abs = os.path.join(INCIDENTS_DIR, clean_fname)
        clean_rel = f"/incident_snapshots/{clean_fname}"
        cv2.imwrite(clean_abs, clean_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        ann_frame = clean_frame.copy()
        fh, fw = ann_frame.shape[:2]
        z_info = job.get("zone_info") or {}
        if inc_type == "zone_breach" and z_info.get("poly") is not None:
            try:
                poly_arr = np.array(z_info.get("poly"), dtype=np.int32)
                if poly_arr.ndim == 2 and len(poly_arr) >= 3:
                    z_ov = ann_frame.copy()
                    z_col_raw = z_info.get("color") or (0, 0, 255)
                    z_col = tuple(int(c) for c in z_col_raw) if isinstance(z_col_raw, (list, tuple)) and len(z_col_raw) == 3 else (0, 0, 255)
                    cv2.fillPoly(z_ov, [poly_arr], z_col)
                    cv2.addWeighted(z_ov, 0.22, ann_frame, 0.78, 0, ann_frame)
                    cv2.polylines(ann_frame, [poly_arr], True, z_col, 3)
            except Exception:
                pass
        bbox = job.get("bbox")
        person_box = job.get("person_box")
        draw_box = bbox or person_box
        if draw_box and len(draw_box) == 4:
            if inc_type == "fire" and bbox and len(bbox) == 4:
                fx, fy, fbw, fbh = map(int, bbox)
                cv2.rectangle(ann_frame, (fx, fy), (fx + fbw, fy + fbh), (0, 0, 255), 3)
            else:
                bx1, by1, bx2, by2 = map(int, draw_box)
                cv2.rectangle(ann_frame, (max(0, bx1), max(0, by1)), (min(fw, bx2), min(fh, by2)), (0, 0, 255), 3)
        draw_bottom_status_bar(ann_frame, [f"LIVE {inc_type.upper()} | {elapsed_sec}s"])
        ann_fname = f"live_ann_{inc_type}_{ts_ms}.jpg"
        ann_abs = os.path.join(INCIDENTS_DIR, ann_fname)
        ann_rel = f"/incident_snapshots/{ann_fname}"
        cv2.imwrite(ann_abs, ann_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        crop_rel = ""
        crop_box = person_box or (bbox if inc_type != "fire" else None)
        vcrop = crop_clean_with_padding(clean_frame, crop_box, pad_ratio=0.25)
        if vcrop is not None:
            vc_fname = f"live_violator_{inc_type}_{ts_ms}.jpg"
            cv2.imwrite(os.path.join(EVIDENCE_DIR, vc_fname), vcrop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            crop_rel = f"/evidence_crops/{vc_fname}"

        if inc_type == "zone_breach":
            vision_target_rel = ann_rel
        elif inc_type == "ppe_violation" and crop_rel:
            vision_target_rel = crop_rel
        else:
            vision_target_rel = clean_rel

        rules_map = load_rulebook_map()
        zone_name = (z_info.get("name") or "").strip() or "البث المباشر (Live Camera)"
        ind_ctx = f" | معدات/مركبات قريبة مرصودة: {job.get('nearby_industrial')}" if job.get("nearby_industrial") else ""
        conf_pct = int(round(float(job.get("conf") or 0.0) * 100))

        eff_action = ""
        policy_ar = ""
        zone_clauses = []
        crime_cat = "ppe_violation"
        is_crit_zone = False
        is_weapon_chk = False

        if inc_type == "fire":
            crime_cat = "fire_smoke"
            init_trig = "طوارئ حريق / لهب في البث المباشر"
            ctx_str = f"رصد محرك البث الحي مؤشر لهب بنسبة {job.get('fire_ratio', 0.0)}% عند الثانية {elapsed_sec}ث{ind_ctx}"
            policy_ar = "ممنوع وجود حريق أو لهب أو دخان في الموقع"
        elif inc_type == "weapon":
            crime_cat = "weapon"
            is_weapon_chk = True
            w_ar = weapon_class_ar(job.get("label"))
            init_trig = "فحص اشتباه وجود سلاح في البث المباشر"
            ctx_str = f"تحقق بصري محايد للبث الحي ({w_ar}، ثقة محلية {conf_pct}%) عند الثانية {elapsed_sec}ث للتأكد هل يحمل الشخص سلاحاً حقيقياً أم غرضاً عادياً."
            policy_ar = "ممنوع حيازة الأسلحة النارية أو الأدوات الخطيرة داخل الموقع"
        elif inc_type == "ppe_violation":
            crime_cat = "ppe_violation"
            p_ar = ppe_label_ar(job.get("label"))
            init_trig = f"رصد مخالفة سلامة مهنية: {p_ar}"
            ctx_str = f"رصد محرك معدات السلامة المحلي في البث الحي {p_ar} بنسبة {conf_pct}% عند الثانية {elapsed_sec}ث{ind_ctx}"
            policy_ar = DEFAULT_ZONE_POLICY_AR
            zone_name = "منطقة العمل والإنتاج (البث المباشر)"
        else:
            crime_cat = "zone_breach"
            is_crit_zone = (z_info.get("zone_mode") == "restricted" or z_info.get("severity") == "critical")
            zone_clauses = build_zone_clauses([z_info], rules_map)
            linked_actions = [c.get("action_on_violation") for c in zone_clauses if c.get("action_on_violation") in VALID_ACTION_POLICIES]
            policy_ar = " | ".join(c["clause_text"] for c in zone_clauses) or (
                DEFAULT_ZONE_POLICY_AR if is_crit_zone else DEFAULT_WARN_POLICY_AR
            )
            z_esc = str(z_info.get("escalation_action") or "").strip()
            if z_esc in VALID_ACTION_POLICIES:
                eff_action = z_esc
            elif linked_actions:
                esc_p = {"telegram_escalate": 3, "pending_review": 2, "log_only": 1}
                eff_action = max(linked_actions, key=lambda x: esc_p.get(x, 0))
            init_trig = f"رصد اشتباه مخالفة في نطاق ({zone_name})"
            ctx_str = f"البث المباشر — تواجد شخص داخل نطاق ({zone_name}) عند الثانية {elapsed_sec}ث{ind_ctx}"

        vres = verify_incident_with_vision(
            vision_target_rel,
            init_trig,
            context=ctx_str,
            policy_ar=policy_ar,
            db_path=DB_PATH,
            is_weapon_check=is_weapon_chk,
            zone_clauses=zone_clauses if zone_clauses else None,
            is_zone_breach=(inc_type == "zone_breach"),
        )

        if not vres.get("ai_verified"):
            tier = "pending_review" if eff_action != "log_only" else "logged_only"
            tg_sent = False
            if inc_type == "fire":
                vres["incident_type_ar"] = "اشتباه مؤشر لهب في البث الحي"
            elif inc_type == "weapon":
                vres["incident_type_ar"] = f"اشتباه {weapon_class_ar(job.get('label'))}"
                vres["confidence_score"] = max(50, conf_pct)
            elif inc_type == "ppe_violation":
                vres["incident_type_ar"] = f"مخالفة معدات سلامة: {ppe_label_ar(job.get('label'))}"
                vres["confidence_score"] = max(55, conf_pct)
            else:
                vres["incident_type_ar"] = f"مخالفة نطاق ({zone_name})"
                vres["confidence_score"] = 75 if is_crit_zone else 65
            vres["violation_title"] = vres["incident_type_ar"]
        else:
            m_rule_id = int(vres.get("matched_rule_id") or 0)
            v_clause_ids = parse_clause_ids_json(vres.get("violated_clause_ids"))
            if vres.get("violated_policy_ar"):
                policy_ar = strip_internal_tracking_ids(vres["violated_policy_ar"])
            elif m_rule_id in rules_map:
                policy_ar = strip_internal_tracking_ids(rules_map[m_rule_id]["rule_text"])
            elif zone_clauses and not vres.get("is_critical_emergency"):
                policy_ar = ""

            if not eff_action:
                if m_rule_id in rules_map:
                    eff_action = rules_map[m_rule_id]["action_on_violation"]
                elif vres.get("requested_action_policy") in VALID_ACTION_POLICIES:
                    eff_action = vres["requested_action_policy"]

            if is_weapon_chk and vres.get("is_real_threat"):
                vres["severity"] = "Critical"
                vres["confidence_score"] = max(92, int(vres.get("confidence_score") or 92))
                vres["is_friendly_or_joking"] = False

            base_tier = classify_escalation_tier(
                bool(vres.get("is_real_threat")),
                int(vres.get("confidence_score") or 0),
                vres.get("severity") or "Medium",
                bool(vres.get("is_friendly_or_joking")),
                is_critical_zone=False,
            )
            if eff_action:
                tier, tg_sent = apply_manager_action_to_tier(
                    base_tier,
                    eff_action,
                    is_real_threat=bool(vres.get("is_real_threat")),
                    is_friendly=bool(vres.get("is_friendly_or_joking")),
                    confidence=int(vres.get("confidence_score") or 0),
                    matched_rule_id=m_rule_id,
                )
            else:
                tier = base_tier
                tg_sent = (tier == "auto_dispatched")
                if tg_sent:
                    eff_action = "telegram_escalate"

        disp_snap = clean_rel if tier == "dismissed_ai" else ann_rel
        em_cat = str(vres.get("emergency_category") or "none")
        if inc_type == "fire":
            is_crit = (tier == "auto_dispatched")
        elif inc_type == "ppe_violation":
            is_crit = bool(vres.get("is_critical_emergency")) and em_cat in ("fire_smoke", "workplace_accident", "weapon") and (tier == "auto_dispatched")
        else:
            is_crit = bool(vres.get("is_critical_emergency")) and (tier == "auto_dispatched")

        v_title_clean = strip_internal_tracking_ids(vres.get("violation_title") or vres.get("incident_type_ar") or init_trig) or init_trig
        v_ev_clean = strip_internal_tracking_ids(vres.get("visual_evidence") or vres.get("arabic_summary") or "")
        v_cids = parse_clause_ids_json(vres.get("violated_clause_ids"))
        v_clauses_meta = vres.get("violated_clauses") or resolve_clauses_metadata(v_cids, policy_ar, rules_map)
        v_cids_json = json.dumps(v_cids)

        if tier == "dismissed_ai":
            with LIVE_AGENT_LOCK:
                LIVE_AGENT_STATE["dismissed_count"] = int(LIVE_AGENT_STATE.get("dismissed_count") or 0) + 1
                LIVE_AGENT_STATE["last_result"] = f"{inc_type} -> dismissed_ai ({int(vres.get('confidence_score') or 0)}%)"
                LIVE_AGENT_STATE["last_error"] = ""
                LIVE_AGENT_STATE["last_ts"] = datetime.now().strftime("%H:%M:%S")
            return

        scene_id = f"live_{ts_ms}_{inc_type}"
        live_tid = None
        if tier != "dismissed_ai":
            conn = sqlite3.connect(DB_PATH, timeout=30.0)
            conn.row_factory = sqlite3.Row
            try:
                c = conn.cursor()
                max_row = c.execute(
                    "SELECT COALESCE(MAX(track_id), 900000) AS m FROM person_events WHERE track_id >= 900000"
                ).fetchone()
                live_tid = int(max_row["m"]) + 1 if max_row else 900001
                if live_tid < 900001:
                    live_tid = 900001
                z_breach_col = 1 if tier == "auto_dispatched" else 0
                st_label = v_title_clean
                if tier == "pending_review":
                    st_label = f"مراجعة: {v_title_clean}"
                elif tier == "logged_only":
                    st_label = f"توثيق: {v_title_clean}"
                c.execute(
                    """
                    INSERT OR REPLACE INTO person_events
                    (track_id, camera_id, first_seen_sec, last_seen_sec, max_confidence, clothing_color,
                     evidence_image, zone_breach, breach_time_sec, breached_zones, max_dwell_sec,
                     status_label, suspicion_score, evidence_notes, incident_snapshot,
                     ai_verified, ai_is_threat, ai_confidence, review_status, ai_severity, ai_summary,
                     ai_action, violated_policy_ar, violated_clause_ids, violation_title, visual_evidence,
                     executed_action, telegram_sent, occurrences_count,
                     video_source, is_critical_emergency)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        live_tid,
                        CAMERA_ID,
                        elapsed_sec,
                        elapsed_sec,
                        round(max(float(job.get("conf") or 0.0), float(vres.get("confidence_score") or 0) / 100.0), 2),
                        "بث مباشر",
                        crop_rel,
                        z_breach_col,
                        elapsed_sec,
                        zone_name,
                        LIVE_AGENT_PERSIST_SEC,
                        st_label,
                        int(vres.get("confidence_score") or 70),
                        v_ev_clean or init_trig,
                        disp_snap,
                        1 if vres.get("ai_verified") else 0,
                        1 if tier != "dismissed_ai" else 0,
                        int(vres.get("confidence_score") or 0),
                        tier,
                        vres.get("severity") or "Medium",
                        v_ev_clean,
                        vres.get("recommended_action") or "",
                        policy_ar,
                        v_cids_json,
                        v_title_clean,
                        v_ev_clean,
                        eff_action,
                        1 if tg_sent else 0,
                        1,
                        "LIVE_WEBCAM",
                        1 if is_crit else 0,
                    ),
                )
                conn.commit()
            finally:
                conn.close()

        SCENE_INCIDENTS.append({
            "id": scene_id,
            "type": v_title_clean,
            "incident_type_ar": v_title_clean,
            "violation_title": v_title_clean,
            "visual_evidence": v_ev_clean,
            "crime_category": crime_cat,
            "is_critical_emergency": is_crit,
            "violated_policy_ar": policy_ar,
            "violated_clause_ids": v_cids,
            "violated_clauses": v_clauses_meta,
            "matched_rule_id": int(vres.get("matched_rule_id") or 0),
            "executed_action": eff_action if tier != "dismissed_ai" else "",
            "zone_name": zone_name,
            "suspect_description_ar": "",
            "suspect_track_ids": [live_tid] if live_tid is not None else [],
            "time_sec": elapsed_sec,
            "first_seen_sec": elapsed_sec,
            "last_seen_sec": elapsed_sec,
            "details": v_ev_clean or v_title_clean,
            "snapshot": disp_snap,
            "violator_crop": crop_rel,
            "ai_verified": bool(vres.get("ai_verified")),
            "ai_is_threat": (tier != "dismissed_ai"),
            "ai_confidence": int(vres.get("confidence_score") or 0),
            "is_friendly_or_joking": bool(vres.get("is_friendly_or_joking")),
            "review_status": tier,
            "ai_severity": vres.get("severity") or "Medium",
            "ai_summary": v_ev_clean,
            "ai_action": vres.get("recommended_action") or "",
            "telegram_sent": tg_sent,
            "occurrences_count": 1,
            "source": "live_webcam",
        })
        if len(SCENE_INCIDENTS) > 50:
            del SCENE_INCIDENTS[: len(SCENE_INCIDENTS) - 50]

        if inc_type == "fire" and tier != "dismissed_ai":
            FIRE_ALERT_STATUS.update({
                "detected": (tier == "auto_dispatched"),
                "first_sec": elapsed_sec,
                "max_intensity": float(job.get("fire_ratio") or 0.0),
                "snapshot": disp_snap,
                "ai_verified": bool(vres.get("ai_verified")),
                "ai_is_threat": True,
                "ai_confidence": int(vres.get("confidence_score") or 0),
                "review_status": tier,
                "ai_severity": vres.get("severity") or "Critical",
                "ai_summary": vres.get("arabic_summary") or "",
                "ai_action": vres.get("recommended_action") or "",
                "telegram_sent": tg_sent,
                "is_critical_emergency": is_crit,
            })

        if tg_sent:
            try:
                dispatch_telegram_alert(
                    image_path=disp_snap,
                    severity=vres.get("severity") or "High",
                    incident_type_ar=vres.get("incident_type_ar") or init_trig,
                    arabic_summary=vres.get("arabic_summary") or "",
                    recommended_action=vres.get("recommended_action") or "",
                    time_sec=elapsed_sec,
                    camera_id=CAMERA_ID,
                    violated_policy_ar=policy_ar,
                    source_type="person" if live_tid is not None else "scene",
                    item_id=str(live_tid) if live_tid is not None else scene_id,
                    zone_name=zone_name,
                    review_status=tier,
                    is_critical_emergency=is_crit,
                )
            except Exception as tg_e:
                print(f"[Live Agent Telegram Warning] {type(tg_e).__name__}: {tg_e}")

        if is_crit:
            iot_em_type = "fire_smoke" if (inc_type == "fire" or em_cat == "fire_smoke") else "workplace_accident"
            trigger_emergency_iot_auto(iot_em_type, zone_name, elapsed_sec, vres.get("arabic_summary") or "")

        prune_evidence_dir(EVIDENCE_DIR, max_files=150)
        prune_evidence_dir(INCIDENTS_DIR, max_files=150)
        with LIVE_AGENT_LOCK:
            LIVE_AGENT_STATE["last_result"] = f"{inc_type} -> {tier} ({int(vres.get('confidence_score') or 0)}%)"
            LIVE_AGENT_STATE["last_error"] = ""
            LIVE_AGENT_STATE["last_ts"] = datetime.now().strftime("%H:%M:%S")
    except Exception as e:
        err_s = f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"
        print(f"[Live Agent Worker Error] {err_s}")
        with LIVE_AGENT_LOCK:
            LIVE_AGENT_STATE["last_error"] = err_s
            LIVE_AGENT_STATE["last_ts"] = datetime.now().strftime("%H:%M:%S")

def _live_agent_worker_loop():
    while True:
        job = LIVE_AGENT_QUEUE.get()
        try:
            if job is not None:
                _process_live_agent_job(job)
        except Exception as e:
            print(f"[Live Agent Loop Guard] {type(e).__name__}: {e}")
        finally:
            try:
                LIVE_AGENT_QUEUE.task_done()
            except Exception:
                pass

def _ensure_live_agent_worker():
    global LIVE_AGENT_WORKER_STARTED, LIVE_AGENT_WORKER_THREAD
    with LIVE_AGENT_LOCK:
        if LIVE_AGENT_WORKER_STARTED and LIVE_AGENT_WORKER_THREAD is not None and LIVE_AGENT_WORKER_THREAD.is_alive():
            return
        t = threading.Thread(target=_live_agent_worker_loop, daemon=True, name="LiveAgentWorker")
        t.start()
        LIVE_AGENT_WORKER_THREAD = t
        LIVE_AGENT_WORKER_STARTED = True

TAMPER_SIGNAL_LOSS_SEC = 5.0
TAMPER_OBSTRUCT_SEC = 3.5
TAMPER_FROZEN_SEC = 8.0
TAMPER_LUMA_THRESHOLD = 18.0
TAMPER_BLUR_THRESHOLD = 15.0
TAMPER_DIFF_THRESHOLD = 1.0
TAMPER_COOLDOWN_SEC = 60.0
TAMPER_LAST_GOOD_INTERVAL_SEC = 2.5

TAMPER_LOCK = threading.Lock()
TAMPER_STATE = {
    "enabled": True,
    "active_reason": "",
    "active_label_ar": "",
    "cooldown_map": {},
    "events_count": 0,
    "last_event": "",
    "last_ts": "",
}

def get_tamper_watchdog_status() -> dict:
    try:
        cfg_en = bool(load_zones_config().get("tamper_watchdog_enabled", True))
    except Exception:
        cfg_en = True
    with TAMPER_LOCK:
        TAMPER_STATE["enabled"] = cfg_en
        return {
            "enabled": bool(TAMPER_STATE["enabled"]),
            "active_reason": str(TAMPER_STATE.get("active_reason") or ""),
            "active_label_ar": str(TAMPER_STATE.get("active_label_ar") or ""),
            "cooldown_sec": float(TAMPER_COOLDOWN_SEC),
            "events_count": int(TAMPER_STATE.get("events_count") or 0),
            "last_event": str(TAMPER_STATE.get("last_event") or ""),
            "last_ts": str(TAMPER_STATE.get("last_ts") or ""),
        }

def reset_tamper_watchdog_session():
    with TAMPER_LOCK:
        TAMPER_STATE["active_reason"] = ""
        TAMPER_STATE["active_label_ar"] = ""
        TAMPER_STATE["cooldown_map"] = {}

def _tamper_metadata(reason: str, sub_cause: str = "", metrics: Optional[dict] = None) -> tuple:
    m = metrics or {}
    if reason == "signal_loss":
        lost_s = m.get("lost_sec", TAMPER_SIGNAL_LOSS_SEC)
        return (
            "انقطاع إشارة الكاميرا (Signal Loss)",
            f"انقطع اتصال البث المباشر عن الكاميرا [{CAMERA_ID}] لمدة {lost_s} ثانية متواصلة — يُرجى فحص الكابل والطاقة فوراً.",
            "فحص توصيلات الكاميرا والشبكة وإرسال فني الصيانة للموقع.",
            "يجب ضمان استمرارية إشارة كاميرات المراقبة والسلامة دون انقطاع",
        )
    if reason == "frozen_feed":
        diff_v = m.get("diff_mean", 0.0)
        return (
            "تجميد أو تثبيت بث الكاميرا (Frozen Feed)",
            f"تجمدت صورة البث المباشر للكاميرا [{CAMERA_ID}] بدون أي تغير في المشهد (فرق الإطارات: {diff_v}) لمدة {TAMPER_FROZEN_SEC} ثوانٍ متواصلة.",
            "التحقق من استقرار وحدة الكاميرا أو احتمال التلاعب ببث الفيديو.",
            "ممنوع تجميد أو إعادة بث إطارات ثابتة على كاميرات المراقبة",
        )
    luma_v = m.get("mean_luma", 0.0)
    blur_v = m.get("lap_var", 0.0)
    detail = "تغطية/تعتيم كامل للعدسة" if sub_cause == "dark_cover" else "تشويش/طمس العدسة (تغطية أو لاصق)"
    return (
        "حجب أو العبث بعدسة الكاميرا (Lens Obstruction)",
        f"تم رصد {detail} في الكاميرا [{CAMERA_ID}] (السطوع: {luma_v}، حدة التفاصيل: {blur_v}) لمدة {TAMPER_OBSTRUCT_SEC} ثوانٍ متواصلة.",
        "توجيه مشرف السلامة والأمن فوراً لفحص الكاميرا وإزالة العائق عن العدسة.",
        "ممنوع حجب أو تغطية أو تشويش عدسات كاميرات المراقبة والسلامة",
    )

class CameraTamperWatchdog:
    """Lightweight OpenCV-only camera tampering & signal-loss watchdog (zero Gemini calls)."""

    def __init__(self):
        self.last_good_frame = None
        self.last_good_ts = -1e9
        self.prev_gray_small = None
        self.signal_loss_since = None
        self.obstruct_since = None
        self.frozen_since = None
        self.active_reason = ""
        self.active_label_ar = ""

    def _try_acquire_cooldown(self, reason: str, now_mono: float) -> bool:
        with TAMPER_LOCK:
            key = (CAMERA_ID, str(reason))
            last_t = TAMPER_STATE["cooldown_map"].get(key, -1e9)
            if (float(now_mono) - float(last_t)) < TAMPER_COOLDOWN_SEC:
                return False
            TAMPER_STATE["cooldown_map"][key] = float(now_mono)
            return True

    def check_signal_loss(self, now_mono: float, enabled: bool = True, elapsed_sec: float = 0.0):
        if not enabled:
            self.signal_loss_since = None
            return None
        if self.signal_loss_since is None:
            self.signal_loss_since = float(now_mono)
        lost_dur = float(now_mono) - float(self.signal_loss_since)
        if lost_dur < TAMPER_SIGNAL_LOSS_SEC:
            return None
        self.active_reason = "signal_loss"
        self.active_label_ar = "فصل الكاميرا (Signal Loss)"
        with TAMPER_LOCK:
            TAMPER_STATE["active_reason"] = self.active_reason
            TAMPER_STATE["active_label_ar"] = self.active_label_ar
        if not self._try_acquire_cooldown("signal_loss", now_mono):
            return None
        return {
            "reason": "signal_loss",
            "sub_cause": "signal_loss",
            "elapsed_sec": round(float(elapsed_sec or 0.0), 2),
            "tamper_frame": None,
            "last_good_frame": self.last_good_frame.copy() if self.last_good_frame is not None else None,
            "metrics": {"lost_sec": round(lost_dur, 2)},
        }

    def check_frame(self, bgr_frame, now_mono: float, enabled: bool = True, elapsed_sec: float = 0.0) -> list:
        self.signal_loss_since = None
        if bgr_frame is None or getattr(bgr_frame, "size", 0) == 0 or (not enabled):
            return []

        small = cv2.resize(bgr_frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray_small))
        lap_var = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())
        diff_mean = (
            float(np.mean(cv2.absdiff(gray_small, self.prev_gray_small)))
            if self.prev_gray_small is not None
            else 99.0
        )
        self.prev_gray_small = gray_small

        events = []
        is_dark = mean_luma < TAMPER_LUMA_THRESHOLD
        is_blur = lap_var < TAMPER_BLUR_THRESHOLD

        if is_dark or is_blur:
            if self.obstruct_since is None:
                self.obstruct_since = float(now_mono)
            if (float(now_mono) - float(self.obstruct_since)) >= TAMPER_OBSTRUCT_SEC:
                self.active_reason = "lens_obstructed"
                self.active_label_ar = "حجب أو تشويش العدسة"
                if self._try_acquire_cooldown("lens_obstructed", now_mono):
                    events.append({
                        "reason": "lens_obstructed",
                        "sub_cause": "dark_cover" if is_dark else "blur_tamper",
                        "elapsed_sec": round(float(elapsed_sec or 0.0), 2),
                        "tamper_frame": bgr_frame.copy(),
                        "last_good_frame": self.last_good_frame.copy() if self.last_good_frame is not None else None,
                        "metrics": {"mean_luma": round(mean_luma, 2), "lap_var": round(lap_var, 2)},
                    })
        else:
            self.obstruct_since = None

        if diff_mean < TAMPER_DIFF_THRESHOLD:
            if self.frozen_since is None:
                self.frozen_since = float(now_mono)
            if (float(now_mono) - float(self.frozen_since)) >= TAMPER_FROZEN_SEC:
                self.active_reason = "frozen_feed"
                self.active_label_ar = "تجميد بث الكاميرا"
                if self._try_acquire_cooldown("frozen_feed", now_mono):
                    events.append({
                        "reason": "frozen_feed",
                        "sub_cause": "frozen_feed",
                        "elapsed_sec": round(float(elapsed_sec or 0.0), 2),
                        "tamper_frame": bgr_frame.copy(),
                        "last_good_frame": self.last_good_frame.copy() if self.last_good_frame is not None else None,
                        "metrics": {"diff_mean": round(diff_mean, 3)},
                    })
        else:
            self.frozen_since = None

        if (not is_dark) and (not is_blur) and (diff_mean >= TAMPER_DIFF_THRESHOLD):
            self.active_reason = ""
            self.active_label_ar = ""
            if self.last_good_frame is None or (float(now_mono) - float(self.last_good_ts)) >= TAMPER_LAST_GOOD_INTERVAL_SEC:
                self.last_good_frame = bgr_frame.copy()
                self.last_good_ts = float(now_mono)

        with TAMPER_LOCK:
            TAMPER_STATE["active_reason"] = self.active_reason
            TAMPER_STATE["active_label_ar"] = self.active_label_ar
        return events

def _handle_tamper_event(event: dict):
    try:
        reason = str(event.get("reason") or "lens_obstructed")
        sub_cause = str(event.get("sub_cause") or reason)
        elapsed_sec = round(float(event.get("elapsed_sec") or 0.0), 2)
        metrics = event.get("metrics") or {}
        ts_ms = int(time.time() * 1000)
        title_ar, summary_ar, action_ar, policy_ar = _tamper_metadata(reason, sub_cause, metrics)

        tamper_fname = f"tamper_{reason}_{ts_ms}.jpg"
        tamper_abs = os.path.join(INCIDENTS_DIR, tamper_fname)
        tamper_rel = f"/incident_snapshots/{tamper_fname}"

        tamper_frm = event.get("tamper_frame")
        if tamper_frm is not None and getattr(tamper_frm, "size", 0) > 0:
            t_img = tamper_frm.copy()
            cv2.rectangle(t_img, (0, 0), (t_img.shape[1], 36), (0, 0, 220), -1)
            cv2.putText(t_img, f"TAMPERING: {reason.upper()}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
            cv2.imwrite(tamper_abs, t_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        else:
            lost_bytes = make_status_jpeg("CAMERA SIGNAL LOST", f"Camera: {CAMERA_ID} | Watchdog Critical Alert")
            with open(tamper_abs, "wb") as lf:
                lf.write(lost_bytes)

        last_good_rel = ""
        good_frm = event.get("last_good_frame")
        tg_img_rel = tamper_rel
        if good_frm is not None and getattr(good_frm, "size", 0) > 0:
            good_fname = f"tamper_good_{reason}_{ts_ms}.jpg"
            good_abs = os.path.join(EVIDENCE_DIR, good_fname)
            last_good_rel = f"/evidence_crops/{good_fname}"
            cv2.imwrite(good_abs, good_frm, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

            try:
                t_read = cv2.imread(tamper_abs)
                if t_read is not None and t_read.size > 0:
                    target_h = 360
                    g_w = max(1, int(good_frm.shape[1] * (target_h / float(max(1, good_frm.shape[0])))))
                    t_w = max(1, int(t_read.shape[1] * (target_h / float(max(1, t_read.shape[0])))))
                    g_res = cv2.resize(good_frm, (g_w, target_h))
                    t_res = cv2.resize(t_read, (t_w, target_h))
                    cv2.rectangle(g_res, (0, 0), (min(g_w, 240), 28), (16, 135, 65), -1)
                    cv2.putText(g_res, "LAST GOOD FRAME", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
                    cmp_img = np.hstack((g_res, t_res))
                    cmp_fname = f"tamper_cmp_{reason}_{ts_ms}.jpg"
                    cmp_abs = os.path.join(INCIDENTS_DIR, cmp_fname)
                    cv2.imwrite(cmp_abs, cmp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    tg_img_rel = f"/incident_snapshots/{cmp_fname}"
            except Exception:
                pass

        conn = sqlite3.connect(DB_PATH, timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            c = conn.cursor()
            max_row = c.execute(
                "SELECT COALESCE(MAX(track_id), 900000) AS m FROM person_events WHERE track_id >= 900000"
            ).fetchone()
            tamper_tid = int(max_row["m"]) + 1 if max_row else 900001
            if tamper_tid < 900001:
                tamper_tid = 900001
            c.execute(
                """
                INSERT OR REPLACE INTO person_events
                (track_id, camera_id, first_seen_sec, last_seen_sec, max_confidence, clothing_color,
                 evidence_image, zone_breach, breach_time_sec, breached_zones, max_dwell_sec,
                 status_label, suspicion_score, evidence_notes, incident_snapshot,
                 ai_verified, ai_is_threat, ai_confidence, review_status, ai_severity, ai_summary,
                 ai_action, violated_policy_ar, violated_clause_ids, violation_title, visual_evidence,
                 executed_action, telegram_sent, occurrences_count,
                 video_source, is_critical_emergency)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tamper_tid,
                    CAMERA_ID,
                    elapsed_sec,
                    elapsed_sec,
                    1.0,
                    "مراقب الكاميرا",
                    last_good_rel,
                    1,
                    elapsed_sec,
                    "حماية الكاميرا والبث المباشر",
                    0.0,
                    title_ar,
                    100,
                    summary_ar,
                    tamper_rel,
                    1,
                    1,
                    100,
                    "auto_dispatched",
                    "Critical",
                    summary_ar,
                    action_ar,
                    policy_ar,
                    "[]",
                    title_ar,
                    summary_ar,
                    "telegram_escalate",
                    1,
                    1,
                    "LIVE_WEBCAM",
                    1,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        scene_id = f"tamper_{ts_ms}_{reason}"
        SCENE_INCIDENTS.append({
            "id": scene_id,
            "type": title_ar,
            "incident_type_ar": title_ar,
            "crime_category": "camera_tampering",
            "tamper_reason": reason,
            "sub_cause": sub_cause,
            "is_critical_emergency": True,
            "violated_policy_ar": policy_ar,
            "matched_rule_id": 0,
            "executed_action": "telegram_escalate",
            "zone_name": "حماية الكاميرا والبث المباشر",
            "suspect_description_ar": f"سبب العطل: {reason}",
            "suspect_track_ids": [tamper_tid],
            "time_sec": elapsed_sec,
            "first_seen_sec": elapsed_sec,
            "last_seen_sec": elapsed_sec,
            "details": summary_ar,
            "snapshot": tamper_rel,
            "violator_crop": last_good_rel,
            "ai_verified": True,
            "ai_is_threat": True,
            "ai_confidence": 100,
            "is_friendly_or_joking": False,
            "review_status": "auto_dispatched",
            "ai_severity": "Critical",
            "ai_summary": summary_ar,
            "ai_action": action_ar,
            "telegram_sent": True,
            "occurrences_count": 1,
            "source": "tamper_watchdog",
        })
        if len(SCENE_INCIDENTS) > 50:
            del SCENE_INCIDENTS[: len(SCENE_INCIDENTS) - 50]

        with IOT_LOCK:
            IOT_STATE["emergency_acknowledged"] = False
            if not IOT_STATE["active_emergency_type"]:
                IOT_STATE["active_emergency_type"] = "camera_tampering"
                IOT_STATE["active_emergency_zone"] = "حماية الكاميرا والبث المباشر"
                IOT_STATE["active_emergency_time_sec"] = elapsed_sec
                IOT_STATE["active_emergency_summary"] = summary_ar

        try:
            dispatch_telegram_alert(
                image_path=tg_img_rel,
                severity="Critical",
                incident_type_ar=title_ar,
                arabic_summary=summary_ar,
                recommended_action=action_ar,
                time_sec=elapsed_sec,
                camera_id=CAMERA_ID,
                force=True,
                violated_policy_ar=policy_ar,
                source_type="person",
                item_id=str(tamper_tid),
                zone_name="حماية الكاميرا والبث المباشر",
                review_status="auto_dispatched",
                is_critical_emergency=True,
            )
        except Exception as tg_e:
            print(f"[Tamper Watchdog Telegram Warning] {type(tg_e).__name__}: {tg_e}")

        prune_evidence_dir(EVIDENCE_DIR, max_files=150)
        prune_evidence_dir(INCIDENTS_DIR, max_files=150)
        with TAMPER_LOCK:
            TAMPER_STATE["events_count"] = int(TAMPER_STATE.get("events_count") or 0) + 1
            TAMPER_STATE["last_event"] = f"{reason} ({sub_cause})"
            TAMPER_STATE["last_ts"] = datetime.now().strftime("%H:%M:%S")
    except Exception as e:
        print(f"[Tamper Watchdog Error] {type(e).__name__}: {e}")

class PointModel(BaseModel):
    x: float
    y: float

class SingleZoneModel(BaseModel):
    zone_id: str
    zone_name: str
    dwell_sec: float = 0.0
    schedule_mode: str = "always"
    active_from: str = "22:00"
    active_to: str = "06:00"
    severity: str = "critical"
    zone_mode: str = "restricted"
    color: str = ""
    linked_rule_ids: List[int] = []
    escalation_action: str = ""
    max_people: int = 0
    policy_ar: str = ""
    points: List[PointModel]

class MultiZonePayload(BaseModel):
    video_source: str = "test_6_people.mp4"
    sim_time: str = "23:30"
    fire_drill: bool = False
    auto_anomaly_detect: bool = True
    weapon_detect_enabled: bool = False
    webcam_agent_enabled: bool = True
    tamper_watchdog_enabled: bool = True
    webhook_url: str = ""
    zones: List[SingleZoneModel]

class WebcamAgentTogglePayload(BaseModel):
    enabled: Optional[bool] = None

class TamperWatchdogTogglePayload(BaseModel):
    enabled: Optional[bool] = None

class ZonesPersistPayload(BaseModel):
    sim_time: str = "23:30"
    zones: List[SingleZoneModel]

class IncidentReviewPayload(BaseModel):
    source_type: str
    item_id: str
    decision: str
    feedback_reason: str = ""
    zone_name: str = "عام"

class MemoryCreatePayload(BaseModel):
    rule_text: str
    zone_name: str = "عام"
    source: str = "manual"
    rule_type: str = "exception"
    action_on_violation: str = "telegram_escalate"

class SeedSectorPayload(BaseModel):
    sector: str = "factory"

class IotTriggerPayload(BaseModel):
    device: str
    zone: str = "الموقع العام"
    reason: str = ""

def serialize_zones(zones):
    out = []
    for z in zones:
        mode = normalize_zone_mode(getattr(z, "zone_mode", ""), getattr(z, "severity", "critical"))
        col_hex = normalize_hex_color(getattr(z, "color", ""), default_color_for_mode(mode))
        esc = str(getattr(z, "escalation_action", "") or "").strip()
        if esc not in VALID_ZONE_ESCALATIONS:
            esc = default_escalation_for_mode(mode)
        if mode == "safe":
            esc = "no_alert"
        linked_ids = []
        for x in (getattr(z, "linked_rule_ids", []) or []):
            try:
                xi = int(x)
                if xi > 0 and xi not in linked_ids:
                    linked_ids.append(xi)
            except Exception:
                pass
        sev = severity_from_mode(mode)
        pol = (z.policy_ar or "").strip()
        if not pol and not linked_ids:
            pol = DEFAULT_SAFE_POLICY_AR if mode == "safe" else (DEFAULT_ZONE_POLICY_AR if mode == "restricted" else DEFAULT_WARN_POLICY_AR)
        out.append({
            "zone_id": z.zone_id,
            "zone_name": z.zone_name,
            "dwell_sec": 0.0 if mode == "safe" else float(z.dwell_sec or 0.0),
            "schedule_mode": z.schedule_mode,
            "active_from": z.active_from,
            "active_to": z.active_to,
            "severity": sev,
            "zone_mode": mode,
            "color": col_hex,
            "linked_rule_ids": linked_ids,
            "escalation_action": esc,
            "max_people": z.max_people,
            "policy_ar": pol,
            "points": [{"x": round(p.x, 4), "y": round(p.y, 4)} for p in z.points]
        })
    return out

def list_available_videos():
    vids = []
    seen = set()
    for base_dir in (DEMO_VIDS_DIR, TEST_VIDS_DIR):
        if not os.path.exists(base_dir):
            continue
        found = sorted(
            f for f in os.listdir(base_dir)
            if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv")) and not f.startswith("tracked_")
        )
        for fname in found:
            if fname not in seen:
                seen.add(fname)
                vids.append(fname)
    return vids if vids else ["test_6_people.mp4"]

def load_zones_config():
    if os.path.exists(ZONES_FILE):
        try:
            with open(ZONES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if "zones" in data and isinstance(data["zones"], list):
                    if "auto_anomaly_detect" not in data:
                        data["auto_anomaly_detect"] = True
                    if "weapon_detect_enabled" not in data:
                        data["weapon_detect_enabled"] = False
                    if "webcam_agent_enabled" not in data:
                        data["webcam_agent_enabled"] = True
                    if "tamper_watchdog_enabled" not in data:
                        data["tamper_watchdog_enabled"] = True
                    for z in data["zones"]:
                        if not isinstance(z, dict):
                            continue
                        mode = normalize_zone_mode(z.get("zone_mode"), z.get("severity", "critical"))
                        z["zone_mode"] = mode
                        z["severity"] = severity_from_mode(mode)
                        z["color"] = normalize_hex_color(z.get("color"), default_color_for_mode(mode))
                        esc = str(z.get("escalation_action") or "").strip()
                        z["escalation_action"] = esc if esc in VALID_ZONE_ESCALATIONS else default_escalation_for_mode(mode)
                        if not isinstance(z.get("linked_rule_ids"), list):
                            z["linked_rule_ids"] = []
                        if not (z.get("policy_ar") or "").strip() and not z["linked_rule_ids"]:
                            z["policy_ar"] = DEFAULT_SAFE_POLICY_AR if mode == "safe" else (DEFAULT_ZONE_POLICY_AR if mode == "restricted" else DEFAULT_WARN_POLICY_AR)
                    return data
        except Exception:
            pass
    default_vid = "demo_hse.mp4" if os.path.exists(os.path.join(DEMO_VIDS_DIR, "demo_hse.mp4")) else "test_6_people.mp4"
    default_cfg = {
        "video_source": default_vid,
        "sim_time": "23:30",
        "fire_drill": False,
        "auto_anomaly_detect": True,
        "weapon_detect_enabled": False,
        "webcam_agent_enabled": True,
        "tamper_watchdog_enabled": True,
        "webhook_url": "",
        "zones": []
    }
    with open(ZONES_FILE, "w", encoding="utf-8") as f:
        json.dump(default_cfg, f, indent=2)
    return default_cfg

def is_zone_active_now(zone, sim_time_str="23:30"):
    if zone.get("schedule_mode", "always") == "always":
        return True
    try:
        t_now = int(sim_time_str.replace(":", ""))
        t_from = int(zone.get("active_from", "00:00").replace(":", ""))
        t_to = int(zone.get("active_to", "23:59").replace(":", ""))
        if t_from <= t_to:
            return t_from <= t_now <= t_to
        return t_now >= t_from or t_now <= t_to
    except Exception:
        return True

def get_dominant_color_name(bgr_img):
    if bgr_img is None or bgr_img.size == 0:
        return "غير محدد"
    h, w, _ = bgr_img.shape
    crop = bgr_img[int(h*0.2):int(h*0.75), int(w*0.2):int(w*0.8)]
    if crop.size == 0:
        crop = bgr_img
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mh, ms, mv = cv2.mean(hsv)[:3]
    if mv < 65:
        return "داكن / أسود"
    if ms < 40 and mv > 170:
        return "فاتح / أبيض"
    if ms < 45:
        return "رمادي"
    if mh < 10 or mh > 165:
        return "أحمر"
    elif 10 <= mh < 25:
        return "برتقالي / بني"
    elif 25 <= mh < 35:
        return "أصفر"
    elif 35 <= mh < 85:
        return "أخضر"
    elif 85 <= mh < 135:
        return "أزرق"
    return "بنفسجي"

def boxes_overlap_or_close(b1, b2, margin=20):
    return not (b1[2] + margin < b2[0] or b1[0] - margin > b2[2] or b1[3] + margin < b2[1] or b1[1] - margin > b2[3])

def compute_iou(b1, b2):
    xA = max(b1[0], b2[0])
    yA = max(b1[1], b2[1])
    xB = min(b1[2], b2[2])
    yB = min(b1[3], b2[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    if interArea == 0:
        return 0.0
    area1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    area2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    unionArea = max(1.0, float(area1 + area2 - interArea))
    return interArea / unionArea

def make_status_jpeg(title, subtitle=""):
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (20, 14, 10)
    cv2.putText(img, title, (40, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if subtitle:
        cv2.putText(img, subtitle, (40, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""

def prepare_zones_for_size(zones_list, sim_time_str, w, h):
    prepared = []
    for idx, z in enumerate(zones_list):
        pts = z.get("points", [])
        if len(pts) >= 3:
            poly = np.array([[int(p["x"] * w), int(p["y"] * h)] for p in pts], np.int32)
            active_now = is_zone_active_now(z, sim_time_str)
            mode = normalize_zone_mode(z.get("zone_mode"), z.get("severity", "critical"))
            sev = severity_from_mode(mode)
            col_hex = normalize_hex_color(z.get("color"), default_color_for_mode(mode))
            col = (140, 140, 140) if not active_now else hex_to_bgr(col_hex, fallback=hex_to_bgr(default_color_for_mode(mode)))
            esc_act = str(z.get("escalation_action") or "").strip()
            if esc_act not in VALID_ZONE_ESCALATIONS:
                esc_act = default_escalation_for_mode(mode)
            linked_ids = []
            for x in (z.get("linked_rule_ids") or []):
                try:
                    xi = int(x)
                    if xi > 0 and xi not in linked_ids:
                        linked_ids.append(xi)
                except Exception:
                    pass
            pol_ar = (z.get("policy_ar") or "").strip()
            if not pol_ar and not linked_ids:
                pol_ar = DEFAULT_SAFE_POLICY_AR if mode == "safe" else (DEFAULT_ZONE_POLICY_AR if mode == "restricted" else DEFAULT_WARN_POLICY_AR)
            prepared.append({
                "id": z.get("zone_id", f"Z{idx+1}"),
                "name": z.get("zone_name", f"Zone {idx+1}"),
                "dwell": 0.0 if mode == "safe" else float(z.get("dwell_sec", 0.0)),
                "active": active_now,
                "severity": sev,
                "zone_mode": mode,
                "color_hex": col_hex,
                "color": col,
                "linked_rule_ids": linked_ids,
                "escalation_action": esc_act,
                "policy_ar": pol_ar,
                "poly": poly,
            })
    return prepared

def compute_torso_hist(bgr_crop):
    if bgr_crop is None or bgr_crop.size == 0 or bgr_crop.shape[0] < 12 or bgr_crop.shape[1] < 12:
        return None
    ch, cw = bgr_crop.shape[:2]
    torso = bgr_crop[int(ch * 0.20):int(ch * 0.72), int(cw * 0.20):int(cw * 0.80)]
    if torso.size == 0:
        torso = bgr_crop
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist

def hist_similarity(h1, h2):
    if h1 is None or h2 is None:
        return 1.0
    return float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))

def build_behavior_storyboards(target_path, frame_detections_log, video_fps):
    n_frames = len(frame_detections_log)
    if n_frames < 4:
        return []

    dur_sec = n_frames / float(video_fps or 24.0)
    if dur_sec < 12.0:
        segments = [(0, n_frames)]
    else:
        mid = n_frames // 2
        segments = [(0, mid), (mid, n_frames)]

    seg_indices = []
    all_needed = set()
    for s_start, s_end in segments:
        span = max(1, s_end - s_start)
        idxs = [min(n_frames - 1, max(s_start, int(s_start + span * f))) for f in (0.12, 0.37, 0.63, 0.88)]
        seg_indices.append(idxs)
        all_needed.update(idxs)

    max_needed = max(all_needed)
    sampled_frames = {}
    cap_sb = cv2.VideoCapture(target_path)
    if not cap_sb.isOpened():
        return []
    try:
        idx = 0
        while idx <= max_needed:
            ret, frm = cap_sb.read()
            if not ret or frm is None:
                break
            if idx in all_needed:
                sampled_frames[idx] = frm
            idx += 1
    finally:
        cap_sb.release()

    storyboards = []
    for seg_i, idxs in enumerate(seg_indices):
        tiles = []
        track_ids = set()
        for pos, f_idx in enumerate(idxs):
            base_frm = sampled_frames.get(f_idx)
            if base_frm is None:
                continue
            tile = base_frm.copy()
            current_sec, f_persons = frame_detections_log[f_idx][0], frame_detections_log[f_idx][1]
            for tid, (x1, y1, x2, y2), _ in f_persons:
                track_ids.add(int(tid))
                cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 240, 255), 2)
                lbl = f"ID:{tid}"
                ly = max(24, y1 - 8)
                cv2.rectangle(tile, (x1, ly - 18), (x1 + max(58, len(lbl) * 12), ly + 4), (0, 0, 0), -1)
                cv2.putText(tile, lbl, (x1 + 3, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 255), 2)

            th, tw = tile.shape[:2]
            tile_w = 512
            tile_h = max(1, int(th * (tile_w / float(max(1, tw)))))
            tile = cv2.resize(tile, (tile_w, tile_h))
            cv2.rectangle(tile, (0, 0), (215, 28), (10, 15, 30), -1)
            cv2.putText(tile, f"Frame {pos + 1} ({current_sec}s)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 180), 2)
            tiles.append(tile)

        if len(tiles) < 4:
            continue
        min_h = min(t.shape[0] for t in tiles)
        tiles = [t[:min_h, :512] for t in tiles[:4]]
        top_row = np.hstack((tiles[0], tiles[1]))
        bot_row = np.hstack((tiles[2], tiles[3]))
        grid = np.vstack((top_row, bot_row))

        fname = f"behavior_seq_{seg_i + 1}.jpg"
        full_p = os.path.join(INCIDENTS_DIR, fname)
        cv2.imwrite(full_p, grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        start_s = frame_detections_log[idxs[0]][0]
        end_s = frame_detections_log[idxs[-1]][0]
        storyboards.append({
            "path": full_p,
            "rel_path": f"/incident_snapshots/{fname}",
            "track_ids": sorted(list(track_ids)),
            "start_sec": start_s,
            "end_sec": end_s,
        })
    return storyboards

def save_frame_at_timestamp(video_path, timestamp_sec, out_path, banner_text):
    cap_snap = cv2.VideoCapture(video_path)
    if not cap_snap.isOpened():
        return False
    try:
        fps = cap_snap.get(cv2.CAP_PROP_FPS) or 24.0
        total_frames = int(cap_snap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_idx = int(round(max(0.0, float(timestamp_sec or 0.0)) * fps))
        if total_frames > 0:
            target_idx = max(0, min(total_frames - 1, target_idx))
        cap_snap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ret, frm = cap_snap.read()
        if (not ret or frm is None) and target_idx > 0:
            cap_snap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frm = cap_snap.read()
        if not ret or frm is None:
            return False
        fh, fw = frm.shape[:2]
        cv2.rectangle(frm, (0, 0), (fw, 34), (10, 12, 24), -1)
        cv2.putText(frm, str(banner_text)[:75], (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)
        cv2.imwrite(out_path, frm, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return True
    finally:
        cap_snap.release()

def extract_violator_crop_near_timestamp(video_path, frame_detections_log, timestamp_sec, out_crop_path):
    if not frame_detections_log or not video_path or not os.path.exists(video_path):
        return "", None
    target_t = max(0.0, float(timestamp_sec or 0.0))
    best_idx = None
    best_dt = 999.0
    for idx, entry in enumerate(frame_detections_log):
        f_sec, f_persons = entry[0], entry[1]
        if not f_persons:
            continue
        dt = abs(float(f_sec) - target_t)
        if dt <= 3.0 and dt < best_dt:
            best_dt = dt
            best_idx = idx
    if best_idx is None:
        return "", None

    f_persons = frame_detections_log[best_idx][1]
    best_p = max(f_persons, key=lambda p: max(1, (p[1][2] - p[1][0]) * (p[1][3] - p[1][1])))
    chosen_tid, (bx1, by1, bx2, by2), _ = best_p

    cap_c = cv2.VideoCapture(video_path)
    if not cap_c.isOpened():
        return "", None
    try:
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, best_idx)
        ret, frm = cap_c.read()
        if not ret or frm is None:
            return "", None
        crop = crop_clean_with_padding(frm, (bx1, by1, bx2, by2), pad_ratio=0.25)
        if crop is None:
            return "", None
        cv2.imwrite(out_crop_path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return f"/evidence_crops/{os.path.basename(out_crop_path)}", int(chosen_tid)
    finally:
        cap_c.release()

def draw_ppe_mini_tag(frame, x1, y1, text, is_violation):
    bg_col = (0, 0, 220) if is_violation else (20, 165, 85)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thick = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    tx = max(2, x1)
    ty = max(th + 8, y1 - 4)
    cv2.rectangle(frame, (tx, ty - th - 6), (tx + tw + 8, ty + 2), bg_col, -1)
    cv2.putText(frame, text, (tx + 4, ty - 3), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

def draw_analytical_hud(frame, person_cnt, vehicle_cnt, machinery_cnt, top_offset=10):
    fh, fw = frame.shape[:2]
    hud_txt = f"Persons: {int(person_cnt)} | Forklifts/Vehicles: {int(vehicle_cnt)} | Equipment/Boxes: {int(machinery_cnt)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.56
    thick = 2
    (tw, th), _ = cv2.getTextSize(hud_txt, font, scale, thick)
    x1, y1 = 12, max(6, int(top_offset))
    x2 = min(fw - 8, x1 + tw + 24)
    y2 = min(fh - 6, y1 + th + 18)
    roi = frame[y1:y2, x1:x2]
    if roi.size > 0:
        dark = np.zeros_like(roi)
        dark[:] = (18, 14, 10)
        cv2.addWeighted(dark, 0.70, roi, 0.30, 0, roi)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (248, 189, 56), 1)
    cv2.putText(frame, hud_txt, (x1 + 12, y2 - 8), font, scale, (255, 245, 220), thick, cv2.LINE_AA)

def draw_bottom_status_bar(frame, lines, accent_bgr=(0, 0, 220)):
    """Render clean non-overlapping bottom-left status lines with dark translucent backing."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return
    clean_lines = [str(ln).strip() for ln in (lines or []) if str(ln).strip()]
    if not clean_lines:
        return
    fh, fw = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.50
    thick = 1
    line_h = 22
    pad_x = 12
    pad_y = 8
    max_tw = max(cv2.getTextSize(ln, font, scale, thick)[0][0] for ln in clean_lines)
    x1 = 10
    x2 = min(fw - 10, x1 + max_tw + pad_x * 2 + 4)
    box_h = len(clean_lines) * line_h + pad_y * 2
    y2 = max(box_h + 6, fh - 10)
    y1 = max(4, y2 - box_h)
    roi = frame[y1:y2, x1:x2]
    if roi.size > 0:
        dark = np.zeros_like(roi)
        dark[:] = (16, 16, 22)
        cv2.addWeighted(dark, 0.72, roi, 0.28, 0, roi)
    cv2.rectangle(frame, (x1, y1), (min(fw - 1, x1 + 4), y2), accent_bgr, -1)
    for idx_l, ln in enumerate(clean_lines):
        ty = y1 + pad_y + (idx_l + 1) * line_h - 6
        cv2.putText(frame, ln, (x1 + pad_x, min(fh - 6, ty)), font, scale, (240, 244, 250), thick, cv2.LINE_AA)

def center_distance(b1, b2):
    c1x, c1y = (b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5
    c2x, c2y = (b2[0] + b2[2]) * 0.5, (b2[1] + b2[3]) * 0.5
    return math.hypot(c1x - c2x, c1y - c2y)

def detect_fire_in_frame(bgr_frame):
    hsv = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2HSV)
    lower_fire = np.array([0, 185, 225], dtype=np.uint8)
    upper_fire = np.array([26, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_fire, upper_fire)
    ratio = (cv2.countNonZero(mask) / float(bgr_frame.shape[0] * bgr_frame.shape[1])) * 100.0
    if ratio > 0.50:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            if cv2.contourArea(c) > 450:
                return True, round(ratio, 2), cv2.boundingRect(c)
    return False, round(ratio, 2), None

def init_db():
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    c = conn.cursor()
    c.execute("PRAGMA journal_mode=WAL;")
    c.execute("""
        CREATE TABLE IF NOT EXISTS person_events (
            track_id INTEGER PRIMARY KEY,
            camera_id TEXT,
            first_seen_sec REAL,
            last_seen_sec REAL,
            max_confidence REAL,
            clothing_color TEXT,
            evidence_image TEXT,
            zone_breach INTEGER DEFAULT 0,
            breach_time_sec REAL DEFAULT NULL,
            breached_zones TEXT DEFAULT '',
            max_dwell_sec REAL DEFAULT 0.0,
            status_label TEXT DEFAULT 'حركة طبيعية (آمن)',
            suspicion_score INTEGER DEFAULT 0,
            evidence_notes TEXT DEFAULT '',
            incident_snapshot TEXT DEFAULT '',
            ai_verified INTEGER DEFAULT 0,
            ai_is_threat INTEGER DEFAULT 1,
            ai_confidence INTEGER DEFAULT 0,
            review_status TEXT DEFAULT 'none',
            ai_severity TEXT DEFAULT '',
            ai_summary TEXT DEFAULT '',
            ai_action TEXT DEFAULT '',
            violated_policy_ar TEXT DEFAULT '',
            violated_clause_ids TEXT DEFAULT '[]',
            violation_title TEXT DEFAULT '',
            visual_evidence TEXT DEFAULT '',
            executed_action TEXT DEFAULT '',
            telegram_sent INTEGER DEFAULT 0,
            occurrences_count INTEGER DEFAULT 1,
            video_source TEXT DEFAULT '',
            is_critical_emergency INTEGER DEFAULT 0
        )
    """)
    cols = [r[1] for r in c.execute("PRAGMA table_info(person_events)").fetchall()]
    for col_name, col_def in [
        ("last_seen_sec", "REAL DEFAULT 0.0"),
        ("zone_breach", "INTEGER DEFAULT 0"),
        ("breach_time_sec", "REAL DEFAULT NULL"),
        ("breached_zones", "TEXT DEFAULT ''"),
        ("max_dwell_sec", "REAL DEFAULT 0.0"),
        ("status_label", "TEXT DEFAULT 'حركة طبيعية (آمن)'"),
        ("suspicion_score", "INTEGER DEFAULT 0"),
        ("evidence_notes", "TEXT DEFAULT ''"),
        ("incident_snapshot", "TEXT DEFAULT ''"),
        ("ai_verified", "INTEGER DEFAULT 0"),
        ("ai_is_threat", "INTEGER DEFAULT 1"),
        ("ai_confidence", "INTEGER DEFAULT 0"),
        ("review_status", "TEXT DEFAULT 'none'"),
        ("ai_severity", "TEXT DEFAULT ''"),
        ("ai_summary", "TEXT DEFAULT ''"),
        ("ai_action", "TEXT DEFAULT ''"),
        ("violated_policy_ar", "TEXT DEFAULT ''"),
        ("violated_clause_ids", "TEXT DEFAULT '[]'"),
        ("violation_title", "TEXT DEFAULT ''"),
        ("visual_evidence", "TEXT DEFAULT ''"),
        ("executed_action", "TEXT DEFAULT ''"),
        ("telegram_sent", "INTEGER DEFAULT 0"),
        ("occurrences_count", "INTEGER DEFAULT 1"),
        ("video_source", "TEXT DEFAULT ''"),
        ("is_critical_emergency", "INTEGER DEFAULT 0")
    ]:
        if col_name not in cols:
            c.execute(f"ALTER TABLE person_events ADD COLUMN {col_name} {col_def}")

    c.execute("""
        CREATE TABLE IF NOT EXISTS agent_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rule_text TEXT NOT NULL,
            zone_name TEXT DEFAULT 'عام',
            source TEXT DEFAULT 'human_feedback',
            ref_image_path TEXT DEFAULT '',
            rule_type TEXT DEFAULT 'exception',
            action_on_violation TEXT DEFAULT 'telegram_escalate',
            created_at TEXT NOT NULL
        )
    """)
    mem_cols = [r[1] for r in c.execute("PRAGMA table_info(agent_memory)").fetchall()]
    if "ref_image_path" not in mem_cols:
        c.execute("ALTER TABLE agent_memory ADD COLUMN ref_image_path TEXT DEFAULT ''")
    if "rule_type" not in mem_cols:
        c.execute("ALTER TABLE agent_memory ADD COLUMN rule_type TEXT DEFAULT 'exception'")
    if "action_on_violation" not in mem_cols:
        c.execute("ALTER TABLE agent_memory ADD COLUMN action_on_violation TEXT DEFAULT 'telegram_escalate'")
    c.execute(
        "DELETE FROM person_events WHERE zone_breach = 0 AND (status_label LIKE '%حركة طبيعية%' OR (review_status = 'none' AND breached_zones IN ('', '—')))"
    )
    conn.commit()
    conn.close()

def insert_agent_memory_rule(
    rule_text,
    zone_name="عام",
    source="human_feedback",
    ref_image_path="",
    rule_type="exception",
    action_on_violation="telegram_escalate",
):
    clean_rule = (rule_text or "").strip()
    if not clean_rule:
        return None
    clean_zone = (zone_name or "").strip() or "عام"
    clean_src = (source or "").strip() or "human_feedback"
    clean_ref = (ref_image_path or "").strip()
    clean_type = normalize_rule_type(rule_type, "exception")
    clean_action = normalize_action_policy(action_on_violation, "telegram_escalate")
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute(
        "INSERT INTO agent_memory (rule_text, zone_name, source, ref_image_path, rule_type, action_on_violation, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (clean_rule, clean_zone, clean_src, clean_ref, clean_type, clean_action, ts_str),
    )
    new_id = c.lastrowid
    row = c.execute("SELECT * FROM agent_memory WHERE id = ?", (new_id,)).fetchone()
    conn.commit()
    conn.close()
    return dict(row) if row else None

init_db()
_boot_cfg = load_zones_config()
if not os.path.exists(REF_IMG_PATH):
    extract_reference_frame(_boot_cfg.get("video_source"))

REVIEW_PRIORITY = {
    "auto_dispatched": 5,
    "approved": 4,
    "pending_review": 3,
    "logged_only": 2,
    "dismissed_ai": 1,
    "dismissed_human": 0,
    "none": 0,
}
SEV_PRIORITY = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1, "": 0}

def normalize_violation_category(raw_cat, status_label=""):
    c = str(raw_cat or "").strip().lower()
    lbl = str(status_label or "").strip().lower()
    if c in ("ppe_violation", "ppe"):
        return "ppe_violation"
    if c in ("sop_violation", "sop"):
        return "sop_violation"
    if c in ("zone_breach", "zone"):
        return "zone_breach"
    if c in ("weapon",):
        return "weapon"
    if c in ("fire",):
        return "fire"
    if "خوذة" in lbl or "فيست" in lbl or "ppe" in lbl or "سلامة" in lbl:
        if "نطاق" in lbl:
            return "zone_breach"
        return "ppe_violation"
    if "تشغيل" in lbl or "sop" in lbl or "تموين" in lbl:
        return "sop_violation"
    if "نطاق" in lbl or "محظور" in lbl or "تجاوز" in lbl:
        return "zone_breach"
    if "سلاح" in lbl:
        return "weapon"
    if "حريق" in lbl or "لهب" in lbl:
        return "fire"
    return c or "other"

def merge_policy_clauses(p1, p2):
    seen = []
    for raw in (p1, p2):
        for part in str(raw or "").split("|"):
            clean = part.strip()
            if clean and clean not in seen:
                seen.append(clean)
    return " | ".join(seen)

def correlate_person_events(records, time_window_sec=12.0):
    if not records:
        return []
    ordered = sorted(
        [dict(r) for r in records],
        key=lambda x: (float(x.get("breach_time_sec") or x.get("first_seen_sec") or 0.0), int(x.get("track_id") or 0)),
    )
    merged = []
    for rec in ordered:
        rec.setdefault("occurrences_count", 1)
        rec_t0 = float(rec.get("first_seen_sec") or 0.0)
        rec_t1 = float(rec.get("last_seen_sec") or rec_t0)
        rec_evt_t = float(rec.get("breach_time_sec") if rec.get("breach_time_sec") is not None else rec_t0)
        rec_tid = int(rec.get("track_id") or 0)
        rec_zkey = str(rec.get("zone_key") or rec.get("breached_zones") or "—").strip()
        rec_zgroup = normalize_zone_group(rec_zkey)
        rec_vcat = normalize_violation_category(rec.get("violation_category"), rec.get("status_label", ""))
        rec_box = rec.get("bbox")
        rec_hist = rec.get("torso_hist")
        rec_col = str(rec.get("clothing_color") or "").strip()

        target = None
        for existing in merged:
            ex_tid = int(existing.get("track_id") or 0)
            ex_vcat = normalize_violation_category(existing.get("violation_category"), existing.get("status_label", ""))
            if rec_tid and ex_tid == rec_tid and ex_vcat == rec_vcat:
                target = existing
                break
            ex_zkey = str(existing.get("zone_key") or existing.get("breached_zones") or "—").strip()
            ex_zgroup = normalize_zone_group(ex_zkey)
            if (ex_zgroup != rec_zgroup and not (rec_tid and ex_tid == rec_tid)) or ex_vcat != rec_vcat:
                continue
            ex_t0 = float(existing.get("first_seen_sec") or 0.0)
            ex_t1 = float(existing.get("last_seen_sec") or ex_t0)
            ex_evt_t = float(existing.get("breach_time_sec") if existing.get("breach_time_sec") is not None else ex_t0)
            gap = max(0.0, max(rec_t0, ex_t0) - min(rec_t1, ex_t1))
            evt_gap = abs(rec_evt_t - ex_evt_t)
            if gap > float(time_window_sec) and evt_gap > float(time_window_sec):
                continue

            spatial_match = False
            ex_box = existing.get("bbox")
            if rec_box is not None and ex_box is not None:
                if boxes_overlap_or_close(rec_box, ex_box, margin=60) or center_distance(rec_box, ex_box) < 150.0:
                    spatial_match = True
            ex_hist = existing.get("torso_hist")
            if (not spatial_match) and rec_hist is not None and ex_hist is not None:
                if hist_similarity(rec_hist, ex_hist) >= 0.55:
                    spatial_match = True
            if spatial_match:
                target = existing
                break

        if target is None:
            merged.append(rec)
            continue

        target["occurrences_count"] = int(target.get("occurrences_count") or 1) + int(rec.get("occurrences_count") or 1)
        target["first_seen_sec"] = round(min(float(target.get("first_seen_sec") or 0.0), rec_t0), 2)
        target["last_seen_sec"] = round(max(float(target.get("last_seen_sec") or 0.0), rec_t1), 2)
        if target.get("breach_time_sec") is None and rec.get("breach_time_sec") is not None:
            target["breach_time_sec"] = rec["breach_time_sec"]
        elif target.get("breach_time_sec") is not None and rec.get("breach_time_sec") is not None:
            target["breach_time_sec"] = round(min(float(target["breach_time_sec"]), float(rec["breach_time_sec"])), 2)

        target["max_confidence"] = max(float(target.get("max_confidence") or 0.0), float(rec.get("max_confidence") or 0.0))
        target["max_dwell_sec"] = max(float(target.get("max_dwell_sec") or 0.0), float(rec.get("max_dwell_sec") or 0.0))
        target["suspicion_score"] = max(int(target.get("suspicion_score") or 0), int(rec.get("suspicion_score") or 0))
        target["zone_breach"] = max(int(target.get("zone_breach") or 0), int(rec.get("zone_breach") or 0))
        target["ai_verified"] = max(int(target.get("ai_verified") or 0), int(rec.get("ai_verified") or 0))
        target["ai_is_threat"] = max(int(target.get("ai_is_threat") or 0), int(rec.get("ai_is_threat") or 0))
        target["ai_confidence"] = max(int(target.get("ai_confidence") or 0), int(rec.get("ai_confidence") or 0))
        target["telegram_sent"] = max(int(target.get("telegram_sent") or 0), int(rec.get("telegram_sent") or 0))
        target["is_critical_emergency"] = max(int(target.get("is_critical_emergency") or 0), int(rec.get("is_critical_emergency") or 0))
        target["violated_policy_ar"] = merge_policy_clauses(target.get("violated_policy_ar"), rec.get("violated_policy_ar"))
        merged_cids = parse_clause_ids_json(target.get("violated_clause_ids")) + parse_clause_ids_json(rec.get("violated_clause_ids"))
        target["violated_clause_ids"] = json.dumps(parse_clause_ids_json(merged_cids))
        if rec.get("breached_zones") and rec.get("breached_zones") != "—":
            merge_subzone_into_event_record(target, str(rec.get("breached_zones")))
        if not (target.get("violation_title") or "").strip() and (rec.get("violation_title") or "").strip():
            target["violation_title"] = rec["violation_title"]
        if not (target.get("visual_evidence") or "").strip() and (rec.get("visual_evidence") or "").strip():
            target["visual_evidence"] = rec["visual_evidence"]

        if not (target.get("evidence_image") or "").strip() and (rec.get("evidence_image") or "").strip():
            target["evidence_image"] = rec["evidence_image"]
        if not (target.get("incident_snapshot") or "").strip() and (rec.get("incident_snapshot") or "").strip():
            target["incident_snapshot"] = rec["incident_snapshot"]

        if REVIEW_PRIORITY.get(rec.get("review_status", "none"), 0) > REVIEW_PRIORITY.get(target.get("review_status", "none"), 0):
            target["review_status"] = rec["review_status"]
            if rec.get("status_label"):
                target["status_label"] = rec["status_label"]
            if rec.get("executed_action"):
                target["executed_action"] = rec["executed_action"]
        if SEV_PRIORITY.get(rec.get("ai_severity", ""), 0) > SEV_PRIORITY.get(target.get("ai_severity", ""), 0):
            target["ai_severity"] = rec["ai_severity"]
        ex_sum = (target.get("ai_summary") or "").strip()
        rec_sum = (rec.get("ai_summary") or "").strip()
        if rec_sum and rec_sum not in ex_sum:
            target["ai_summary"] = f"{ex_sum} | {rec_sum}".strip(" |") if ex_sum else rec_sum
        if not (target.get("ai_action") or "").strip() and (rec.get("ai_action") or "").strip():
            target["ai_action"] = rec["ai_action"]
        if rec.get("_dispatch_pending") and not target.get("_dispatch_pending"):
            target["_dispatch_pending"] = rec["_dispatch_pending"]
    return merged

def correlate_scene_and_person_events(scene_incidents, person_records, time_window_sec=10.0):
    deduped_scenes = []
    for raw_inc in (scene_incidents or []):
        inc = dict(raw_inc)
        t_sec = float(inc.get("time_sec") or 0.0)
        inc.setdefault("occurrences_count", 1)
        inc.setdefault("first_seen_sec", t_sec)
        inc.setdefault("last_seen_sec", t_sec)
        inc_cat = normalize_violation_category(inc.get("crime_category"), inc.get("type", ""))
        inc_threat = (inc.get("review_status") not in ("dismissed_ai", "dismissed_human")) and bool(inc.get("ai_is_threat", True))

        matched_scene = None
        inc_sids_s = {int(x) for x in (inc.get("suspect_track_ids") or []) if str(x).isdigit()}
        inc_box_s = inc.get("bbox")
        for ex in deduped_scenes:
            ex_cat = normalize_violation_category(ex.get("crime_category"), ex.get("type", ""))
            ex_threat = (ex.get("review_status") not in ("dismissed_ai", "dismissed_human")) and bool(ex.get("ai_is_threat", True))
            if inc_cat != ex_cat or inc_threat != ex_threat:
                continue
            ex_t0 = float(ex.get("first_seen_sec") if ex.get("first_seen_sec") is not None else ex.get("time_sec") or 0.0)
            ex_t1 = float(ex.get("last_seen_sec") if ex.get("last_seen_sec") is not None else ex.get("time_sec") or 0.0)
            if abs(t_sec - ex_t0) > float(time_window_sec) and abs(t_sec - ex_t1) > float(time_window_sec):
                continue
            if inc_cat == "ppe_violation":
                ex_sids_s = {int(x) for x in (ex.get("suspect_track_ids") or []) if str(x).isdigit()}
                ex_box_s = ex.get("bbox")
                tid_overlap = bool(inc_sids_s and ex_sids_s and (inc_sids_s & ex_sids_s))
                box_overlap = (inc_box_s is not None and ex_box_s is not None) and (
                    boxes_overlap_or_close(inc_box_s, ex_box_s, margin=65) or center_distance(inc_box_s, ex_box_s) < 155.0
                )
                if not (tid_overlap or box_overlap):
                    continue
            matched_scene = ex
            break

        if matched_scene is None:
            deduped_scenes.append(inc)
        else:
            matched_scene["occurrences_count"] = int(matched_scene.get("occurrences_count") or 1) + int(inc.get("occurrences_count") or 1)
            matched_scene["first_seen_sec"] = round(min(float(matched_scene.get("first_seen_sec") or t_sec), float(inc.get("first_seen_sec") or t_sec)), 2)
            matched_scene["last_seen_sec"] = round(max(float(matched_scene.get("last_seen_sec") or t_sec), float(inc.get("last_seen_sec") or t_sec)), 2)
            matched_scene["violated_policy_ar"] = merge_policy_clauses(matched_scene.get("violated_policy_ar"), inc.get("violated_policy_ar"))
            matched_scene["violated_clause_ids"] = parse_clause_ids_json(
                list(matched_scene.get("violated_clause_ids") or []) + list(inc.get("violated_clause_ids") or [])
            )
            if not (matched_scene.get("violation_title") or "").strip() and (inc.get("violation_title") or "").strip():
                matched_scene["violation_title"] = inc["violation_title"]
            if not (matched_scene.get("visual_evidence") or "").strip() and (inc.get("visual_evidence") or "").strip():
                matched_scene["visual_evidence"] = inc["visual_evidence"]
            matched_scene["ai_confidence"] = max(int(matched_scene.get("ai_confidence") or 0), int(inc.get("ai_confidence") or 0))
            matched_scene["telegram_sent"] = bool(matched_scene.get("telegram_sent") or inc.get("telegram_sent"))
            matched_scene["is_critical_emergency"] = bool(matched_scene.get("is_critical_emergency") or inc.get("is_critical_emergency"))
            if not (matched_scene.get("violator_crop") or "").strip() and (inc.get("violator_crop") or "").strip():
                matched_scene["violator_crop"] = inc["violator_crop"]
            if REVIEW_PRIORITY.get(inc.get("review_status", "none"), 0) > REVIEW_PRIORITY.get(matched_scene.get("review_status", "none"), 0):
                matched_scene["review_status"] = inc["review_status"]
            if SEV_PRIORITY.get(inc.get("ai_severity", ""), 0) > SEV_PRIORITY.get(matched_scene.get("ai_severity", ""), 0):
                matched_scene["ai_severity"] = inc["ai_severity"]
            ex_s = (matched_scene.get("ai_summary") or matched_scene.get("details") or "").strip()
            in_s = (inc.get("ai_summary") or inc.get("details") or "").strip()
            if in_s and in_s not in ex_s:
                matched_scene["ai_summary"] = f"{ex_s} | {in_s}".strip(" |") if ex_s else in_s
            for sid in (inc.get("suspect_track_ids") or []):
                if sid not in matched_scene.setdefault("suspect_track_ids", []):
                    matched_scene["suspect_track_ids"].append(sid)

    final_scenes = []
    for inc in deduped_scenes:
        if inc.get("review_status") in ("dismissed_ai", "dismissed_human") or (not inc.get("ai_is_threat", True)):
            final_scenes.append(inc)
            continue

        inc_cat = normalize_violation_category(inc.get("crime_category"), inc.get("type", ""))
        inc_t0 = float(inc.get("first_seen_sec") if inc.get("first_seen_sec") is not None else inc.get("time_sec") or 0.0)
        inc_t1 = float(inc.get("last_seen_sec") if inc.get("last_seen_sec") is not None else inc.get("time_sec") or 0.0)
        inc_snaps = {(inc.get("snapshot") or "").strip()}
        inc_sids = {int(x) for x in (inc.get("suspect_track_ids") or []) if str(x).isdigit()}

        matched_person = None
        for p in (person_records or []):
            p_rev = p.get("review_status", "none")
            if p_rev in ("dismissed_ai", "dismissed_human") or int(p.get("ai_is_threat", 1)) == 0:
                continue
            p_tid = int(p.get("track_id") or 0)
            p_t0 = float(p.get("first_seen_sec") or 0.0)
            p_t1 = float(p.get("last_seen_sec") or p_t0)
            p_cat = normalize_violation_category(p.get("violation_category"), p.get("status_label", ""))
            p_snap = (p.get("incident_snapshot") or "").strip()

            near_time = (abs(inc_t0 - p_t0) <= float(time_window_sec)) or (abs(inc_t1 - p_t1) <= float(time_window_sec)) or (p_t0 - float(time_window_sec) <= inc_t0 <= p_t1 + float(time_window_sec))
            same_snap = bool(p_snap and p_snap in inc_snaps)
            tid_match = bool(p_tid and p_tid in inc_sids)
            same_category = (inc_cat == p_cat)

            if same_category and (same_snap or (tid_match and near_time)):
                matched_person = p
                break

        if matched_person is None:
            final_scenes.append(inc)
        else:
            matched_person["occurrences_count"] = int(matched_person.get("occurrences_count") or 1) + int(inc.get("occurrences_count") or 1)
            matched_person["first_seen_sec"] = round(min(float(matched_person.get("first_seen_sec") or inc_t0), inc_t0), 2)
            matched_person["last_seen_sec"] = round(max(float(matched_person.get("last_seen_sec") or inc_t1), inc_t1), 2)
            matched_person["violated_policy_ar"] = merge_policy_clauses(matched_person.get("violated_policy_ar"), inc.get("violated_policy_ar"))
            merged_pcids = parse_clause_ids_json(matched_person.get("violated_clause_ids")) + parse_clause_ids_json(inc.get("violated_clause_ids"))
            matched_person["violated_clause_ids"] = json.dumps(parse_clause_ids_json(merged_pcids))
            if not (matched_person.get("violation_title") or "").strip() and (inc.get("violation_title") or "").strip():
                matched_person["violation_title"] = inc["violation_title"]
            if not (matched_person.get("visual_evidence") or "").strip() and (inc.get("visual_evidence") or "").strip():
                matched_person["visual_evidence"] = inc["visual_evidence"]
            matched_person["ai_confidence"] = max(int(matched_person.get("ai_confidence") or 0), int(inc.get("ai_confidence") or 0))
            matched_person["telegram_sent"] = max(int(matched_person.get("telegram_sent") or 0), 1 if inc.get("telegram_sent") else 0)
            matched_person["is_critical_emergency"] = max(int(matched_person.get("is_critical_emergency") or 0), 1 if inc.get("is_critical_emergency") else 0)
            if not (matched_person.get("evidence_image") or "").strip() and (inc.get("violator_crop") or "").strip():
                matched_person["evidence_image"] = inc["violator_crop"]
            if not (matched_person.get("incident_snapshot") or "").strip() and (inc.get("snapshot") or "").strip():
                matched_person["incident_snapshot"] = inc["snapshot"]
            if REVIEW_PRIORITY.get(inc.get("review_status", "none"), 0) > REVIEW_PRIORITY.get(matched_person.get("review_status", "none"), 0):
                matched_person["review_status"] = inc["review_status"]
            if SEV_PRIORITY.get(inc.get("ai_severity", ""), 0) > SEV_PRIORITY.get(matched_person.get("ai_severity", ""), 0):
                matched_person["ai_severity"] = inc["ai_severity"]
            p_sum = (matched_person.get("ai_summary") or "").strip()
            s_sum = (inc.get("ai_summary") or inc.get("details") or "").strip()
            if s_sum and s_sum not in p_sum:
                matched_person["ai_summary"] = f"{p_sum} | {s_sum}".strip(" |") if p_sum else s_sum

    return final_scenes, (person_records or [])

def run_video_analysis(video_filename=None):
    global PROCESSED_FRAMES, VIDEO_FPS, FIRE_ALERT_STATUS, SCENE_INCIDENTS, LAST_RUN_STATS
    with ANALYSIS_LOCK:
        cfg = load_zones_config()
        if not video_filename:
            video_filename = cfg.get("video_source", "test_6_people.mp4")
        video_filename = os.path.basename(video_filename) or "test_6_people.mp4"
        sim_time_str = cfg.get("sim_time", "23:30")
        fire_drill = bool(cfg.get("fire_drill", False))
        auto_anomaly = bool(cfg.get("auto_anomaly_detect", True))
        weapon_detect_enabled = bool(cfg.get("weapon_detect_enabled", False))
        zones_list = cfg.get("zones", [])

        target_path = resolve_video_file_path(video_filename)
        if not os.path.exists(target_path):
            return

        cap = cv2.VideoCapture(target_path)
        if not cap.isOpened():
            return

        PROCESSED_FRAMES = []
        gc.collect()

        clear_jpg_files(EVIDENCE_DIR)
        clear_jpg_files(INCIDENTS_DIR)

        FIRE_ALERT_STATUS = {"detected": False, "first_sec": None, "max_intensity": 0.0, "snapshot": "", "is_critical_emergency": False}
        SCENE_INCIDENTS = []
        reset_ai_runtime_status()
        reset_iot_state_standby("بدء فحص فيديو جديد", log_action=False, acknowledged=False)

        VIDEO_FPS = cap.get(cv2.CAP_PROP_FPS) or 24.0
        dt_frame = 1.0 / VIDEO_FPS
        frame_stride = max(1, int(round(float(VIDEO_FPS) / 4.5)))
        dt_detect = float(frame_stride) / float(VIDEO_FPS)
        min_zone_consec = 2 if frame_stride >= 3 else 3
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        prepared_zones = prepare_zones_for_size(zones_list, sim_time_str, w, h)
        safe_zones = [pz for pz in prepared_zones if pz["active"] and (pz.get("zone_mode") == "safe" or pz.get("escalation_action") == "no_alert")]
        init_rules_map = load_rulebook_map()
        ppe_gate = evaluate_ppe_policy_gate(prepared_zones, init_rules_map)
        print(f"[PPE-GATE] mode={ppe_gate['mode']} enabled={ppe_gate['enabled']} ppe_zones={sorted(list(ppe_gate['ppe_zone_ids']))}")

        model = get_yolo_model()
        weapon_model = get_weapon_model() if weapon_detect_enabled else None
        ppe_model = get_ppe_model() if auto_anomaly else None
        industrial_model = get_industrial_object_model() if auto_anomaly else None
        tracker_to_use = TRACKER_CFG if os.path.exists(TRACKER_CFG) else "botsort.yaml"

        tracks_data = {}
        track_remap = {}
        next_split_id = 1000
        frame_detections_log = []
        frame_idx = 0
        detect_step = 0
        weapon_recent_hits = []
        last_weapon_inc_sec = -999.0
        weapon_candidates = []
        ppe_recent_hits = []
        last_ppe_capture_by_key = {}
        ppe_candidates = []
        last_f_persons = []
        last_f_vehicles = []
        last_f_bags = []
        last_f_weapons = []
        last_f_firearms = []
        last_f_ppe = []
        last_f_industrial = []

        with MODEL_INFER_LOCK:
            model.predictor = None
            try:
                from ultralytics.trackers.basetrack import BaseTrack
                BaseTrack.reset_id()
            except Exception:
                pass
            try:
                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    frame_idx += 1
                    if frame_idx == 1 or frame_idx == 15:
                        cv2.imwrite(REF_IMG_PATH, frame)

                    current_sec = round(frame_idx / VIDEO_FPS, 2)

                    if fire_drill and 3.0 <= current_sec <= 7.5:
                        fx_c, fy_c = int(w * 0.12), int(h * 0.72)
                        cv2.circle(frame, (fx_c, fy_c), 36, (0, 60, 255), -1)
                        cv2.circle(frame, (fx_c, fy_c), 22, (0, 215, 255), -1)

                    if (frame_idx - 1) % frame_stride != 0:
                        frame_detections_log.append((
                            current_sec,
                            list(last_f_persons),
                            list(last_f_vehicles),
                            list(last_f_bags),
                            list(last_f_weapons),
                            list(last_f_firearms),
                            list(last_f_ppe),
                            list(last_f_industrial),
                        ))
                        continue

                    detect_step += 1
                    results = model.track(
                        frame,
                        persist=True,
                        classes=TARGET_CLASSES,
                        tracker=tracker_to_use,
                        conf=0.30,
                        iou=0.55,
                        verbose=False,
                    )

                    raw_persons = []
                    f_persons = []
                    f_vehicles = []
                    f_bags = []
                    f_ind_coco = []
                    f_weapons = []
                    f_firearms = []
                    f_ppe = []
                    f_ppe_low_ind = []

                    if results and results[0].boxes.id is not None:
                        boxes = results[0].boxes.xyxy.cpu().numpy()
                        ids = results[0].boxes.id.int().cpu().tolist()
                        confs = results[0].boxes.conf.cpu().tolist()
                        clss = results[0].boxes.cls.int().cpu().tolist()

                        for box, raw_id, conf, cls_id in zip(boxes, ids, confs, clss):
                            x1, y1, x2, y2 = map(int, box)
                            x1, y1 = max(0, x1), max(0, y1)
                            x2, y2 = min(w, x2), min(h, y2)

                            if cls_id == 0:
                                raw_persons.append((raw_id, (x1, y1, x2, y2), conf))
                            elif cls_id in VEHICLE_CLASSES:
                                f_vehicles.append((raw_id, (x1, y1, x2, y2), conf, cls_id))
                            elif cls_id in FALLBACK_IND_CLASSES:
                                if cls_id in BAG_CLASSES:
                                    f_bags.append((raw_id, (x1, y1, x2, y2), conf, cls_id))
                                cname = FALLBACK_IND_NAMES.get(cls_id, "box")
                                f_ind_coco.append((x1, y1, x2, y2, cname, float(conf), classify_industrial_category(cname)))
                            elif cls_id in WEAPON_CLASSES:
                                f_weapons.append((raw_id, (x1, y1, x2, y2), conf, cls_id))

                    if weapon_model is not None:
                        w_res = weapon_model.predict(frame, conf=0.50, verbose=False)
                        if w_res and w_res[0].boxes is not None and len(w_res[0].boxes) > 0:
                            w_boxes = w_res[0].boxes.xyxy.cpu().numpy()
                            w_confs = w_res[0].boxes.conf.cpu().tolist()
                            w_clss = w_res[0].boxes.cls.int().cpu().tolist()
                            w_names = getattr(weapon_model, "names", {}) or {}
                            for wb, wc, wcid in zip(w_boxes, w_confs, w_clss):
                                cls_label = str(w_names.get(int(wcid), wcid) if isinstance(w_names, dict) else wcid)
                                if not is_allowed_weapon_class(cls_label):
                                    continue
                                wx1, wy1, wx2, wy2 = map(int, wb)
                                wx1, wy1 = max(0, wx1), max(0, wy1)
                                wx2, wy2 = min(w, wx2), min(h, wy2)
                                f_firearms.append((wx1, wy1, wx2, wy2, cls_label, float(wc)))

                    if ppe_model is not None:
                        p_res = ppe_model.predict(frame, conf=0.22, verbose=False)
                        if p_res and p_res[0].boxes is not None and len(p_res[0].boxes) > 0:
                            p_boxes = p_res[0].boxes.xyxy.cpu().numpy()
                            p_confs = p_res[0].boxes.conf.cpu().tolist()
                            p_clss = p_res[0].boxes.cls.int().cpu().tolist()
                            p_names = getattr(ppe_model, "names", {}) or {}
                            for pb, pc, pcid in zip(p_boxes, p_confs, p_clss):
                                p_cls_lbl = str(p_names.get(int(pcid), pcid) if isinstance(p_names, dict) else pcid)
                                p_kind = classify_ppe_label(p_cls_lbl)
                                px1, py1, px2, py2 = map(int, pb)
                                px1, py1 = max(0, px1), max(0, py1)
                                px2, py2 = min(w, px2), min(h, py2)
                                if p_kind in ("violation", "gear") and float(pc) >= 0.40:
                                    f_ppe.append((px1, py1, px2, py2, p_cls_lbl, float(pc), p_kind))
                                elif p_kind in ("machinery", "vehicle"):
                                    f_ppe.append((px1, py1, px2, py2, p_cls_lbl, float(pc), p_kind))
                                    f_ppe_low_ind.append((px1, py1, px2, py2, p_cls_lbl, float(pc), classify_industrial_category(p_cls_lbl)))

                    if auto_anomaly and detect_step % 2 == 1:
                        new_ind = []
                        if industrial_model is not None:
                            ind_res = industrial_model.predict(frame, conf=0.20, verbose=False)
                            if ind_res and ind_res[0].boxes is not None and len(ind_res[0].boxes) > 0:
                                i_boxes = ind_res[0].boxes.xyxy.cpu().numpy()
                                i_confs = ind_res[0].boxes.conf.cpu().tolist()
                                i_clss = ind_res[0].boxes.cls.int().cpu().tolist()
                                i_names = getattr(industrial_model, "names", {}) or {}
                                for ib, ic, icid in zip(i_boxes, i_confs, i_clss):
                                    ilbl = str(i_names.get(int(icid), icid) if isinstance(i_names, dict) else icid)
                                    ix1, iy1, ix2, iy2 = map(int, ib)
                                    ix1, iy1 = max(0, ix1), max(0, iy1)
                                    ix2, iy2 = min(w, ix2), min(h, iy2)
                                    new_ind.append((ix1, iy1, ix2, iy2, ilbl, float(ic), classify_industrial_category(ilbl)))
                        if not new_ind:
                            new_ind = list(f_ppe_low_ind) + list(f_ind_coco)
                        last_f_industrial = new_ind
                    f_industrial = list(last_f_industrial)

                    # تتبع الأشخاص وحارس منع انتقال الاتهام (Anti-ID-Switch Guard) وفحص المناطق المحظورة بـ 3 فريمات متتالية
                    for raw_id, (x1, y1, x2, y2), conf in raw_persons:
                        track_id = track_remap.get(raw_id, raw_id)
                        bh_box = max(1, y2 - y1)
                        fx, fy = int((x1 + x2) / 2), int(y2 - bh_box * 0.08)
                        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                        crop = frame[y1:y2, x1:x2]
                        cur_hist = compute_torso_hist(crop)

                        if (
                            track_id in tracks_data
                            and tracks_data[track_id]["breach"] == 1
                            and tracks_data[track_id]["breach_hist"] is not None
                            and cur_hist is not None
                        ):
                            t_existing = tracks_data[track_id]
                            inside_breached = any(
                                cv2.pointPolygonTest(pz["poly"], (fx, fy), False) >= 0
                                for pz in prepared_zones
                                if pz["id"] in t_existing["breached_zone_ids"]
                            )
                            sim = hist_similarity(t_existing["breach_hist"], cur_hist)
                            if (not inside_breached) and sim < 0.28:
                                t_existing["id_switch_frames"] += 1
                                if t_existing["id_switch_frames"] >= 2:
                                    new_id = next_split_id
                                    next_split_id += 1
                                    track_remap[raw_id] = new_id
                                    track_id = new_id
                            else:
                                t_existing["id_switch_frames"] = 0

                        rel_img = f"/evidence_crops/person_ID_{track_id}.jpg"
                        full_img = os.path.join(EVIDENCE_DIR, f"person_ID_{track_id}.jpg")

                        if track_id not in tracks_data:
                            tracks_data[track_id] = {
                                "first_seen": current_sec,
                                "last_seen": current_sec,
                                "max_conf": round(conf, 2),
                                "color": get_dominant_color_name(crop),
                                "img_path": "",
                                "breach": 0,
                                "breach_time": None,
                                "zone_timers": {},
                                "zone_consec": {},
                                "breached_zones": set(),
                                "breached_zone_ids": set(),
                                "breached_zone_details": {},
                                "max_dwell": 0.0,
                                "incident_snap": "",
                                "clean_incident_snap": "",
                                "clean_padded_crop": "",
                                "breach_hist": None,
                                "id_switch_frames": 0,
                                "behavior_incident": None,
                                "behavior_snap": "",
                                "behavior_tg_sent": False,
                                "max_h": bh_box,
                                "prev_center": (cx, cy),
                                "max_speed": 0.0,
                                "last_bbox": (x1, y1, x2, y2),
                                "breach_bbox": None,
                                "nearby_industrial": set(),
                            }
                        else:
                            t_info = tracks_data[track_id]
                            t_info["last_seen"] = current_sec
                            t_info["last_bbox"] = (x1, y1, x2, y2)
                            if bh_box > t_info["max_h"]:
                                t_info["max_h"] = bh_box
                            if conf > t_info["max_conf"]:
                                t_info["max_conf"] = round(conf, 2)
                                t_info["color"] = get_dominant_color_name(crop)
                                if t_info["breach"] == 1 and hist_similarity(t_info["breach_hist"], cur_hist) >= 0.45:
                                    padded_crop = crop_clean_with_padding(frame, (x1, y1, x2, y2), pad_ratio=0.25)
                                    cv2.imwrite(full_img, padded_crop if padded_crop is not None else crop)
                                    t_info["img_path"] = rel_img
                                    t_info["clean_padded_crop"] = rel_img

                        t_info = tracks_data[track_id]
                        px, py = t_info["prev_center"]
                        spd = (math.hypot(cx - px, cy - py) / float(w)) / max(1e-3, dt_detect)
                        if spd > t_info["max_speed"]:
                            t_info["max_speed"] = spd
                        t_info["prev_center"] = (cx, cy)

                        in_safe_zone = any(
                            cv2.pointPolygonTest(sz["poly"], (fx, fy), False) >= 0 or cv2.pointPolygonTest(sz["poly"], (cx, cy), False) >= 0
                            for sz in safe_zones
                        )

                        # فحص المناطق عبر نقطة القدم (fx, fy) لمدة متصلة (مع استثناء المناطق الآمنة)
                        for pz in prepared_zones:
                            if not pz["active"]:
                                continue
                            if pz.get("zone_mode") == "safe" or pz.get("escalation_action") == "no_alert" or in_safe_zone:
                                continue
                            zid = pz["id"]
                            c_foot = cv2.pointPolygonTest(pz["poly"], (fx, fy), False) >= 0
                            if c_foot:
                                t_info["zone_consec"][zid] = t_info["zone_consec"].get(zid, 0) + 1
                                prev_t = t_info["zone_timers"].get(zid, 0.0)
                                new_t = round(prev_t + dt_detect, 2)
                                t_info["zone_timers"][zid] = new_t
                                if new_t > t_info["max_dwell"]:
                                    t_info["max_dwell"] = new_t
                                if t_info["zone_consec"][zid] >= min_zone_consec and new_t >= pz["dwell"]:
                                    if t_info["breach"] == 0:
                                        t_info["breach"] = 1
                                        t_info["breach_time"] = current_sec
                                        t_info["breach_bbox"] = (x1, y1, x2, y2)
                                        padded_crop = crop_clean_with_padding(frame, (x1, y1, x2, y2), pad_ratio=0.25)
                                        cv2.imwrite(full_img, padded_crop if padded_crop is not None else crop)
                                        t_info["img_path"] = rel_img
                                        t_info["clean_padded_crop"] = rel_img
                                        t_info["color"] = get_dominant_color_name(crop)
                                        if t_info["breach_hist"] is None and cur_hist is not None:
                                            t_info["breach_hist"] = cur_hist
                                    t_info["breached_zones"].add(str(pz["name"]).strip())
                                    t_info["breached_zone_ids"].add(zid)
                                    t_info["breached_zone_details"][zid] = {
                                        "name": pz["name"],
                                        "severity": pz["severity"],
                                        "zone_mode": pz.get("zone_mode", "restricted"),
                                        "linked_rule_ids": list(pz.get("linked_rule_ids") or []),
                                        "escalation_action": pz.get("escalation_action", "telegram_escalate"),
                                        "policy_ar": pz.get("policy_ar", ""),
                                    }
                            else:
                                t_info["zone_consec"][zid] = 0

                        for ix1, iy1, ix2, iy2, ilbl, _, icat in f_industrial:
                            if icat in ("forklift_vehicle", "equipment"):
                                if boxes_overlap_or_close((x1, y1, x2, y2), (ix1, iy1, ix2, iy2), margin=60) or center_distance((x1, y1, x2, y2), (ix1, iy1, ix2, iy2)) <= max(w, h) * 0.28:
                                    t_info["nearby_industrial"].add(format_industrial_label(ilbl))

                        f_persons.append((track_id, (x1, y1, x2, y2), conf))

                    if f_firearms:
                        weapon_recent_hits = [t for t in weapon_recent_hits if (current_sec - t) <= 2.5]
                        weapon_recent_hits.append(current_sec)
                        if len(weapon_recent_hits) >= 2 and (current_sec - last_weapon_inc_sec) >= 6.0 and len(weapon_candidates) < 3:
                            last_weapon_inc_sec = current_sec
                            best_w = max(f_firearms, key=lambda item: item[5])
                            wx1, wy1, wx2, wy2, wcls, wconf = best_w
                            w_idx = len(weapon_candidates) + 1
                            w_clean_fname = f"weapon_clean_{w_idx}.jpg"
                            w_clean_full = os.path.join(INCIDENTS_DIR, w_clean_fname)
                            cv2.imwrite(w_clean_full, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                            w_snap = frame.copy()
                            cv2.rectangle(w_snap, (wx1, wy1), (wx2, wy2), (0, 0, 255), 3)
                            w_lbl = f"WEAPON: {wcls} {int(wconf * 100)}%"
                            cv2.putText(w_snap, w_lbl, (wx1, max(24, wy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                            draw_bottom_status_bar(w_snap, [f"FIREARM ALERT | {current_sec}s"])
                            w_fname = f"weapon_firearm_{w_idx}.jpg"
                            w_full = os.path.join(INCIDENTS_DIR, w_fname)
                            cv2.imwrite(w_full, w_snap, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                            nearest_tid = None
                            best_dist = max(w, h) * 0.35
                            w_box = (wx1, wy1, wx2, wy2)
                            for ptid, pbox, _ in f_persons:
                                d_px = center_distance(w_box, pbox)
                                if boxes_overlap_or_close(w_box, pbox, margin=30) or d_px < best_dist:
                                    best_dist = d_px
                                    nearest_tid = ptid

                            weapon_candidates.append({
                                "first_sec": current_sec,
                                "cls_name": wcls,
                                "conf": wconf,
                                "rel_path": f"/incident_snapshots/{w_fname}",
                                "clean_rel_path": f"/incident_snapshots/{w_clean_fname}",
                                "nearest_tid": nearest_tid,
                            })

                    f_ppe_viols = [
                        item for item in f_ppe
                        if item[6] == "violation"
                        and _ppe_box_allowed_by_gate((item[0], item[1], item[2], item[3]), ppe_gate, prepared_zones)
                        and not any(
                            cv2.pointPolygonTest(sz["poly"], (int((item[0] + item[2]) / 2), int((item[1] + item[3]) / 2)), False) >= 0
                            or cv2.pointPolygonTest(sz["poly"], (int((item[0] + item[2]) / 2), int(item[3])), False) >= 0
                            for sz in safe_zones
                        )
                    ]
                    if f_ppe_viols:
                        ppe_recent_hits = [t for t in ppe_recent_hits if (current_sec - t) <= 3.0]
                        ppe_recent_hits.append(current_sec)
                        if len(ppe_recent_hits) >= 2 and len(ppe_candidates) < 6:
                            for cand_p in sorted(f_ppe_viols, key=lambda item: item[5], reverse=True):
                                if len(ppe_candidates) >= 6:
                                    break
                                px1, py1, px2, py2, pcls, pconf, _ = cand_p
                                nearest_tid = None
                                nearest_box = None
                                best_dist = max(w, h) * 0.35
                                p_box = (px1, py1, px2, py2)
                                for ptid, pbox, _ in f_persons:
                                    d_px = center_distance(p_box, pbox)
                                    if boxes_overlap_or_close(p_box, pbox, margin=25) or d_px < best_dist:
                                        best_dist = d_px
                                        nearest_tid = ptid
                                        nearest_box = pbox
                                crop_box_ppe = nearest_box if nearest_box is not None else p_box
                                ppe_cap_key = ("tid", int(nearest_tid)) if nearest_tid is not None else (
                                    "cell",
                                    int(((crop_box_ppe[0] + crop_box_ppe[2]) * 0.5) // 160),
                                    int(((crop_box_ppe[1] + crop_box_ppe[3]) * 0.5) // 160),
                                )
                                if (current_sec - last_ppe_capture_by_key.get(ppe_cap_key, -999.0)) < 3.0:
                                    continue
                                last_ppe_capture_by_key[ppe_cap_key] = current_sec

                                p_idx = len(ppe_candidates) + 1
                                p_clean_fname = f"ppe_clean_{p_idx}.jpg"
                                cv2.imwrite(os.path.join(INCIDENTS_DIR, p_clean_fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                                p_snap = frame.copy()
                                cv2.rectangle(p_snap, (px1, py1), (px2, py2), (0, 0, 255), 3)
                                cv2.putText(p_snap, f"PPE VIOLATION: {pcls} {int(pconf * 100)}%", (px1, max(24, py1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 2)
                                draw_bottom_status_bar(p_snap, [f"HSE PPE ALERT: {pcls} | {current_sec}s"])
                                p_fname = f"ppe_violation_{p_idx}.jpg"
                                cv2.imwrite(os.path.join(INCIDENTS_DIR, p_fname), p_snap, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

                                viol_crop_rel = ""
                                vcrop = crop_clean_with_padding(frame, crop_box_ppe, pad_ratio=0.25)
                                if vcrop is not None:
                                    vc_fname = f"ppe_violator_{p_idx}.jpg"
                                    cv2.imwrite(os.path.join(EVIDENCE_DIR, vc_fname), vcrop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                                    viol_crop_rel = f"/evidence_crops/{vc_fname}"

                                ppe_zone_id = "general_ppe"
                                ppe_zone_name = "منطقة العمل والإنتاج"
                                if crop_box_ppe:
                                    pcx = int((crop_box_ppe[0] + crop_box_ppe[2]) / 2)
                                    pcy = int(crop_box_ppe[3] - max(1, crop_box_ppe[3] - crop_box_ppe[1]) * 0.08)
                                    for pz in prepared_zones:
                                        if pz["active"] and pz.get("zone_mode") != "safe" and cv2.pointPolygonTest(pz["poly"], (pcx, pcy), False) >= 0:
                                            ppe_zone_id = str(pz["id"])
                                            ppe_zone_name = str(pz["name"])
                                            break

                                nearby_ind_str = ""
                                if nearest_box is not None:
                                    near_labels = []
                                    for ix1, iy1, ix2, iy2, ilbl, _, icat in f_industrial:
                                        if boxes_overlap_or_close(nearest_box, (ix1, iy1, ix2, iy2), margin=65) or center_distance(nearest_box, (ix1, iy1, ix2, iy2)) <= max(w, h) * 0.28:
                                            lbl_ind = format_industrial_label(ilbl)
                                            if lbl_ind not in near_labels:
                                                near_labels.append(lbl_ind)
                                    if near_labels:
                                        nearby_ind_str = ", ".join(near_labels[:4])

                                ppe_candidates.append({
                                    "first_sec": current_sec,
                                    "cls_name": pcls,
                                    "conf": pconf,
                                    "rel_path": f"/incident_snapshots/{p_fname}",
                                    "clean_rel_path": f"/incident_snapshots/{p_clean_fname}",
                                    "violator_crop": viol_crop_rel,
                                    "zone_id": ppe_zone_id,
                                    "zone_name": ppe_zone_name,
                                    "nearest_tid": nearest_tid,
                                    "bbox": crop_box_ppe,
                                    "nearby_industrial": nearby_ind_str,
                                })

                    last_f_persons = list(f_persons)
                    last_f_vehicles = list(f_vehicles)
                    last_f_bags = list(f_bags)
                    last_f_weapons = list(f_weapons)
                    last_f_firearms = list(f_firearms)
                    last_f_ppe = list(f_ppe)
                    frame_detections_log.append((current_sec, f_persons, f_vehicles, f_bags, f_weapons, f_firearms, f_ppe, f_industrial))
            finally:
                cap.release()

        MAX_VISION_CALLS = max(1, int(os.getenv("MAX_VISION_CALLS", "6")))
        vision_calls = 0
        verified_snaps = set()
        pre_vision_dedup = {"by_group": {}, "by_track": {}}
        rules_map = load_rulebook_map()
        global_life_safety_rules = extract_global_life_safety_rules(rules_map)
        global_ls_ids = {int(r["id"]) for r in global_life_safety_rules if r.get("id") is not None}
        print(f"[LIFE-SAFETY] global_24_7_rules={len(global_life_safety_rules)} zones_drawn={len(prepared_zones)}")
        run_diag = {
            "zb_detected": 0,
            "zb_dedup_merged": 0,
            "zb_sent_gemini": 0,
            "zb_accepted": 0,
            "zb_dismissed_ai": 0,
            "ppe_detected": len(ppe_candidates),
            "ppe_dedup_merged": 0,
            "ppe_sent_gemini": 0,
            "ppe_accepted": 0,
            "ppe_dismissed_ai": 0,
            "dismissed_reasons": [],
        }

        def _dispatch_bg(img_path, sev, inc_type, summary, action, t_sec, violated_policy_ar="", source_type="", item_id="", zone_name="", review_status="auto_dispatched", is_critical_emergency=False):
            threading.Thread(
                target=dispatch_telegram_alert,
                kwargs={
                    "image_path": img_path,
                    "severity": sev,
                    "incident_type_ar": inc_type,
                    "arabic_summary": summary,
                    "recommended_action": action,
                    "time_sec": float(t_sec or 0.0),
                    "camera_id": CAMERA_ID,
                    "violated_policy_ar": violated_policy_ar,
                    "source_type": source_type,
                    "item_id": str(item_id or ""),
                    "zone_name": zone_name,
                    "review_status": review_status,
                    "is_critical_emergency": bool(is_critical_emergency),
                },
                daemon=True,
            ).start()

        # --- المرحلة 2أ: التحقق من رصد الأسلحة النارية عبر Vision Agent ---
        for wc in weapon_candidates:
            w_t = float(wc.get("first_sec") or 0.0)
            w_tid = wc.get("nearest_tid")
            prev_w = find_active_dedup_match(
                pre_vision_dedup,
                violation_type="weapon",
                event_sec=w_t,
                zone_name="نطاق الكاميرا العام",
                track_id=w_tid,
            )
            if prev_w is not None:
                update_existing_event_duration(prev_w["record"], w_t)
                register_active_dedup_entry(
                    pre_vision_dedup,
                    violation_type="weapon",
                    last_seen_sec=w_t,
                    record=prev_w["record"],
                    zone_name="نطاق الكاميرا العام",
                    track_id=w_tid,
                    existing_entry=prev_w,
                )
                continue
            if vision_calls >= MAX_VISION_CALLS:
                break
            vision_calls += 1
            verified_snaps.add(wc["rel_path"])
            verified_snaps.add(wc["clean_rel_path"])
            weapon_policy_ar = "ممنوع حيازة الأسلحة النارية أو الأدوات الخطيرة داخل الموقع"
            w_ar_label = weapon_class_ar(wc["cls_name"])
            w_pct = int(wc["conf"] * 100)
            vres = verify_incident_with_vision(
                wc["clean_rel_path"],
                "فحص اشتباه وجود سلاح في اللقطة",
                context=f"تحقق بصري محايد عند الثانية {wc['first_sec']}ث للتأكد هل يحمل الشخص سلاحاً حقيقياً أم غرضاً عادياً مثل حقيبة أو هاتف.",
                policy_ar=weapon_policy_ar,
                db_path=DB_PATH,
                is_weapon_check=True,
            )
            if not vres["ai_verified"]:
                vres["incident_type_ar"] = f"اشتباه {w_ar_label}"
                vres["arabic_summary"] = f"رصد محرك الأسلحة المحلي اشتباه {w_ar_label} (نسبة الثقة: {w_pct}%) — تعذر التحقق السحابي حالياً، بانتظار مراجعة المشرف."
                vres["recommended_action"] = "يرجى مراجعة اللقطة وتأكيدها يدوياً من قبل المشرف."
                vres["confidence_score"] = w_pct
                vres["severity"] = "High" if w_pct >= 50 else "Medium"
                w_tier = "pending_review"
            else:
                if vres["is_real_threat"]:
                    vres["severity"] = "Critical"
                    vres["confidence_score"] = max(92, vres["confidence_score"])
                    vres["is_friendly_or_joking"] = False
                w_tier = classify_escalation_tier(
                    vres["is_real_threat"],
                    vres["confidence_score"],
                    vres["severity"],
                    vres["is_friendly_or_joking"],
                    is_critical_zone=False,
                )

            w_tg = (w_tier == "auto_dispatched")
            w_is_crit = bool(vres.get("is_critical_emergency", False)) and w_tg
            w_display_snap = wc["clean_rel_path"] if w_tier == "dismissed_ai" else wc["rel_path"]
            w_inc_id = f"scene_{len(SCENE_INCIDENTS) + 1}"
            w_suspect_ids = [wc["nearest_tid"]] if wc["nearest_tid"] is not None else []
            w_inc_rec = {
                "id": w_inc_id,
                "type": vres["incident_type_ar"],
                "incident_type_ar": vres["incident_type_ar"],
                "crime_category": "weapon",
                "is_critical_emergency": w_is_crit,
                "violated_policy_ar": weapon_policy_ar,
                "violated_clause_ids": parse_clause_ids_json(vres.get("violated_clause_ids")),
                "violated_clauses": vres.get("violated_clauses") or [],
                "violation_title": strip_internal_tracking_ids(vres.get("violation_title") or vres["incident_type_ar"]),
                "visual_evidence": strip_internal_tracking_ids(vres.get("visual_evidence") or vres["arabic_summary"]),
                "zone_name": "نطاق الكاميرا العام",
                "suspect_description_ar": "",
                "suspect_track_ids": w_suspect_ids,
                "time_sec": wc["first_sec"],
                "first_seen_sec": wc["first_sec"],
                "last_seen_sec": wc["first_sec"],
                "occurrences_count": 1,
                "details": vres["arabic_summary"],
                "snapshot": w_display_snap,
                "ai_verified": vres["ai_verified"],
                "ai_is_threat": (w_tier != "dismissed_ai"),
                "ai_confidence": vres["confidence_score"],
                "is_friendly_or_joking": vres["is_friendly_or_joking"],
                "review_status": w_tier,
                "ai_severity": vres["severity"],
                "ai_summary": vres["arabic_summary"],
                "ai_action": vres["recommended_action"],
                "telegram_sent": w_tg,
            }
            SCENE_INCIDENTS.append(w_inc_rec)
            if w_tier != "dismissed_ai":
                register_active_dedup_entry(
                    pre_vision_dedup,
                    violation_type="weapon",
                    last_seen_sec=w_t,
                    record=w_inc_rec,
                    zone_name="نطاق الكاميرا العام",
                    track_id=wc.get("nearest_tid"),
                )
            ntid = wc["nearest_tid"]
            if ntid is not None and ntid in tracks_data and w_tier != "dismissed_ai":
                if w_tier == "auto_dispatched":
                    tracks_data[ntid]["breach"] = 1
                if tracks_data[ntid]["breach_time"] is None:
                    tracks_data[ntid]["breach_time"] = wc["first_sec"]
                tracks_data[ntid]["behavior_incident"] = {
                    "incident_type_ar": vres["incident_type_ar"],
                    "arabic_summary": vres["arabic_summary"],
                    "recommended_action": vres["recommended_action"],
                    "confidence_score": vres["confidence_score"],
                    "severity": vres["severity"],
                    "violated_policy_ar": weapon_policy_ar,
                    "violated_clause_ids": parse_clause_ids_json(vres.get("violated_clause_ids")),
                    "violation_title": strip_internal_tracking_ids(vres.get("violation_title") or vres["incident_type_ar"]),
                    "visual_evidence": strip_internal_tracking_ids(vres.get("visual_evidence") or vres["arabic_summary"]),
                    "is_critical_emergency": w_is_crit,
                }
                tracks_data[ntid]["behavior_snap"] = w_display_snap
                tracks_data[ntid]["behavior_review_status"] = w_tier
                tracks_data[ntid]["behavior_tg_sent"] = w_tg
            if w_is_crit:
                trigger_emergency_iot_auto("workplace_accident", "نطاق الكاميرا العام", wc["first_sec"], vres["arabic_summary"])
            if w_tg:
                _dispatch_bg(
                    w_display_snap,
                    vres["severity"],
                    vres["incident_type_ar"],
                    vres["arabic_summary"],
                    vres["recommended_action"],
                    wc["first_sec"],
                    violated_policy_ar=weapon_policy_ar,
                    source_type="scene",
                    item_id=w_inc_id,
                    zone_name="نطاق الكاميرا العام",
                    review_status=w_tier,
                    is_critical_emergency=w_is_crit,
                )

        # --- المرحلة 2ب: التحليل السلوكي الكامل للفيديو عبر Gemini Video API ---
        if (auto_anomaly or bool(global_life_safety_rules)) and frame_idx >= 4:
            total_dur_sec = round(frame_idx / float(VIDEO_FPS or 24.0), 2)
            v_res = analyze_video_behavior(
                target_path,
                duration_sec=total_dur_sec,
                scene_context=f"فيديو مراقبة: {video_filename}",
                db_path=DB_PATH,
                global_emergency_rules=global_life_safety_rules,
            )
            for v_idx, inc in enumerate(v_res.get("incidents", []), start=1):
                if (not inc["is_real_threat"]) and (not inc["is_friendly_or_joking"]):
                    continue
                if inc["crime_category"] == "normal" and (not inc["is_friendly_or_joking"]):
                    continue
                v_cat_norm = normalize_violation_category(inc.get("crime_category"), inc.get("incident_type_ar", ""))
                if v_cat_norm == "ppe_violation" and not ppe_gate.get("enabled"):
                    continue

                snap_fname = f"video_ai_{v_idx}.jpg"
                snap_full = os.path.join(INCIDENTS_DIR, snap_fname)
                snap_rel = f"/incident_snapshots/{snap_fname}"
                banner_lbl = f"VIDEO AI | {str(inc['crime_category']).upper()} | {inc['timestamp_sec']}s"
                saved_ok = save_frame_at_timestamp(target_path, inc["timestamp_sec"], snap_full, banner_lbl)
                if not saved_ok:
                    snap_rel = "/test_videos/camera_reference.jpg" if os.path.exists(REF_IMG_PATH) else ""

                vc_full = os.path.join(EVIDENCE_DIR, f"video_violator_{v_idx}.jpg")
                violator_crop_rel, nearest_tid = extract_violator_crop_near_timestamp(
                    target_path, frame_detections_log, inc["timestamp_sec"], vc_full
                )

                m_rule_id = int(inc.get("matched_rule_id") or 0)
                is_global_ls_inc = bool(inc.get("is_global_life_safety")) or (m_rule_id in global_ls_ids)
                if m_rule_id in rules_map:
                    matched_rule = rules_map[m_rule_id]
                    eff_action = matched_rule["action_on_violation"]
                    v_policy = matched_rule["rule_text"]
                    v_zone = "عام" if is_global_zone_scope(matched_rule.get("zone_name") or "") else matched_rule["zone_name"]
                else:
                    matched_global = (
                        _match_global_life_safety_rule(
                            f"{inc.get('incident_type_ar', '')} {inc.get('arabic_summary', '')}",
                            inc.get("crime_category", ""),
                            global_life_safety_rules,
                        )
                        if (inc.get("is_critical_emergency") and global_life_safety_rules)
                        else None
                    )
                    if matched_global is not None and matched_global.get("id") is not None:
                        m_rule_id = int(matched_global["id"])
                        eff_action = matched_global.get("action_on_violation") or "telegram_escalate"
                        v_policy = (inc.get("violated_policy_ar") or "").strip() or matched_global.get("rule_text") or inc["incident_type_ar"]
                        v_zone = "عام"
                        is_global_ls_inc = True
                    else:
                        eff_action = normalize_action_policy(inc.get("requested_action_policy"), "telegram_escalate")
                        v_policy = (inc.get("violated_policy_ar") or "").strip() or inc["incident_type_ar"]
                        v_zone = "عام" if (is_global_ls_inc or inc.get("is_critical_emergency")) else "المشهد العام"

                if is_global_ls_inc and inc["is_real_threat"] and (not inc["is_friendly_or_joking"]):
                    inc["is_critical_emergency"] = True
                v_cids = parse_clause_ids_json(inc.get("violated_clause_ids"))
                if m_rule_id > 0 and m_rule_id not in v_cids:
                    v_cids.append(m_rule_id)

                base_tier = classify_escalation_tier(
                    inc["is_real_threat"],
                    inc["confidence_score"],
                    inc["severity"],
                    inc["is_friendly_or_joking"],
                    is_critical_zone=False,
                )
                if inc["is_friendly_or_joking"] and (not inc["is_real_threat"]):
                    base_tier = "dismissed_ai"

                tier, tg_sent = apply_manager_action_to_tier(
                    base_tier,
                    eff_action,
                    is_real_threat=inc["is_real_threat"],
                    is_friendly=inc["is_friendly_or_joking"],
                    confidence=inc["confidence_score"],
                    matched_rule_id=m_rule_id,
                )

                v_is_crit = bool(inc.get("is_critical_emergency", False)) and (tier in ("auto_dispatched", "approved"))
                inc_id = f"scene_{len(SCENE_INCIDENTS) + 1}"
                SCENE_INCIDENTS.append({
                    "id": inc_id,
                    "type": inc["incident_type_ar"],
                    "incident_type_ar": inc["incident_type_ar"],
                    "crime_category": inc["crime_category"],
                    "is_critical_emergency": v_is_crit,
                    "violated_policy_ar": v_policy,
                    "violated_clause_ids": v_cids,
                    "violation_title": strip_internal_tracking_ids(inc.get("violation_title") or inc["incident_type_ar"]),
                    "visual_evidence": strip_internal_tracking_ids(inc.get("visual_evidence") or inc["arabic_summary"]),
                    "matched_rule_id": m_rule_id,
                    "executed_action": eff_action if tier != "dismissed_ai" else "",
                    "zone_name": v_zone,
                    "suspect_description_ar": inc["suspect_description_ar"],
                    "suspect_track_ids": [nearest_tid] if nearest_tid is not None else [],
                    "time_sec": inc["timestamp_sec"],
                    "first_seen_sec": inc["timestamp_sec"],
                    "last_seen_sec": inc["timestamp_sec"],
                    "details": inc["arabic_summary"],
                    "snapshot": snap_rel,
                    "violator_crop": violator_crop_rel,
                    "ai_verified": True,
                    "ai_is_threat": (tier != "dismissed_ai"),
                    "ai_confidence": inc["confidence_score"],
                    "is_friendly_or_joking": inc["is_friendly_or_joking"],
                    "review_status": tier,
                    "ai_severity": inc["severity"],
                    "ai_summary": inc["arabic_summary"],
                    "ai_action": inc["recommended_action"],
                    "telegram_sent": tg_sent,
                })
                if v_is_crit:
                    em_t = "fire_smoke" if inc["crime_category"] in ("fire_smoke", "fire") else "workplace_accident"
                    trigger_emergency_iot_auto(em_t, v_zone, inc["timestamp_sec"], inc["arabic_summary"])
                if tg_sent:
                    _dispatch_bg(
                        snap_rel,
                        inc["severity"],
                        inc["incident_type_ar"],
                        inc["arabic_summary"],
                        inc["recommended_action"],
                        inc["timestamp_sec"],
                        violated_policy_ar=v_policy,
                        source_type="scene",
                        item_id=inc_id,
                        zone_name=v_zone,
                        review_status=tier,
                        is_critical_emergency=v_is_crit,
                    )

        # --- المرحلة 2ج: التحقق من مخالفات معدات السلامة المهنية (PPE) ---
        for pc in ppe_candidates:
            ppe_zname = str(pc.get("zone_name") or "منطقة العمل والإنتاج")
            ppe_vtype = normalize_violation_category("ppe_violation", pc.get("cls_name") or "")
            ppe_tid = pc.get("nearest_tid")
            ppe_bbox = pc.get("bbox")
            pc_t = float(pc.get("first_sec") or 0.0)
            prev_ppe = find_active_dedup_match(
                pre_vision_dedup,
                violation_type=ppe_vtype,
                event_sec=pc_t,
                zone_name=ppe_zname,
                track_id=ppe_tid,
                bbox=ppe_bbox,
                spatial_group_only=True,
            )
            if prev_ppe is not None:
                run_diag["ppe_dedup_merged"] += 1
                update_existing_event_duration(prev_ppe["record"], pc_t, subzone_name=ppe_zname)
                register_active_dedup_entry(
                    pre_vision_dedup,
                    violation_type=ppe_vtype,
                    last_seen_sec=pc_t,
                    record=prev_ppe["record"],
                    zone_name=ppe_zname,
                    track_id=ppe_tid,
                    existing_entry=prev_ppe,
                    bbox=ppe_bbox,
                )
                continue
            if vision_calls >= MAX_VISION_CALLS:
                break
            vision_calls += 1
            run_diag["ppe_sent_gemini"] += 1
            verified_snaps.add(pc["rel_path"])
            verified_snaps.add(pc["clean_rel_path"])
            p_ar = ppe_label_ar(pc["cls_name"])
            p_pct = int(pc["conf"] * 100)
            ppe_policy = "ممنوع دخول منطقة الإنتاج بدون خوذة أمان (Hardhat) وفيست عاكس (Safety Vest)"
            ind_ctx = f" | معدات/مركبات قريبة مرصودة: {pc['nearby_industrial']}" if pc.get("nearby_industrial") else ""
            ppe_vision_img = (pc.get("violator_crop") or "").strip() or pc["clean_rel_path"]
            vres = verify_incident_with_vision(
                ppe_vision_img,
                f"رصد مخالفة سلامة مهنية: {p_ar}",
                context=f"رصد محرك معدات السلامة المحلي {p_ar} بنسبة {p_pct}% عند الثانية {pc['first_sec']}ث{ind_ctx}",
                policy_ar=ppe_policy,
                db_path=DB_PATH,
            )
            p_rule_id = 0
            p_exec_action = ""
            if not vres["ai_verified"]:
                vres["incident_type_ar"] = f"مخالفة معدات سلامة: {p_ar}"
                vres["violation_title"] = vres["incident_type_ar"]
                vres["arabic_summary"] = f"رصد محرك السلامة المحلي {p_ar} (ثقة {p_pct}%) عند الثانية {pc['first_sec']}ث — تعذر التحقق السحابي حالياً، بانتظار مراجعة المشرف."
                vres["visual_evidence"] = vres["arabic_summary"]
                vres["recommended_action"] = _specific_action_for_violation(vres["incident_type_ar"], ppe_policy)
                vres["confidence_score"] = p_pct
                vres["severity"] = "High" if p_pct >= 55 else "Medium"
                p_tier = "pending_review"
                p_tg = False
            else:
                p_rule_id = int(vres.get("matched_rule_id") or 0)
                if vres.get("violated_policy_ar"):
                    ppe_policy = strip_internal_tracking_ids(vres["violated_policy_ar"])
                elif p_rule_id in rules_map:
                    ppe_policy = strip_internal_tracking_ids(rules_map[p_rule_id]["rule_text"])
                if p_rule_id in rules_map:
                    p_exec_action = rules_map[p_rule_id]["action_on_violation"]
                base_p_tier = classify_escalation_tier(
                    vres["is_real_threat"],
                    vres["confidence_score"],
                    vres["severity"],
                    vres["is_friendly_or_joking"],
                    is_critical_zone=False,
                )
                if p_exec_action:
                    p_tier, p_tg = apply_manager_action_to_tier(
                        base_p_tier,
                        p_exec_action,
                        is_real_threat=vres["is_real_threat"],
                        is_friendly=vres["is_friendly_or_joking"],
                        confidence=vres["confidence_score"],
                        matched_rule_id=p_rule_id,
                    )
                else:
                    p_tier = base_p_tier
                    p_tg = (p_tier == "auto_dispatched")
                    if p_tg:
                        p_exec_action = "telegram_escalate"

            p_display_snap = pc["clean_rel_path"] if p_tier == "dismissed_ai" else pc["rel_path"]
            p_inc_id = f"scene_{len(SCENE_INCIDENTS) + 1}"
            p_suspect_ids = [pc["nearest_tid"]] if pc["nearest_tid"] is not None else []
            p_inc_rec = {
                "id": p_inc_id,
                "type": vres["incident_type_ar"],
                "incident_type_ar": vres["incident_type_ar"],
                "crime_category": "ppe_violation",
                "is_critical_emergency": False,
                "violated_policy_ar": ppe_policy,
                "violated_clause_ids": parse_clause_ids_json(vres.get("violated_clause_ids")),
                "violated_clauses": vres.get("violated_clauses") or [],
                "violation_title": strip_internal_tracking_ids(vres.get("violation_title") or vres["incident_type_ar"]),
                "visual_evidence": strip_internal_tracking_ids(vres.get("visual_evidence") or vres["arabic_summary"]),
                "matched_rule_id": p_rule_id,
                "executed_action": p_exec_action if p_tier != "dismissed_ai" else "",
                "zone_name": pc.get("zone_name") or "منطقة العمل والإنتاج",
                "suspect_description_ar": "",
                "suspect_track_ids": p_suspect_ids,
                "bbox": ppe_bbox,
                "time_sec": pc["first_sec"],
                "first_seen_sec": pc["first_sec"],
                "last_seen_sec": pc["first_sec"],
                "occurrences_count": 1,
                "details": vres["arabic_summary"],
                "snapshot": p_display_snap,
                "violator_crop": pc.get("violator_crop", ""),
                "ai_verified": vres["ai_verified"],
                "ai_is_threat": (p_tier != "dismissed_ai"),
                "ai_confidence": vres["confidence_score"],
                "is_friendly_or_joking": vres["is_friendly_or_joking"],
                "review_status": p_tier,
                "ai_severity": vres["severity"],
                "ai_summary": vres["arabic_summary"],
                "ai_action": vres["recommended_action"],
                "telegram_sent": p_tg,
            }
            SCENE_INCIDENTS.append(p_inc_rec)
            if p_tier == "dismissed_ai":
                run_diag["ppe_dismissed_ai"] += 1
                run_diag["dismissed_reasons"].append(
                    f"PPE(tid={pc.get('nearest_tid')}): {str(vres.get('arabic_summary') or '')[:80]}"
                )
            else:
                run_diag["ppe_accepted"] += 1
                register_active_dedup_entry(
                    pre_vision_dedup,
                    violation_type=ppe_vtype,
                    last_seen_sec=pc_t,
                    record=p_inc_rec,
                    zone_name=ppe_zname,
                    track_id=pc.get("nearest_tid"),
                    bbox=ppe_bbox,
                )
            if p_tg:
                _dispatch_bg(
                    p_display_snap,
                    vres["severity"],
                    vres["incident_type_ar"],
                    vres["arabic_summary"],
                    vres["recommended_action"],
                    pc["first_sec"],
                    violated_policy_ar=ppe_policy,
                    source_type="scene",
                    item_id=p_inc_id,
                    zone_name="منطقة العمل والإنتاج",
                    review_status=p_tier,
                )

        # --- المرحلة 3: رسم النتائج وتوثيق لقطات الحوادث (بث من القرص لتوفير الذاكرة) ---
        new_frames = []
        cap2 = cv2.VideoCapture(target_path)
        try:
            for log_idx, (current_sec, f_persons, f_vehicles, f_bags, f_weapons, f_firearms, f_ppe, f_industrial) in enumerate(frame_detections_log):
                ret, frame = cap2.read()
                if not ret or frame is None:
                    break
                clean_frame_stage3 = frame.copy()
                annotated = frame
                if fire_drill and 3.0 <= current_sec <= 7.5:
                    fx_c, fy_c = int(w * 0.12), int(h * 0.72)
                    cv2.circle(annotated, (fx_c, fy_c), 36, (0, 60, 255), -1)
                    cv2.circle(annotated, (fx_c, fy_c), 22, (0, 215, 255), -1)

                if log_idx % frame_stride == 0:
                    is_fire, fire_ratio, fire_box = detect_fire_in_frame(annotated)
                    if is_fire:
                        if not FIRE_ALERT_STATUS["detected"]:
                            FIRE_ALERT_STATUS["detected"] = True
                            FIRE_ALERT_STATUS["first_sec"] = current_sec
                            fire_snap = os.path.join(INCIDENTS_DIR, "fire_emergency.jpg")
                            cv2.imwrite(fire_snap, annotated)
                            FIRE_ALERT_STATUS["snapshot"] = "/incident_snapshots/fire_emergency.jpg"

                if prepared_zones:
                    overlay = annotated.copy()
                    for pz in prepared_zones:
                        cv2.fillPoly(overlay, [pz["poly"]], pz["color"])
                    cv2.addWeighted(overlay, 0.24, annotated, 0.76, 0, annotated)
                    for z_idx, pz in enumerate(prepared_zones, start=1):
                        cv2.polylines(annotated, [pz["poly"]], True, pz["color"], 3)
                        zx, zy = int(pz["poly"][0][0]), max(22, int(pz["poly"][0][1]) - 6)
                        z_tag = f"Zone {z_idx} [SAFE]" if pz.get("zone_mode") == "safe" else f"Zone {z_idx}"
                        cv2.putText(annotated, z_tag, (zx, zy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pz["color"], 2)

                veh_boxes_drawn = []
                veh_cnt = 0
                for v_id, (x1, y1, x2, y2), _, cls_id in f_vehicles:
                    veh_cnt += 1
                    veh_boxes_drawn.append((x1, y1, x2, y2))
                    col_v = (22, 115, 249)
                    lbl_v = "Moto" if cls_id == 3 else ("Truck" if cls_id == 7 else "Vehicle")
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), col_v, 2)
                    cv2.putText(annotated, f"{lbl_v} #{v_id}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col_v, 2)

                f_ppe_machinery = [item for item in f_ppe if item[6] == "machinery"]
                f_ppe_vehicles = [item for item in f_ppe if item[6] == "vehicle"]
                f_ppe_tags = [
                    item for item in f_ppe
                    if item[6] == "gear" or (
                        item[6] == "violation"
                        and _ppe_box_allowed_by_gate((item[0], item[1], item[2], item[3]), ppe_gate, prepared_zones)
                    )
                ]
                f_ppe_viol_boxes = [(item[0], item[1], item[2], item[3]) for item in f_ppe_tags if item[6] == "violation"]

                for mx1, my1, mx2, my2, _, mconf, _ in f_ppe_vehicles:
                    if not any(compute_iou((mx1, my1, mx2, my2), vb) >= 0.45 for vb in veh_boxes_drawn):
                        veh_cnt += 1
                        veh_boxes_drawn.append((mx1, my1, mx2, my2))
                        cv2.rectangle(annotated, (mx1, my1), (mx2, my2), (22, 115, 249), 2)
                        cv2.putText(annotated, "Vehicle", (mx1, max(20, my1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (22, 115, 249), 2)

                mach_boxes_drawn = []
                equip_cnt = 0
                for mx1, my1, mx2, my2, _, mconf, _ in f_ppe_machinery:
                    equip_cnt += 1
                    mach_boxes_drawn.append((mx1, my1, mx2, my2))
                    cv2.rectangle(annotated, (mx1, my1), (mx2, my2), (247, 85, 168), 2)
                    cv2.putText(annotated, f"Machinery {int(mconf * 100)}%", (mx1, max(20, my1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (247, 85, 168), 2)

                forklift_idx = 0
                for ix1, iy1, ix2, iy2, ilbl, iconf, icat in f_industrial:
                    ibox = (ix1, iy1, ix2, iy2)
                    if icat == "forklift_vehicle":
                        if any(compute_iou(ibox, vb) >= 0.45 for vb in veh_boxes_drawn) and "forklift" not in ilbl.lower() and "pallet jack" not in ilbl.lower():
                            continue
                        forklift_idx += 1
                        veh_cnt += 1
                        veh_boxes_drawn.append(ibox)
                        col_i = (22, 115, 249)
                        txt_i = format_industrial_label(ilbl, forklift_idx)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), col_i, 2)
                        cv2.putText(annotated, txt_i, (ix1, max(20, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col_i, 2)
                    elif icat == "box_pallet":
                        equip_cnt += 1
                        col_i = (166, 184, 20)
                        txt_i = format_industrial_label(ilbl)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), col_i, 2)
                        cv2.putText(annotated, txt_i, (ix1, max(20, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col_i, 2)
                    else:
                        if any(compute_iou(ibox, mb) >= 0.45 for mb in mach_boxes_drawn):
                            continue
                        equip_cnt += 1
                        mach_boxes_drawn.append(ibox)
                        col_i = (247, 85, 168)
                        txt_i = format_industrial_label(ilbl)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), col_i, 2)
                        cv2.putText(annotated, txt_i, (ix1, max(20, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col_i, 2)

                for wx1, wy1, wx2, wy2, wcls, wconf in f_firearms:
                    cv2.rectangle(annotated, (wx1, wy1), (wx2, wy2), (0, 0, 255), 3)
                    cv2.putText(annotated, f"WEAPON: {wcls} {int(wconf * 100)}%", (wx1, max(22, wy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 2)

                for track_id, (x1, y1, x2, y2), _ in f_persons:
                    t_info = tracks_data[track_id]
                    bh_box = max(1, y2 - y1)
                    fx, fy = int((x1 + x2) / 2), int(y2 - bh_box * 0.08)
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                    p_in_safe = any(
                        cv2.pointPolygonTest(sz["poly"], (fx, fy), False) >= 0 or cv2.pointPolygonTest(sz["poly"], (cx, cy), False) >= 0
                        for sz in safe_zones
                    )
                    has_ppe_viol_overlap = (not p_in_safe) and any(
                        boxes_overlap_or_close((x1, y1, x2, y2), vb, margin=12)
                        for vb in f_ppe_viol_boxes
                    )
                    is_suspect = (t_info["breach"] == 1)
                    if is_suspect or has_ppe_viol_overlap:
                        b_col = (0, 0, 255)
                        lbl = f"Person #{track_id} [ALERT]"
                    else:
                        b_col = (255, 210, 0)
                        lbl = f"Person #{track_id}"

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), b_col, 2)
                    cv2.circle(annotated, (fx, fy), 4, b_col, -1)
                    cv2.putText(annotated, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, b_col, 2)

                    if is_suspect and t_info["breached_zones"] and not t_info["incident_snap"] and current_sec >= (t_info["breach_time"] or 0):
                        snap_name = f"incident_ID_{track_id}.jpg"
                        snap_full = os.path.join(INCIDENTS_DIR, snap_name)
                        inc_frame = annotated.copy()
                        draw_bottom_status_bar(inc_frame, [f"ZONE BREACH ALERT | {current_sec}s"])
                        cv2.imwrite(snap_full, inc_frame)
                        t_info["incident_snap"] = f"/incident_snapshots/{snap_name}"

                        clean_snap_name = f"incident_clean_ID_{track_id}.jpg"
                        cv2.imwrite(os.path.join(INCIDENTS_DIR, clean_snap_name), clean_frame_stage3, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                        t_info["clean_incident_snap"] = f"/incident_snapshots/{clean_snap_name}"

                        padded_ev_crop = crop_clean_with_padding(clean_frame_stage3, (x1, y1, x2, y2), pad_ratio=0.25)
                        if padded_ev_crop is not None:
                            pad_crop_name = f"person_ID_{track_id}.jpg"
                            cv2.imwrite(os.path.join(EVIDENCE_DIR, pad_crop_name), padded_ev_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                            t_info["img_path"] = f"/evidence_crops/{pad_crop_name}"
                            t_info["clean_padded_crop"] = f"/evidence_crops/{pad_crop_name}"

                for px1, py1, px2, py2, pcls, pconf, pkind in f_ppe_tags:
                    is_v = (pkind == "violation")
                    box_col = (0, 0, 220) if is_v else (20, 185, 95)
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), box_col, 2)
                    draw_ppe_mini_tag(annotated, px1, py1, f"{pcls}", is_v)

                draw_analytical_hud(annotated, len(f_persons), veh_cnt, equip_cnt, top_offset=10)

                stream_frame = annotated
                if w > 960:
                    scale = 960.0 / float(w)
                    stream_frame = cv2.resize(annotated, (960, max(1, int(h * scale))))
                ok, buf = cv2.imencode(".jpg", stream_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
                if ok:
                    new_frames.append(buf.tobytes())
        finally:
            cap2.release()

        PROCESSED_FRAMES = new_frames
        gc.collect()

        # --- المرحلة 4: التحقق من الحرائق والمناطق المحظورة وحفظ SQLite ---
        if FIRE_ALERT_STATUS.get("detected") and FIRE_ALERT_STATUS.get("snapshot"):
            f_snap = FIRE_ALERT_STATUS["snapshot"]
            if vision_calls < MAX_VISION_CALLS and f_snap not in verified_snaps:
                verified_snaps.add(f_snap)
                vision_calls += 1
                vres = verify_incident_with_vision(
                    f_snap,
                    "طوارئ حريق / لهب",
                    f"تم رصد مؤشر لهب عند الثانية {FIRE_ALERT_STATUS.get('first_sec')}ث",
                    policy_ar="ممنوع وجود حريق أو لهب أو دخان في الموقع",
                    db_path=DB_PATH,
                )
                if not vres["ai_verified"]:
                    f_tier = "pending_review"
                    vres["arabic_summary"] = f"رصد محلي لمؤشر لهب محتمل عند الثانية {FIRE_ALERT_STATUS.get('first_sec')}ث — تعذر التحقق السحابي حالياً، بانتظار مراجعة المشرف."
                    vres["recommended_action"] = "يرجى مراجعة اللقطة وتأكيدها يدوياً من قبل المشرف."
                else:
                    f_tier = classify_escalation_tier(
                        vres["is_real_threat"],
                        vres["confidence_score"],
                        vres["severity"],
                        vres["is_friendly_or_joking"],
                        is_critical_zone=False,
                    )
                FIRE_ALERT_STATUS["ai_verified"] = vres["ai_verified"]
                FIRE_ALERT_STATUS["ai_is_threat"] = (f_tier != "dismissed_ai")
                FIRE_ALERT_STATUS["ai_confidence"] = vres["confidence_score"]
                FIRE_ALERT_STATUS["review_status"] = f_tier
                FIRE_ALERT_STATUS["ai_severity"] = vres["severity"]
                FIRE_ALERT_STATUS["ai_summary"] = strip_internal_tracking_ids(vres["arabic_summary"])
                FIRE_ALERT_STATUS["violation_title"] = strip_internal_tracking_ids(vres.get("violation_title") or vres["incident_type_ar"] or "طوارئ حريق ودخان")
                FIRE_ALERT_STATUS["visual_evidence"] = strip_internal_tracking_ids(vres.get("visual_evidence") or vres["arabic_summary"])
                FIRE_ALERT_STATUS["violated_clause_ids"] = parse_clause_ids_json(vres.get("violated_clause_ids"))
                FIRE_ALERT_STATUS["violated_clauses"] = vres.get("violated_clauses") or []
                fire_policy_lbl = "ممنوع وجود حريق أو لهب أو دخان في الموقع"
                if (not FIRE_ALERT_STATUS["violated_clause_ids"]) and global_life_safety_rules:
                    matched_fire_rule = _match_global_life_safety_rule("حريق دخان نار لهب", "fire_smoke", global_life_safety_rules)
                    if matched_fire_rule and matched_fire_rule.get("id") is not None:
                        FIRE_ALERT_STATUS["violated_clause_ids"] = [int(matched_fire_rule["id"])]
                        if matched_fire_rule.get("rule_text"):
                            fire_policy_lbl = matched_fire_rule["rule_text"]
                FIRE_ALERT_STATUS["zone_name"] = "عام"
                FIRE_ALERT_STATUS["ai_action"] = vres["recommended_action"]
                FIRE_ALERT_STATUS["telegram_sent"] = False
                FIRE_ALERT_STATUS["is_critical_emergency"] = (f_tier == "auto_dispatched")
                if f_tier != "auto_dispatched":
                    FIRE_ALERT_STATUS["detected"] = False
                else:
                    FIRE_ALERT_STATUS["telegram_sent"] = True
                    trigger_emergency_iot_auto(
                        "fire_smoke",
                        "عام",
                        FIRE_ALERT_STATUS.get("first_sec") or 0.0,
                        vres["arabic_summary"],
                    )
                    _dispatch_bg(
                        f_snap, vres["severity"], vres["incident_type_ar"],
                        vres["arabic_summary"], vres["recommended_action"],
                        FIRE_ALERT_STATUS.get("first_sec") or 0.0,
                        violated_policy_ar=fire_policy_lbl,
                        zone_name="عام",
                        review_status=f_tier,
                        is_critical_emergency=True,
                    )

        for idx_s, inc in enumerate(SCENE_INCIDENTS):
            inc.setdefault("id", f"scene_{idx_s + 1}")
            if inc.get("ai_verified"):
                continue
            inc.setdefault("ai_verified", False)
            inc.setdefault("ai_is_threat", True)
            inc.setdefault("ai_confidence", 70)
            inc.setdefault("review_status", "pending_review")
            inc.setdefault("ai_severity", "Medium")
            inc.setdefault("ai_summary", inc.get("details", ""))
            inc.setdefault("ai_action", "مراجعة اللقطة واعتماد الإجراء التصحيحي.")
            inc.setdefault("telegram_sent", False)
            s_snap = inc.get("snapshot", "")
            if s_snap and vision_calls < MAX_VISION_CALLS and s_snap not in verified_snaps:
                verified_snaps.add(s_snap)
                vision_calls += 1
                vres = verify_incident_with_vision(
                    s_snap,
                    inc.get("type", "مخالفة لائحة السلامة"),
                    inc.get("details", ""),
                    policy_ar=inc.get("violated_policy_ar", ""),
                    db_path=DB_PATH,
                )
                if not vres["ai_verified"]:
                    s_tier = "pending_review"
                    inc["ai_verified"] = False
                    inc["review_status"] = s_tier
                    inc["telegram_sent"] = False
                else:
                    s_tier = classify_escalation_tier(
                        vres["is_real_threat"],
                        vres["confidence_score"],
                        vres["severity"],
                        vres["is_friendly_or_joking"],
                        is_critical_zone=False,
                    )
                    inc["ai_verified"] = True
                    inc["ai_is_threat"] = (s_tier != "dismissed_ai")
                    inc["ai_confidence"] = vres["confidence_score"]
                    inc["review_status"] = s_tier
                    inc["ai_severity"] = vres["severity"]
                    inc["violation_title"] = strip_internal_tracking_ids(vres.get("violation_title") or vres["incident_type_ar"])
                    inc["visual_evidence"] = strip_internal_tracking_ids(vres.get("visual_evidence") or vres["arabic_summary"])
                    inc["violated_clause_ids"] = parse_clause_ids_json(vres.get("violated_clause_ids"))
                    inc["violated_clauses"] = vres.get("violated_clauses") or []
                    inc["type"] = inc["violation_title"]
                    inc["incident_type_ar"] = inc["violation_title"]
                    inc["ai_summary"] = inc["visual_evidence"]
                    inc["ai_action"] = vres["recommended_action"]
                    if vres.get("violated_policy_ar"):
                        inc["violated_policy_ar"] = strip_internal_tracking_ids(vres["violated_policy_ar"])
                    s_is_crit = bool(vres.get("is_critical_emergency", False)) and (s_tier in ("auto_dispatched", "approved"))
                    inc["is_critical_emergency"] = s_is_crit
                    if s_is_crit:
                        trigger_emergency_iot_auto(
                            vres.get("emergency_category") or "workplace_accident",
                            inc.get("zone_name", "الموقع العام"),
                            inc.get("time_sec", 0.0),
                            vres["arabic_summary"],
                        )
                    if s_tier == "auto_dispatched":
                        inc["telegram_sent"] = True
                        _dispatch_bg(
                            s_snap, vres["severity"], vres["incident_type_ar"],
                            vres["arabic_summary"], vres["recommended_action"],
                            inc.get("time_sec", 0.0),
                            violated_policy_ar=inc.get("violated_policy_ar", ""),
                            source_type="scene",
                            item_id=inc["id"],
                            zone_name=inc.get("zone_name", "الموقع العام"),
                            review_status=s_tier,
                            is_critical_emergency=s_is_crit,
                        )

        candidate_person_rows = []
        dismissed_ai_run_count = 0
        sorted_tracks = sorted(
            tracks_data.items(),
            key=lambda kv: float(kv[1].get("breach_time") if kv[1].get("breach_time") is not None else kv[1].get("first_seen") or 0.0),
        )
        for t_id, d in sorted_tracks:
            b_inc = d.get("behavior_incident")
            b_rev = d.get("behavior_review_status", "none")

            # Event-Driven Storage Only: skip innocent passersby with no zone breach or incident
            if not d["breached_zones"] and not b_inc:
                continue

            reasons = []
            score = 0
            ai_verified = 0
            ai_is_threat = 1
            ai_confidence = 0
            review_status = "none"
            ai_severity = ""
            ai_summary = ""
            ai_action = ""
            violated_policy_ar = ""
            violated_clause_ids_list = []
            violation_title = ""
            visual_evidence = ""
            executed_action = ""
            telegram_sent = 0
            is_critical_emergency = 0
            dispatch_pending = None
            near_ind_list = sorted(list(d.get("nearby_industrial") or []))
            near_ind_ctx = (" | معدات/مركبات قريبة من الشخص: " + ", ".join(near_ind_list[:4])) if near_ind_list else ""

            if d["breached_zones"]:
                bz_str = " ، ".join(sorted(list(d["breached_zones"])))
                score += 75
                reasons.append(f"رصد في نطاق ({bz_str}) عند الثانية {d['breach_time']}ث")
            else:
                bz_str = "—"

            if b_inc:
                if b_rev == "auto_dispatched":
                    score += 85
                elif b_rev == "pending_review":
                    score += 55
                reasons.append(f"{strip_internal_tracking_ids(b_inc['incident_type_ar'])}: {strip_internal_tracking_ids(b_inc['arabic_summary'])}")
                if b_inc.get("is_critical_emergency") and b_rev in ("auto_dispatched", "approved"):
                    is_critical_emergency = 1
                if not d["incident_snap"] and d.get("behavior_snap"):
                    d["incident_snap"] = d["behavior_snap"]
                if not d["img_path"] and d.get("behavior_snap"):
                    d["img_path"] = d["behavior_snap"]
                violated_policy_ar = merge_policy_clauses(violated_policy_ar, b_inc.get("violated_policy_ar", ""))
                violated_clause_ids_list = parse_clause_ids_json(b_inc.get("violated_clause_ids"))
                violation_title = strip_internal_tracking_ids(b_inc.get("violation_title") or b_inc.get("incident_type_ar") or "")
                visual_evidence = strip_internal_tracking_ids(b_inc.get("visual_evidence") or b_inc.get("arabic_summary") or "")
                executed_action = b_inc.get("executed_action", "")

            v_cat = "zone_breach" if d["breached_zones"] else "ppe_violation"
            if d["breached_zones"]:
                score = min(98, max(80, score))
                status_label = strip_internal_tracking_ids(b_inc["incident_type_ar"]) if b_inc else "مخالفة نطاق محظور"
                notes_str = " | ".join(reasons)

                zone_details = list(d.get("breached_zone_details", {}).values())
                has_critical_zone = any(z.get("zone_mode") == "restricted" or z.get("severity") == "critical" for z in zone_details)

                zone_clauses = build_zone_clauses(zone_details, rules_map)
                linked_rule_actions = [c["action_on_violation"] for c in zone_clauses if c.get("action_on_violation") in VALID_ACTION_POLICIES]
                zone_policy_ar = " | ".join(c["clause_text"] for c in zone_clauses) or (DEFAULT_ZONE_POLICY_AR if has_critical_zone else DEFAULT_WARN_POLICY_AR)
                violated_policy_ar = merge_policy_clauses(violated_policy_ar, zone_policy_ar)

                esc_priority = {"telegram_escalate": 3, "pending_review": 2, "log_only": 1, "no_alert": 0}
                zone_escalations = [str(z.get("escalation_action") or "").strip() for z in zone_details if z.get("escalation_action") in VALID_ZONE_ESCALATIONS]
                if zone_escalations:
                    zone_esc_policy = max(zone_escalations, key=lambda x: esc_priority.get(x, 0))
                elif linked_rule_actions:
                    zone_esc_policy = max(linked_rule_actions, key=lambda x: esc_priority.get(x, 0))
                else:
                    zone_esc_policy = "telegram_escalate" if has_critical_zone else "pending_review"

                zone_ctx_parts = [f"{z['name']}" for z in zone_details]
                zone_ctx = (" | المناطق: " + " ، ".join(zone_ctx_parts)) if zone_ctx_parts else ""
                inc_type_tg = status_label
                rec_action_tg = _specific_action_for_violation(status_label, zone_policy_ar, bz_str)
                vres_joking = False
                ai_confidence = 92 if has_critical_zone else 75
                ai_severity = "High" if has_critical_zone else "Medium"
                m_rule_id = 0
                vres = {}

                if zone_esc_policy == "no_alert":
                    dismissed_ai_run_count += 1
                    d["breach"] = 0
                    continue
                else:
                    run_diag["zb_detected"] += 1
                    ev_t0 = float(d.get("breach_time") if d.get("breach_time") is not None else d.get("first_seen") or 0.0)
                    ev_t1 = float(d.get("last_seen") if d.get("last_seen") is not None else ev_t0)
                    zb_box = d.get("breach_bbox") or d.get("last_bbox")
                    zb_hist = d.get("breach_hist")
                    prev_z = find_active_dedup_match(
                        pre_vision_dedup,
                        violation_type=v_cat,
                        event_sec=ev_t0,
                        zone_name=bz_str,
                        track_id=t_id,
                        bbox=zb_box,
                        torso_hist=zb_hist,
                        same_person_only=True,
                    )
                    if prev_z is not None:
                        run_diag["zb_dedup_merged"] += 1
                        update_existing_event_duration(
                            prev_z["record"],
                            ev_t1,
                            extra_dwell=float(d.get("max_dwell") or 0.0),
                            subzone_name=bz_str,
                        )
                        register_active_dedup_entry(
                            pre_vision_dedup,
                            violation_type=v_cat,
                            last_seen_sec=ev_t1,
                            record=prev_z["record"],
                            zone_name=bz_str,
                            track_id=t_id,
                            existing_entry=prev_z,
                            bbox=zb_box,
                            torso_hist=zb_hist,
                        )
                        continue

                    if zone_esc_policy in VALID_ACTION_POLICIES:
                        executed_action = zone_esc_policy
                    vision_img_path = d.get("incident_snap") or d.get("clean_incident_snap") or d.get("clean_padded_crop") or d.get("img_path")
                    if vision_img_path and vision_calls < MAX_VISION_CALLS and vision_img_path not in verified_snaps:
                        verified_snaps.add(vision_img_path)
                        if d.get("incident_snap"):
                            verified_snaps.add(d["incident_snap"])
                        vision_calls += 1
                        run_diag["zb_sent_gemini"] += 1
                        vres = verify_incident_with_vision(
                            vision_img_path,
                            status_label,
                            f"{notes_str}{zone_ctx}{near_ind_ctx}",
                            policy_ar=zone_policy_ar,
                            db_path=DB_PATH,
                            zone_clauses=zone_clauses if zone_clauses else None,
                            is_zone_breach=True,
                        )
                        ai_verified = 1 if vres["ai_verified"] else 0
                        ai_is_threat = 1 if vres["is_real_threat"] else 0
                        ai_confidence = vres["confidence_score"]
                        vres_joking = vres["is_friendly_or_joking"]
                        ai_severity = vres["severity"]
                        if ai_verified == 1:
                            violation_title = strip_internal_tracking_ids(vres.get("violation_title") or vres["incident_type_ar"])
                            visual_evidence = strip_internal_tracking_ids(vres.get("visual_evidence") or vres["arabic_summary"])
                            ai_summary = visual_evidence
                            ai_action = vres["recommended_action"]
                            inc_type_tg = violation_title
                            status_label = violation_title
                            rec_action_tg = vres["recommended_action"]
                            m_rule_id = int(vres.get("matched_rule_id") or 0)
                            v_cids = parse_clause_ids_json(vres.get("violated_clause_ids"))
                            if v_cids:
                                violated_clause_ids_list = v_cids
                            if vres.get("violated_policy_ar"):
                                violated_policy_ar = strip_internal_tracking_ids(vres["violated_policy_ar"])
                            elif m_rule_id in rules_map:
                                violated_policy_ar = strip_internal_tracking_ids(rules_map[m_rule_id]["rule_text"])
                            elif zone_clauses and not vres.get("is_critical_emergency"):
                                violated_policy_ar = ""
                            if m_rule_id in rules_map and not zone_escalations:
                                executed_action = rules_map[m_rule_id]["action_on_violation"]
                        else:
                            violation_title = violation_title or f"مخالفة نطاق ({bz_str})"
                            visual_evidence = f"رصد تواجد داخل نطاق ({bz_str}) عند الثانية {d['breach_time']}ث — تعذر التحقق السحابي حالياً."
                            ai_summary = visual_evidence
                            ai_action = _specific_action_for_violation(violation_title, zone_policy_ar, bz_str)

                    if ai_verified == 0 and not (b_inc and b_rev == "auto_dispatched"):
                        tier = "pending_review" if zone_esc_policy != "log_only" else "logged_only"
                        if not violation_title:
                            violation_title = f"مخالفة نطاق ({bz_str})"
                        if not ai_summary:
                            ai_summary = f"رصد تواجد داخل نطاق ({bz_str}) عند الثانية {d['breach_time']}ث — بانتظار مراجعة المشرف."
                            visual_evidence = ai_summary
                        if not ai_action:
                            ai_action = _specific_action_for_violation(violation_title, zone_policy_ar, bz_str)
                    else:
                        tier = classify_escalation_tier(
                            bool(ai_is_threat),
                            ai_confidence,
                            ai_severity or "Medium",
                            vres_joking,
                            is_critical_zone=False,
                        )
                        if executed_action:
                            tier, _ = apply_manager_action_to_tier(
                                tier,
                                executed_action,
                                is_real_threat=bool(ai_is_threat),
                                is_friendly=vres_joking,
                                confidence=ai_confidence,
                                matched_rule_id=m_rule_id,
                            )
                        elif b_inc and b_rev == "auto_dispatched":
                            tier = "auto_dispatched"

                    review_status = tier
                    if ai_verified == 1 and vres.get("is_critical_emergency") and tier in ("auto_dispatched", "approved"):
                        is_critical_emergency = 1
                        trigger_emergency_iot_auto(
                            vres.get("emergency_category") or "workplace_accident",
                            bz_str,
                            d["breach_time"] if d["breach_time"] is not None else d["first_seen"],
                            ai_summary,
                        )
                    if tier == "dismissed_ai":
                        dismissed_ai_run_count += 1
                        run_diag["zb_dismissed_ai"] += 1
                        run_diag["dismissed_reasons"].append(
                            f"ZoneBreach(tid={t_id}, zone={bz_str}): {str(ai_summary or notes_str)[:80]}"
                        )
                        d["breach"] = 0
                        continue
                    run_diag["zb_accepted"] += 1
                    if tier == "logged_only":
                        d["breach"] = 0
                        score = 40
                        ai_is_threat = 1
                        telegram_sent = 0
                        executed_action = "log_only"
                        status_label = violation_title or "توثيق في السجل (بدون تصعيد)"
                        notes_str = ai_summary or notes_str
                    elif tier == "pending_review":
                        d["breach"] = 0
                        ai_is_threat = 1
                        telegram_sent = 0
                        status_label = violation_title or "بانتظار مراجعة المشرف"
                        notes_str = ai_summary or notes_str
                    else:
                        d["breach"] = 1
                        ai_is_threat = 1
                        if not executed_action:
                            executed_action = "telegram_escalate"
                        if ai_severity not in ("High", "Critical"):
                            ai_severity = "High"
                        if not ai_summary:
                            ai_summary = notes_str
                            visual_evidence = visual_evidence or ai_summary
                        if not ai_action:
                            ai_action = rec_action_tg
                        if d["incident_snap"]:
                            telegram_sent = 1
                            dispatch_pending = {
                                "img_path": d["incident_snap"],
                                "sev": ai_severity,
                                "inc_type": inc_type_tg,
                                "summary": ai_summary,
                                "action": ai_action,
                                "t_sec": d["breach_time"] if d["breach_time"] is not None else d["first_seen"],
                                "violated_policy_ar": violated_policy_ar or zone_policy_ar,
                                "source_type": "person",
                                "item_id": str(t_id),
                                "zone_name": bz_str,
                                "review_status": review_status,
                            }
            else:
                ai_verified = 1
                ai_confidence = b_inc["confidence_score"]
                review_status = b_rev
                ai_severity = b_inc["severity"]
                ai_summary = strip_internal_tracking_ids(b_inc["arabic_summary"])
                ai_action = b_inc["recommended_action"]
                notes_str = ai_summary
                violation_title = strip_internal_tracking_ids(b_inc.get("violation_title") or b_inc["incident_type_ar"])
                visual_evidence = strip_internal_tracking_ids(b_inc.get("visual_evidence") or ai_summary)
                if review_status == "auto_dispatched":
                    d["breach"] = 1
                    ai_is_threat = 1
                    score = min(98, max(80, score))
                    status_label = violation_title
                    telegram_sent = 1 if d.get("behavior_tg_sent") else 0
                elif review_status == "logged_only":
                    d["breach"] = 0
                    ai_is_threat = 1
                    score = 40
                    executed_action = "log_only"
                    status_label = violation_title or "توثيق في السجل (بدون تصعيد)"
                    telegram_sent = 0
                elif review_status == "pending_review":
                    d["breach"] = 0
                    ai_is_threat = 1
                    score = 55
                    status_label = violation_title or "بانتظار مراجعة المشرف"
                    telegram_sent = 0
                else:
                    dismissed_ai_run_count += 1
                    d["breach"] = 0
                    continue

            new_row_rec = {
                "track_id": t_id,
                "camera_id": CAMERA_ID,
                "first_seen_sec": d["first_seen"],
                "last_seen_sec": d["last_seen"],
                "max_confidence": d["max_conf"],
                "clothing_color": d["color"],
                "evidence_image": d["img_path"],
                "zone_breach": d["breach"],
                "breach_time_sec": d["breach_time"],
                "breached_zones": bz_str,
                "max_dwell_sec": d["max_dwell"],
                "status_label": status_label,
                "suspicion_score": score,
                "evidence_notes": notes_str,
                "incident_snapshot": d["incident_snap"],
                "ai_verified": ai_verified,
                "ai_is_threat": ai_is_threat,
                "ai_confidence": ai_confidence,
                "review_status": review_status,
                "ai_severity": ai_severity,
                "ai_summary": ai_summary,
                "ai_action": ai_action,
                "violated_policy_ar": violated_policy_ar,
                "violated_clause_ids": json.dumps(parse_clause_ids_json(violated_clause_ids_list)),
                "violation_title": violation_title or strip_internal_tracking_ids(status_label),
                "visual_evidence": visual_evidence or ai_summary,
                "executed_action": executed_action,
                "telegram_sent": telegram_sent,
                "occurrences_count": 1,
                "video_source": video_filename,
                "is_critical_emergency": is_critical_emergency,
                "zone_key": bz_str,
                "violation_category": v_cat,
                "bbox": d.get("breach_bbox") or d.get("last_bbox"),
                "torso_hist": d.get("breach_hist"),
                "_dispatch_pending": dispatch_pending,
            }
            candidate_person_rows.append(new_row_rec)
            if d["breached_zones"] and review_status != "dismissed_ai":
                register_active_dedup_entry(
                    pre_vision_dedup,
                    violation_type=v_cat,
                    last_seen_sec=float(d.get("last_seen") if d.get("last_seen") is not None else d.get("first_seen") or 0.0),
                    record=new_row_rec,
                    zone_name=bz_str,
                    track_id=t_id,
                    bbox=new_row_rec.get("bbox"),
                    torso_hist=new_row_rec.get("torso_hist"),
                )

        consolidated_persons = correlate_person_events(candidate_person_rows, time_window_sec=DEDUP_COOLDOWN_SEC)
        SCENE_INCIDENTS, consolidated_persons = correlate_scene_and_person_events(
            SCENE_INCIDENTS, consolidated_persons, time_window_sec=10.0
        )

        conn = sqlite3.connect(DB_PATH, timeout=30.0)
        c = conn.cursor()
        c.execute("DELETE FROM person_events")

        inserted_person_rows = 0
        for rec in consolidated_persons:
            dp = rec.get("_dispatch_pending")
            if dp and int(rec.get("zone_breach") or 0) == 1:
                _dispatch_bg(
                    dp["img_path"], dp["sev"], dp["inc_type"],
                    dp["summary"], dp["action"], dp["t_sec"],
                    violated_policy_ar=rec.get("violated_policy_ar") or dp["violated_policy_ar"],
                    source_type=dp["source_type"],
                    item_id=str(rec["track_id"]),
                    zone_name=dp["zone_name"],
                    review_status=rec.get("review_status") or dp["review_status"],
                    is_critical_emergency=bool(rec.get("is_critical_emergency")),
                )

            c.execute("""
                INSERT OR REPLACE INTO person_events
                (track_id, camera_id, first_seen_sec, last_seen_sec, max_confidence, clothing_color,
                 evidence_image, zone_breach, breach_time_sec, breached_zones, max_dwell_sec,
                 status_label, suspicion_score, evidence_notes, incident_snapshot,
                 ai_verified, ai_is_threat, ai_confidence, review_status, ai_severity, ai_summary, ai_action,
                 violated_policy_ar, violated_clause_ids, violation_title, visual_evidence,
                 executed_action, telegram_sent, occurrences_count, video_source, is_critical_emergency)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                rec["track_id"], rec["camera_id"], rec["first_seen_sec"], rec["last_seen_sec"], rec["max_confidence"], rec["clothing_color"],
                rec["evidence_image"], rec["zone_breach"], rec["breach_time_sec"], rec["breached_zones"], rec["max_dwell_sec"],
                rec["status_label"], rec["suspicion_score"], rec["evidence_notes"], rec["incident_snapshot"],
                rec["ai_verified"], rec["ai_is_threat"], rec["ai_confidence"], rec["review_status"], rec["ai_severity"],
                rec["ai_summary"], rec["ai_action"], rec["violated_policy_ar"],
                rec.get("violated_clause_ids") or "[]",
                rec.get("violation_title") or rec["status_label"],
                rec.get("visual_evidence") or rec["ai_summary"],
                rec["executed_action"], rec["telegram_sent"],
                int(rec.get("occurrences_count") or 1), rec.get("video_source") or video_filename,
                int(rec.get("is_critical_emergency") or 0)
            ))
            inserted_person_rows += 1

        conn.commit()
        conn.close()

        post_corr_merges = max(0, len(candidate_person_rows) - len(consolidated_persons))
        deduplicated_total = run_diag["zb_dedup_merged"] + run_diag["ppe_dedup_merged"] + post_corr_merges
        active_scene_cnt = sum(
            1 for s in SCENE_INCIDENTS
            if s.get("review_status", "none") not in ("dismissed_ai", "dismissed_human") and s.get("ai_is_threat", True)
        )
        dismissed_scene_cnt = sum(
            1 for s in SCENE_INCIDENTS
            if s.get("review_status", "none") in ("dismissed_ai", "dismissed_human") or (not s.get("ai_is_threat", True))
        )
        f_rev_end = (FIRE_ALERT_STATUS.get("review_status") or "").strip()
        active_fire_cnt = 1 if (FIRE_ALERT_STATUS.get("detected") or f_rev_end in ("pending_review", "logged_only")) else 0
        dismissed_fire_cnt = 1 if f_rev_end in ("dismissed_ai", "dismissed_human") else 0
        total_scene_raw = len(SCENE_INCIDENTS) + active_fire_cnt + dismissed_fire_cnt
        raw_person_tracks = len(tracks_data)
        total_saved_cards = inserted_person_rows + active_scene_cnt + active_fire_cnt
        total_det = max(
            raw_person_tracks + total_scene_raw,
            total_saved_cards + deduplicated_total + dismissed_ai_run_count + dismissed_scene_cnt + dismissed_fire_cnt,
        )
        saved_pct = (
            round(max(0.0, min(100.0, ((total_det - total_saved_cards) / float(total_det)) * 100.0)), 1)
            if total_det > 0
            else 0.0
        )
        LAST_RUN_STATS = {
            "raw_person_count": raw_person_tracks,
            "total_detected_count": total_det,
            "saved_event_count": total_saved_cards,
            "dismissed_ai_count": dismissed_ai_run_count,
            "deduplicated_count": deduplicated_total,
            "storage_saved_pct": saved_pct,
            "video_source": video_filename,
        }
        prune_evidence_dir(EVIDENCE_DIR, max_files=150)
        prune_evidence_dir(INCIDENTS_DIR, max_files=150)

        real_scene_cnt = sum(1 for s in SCENE_INCIDENTS if s.get("review_status") in ("auto_dispatched", "approved"))
        breach_tot = sum(1 for rec in consolidated_persons if int(rec.get("zone_breach") or 0) == 1) + real_scene_cnt + (1 if FIRE_ALERT_STATUS.get("detected") else 0)
        print(
            f"==> Event-Driven Engine Complete ({video_filename}): {total_det} tracks, "
            f"{total_saved_cards} active cards ({saved_pct}% saved), {breach_tot} alerts.\n"
            f"    [DIAG] ZoneBreach: detected={run_diag['zb_detected']}, dedup_merged={run_diag['zb_dedup_merged']}, "
            f"gemini_calls={run_diag['zb_sent_gemini']}, accepted={run_diag['zb_accepted']}, dismissed_ai={run_diag['zb_dismissed_ai']}\n"
            f"    [DIAG] PPE: candidates={run_diag['ppe_detected']}, dedup_merged={run_diag['ppe_dedup_merged']}, "
            f"gemini_calls={run_diag['ppe_sent_gemini']}, accepted={run_diag['ppe_accepted']}, dismissed_ai={run_diag['ppe_dismissed_ai']}\n"
            f"    [DIAG] Correlation merged={post_corr_merges}, total_dedup={deduplicated_total}, "
            f"dismissed_reasons={run_diag['dismissed_reasons'] or 'None'}"
        )

app.mount("/evidence_crops", StaticFiles(directory=EVIDENCE_DIR), name="evidence_crops")
app.mount("/incident_snapshots", StaticFiles(directory=INCIDENTS_DIR), name="incident_snapshots")
app.mount("/test_videos", StaticFiles(directory=TEST_VIDS_DIR), name="test_videos")
app.mount("/demo_videos", StaticFiles(directory=DEMO_VIDS_DIR), name="demo_videos")
app.mount("/sample_policies", StaticFiles(directory=SAMPLE_POLICIES_DIR), name="sample_policies")
app.mount("/memory_refs", StaticFiles(directory=MEMORY_REFS_DIR), name="memory_refs")

@app.get("/api/stream_tracked")
async def stream_tracked(request: Request, start_sec: float = Query(0.0)):
    async def generate():
        if not PROCESSED_FRAMES:
            idle_jpg = make_status_jpeg(
                "EVENT-DRIVEN ENGINE READY",
                "Click 'Run Full Scan' in Tab 1 to start tracked video playback"
            )
            if idle_jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + idle_jpg + b"\r\n"
            return
        idx = max(0, min(len(PROCESSED_FRAMES) - 1, int(start_sec * VIDEO_FPS)))
        delay = 1.0 / (VIDEO_FPS or 24.0)
        try:
            while True:
                if await request.is_disconnected():
                    break
                if not PROCESSED_FRAMES:
                    break
                idx = idx % len(PROCESSED_FRAMES)
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + PROCESSED_FRAMES[idx] + b"\r\n"
                await asyncio.sleep(delay)
                idx = (idx + 1) % len(PROCESSED_FRAMES)
        except (asyncio.CancelledError, Exception):
            return
    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/ref_frame")
def get_ref_frame(video: str = Query("")):
    ok = extract_reference_frame(video or None)
    return JSONResponse({
        "status": "ok" if ok else "error",
        "ref_url": f"/test_videos/camera_reference.jpg?t={int(time.time() * 1000)}",
    })

def _open_live_capture(src_str: str):
    low_src = (src_str or "0").strip().lower()
    if low_src.startswith(("http://", "https://", "rtsp://")):
        return cv2.VideoCapture(src_str)
    if (src_str or "").strip().isdigit():
        cam_idx = int(src_str.strip())
        if os.name == "nt":
            cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(cam_idx)
        else:
            cap = cv2.VideoCapture(cam_idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
        return cap
    return cv2.VideoCapture(src_str)

@app.get("/api/stream_webcam")
def stream_webcam(source: str = Query("0")):
    src_str = (source or "0").strip() or "0"

    def generate_webcam():
        global LAST_LIVE_RAW_FRAME_JPEG
        with LIVE_FRAME_LOCK:
            LAST_LIVE_RAW_FRAME_JPEG = b""
        cap = _open_live_capture(src_str)

        if not cap.isOpened():
            err_jpg = make_status_jpeg(
                "LIVE CAMERA UNAVAILABLE",
                f"Source failed to open: {src_str[:65]}"
            )
            if err_jpg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + err_jpg + b"\r\n"
            return

        try:
            _ensure_live_agent_worker()
            reset_live_agent_session()
            reset_tamper_watchdog_session()
            tamper_watchdog = CameraTamperWatchdog()
            last_reconnect_mono = 0.0
            last_lost_frame_mono = 0.0
            stream_start_mono = time.monotonic()
            live_persist_tracker = {}
            last_fire_det = (False, 0.0, None)
            frame_num = 0
            last_person_boxes = []
            last_vehicle_boxes = []
            last_weapon_boxes = []
            last_ppe_boxes = []
            last_industrial_boxes = []
            last_coco_ind_boxes = []
            last_ppe_low_ind_boxes = []
            cfg = load_zones_config()
            with LIVE_AGENT_LOCK:
                LIVE_AGENT_STATE["enabled"] = bool(cfg.get("webcam_agent_enabled", True))
            with TAMPER_LOCK:
                TAMPER_STATE["enabled"] = bool(cfg.get("tamper_watchdog_enabled", True))
            prepared_zones = None
            live_ppe_gate = {"enabled": False, "mode": "disabled_no_catalog_ppe", "ppe_zone_ids": set()}
            tracker_to_use = TRACKER_CFG if os.path.exists(TRACKER_CFG) else "botsort.yaml"
            webcam_predictor_reset = False

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    if frame_num == 0:
                        err_jpg = make_status_jpeg(
                            "NO SIGNAL FROM CAMERA",
                            f"No frames received from: {src_str[:65]}"
                        )
                        if err_jpg:
                            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + err_jpg + b"\r\n"
                        break

                    if not bool(cfg.get("tamper_watchdog_enabled", True)):
                        break

                    now_sig = time.monotonic()
                    sig_ev = tamper_watchdog.check_signal_loss(
                        now_sig,
                        enabled=True,
                        elapsed_sec=round(now_sig - stream_start_mono, 2),
                    )
                    if sig_ev is not None:
                        threading.Thread(target=_handle_tamper_event, args=(sig_ev,), daemon=True).start()
                    if (now_sig - last_lost_frame_mono) >= 0.40:
                        last_lost_frame_mono = now_sig
                        lost_jpg = make_status_jpeg(
                            "CAMERA SIGNAL LOST",
                            f"Source: {src_str[:46]} | Reconnecting..."
                        )
                        if lost_jpg:
                            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + lost_jpg + b"\r\n"
                    if (now_sig - last_reconnect_mono) >= 2.0:
                        last_reconnect_mono = now_sig
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = _open_live_capture(src_str)
                    time.sleep(0.15)
                    continue
                frame_num += 1
                if frame_num == 1 or frame_num % 5 == 0:
                    ok_raw, raw_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    if ok_raw:
                        with LIVE_FRAME_LOCK:
                            LAST_LIVE_RAW_FRAME_JPEG = raw_buf.tobytes()
                h, w = frame.shape[:2]

                if prepared_zones is None or frame_num % 45 == 1:
                    cfg = load_zones_config()
                    with LIVE_AGENT_LOCK:
                        LIVE_AGENT_STATE["enabled"] = bool(cfg.get("webcam_agent_enabled", True))
                    with TAMPER_LOCK:
                        TAMPER_STATE["enabled"] = bool(cfg.get("tamper_watchdog_enabled", True))
                    prepared_zones = prepare_zones_for_size(
                        cfg.get("zones", []), cfg.get("sim_time", "23:30"), w, h
                    )
                    live_ppe_gate = evaluate_ppe_policy_gate(prepared_zones, load_rulebook_map())

                if frame_num % 3 == 1:
                    if MODEL_INFER_LOCK.acquire(blocking=False):
                        try:
                            model = get_yolo_model()
                            if not webcam_predictor_reset:
                                model.predictor = None
                                webcam_predictor_reset = True
                            res = model.track(
                                frame,
                                persist=True,
                                classes=[0, 2, 3, 5, 7, 24, 26, 28, 39, 56],
                                tracker=tracker_to_use,
                                conf=0.30,
                                verbose=False,
                            )
                            new_persons = []
                            new_vehicles = []
                            new_coco_ind = []
                            if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                                xyxy = res[0].boxes.xyxy.cpu().numpy()
                                confs = res[0].boxes.conf.cpu().tolist()
                                clss = res[0].boxes.cls.int().cpu().tolist()
                                ids_obj = res[0].boxes.id
                                ids_list = ids_obj.int().cpu().tolist() if ids_obj is not None else list(range(1, len(xyxy) + 1))
                                for box, tid, conf, cid in zip(xyxy, ids_list, confs, clss):
                                    x1, y1, x2, y2 = map(int, box)
                                    x1, y1 = max(0, x1), max(0, y1)
                                    x2, y2 = min(w, x2), min(h, y2)
                                    if cid == 0:
                                        new_persons.append((int(tid), x1, y1, x2, y2, float(conf)))
                                    elif cid in VEHICLE_CLASSES:
                                        new_vehicles.append((int(tid), x1, y1, x2, y2, float(conf), int(cid)))
                                    elif cid in FALLBACK_IND_CLASSES:
                                        cname = FALLBACK_IND_NAMES.get(cid, "box")
                                        new_coco_ind.append((x1, y1, x2, y2, cname, float(conf), classify_industrial_category(cname)))
                            last_person_boxes = new_persons
                            last_vehicle_boxes = new_vehicles
                            last_coco_ind_boxes = new_coco_ind
                        finally:
                            MODEL_INFER_LOCK.release()

                if frame_num % 6 == 1:
                    if bool(cfg.get("auto_anomaly_detect", True)):
                        p_model = get_ppe_model()
                        if p_model is not None and MODEL_INFER_LOCK.acquire(blocking=False):
                            try:
                                p_res = p_model.predict(frame, conf=0.22, verbose=False)
                                new_p = []
                                new_p_low = []
                                if p_res and p_res[0].boxes is not None and len(p_res[0].boxes) > 0:
                                    p_xyxy = p_res[0].boxes.xyxy.cpu().numpy()
                                    p_confs = p_res[0].boxes.conf.cpu().tolist()
                                    p_clss = p_res[0].boxes.cls.int().cpu().tolist()
                                    p_names = getattr(p_model, "names", {}) or {}
                                    for pb, pc, pcid in zip(p_xyxy, p_confs, p_clss):
                                        p_lbl = str(p_names.get(int(pcid), pcid) if isinstance(p_names, dict) else pcid)
                                        p_kind = classify_ppe_label(p_lbl)
                                        px1, py1, px2, py2 = map(int, pb)
                                        px1, py1 = max(0, px1), max(0, py1)
                                        px2, py2 = min(w, px2), min(h, py2)
                                        if p_kind in ("violation", "gear") and float(pc) >= 0.40:
                                            new_p.append((px1, py1, px2, py2, p_lbl, float(pc), p_kind))
                                        elif p_kind in ("machinery", "vehicle"):
                                            new_p.append((px1, py1, px2, py2, p_lbl, float(pc), p_kind))
                                            new_p_low.append((px1, py1, px2, py2, p_lbl, float(pc), classify_industrial_category(p_lbl)))
                                last_ppe_boxes = new_p
                                last_ppe_low_ind_boxes = new_p_low
                            finally:
                                MODEL_INFER_LOCK.release()
                    else:
                        last_ppe_boxes = []
                        last_ppe_low_ind_boxes = []

                    if bool(cfg.get("weapon_detect_enabled", False)):
                        w_model = get_weapon_model()
                        if w_model is not None and MODEL_INFER_LOCK.acquire(blocking=False):
                            try:
                                w_res = w_model.predict(frame, conf=0.50, verbose=False)
                                new_w = []
                                if w_res and w_res[0].boxes is not None and len(w_res[0].boxes) > 0:
                                    w_xyxy = w_res[0].boxes.xyxy.cpu().numpy()
                                    w_confs = w_res[0].boxes.conf.cpu().tolist()
                                    w_clss = w_res[0].boxes.cls.int().cpu().tolist()
                                    w_names = getattr(w_model, "names", {}) or {}
                                    for wb, wc, wcid in zip(w_xyxy, w_confs, w_clss):
                                        cls_lbl = str(w_names.get(int(wcid), wcid) if isinstance(w_names, dict) else wcid)
                                        if not is_allowed_weapon_class(cls_lbl):
                                            continue
                                        wx1, wy1, wx2, wy2 = map(int, wb)
                                        wx1, wy1 = max(0, wx1), max(0, wy1)
                                        wx2, wy2 = min(w, wx2), min(h, wy2)
                                        new_w.append((wx1, wy1, wx2, wy2, cls_lbl, float(wc)))
                                last_weapon_boxes = new_w
                            finally:
                                MODEL_INFER_LOCK.release()
                    else:
                        last_weapon_boxes = []

                if frame_num % 5 == 1:
                    if bool(cfg.get("auto_anomaly_detect", True)):
                        ind_m = get_industrial_object_model()
                        new_ind = []
                        if ind_m is not None and MODEL_INFER_LOCK.acquire(blocking=False):
                            try:
                                i_res = ind_m.predict(frame, conf=0.20, verbose=False)
                                if i_res and i_res[0].boxes is not None and len(i_res[0].boxes) > 0:
                                    i_xyxy = i_res[0].boxes.xyxy.cpu().numpy()
                                    i_confs = i_res[0].boxes.conf.cpu().tolist()
                                    i_clss = i_res[0].boxes.cls.int().cpu().tolist()
                                    i_names = getattr(ind_m, "names", {}) or {}
                                    for ib, ic, icid in zip(i_xyxy, i_confs, i_clss):
                                        ilbl = str(i_names.get(int(icid), icid) if isinstance(i_names, dict) else icid)
                                        ix1, iy1, ix2, iy2 = map(int, ib)
                                        ix1, iy1 = max(0, ix1), max(0, iy1)
                                        ix2, iy2 = min(w, ix2), min(h, iy2)
                                        new_ind.append((ix1, iy1, ix2, iy2, ilbl, float(ic), classify_industrial_category(ilbl)))
                            finally:
                                MODEL_INFER_LOCK.release()
                        if not new_ind:
                            new_ind = list(last_ppe_low_ind_boxes) + list(last_coco_ind_boxes)
                        last_industrial_boxes = new_ind
                    else:
                        last_industrial_boxes = []

                if frame_num % 5 == 1:
                    if bool(cfg.get("auto_anomaly_detect", True)):
                        try:
                            last_fire_det = detect_fire_in_frame(frame)
                        except Exception:
                            last_fire_det = (False, 0.0, None)
                    else:
                        last_fire_det = (False, 0.0, None)

                if frame_num % 4 == 1:
                    try:
                        t_events = tamper_watchdog.check_frame(
                            frame,
                            time.monotonic(),
                            enabled=bool(cfg.get("tamper_watchdog_enabled", True)),
                            elapsed_sec=round(time.monotonic() - stream_start_mono, 2),
                        )
                        for tev in t_events:
                            threading.Thread(target=_handle_tamper_event, args=(tev,), daemon=True).start()
                    except Exception:
                        pass

                clean_frame_stage3 = frame.copy()
                annotated = frame.copy()
                cam_safe_zones = [pz for pz in prepared_zones if pz["active"] and (pz.get("zone_mode") == "safe" or pz.get("escalation_action") == "no_alert")]
                active_live_zones = [pz for pz in prepared_zones if pz["active"]]
                for z_idx_live, pz in enumerate(active_live_zones, start=1):
                    overlay = annotated.copy()
                    cv2.fillPoly(overlay, [pz["poly"]], pz["color"])
                    cv2.addWeighted(overlay, 0.22, annotated, 0.78, 0, annotated)
                    cv2.polylines(annotated, [pz["poly"]], True, pz["color"], 2)
                    zx, zy = int(pz["poly"][0][0]), max(20, int(pz["poly"][0][1]) - 6)
                    z_tag = f"Zone {z_idx_live} [SAFE]" if pz.get("zone_mode") == "safe" else f"Zone {z_idx_live}"
                    cv2.putText(annotated, z_tag, (zx, zy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, pz["color"], 2)

                cam_ppe_mach = [x for x in last_ppe_boxes if x[6] == "machinery"]
                cam_ppe_veh = [x for x in last_ppe_boxes if x[6] == "vehicle"]
                cam_ppe_tags = [
                    x for x in last_ppe_boxes
                    if x[6] == "gear" or (
                        x[6] == "violation"
                        and _ppe_box_allowed_by_gate((x[0], x[1], x[2], x[3]), live_ppe_gate, prepared_zones)
                    )
                ]
                cam_viol_boxes = [
                    (x[0], x[1], x[2], x[3])
                    for x in cam_ppe_tags
                    if x[6] == "violation" and not any(
                        cv2.pointPolygonTest(sz["poly"], (int((x[0] + x[2]) / 2), int((x[1] + x[3]) / 2)), False) >= 0
                        or cv2.pointPolygonTest(sz["poly"], (int((x[0] + x[2]) / 2), int(x[3])), False) >= 0
                        for sz in cam_safe_zones
                    )
                ]

                cam_veh_drawn = []
                cam_veh_cnt = 0
                for vid, vx1, vy1, vx2, vy2, _, cid in last_vehicle_boxes:
                    cam_veh_cnt += 1
                    cam_veh_drawn.append((vx1, vy1, vx2, vy2))
                    vlbl = "Moto" if cid == 3 else ("Truck" if cid == 7 else "Vehicle")
                    cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), (22, 115, 249), 2)
                    cv2.putText(annotated, f"{vlbl} #{vid}", (vx1, max(20, vy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (22, 115, 249), 2)

                for vx1, vy1, vx2, vy2, _, _, _ in cam_ppe_veh:
                    if not any(compute_iou((vx1, vy1, vx2, vy2), vb) >= 0.45 for vb in cam_veh_drawn):
                        cam_veh_cnt += 1
                        cam_veh_drawn.append((vx1, vy1, vx2, vy2))
                        cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), (22, 115, 249), 2)
                        cv2.putText(annotated, "Vehicle", (vx1, max(20, vy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (22, 115, 249), 2)

                cam_mach_drawn = []
                cam_equip_cnt = 0
                for mx1, my1, mx2, my2, _, mconf, _ in cam_ppe_mach:
                    cam_equip_cnt += 1
                    cam_mach_drawn.append((mx1, my1, mx2, my2))
                    cv2.rectangle(annotated, (mx1, my1), (mx2, my2), (247, 85, 168), 2)
                    cv2.putText(annotated, f"Machinery {int(mconf * 100)}%", (mx1, max(20, my1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (247, 85, 168), 2)

                cam_fork_idx = 0
                for ix1, iy1, ix2, iy2, ilbl, iconf, icat in last_industrial_boxes:
                    ibox = (ix1, iy1, ix2, iy2)
                    if icat == "forklift_vehicle":
                        if any(compute_iou(ibox, vb) >= 0.45 for vb in cam_veh_drawn) and "forklift" not in ilbl.lower() and "pallet jack" not in ilbl.lower():
                            continue
                        cam_fork_idx += 1
                        cam_veh_cnt += 1
                        cam_veh_drawn.append(ibox)
                        col_i = (22, 115, 249)
                        txt_i = format_industrial_label(ilbl, cam_fork_idx)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), col_i, 2)
                        cv2.putText(annotated, txt_i, (ix1, max(20, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col_i, 2)
                    elif icat == "box_pallet":
                        cam_equip_cnt += 1
                        col_i = (166, 184, 20)
                        txt_i = format_industrial_label(ilbl)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), col_i, 2)
                        cv2.putText(annotated, txt_i, (ix1, max(20, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col_i, 2)
                    else:
                        if any(compute_iou(ibox, mb) >= 0.45 for mb in cam_mach_drawn):
                            continue
                        cam_equip_cnt += 1
                        cam_mach_drawn.append(ibox)
                        col_i = (247, 85, 168)
                        txt_i = format_industrial_label(ilbl)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), col_i, 2)
                        cv2.putText(annotated, txt_i, (ix1, max(20, iy1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col_i, 2)

                any_breach = False
                first_breach_hit = None
                for ptid, x1, y1, x2, y2, conf in last_person_boxes:
                    bh_box = max(1, y2 - y1)
                    fx, fy = int((x1 + x2) / 2), int(y2 - bh_box * 0.1)
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                    in_safe = any(
                        cv2.pointPolygonTest(sz["poly"], (fx, fy), False) >= 0 or cv2.pointPolygonTest(sz["poly"], (cx, cy), False) >= 0
                        for sz in cam_safe_zones
                    )

                    breached = False
                    breached_zone_obj = None
                    if not in_safe:
                        for pz in prepared_zones:
                            if not pz["active"] or pz.get("zone_mode") == "safe" or pz.get("escalation_action") == "no_alert":
                                continue
                            if cv2.pointPolygonTest(pz["poly"], (fx, fy), False) >= 0 or cv2.pointPolygonTest(pz["poly"], (cx, cy), False) >= 0:
                                breached = True
                                breached_zone_obj = pz
                                break

                    has_ppe_overlap = (not in_safe) and any(boxes_overlap_or_close((x1, y1, x2, y2), vb, margin=12) for vb in cam_viol_boxes)
                    if breached or has_ppe_overlap:
                        if breached:
                            any_breach = True
                            if first_breach_hit is None and breached_zone_obj is not None:
                                first_breach_hit = {
                                    "tid": int(ptid),
                                    "bbox": (x1, y1, x2, y2),
                                    "zone": {
                                        "id": breached_zone_obj.get("id"),
                                        "name": breached_zone_obj.get("name"),
                                        "zone_mode": breached_zone_obj.get("zone_mode"),
                                        "severity": breached_zone_obj.get("severity"),
                                        "escalation_action": breached_zone_obj.get("escalation_action"),
                                        "policy_ar": breached_zone_obj.get("policy_ar"),
                                        "linked_rule_ids": list(breached_zone_obj.get("linked_rule_ids") or []),
                                    },
                                }
                        b_col = (0, 0, 255)
                        lbl = f"Person #{ptid} [ALERT]"
                    else:
                        b_col = (255, 210, 0)
                        lbl = f"Person #{ptid}"

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), b_col, 2)
                    cv2.circle(annotated, (fx, fy), 4, b_col, -1)
                    cv2.putText(annotated, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, b_col, 2)

                for wx1, wy1, wx2, wy2, wcls, wconf in last_weapon_boxes:
                    cv2.rectangle(annotated, (wx1, wy1), (wx2, wy2), (0, 0, 255), 3)
                    cv2.putText(annotated, f"WEAPON: {wcls} {int(wconf * 100)}%", (wx1, max(24, wy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

                fire_det_flag, fire_det_ratio, fire_det_bbox = last_fire_det
                if fire_det_flag and fire_det_bbox is not None:
                    fx_b, fy_b, fw_b, fh_b = fire_det_bbox
                    cv2.rectangle(annotated, (fx_b, fy_b), (fx_b + fw_b, fy_b + fh_b), (0, 0, 255), 3)
                    cv2.putText(annotated, f"FIRE? {fire_det_ratio}%", (fx_b, max(24, fy_b - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 2)

                any_ppe_viol = False
                first_ppe_hit = None
                for px1, py1, px2, py2, pcls, pconf, pkind in cam_ppe_tags:
                    is_v = (pkind == "violation")
                    v_in_safe = is_v and any(
                        cv2.pointPolygonTest(sz["poly"], (int((px1 + px2) / 2), int((py1 + py2) / 2)), False) >= 0
                        for sz in cam_safe_zones
                    )
                    if v_in_safe:
                        continue
                    if is_v:
                        any_ppe_viol = True
                        if first_ppe_hit is None:
                            near_pbox = None
                            near_ptid = None
                            for p_tid, pbx1, pby1, pbx2, pby2, _ in last_person_boxes:
                                if boxes_overlap_or_close((px1, py1, px2, py2), (pbx1, pby1, pbx2, pby2), margin=20):
                                    near_pbox = (pbx1, pby1, pbx2, pby2)
                                    near_ptid = p_tid
                                    break
                            first_ppe_hit = {
                                "bbox": (px1, py1, px2, py2),
                                "person_box": near_pbox,
                                "track_id": near_ptid,
                                "label": pcls,
                                "conf": pconf,
                            }
                    box_col = (0, 0, 220) if is_v else (20, 185, 95)
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), box_col, 2)
                    draw_ppe_mini_tag(annotated, px1, py1, f"{pcls}", is_v)

                try:
                    live_elapsed = round(time.monotonic() - stream_start_mono, 2)
                    ind_near_list = [
                        format_industrial_label(ilbl)
                        for _, _, _, _, ilbl, _, _ in last_industrial_boxes[:4]
                    ]
                    ind_near_str = ", ".join(dict.fromkeys(ind_near_list))
                    active_live_cands = {}
                    if fire_det_flag and bool(cfg.get("auto_anomaly_detect", True)):
                        active_live_cands["fire"] = {
                            "clean_frame": frame,
                            "elapsed_sec": live_elapsed,
                            "bbox": fire_det_bbox,
                            "fire_ratio": fire_det_ratio,
                            "nearby_industrial": ind_near_str,
                        }
                    if last_weapon_boxes and bool(cfg.get("weapon_detect_enabled", False)):
                        bw = max(last_weapon_boxes, key=lambda x: x[5])
                        active_live_cands["weapon"] = {
                            "clean_frame": frame,
                            "elapsed_sec": live_elapsed,
                            "bbox": (bw[0], bw[1], bw[2], bw[3]),
                            "label": bw[4],
                            "conf": bw[5],
                            "nearby_industrial": ind_near_str,
                        }
                    if any_ppe_viol and first_ppe_hit is not None and bool(cfg.get("auto_anomaly_detect", True)):
                        active_live_cands["ppe_violation"] = {
                            "clean_frame": frame,
                            "elapsed_sec": live_elapsed,
                            "bbox": first_ppe_hit["bbox"],
                            "person_box": first_ppe_hit["person_box"],
                            "track_id": first_ppe_hit.get("track_id"),
                            "label": first_ppe_hit["label"],
                            "conf": first_ppe_hit["conf"],
                            "nearby_industrial": ind_near_str,
                        }
                    if first_breach_hit is not None:
                        active_live_cands["zone_breach"] = {
                            "clean_frame": frame,
                            "elapsed_sec": live_elapsed,
                            "person_box": first_breach_hit["bbox"],
                            "track_id": first_breach_hit["tid"],
                            "zone_info": first_breach_hit["zone"],
                            "nearby_industrial": ind_near_str,
                        }
                    evaluate_live_persistence_and_enqueue(
                        live_persist_tracker,
                        active_live_cands,
                        time.monotonic(),
                        enabled=bool(cfg.get("webcam_agent_enabled", True)),
                    )
                except Exception:
                    pass

                tamper_active_r = tamper_watchdog.active_reason if bool(cfg.get("tamper_watchdog_enabled", True)) else ""
                has_top_banner = bool(tamper_active_r or fire_det_flag or last_weapon_boxes or any_ppe_viol or any_breach)
                if tamper_active_r:
                    t_banner_txt = (
                        "TAMPER ALERT: CAMERA FROZEN FEED!"
                        if tamper_active_r == "frozen_feed"
                        else "TAMPER ALERT: LENS OBSTRUCTED / BLURRED!"
                    )
                    cv2.rectangle(annotated, (0, 0), (w, 36), (0, 0, 220), -1)
                    cv2.putText(annotated, t_banner_txt, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
                elif fire_det_flag:
                    cv2.rectangle(annotated, (0, 0), (w, 36), (0, 0, 220), -1)
                    cv2.putText(annotated, "LIVE FIRE INDICATOR DETECTED!", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
                elif last_weapon_boxes:
                    cv2.rectangle(annotated, (0, 0), (w, 36), (0, 0, 220), -1)
                    cv2.putText(annotated, "LIVE ALERT: WEAPON DETECTED!", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
                elif any_ppe_viol:
                    cv2.rectangle(annotated, (0, 0), (w, 36), (0, 100, 230), -1)
                    cv2.putText(annotated, "LIVE HSE ALERT: PPE VIOLATION!", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)
                elif any_breach:
                    cv2.rectangle(annotated, (0, 0), (w, 34), (0, 0, 200), -1)
                    cv2.putText(annotated, "LIVE ALERT: ZONE BREACH DETECTED", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                draw_analytical_hud(
                    annotated,
                    len(last_person_boxes),
                    cam_veh_cnt,
                    cam_equip_cnt,
                    top_offset=42 if has_top_banner else 10,
                )

                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
                time.sleep(0.01)
        except Exception:
            return
        finally:
            cap.release()

    return StreamingResponse(generate_webcam(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/live_snapshot")
def get_live_snapshot(source: str = Query("0")):
    global LAST_LIVE_RAW_FRAME_JPEG
    with LIVE_FRAME_LOCK:
        cached_jpg = LAST_LIVE_RAW_FRAME_JPEG
    if cached_jpg:
        return Response(
            content=cached_jpg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    src_str = (source or "0").strip() or "0"
    cap = _open_live_capture(src_str)
    if not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        return JSONResponse(
            {"status": "error", "message": f"تعذر فتح مصدر الكاميرا ({src_str}) لالتقاط الخلفية."},
            status_code=404,
        )
    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            return JSONResponse(
                {"status": "error", "message": f"لم يصل إطار صالح من المصدر ({src_str})."},
                status_code=404,
            )
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return JSONResponse(
                {"status": "error", "message": "تعذر ترميز لقطة الكاميرا الحية."},
                status_code=500,
            )
        jpg_bytes = buf.tobytes()
        with LIVE_FRAME_LOCK:
            LAST_LIVE_RAW_FRAME_JPEG = jpg_bytes
        return Response(
            content=jpg_bytes,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )
    finally:
        cap.release()

@app.post("/api/upload_video")
async def upload_video(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename or "")
    if not safe_name:
        raise HTTPException(status_code=400, detail="اسم الملف غير صالح.")
    _, ext = os.path.splitext(safe_name)
    if ext.lower() not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(status_code=400, detail="صيغة الملف غير مدعومة. المسموح: .mp4, .avi, .mov, .mkv")
    if safe_name.lower().startswith("tracked_"):
        safe_name = f"uploaded_{safe_name}"
    dest_path = os.path.join(TEST_VIDS_DIR, safe_name)
    try:
        with open(dest_path, "wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                out_f.write(chunk)
    finally:
        await file.close()
    return JSONResponse({
        "status": "ok",
        "filename": safe_name,
        "available_videos": list_available_videos(),
        "message": f"تم رفع الفيديو ({safe_name}) بنجاح!"
    })

def query_db(color_filter=None, breach_only=False):
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    sql = "SELECT * FROM person_events WHERE NOT (zone_breach = 0 AND status_label LIKE '%حركة طبيعية%')"
    params = []
    if color_filter and color_filter != "الكل":
        sql += " AND clothing_color LIKE ?"
        params.append(f"%{color_filter}%")
    if breach_only:
        sql += " AND zone_breach = 1"
    sql += " ORDER BY zone_breach DESC, suspicion_score DESC, first_seen_sec ASC"
    rows = [dict(r) for r in c.execute(sql, params).fetchall()]
    conn.close()
    return rows

@app.post("/api/events/clear")
def clear_old_events():
    global FIRE_ALERT_STATUS, SCENE_INCIDENTS, LAST_RUN_STATS, PROCESSED_FRAMES
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    c = conn.cursor()
    c.execute("DELETE FROM person_events")
    conn.commit()
    conn.close()
    SCENE_INCIDENTS = []
    PROCESSED_FRAMES = []
    FIRE_ALERT_STATUS = {"detected": False, "first_sec": None, "max_intensity": 0.0, "snapshot": "", "is_critical_emergency": False}
    LAST_RUN_STATS = {
        "raw_person_count": 0,
        "total_detected_count": 0,
        "saved_event_count": 0,
        "dismissed_ai_count": 0,
        "deduplicated_count": 0,
        "storage_saved_pct": 0.0,
        "video_source": "",
    }
    reset_iot_state_standby("تم مسح السجل القديم وتصفير حالة الطوارئ", log_action=False, acknowledged=True)
    reset_live_agent_session()
    reset_tamper_watchdog_session()
    clear_jpg_files(EVIDENCE_DIR)
    clear_jpg_files(INCIDENTS_DIR)
    return JSONResponse({"status": "ok", "message": "تم مسح السجل القديم وتنظيف لقطات الاختبار بنجاح!"})

@app.post("/api/webcam_agent/toggle")
def toggle_webcam_agent_endpoint(payload: WebcamAgentTogglePayload):
    cfg = load_zones_config()
    cur_en = bool(cfg.get("webcam_agent_enabled", True))
    new_en = (not cur_en) if payload.enabled is None else bool(payload.enabled)
    cfg["webcam_agent_enabled"] = new_en
    with open(ZONES_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with LIVE_AGENT_LOCK:
        LIVE_AGENT_STATE["enabled"] = new_en
    return JSONResponse({
        "status": "ok",
        "webcam_agent_enabled": new_en,
        "live_agent_status": get_live_agent_status(),
        "message": "تم تفعيل ربط وكيل التحقق والتصعيد (Live AI Agent) مع البث الحي." if new_en else "تم إيقاف ربط وكيل التحقق مع البث الحي (YOLO محلي فقط).",
    })

@app.post("/api/tamper_watchdog/toggle")
def toggle_tamper_watchdog_endpoint(payload: TamperWatchdogTogglePayload):
    cfg = load_zones_config()
    cur_en = bool(cfg.get("tamper_watchdog_enabled", True))
    new_en = (not cur_en) if payload.enabled is None else bool(payload.enabled)
    cfg["tamper_watchdog_enabled"] = new_en
    with open(ZONES_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with TAMPER_LOCK:
        TAMPER_STATE["enabled"] = new_en
        if not new_en:
            TAMPER_STATE["active_reason"] = ""
            TAMPER_STATE["active_label_ar"] = ""
    return JSONResponse({
        "status": "ok",
        "tamper_watchdog_enabled": new_en,
        "tamper_watchdog_status": get_tamper_watchdog_status(),
        "message": "تم تفعيل كاشف عطل وحجب الكاميرا (Watchdog)." if new_en else "تم إيقاف كاشف عطل وحجب الكاميرا.",
    })

@app.post("/api/iot/trigger")
def trigger_iot_device_endpoint(payload: IotTriggerPayload):
    dev = str(payload.device or "").strip().lower()
    zone = (payload.zone or "").strip() or "الموقع العام"
    reason = (payload.reason or "").strip()

    if dev == "pa_alarm":
        with IOT_LOCK:
            new_pa = not bool(IOT_STATE["pa_alarm_active"])
            IOT_STATE["pa_alarm_active"] = new_pa
            cmd = "PA_ALARM_ON" if new_pa else "PA_ALARM_OFF"
            lbl = f"{'تشغيل' if new_pa else 'إيقاف'} سماعات الطوارئ الصوتية (PA) — {zone}"
            _record_iot_dispatch_locked(
                cmd,
                "safeguard/plc/pa_audio",
                zone,
                True,
                lbl,
            )
        snap = get_iot_state_snapshot()
        return JSONResponse({
            "status": "ok",
            "message": f"تم {'تشغيل' if snap['pa_alarm_active'] else 'إيقاف'} سماعات الطوارئ (PA).",
            "iot_state": snap,
        })

    if dev == "arm_fire_demo":
        with IOT_LOCK:
            IOT_STATE["pa_alarm_active"] = True
            IOT_STATE["suppression_status"] = "armed"
            IOT_STATE["active_emergency_type"] = "fire_smoke"
            IOT_STATE["active_emergency_zone"] = zone if zone != "الموقع العام" else "منطقة الإنتاج والمخزن"
            IOT_STATE["active_emergency_time_sec"] = 0.0
            IOT_STATE["active_emergency_summary"] = reason or "محاكاة طوارئ حريق لاختبار الأمان المزدوج (Fail-Safe) وتجهيز منظومة الإطفاء"
            IOT_STATE["emergency_acknowledged"] = False
            _record_iot_dispatch_locked(
                "PA_EVACUATE_AND_ARM_SUPPRESSION",
                "safeguard/plc/fire_suppression",
                IOT_STATE["active_emergency_zone"],
                False,
                f"محاكاة طوارئ حريق: تشغيل سماعات الإخلاء وتجهيز الإطفاء بانتظار تأكيد المشرف — {IOT_STATE['active_emergency_zone']}",
                emergency_type="fire_smoke",
            )
        return JSONResponse({
            "status": "ok",
            "message": "تم تفعيل وضع محاكاة طوارئ الحريق (PA مفعّل + الإطفاء جاهز بانتظار تأكيد المشرف).",
            "iot_state": get_iot_state_snapshot(),
        })

    if dev == "fire_suppression":
        with IOT_LOCK:
            IOT_STATE["suppression_status"] = "activated"
            IOT_STATE["pa_alarm_active"] = True
            if not IOT_STATE["active_emergency_type"]:
                IOT_STATE["active_emergency_type"] = "fire_smoke"
            eff_zone = zone if zone != "الموقع العام" else (IOT_STATE["active_emergency_zone"] or "الموقع العام")
            IOT_STATE["active_emergency_zone"] = eff_zone
            IOT_STATE["emergency_acknowledged"] = False
            plc_payload = _record_iot_dispatch_locked(
                "ACTIVATE_FIRE_SUPPRESSION",
                "safeguard/plc/fire_suppression",
                eff_zone,
                True,
                f"تفعيل منظومة الإطفاء الآلي بعد تأكيد المشرف (Fail-Safe Verified) — {eff_zone}",
                emergency_type=IOT_STATE["active_emergency_type"],
            )
        tg_notice = (
            "🚒 تأكيد تفعيل منظومة الإطفاء الآلي (Fail-Safe) — SafeGuard HSE\n"
            "━━━━━━━━━━━━━━━━━━━━\n"
            f"📍 الموقع: {plc_payload['zone']}\n"
            f"🕒 وقت التفعيل: {plc_payload['timestamp']}\n"
            f"🛡️ التحقق المزدوج (Fail-Safe Verified): نعم (بموافقة المشرف)\n"
            f"📡 أمر PLC/MQTT: {plc_payload['command']} ({plc_payload['topic']})\n"
            "🔊 حالة سماعات الطوارئ (PA): مفعّلة للإخلاء\n"
            "━━━━━━━━━━━━━━━━━━━━"
        )
        threading.Thread(target=send_telegram_system_notice, args=(tg_notice,), daemon=True).start()
        return JSONResponse({
            "status": "ok",
            "message": "تم تفعيل منظومة الإطفاء الآلي بنجاح وإرسال التأكيد الرسمي لتليجرام!",
            "iot_state": get_iot_state_snapshot(),
        })

    if dev == "reset":
        snap = reset_iot_state_standby(
            reason or "إسكات وإنهاء حالة الطوارئ وإعادة جميع الأنظمة لوضع الاستعداد",
            log_action=True,
            acknowledged=True,
        )
        return JSONResponse({
            "status": "ok",
            "message": "تم إسكات الإنذار وإنهاء حالة الطوارئ وإعادة الأنظمة لوضع الاستعداد (Standby).",
            "iot_state": snap,
        })

    raise HTTPException(status_code=400, detail="أمر IoT غير معروف")

@app.get("/api/events")
def get_events(color: str = Query(None), breach_only: bool = Query(False)):
    rules_map = load_rulebook_map()
    events = [enrich_violation_record(e, rules_map, is_person=True) for e in query_db(color, breach_only)]
    all_ev = [enrich_violation_record(e, rules_map, is_person=True) for e in query_db()]
    enriched_scenes = [enrich_violation_record(s, rules_map, is_person=False) for s in SCENE_INCIDENTS]
    enriched_fire = dict(FIRE_ALERT_STATUS or {})
    if enriched_fire.get("snapshot"):
        enriched_fire = enrich_violation_record(enriched_fire, rules_map, is_person=False)

    with LIVE_AGENT_LOCK:
        live_dismissed = int(LIVE_AGENT_STATE.get("dismissed_count") or 0)
        live_dedup = int(LIVE_AGENT_STATE.get("dedup_skipped_count") or 0)
    extra_dis = int(LAST_RUN_STATS.get("dismissed_ai_count") or 0) + live_dismissed
    dedup_count = int(LAST_RUN_STATS.get("deduplicated_count") or 0) + live_dedup

    raw_person_det = int(LAST_RUN_STATS.get("raw_person_count") or 0)
    if raw_person_det <= 0 and all_ev:
        raw_person_det = len(all_ev)

    unified = compute_unified_incident_summary(
        DB_PATH,
        enriched_scenes,
        enriched_fire,
        extra_dismissed=extra_dis,
        total_detected_persons=raw_person_det,
        person_events_override=all_ev,
        deduplicated_count=dedup_count,
    )
    u_counts = unified["counts"]

    breached_list = [
        e for e in all_ev
        if e.get("zone_breach") == 1 and e.get("review_status", "none") in ("auto_dispatched", "approved", "none", "")
    ]
    real_scene = [
        s for s in enriched_scenes
        if s.get("review_status", "auto_dispatched") in ("auto_dispatched", "approved")
    ]
    confirmed_count = u_counts["confirmed_count"]
    pending_review_count = u_counts["pending_review_count"]
    dismissed_count = u_counts["dismissed_count"]
    logged_only_count = u_counts["logged_only_count"]
    active_total_count = u_counts["active_total_count"]
    compliance_rate_pct = u_counts["compliance_rate_pct"]
    saved_ev = u_counts["recorded_total"]
    total_det = u_counts["raw_total"]
    storage_saved_pct = u_counts["storage_saved_pct"]

    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    mem_cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM agent_memory").fetchone()
    memory_count = int(mem_cnt_row["cnt"]) if mem_cnt_row else 0
    conn.close()

    iot_snap = get_iot_state_snapshot()
    active_critical_emergencies = []
    if not iot_snap.get("emergency_acknowledged"):
        if enriched_fire.get("detected"):
            active_critical_emergencies.append({
                "id": "fire_1",
                "type": "fire_smoke",
                "title_ar": "طوارئ حريق مؤكدة",
                "zone_name": enriched_fire.get("zone_name") or "عام",
                "time_sec": enriched_fire.get("first_sec") or 0.0,
                "summary": enriched_fire.get("visual_evidence") or enriched_fire.get("ai_summary") or "تم رصد حريق/لهب مؤكد وتفعيل بروتوكول الطوارئ.",
                "source": "fire",
            })
        for s in enriched_scenes:
            if s.get("is_critical_emergency") and s.get("review_status", "auto_dispatched") in ("auto_dispatched", "approved"):
                s_cat = s.get("crime_category") or ""
                if s_cat == "camera_tampering":
                    em_t = "camera_tampering"
                elif s_cat in ("fire_smoke", "fire"):
                    em_t = "fire_smoke"
                else:
                    em_t = "workplace_accident"
                active_critical_emergencies.append({
                    "id": s.get("id") or "scene",
                    "type": em_t,
                    "title_ar": s.get("violation_title") or s.get("type") or "حادث عمل حرج",
                    "zone_name": s.get("zone_name") or "الموقع العام",
                    "time_sec": s.get("time_sec") or 0.0,
                    "summary": s.get("visual_evidence") or s.get("ai_summary") or s.get("details") or "",
                    "source": "scene",
                })
        for e in all_ev:
            if int(e.get("is_critical_emergency") or 0) == 1 and e.get("review_status", "none") in ("auto_dispatched", "approved", "none", ""):
                active_critical_emergencies.append({
                    "id": str(e.get("track_id")),
                    "type": "workplace_accident",
                    "title_ar": e.get("violation_title") or e.get("status_label") or "حادث عمل حرج",
                    "zone_name": e.get("breached_zones") or "الموقع العام",
                    "time_sec": e.get("breach_time_sec") or e.get("first_seen_sec") or 0.0,
                    "summary": e.get("visual_evidence") or e.get("ai_summary") or e.get("evidence_notes") or "",
                    "source": "person",
                })
        if not active_critical_emergencies and iot_snap.get("active_emergency_type"):
            active_critical_emergencies.append({
                "id": "iot_active",
                "type": iot_snap["active_emergency_type"],
                "title_ar": "طوارئ حريق مؤكدة" if iot_snap["active_emergency_type"] == "fire_smoke" else "حادث عمل حرج",
                "zone_name": iot_snap.get("active_emergency_zone") or "الموقع العام",
                "time_sec": iot_snap.get("active_emergency_time_sec") or 0.0,
                "summary": strip_internal_tracking_ids(iot_snap.get("active_emergency_summary") or "تم تنشيط حالة الطوارئ الميدانية (IoT/PA)."),
                "source": "iot",
            })

    rules_catalog = {
        str(rid): {
            "clause_id": int(rid),
            "clause_title": make_short_clause_title(r_obj.get("rule_text") or ""),
            "clause_text": strip_internal_tracking_ids(r_obj.get("rule_text") or ""),
            "rule_type": r_obj.get("rule_type") or "exception",
            "zone_name": r_obj.get("zone_name") or "عام",
        }
        for rid, r_obj in rules_map.items()
    }

    top_alert = breached_list[0] if breached_list else (real_scene[0] if real_scene else None)
    return JSONResponse({
        "count": len(events),
        "total_count": total_det,
        "total_detected_count": total_det,
        "saved_event_count": saved_ev,
        "storage_saved_pct": storage_saved_pct,
        "has_processed_stream": len(PROCESSED_FRAMES) > 0,
        "memory_count": memory_count,
        "person_breach_count": len(breached_list),
        "active_total_count": active_total_count,
        "confirmed_count": confirmed_count,
        "breach_count": confirmed_count,
        "pending_review_count": pending_review_count,
        "dismissed_count": dismissed_count,
        "deduplicated_count": dedup_count,
        "logged_only_count": logged_only_count,
        "compliance_rate_pct": compliance_rate_pct,
        "dedup_cooldown_sec": DEDUP_COOLDOWN_SEC,
        "top_alert": top_alert,
        "fire_alert": enriched_fire,
        "scene_incidents": enriched_scenes,
        "rules_catalog": rules_catalog,
        "active_critical_emergencies": active_critical_emergencies,
        "iot_state": iot_snap,
        "live_agent_status": get_live_agent_status(),
        "tamper_watchdog_status": get_tamper_watchdog_status(),
        "ai_status": get_engine_ai_status(),
        "telegram_bot": get_telegram_bot_status(),
        "available_videos": list_available_videos(),
        "events": events,
        "config": load_zones_config()
    })

@app.get("/api/ai/keys_status")
def get_ai_keys_status():
    return JSONResponse(get_gemini_keys_diagnostics())

@app.get("/api/memory")
def list_memory_rules():
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    rows = [
        dict(r)
        for r in conn.execute(
            "SELECT id, rule_text, zone_name, source, ref_image_path, rule_type, action_on_violation, created_at FROM agent_memory ORDER BY id DESC"
        ).fetchall()
    ]
    conn.close()
    for r in rows:
        r["rule_type"] = normalize_rule_type(r.get("rule_type"), "exception")
        r["action_on_violation"] = normalize_action_policy(r.get("action_on_violation"), "telegram_escalate")
    return JSONResponse({"status": "ok", "count": len(rows), "rules": rows})

@app.post("/api/memory")
def create_memory_rule(payload: MemoryCreatePayload):
    if not (payload.rule_text or "").strip():
        raise HTTPException(status_code=400, detail="نص القاعدة مطلوب.")
    rule = insert_agent_memory_rule(
        payload.rule_text,
        zone_name=payload.zone_name,
        source=payload.source or "manual",
        rule_type=payload.rule_type,
        action_on_violation=payload.action_on_violation,
    )
    return JSONResponse({
        "status": "ok",
        "rule": rule,
        "message": "تم حفظ البند في كتالوج القوانين والذاكرة بنجاح!"
    })

@app.post("/api/memory/upload")
async def upload_memory_rule(
    rule_text: str = Form(...),
    zone_name: str = Form("عام"),
    source: str = Form("manual"),
    rule_type: str = Form("exception"),
    action_on_violation: str = Form("telegram_escalate"),
    ref_image: Optional[UploadFile] = File(None),
):
    if not (rule_text or "").strip():
        raise HTTPException(status_code=400, detail="نص القاعدة مطلوب.")
    rel_img_path = ""
    if ref_image is not None and (ref_image.filename or "").strip():
        _, ext = os.path.splitext(os.path.basename(ref_image.filename))
        ext_low = ext.lower()
        if ext_low not in ALLOWED_IMAGE_EXTS:
            raise HTTPException(status_code=400, detail="صيغة الصورة غير مدعومة. المسموح: .jpg, .png, .webp")
        fname = f"mem_ref_{int(time.time() * 1000)}_{os.getpid()}{ext_low}"
        dest = os.path.join(MEMORY_REFS_DIR, fname)
        try:
            content = await ref_image.read()
            if content:
                with open(dest, "wb") as out_f:
                    out_f.write(content)
                rel_img_path = f"/memory_refs/{fname}"
        finally:
            await ref_image.close()

    rule = insert_agent_memory_rule(
        rule_text,
        zone_name=zone_name,
        source=source or "manual",
        ref_image_path=rel_img_path,
        rule_type=rule_type,
        action_on_violation=action_on_violation,
    )
    return JSONResponse({
        "status": "ok",
        "rule": rule,
        "message": "تم حفظ البند والصورة المرجعية في الكتالوج!" if rel_img_path else "تم حفظ البند في كتالوج القوانين بنجاح!"
    })

@app.post("/api/memory/seed_hse")
def seed_hse_memory_rules(payload: Optional[SeedSectorPayload] = None, sector: Optional[str] = Query(None)):
    sec = ((payload.sector if payload else None) or sector or "factory").strip().lower()
    if sec not in ("factory", "gas_station"):
        sec = "factory"

    sector_catalogs = {
        "factory": [
            (
                "ارتداء خوذة الأمان (Hardhat) والفيست العاكس (Safety Vest) إلزامي لجميع العاملين داخل منطقة الإنتاج.",
                "منطقة الإنتاج",
                "hse_rule",
                "telegram_escalate",
            ),
            (
                "ممر الرافعات الشوكية مخصص لحركة الرافعات فقط — يجب إخلاء الممر من المشاة أثناء التشغيل.",
                "ممر الرافعات الشوكية",
                "sop_rule",
                "pending_review",
            ),
            (
                "طاقم الإشراف والهندسة يرتدي خوذة بيضاء وفيست برتقالي ومصرح له بالدخول للمعاينة.",
                "منطقة الإنتاج",
                "exception",
                "log_only",
            ),
        ],
        "gas_station": [
            (
                "إجراء تشغيلي إلزامي: يجب على العامل فحص وفتح صندوق السيارة الخلفي (الشنطة) قبل بدء عملية تموين الغاز أو الوقود",
                "طلمبات تموين الغاز والوقود",
                "sop_rule",
                "telegram_escalate",
            ),
            (
                "ممنوع التدخين أو استخدام الهاتف المحمول بجوار طلمبات الوقود",
                "طلمبات الوقود",
                "hse_rule",
                "telegram_escalate",
            ),
            (
                "ارتداء الفيست العاكس إلزامي لجميع عمال المحطة",
                "ساحة المحطة",
                "hse_rule",
                "pending_review",
            ),
        ],
    }

    starter_rules = sector_catalogs[sec]
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    existing = {r[0] for r in conn.execute("SELECT rule_text FROM agent_memory").fetchall()}
    conn.close()
    added = 0
    created_rules = []
    for r_txt, z_txt, r_type, r_act in starter_rules:
        if r_txt not in existing:
            saved = insert_agent_memory_rule(
                r_txt,
                zone_name=z_txt,
                source="sector_preset",
                rule_type=r_type,
                action_on_violation=r_act,
            )
            if saved:
                created_rules.append(saved)
            added += 1

    sec_label = "محطات الغاز والوقود" if sec == "gas_station" else "المصانع وخطوط الإنتاج"
    return JSONResponse({
        "status": "ok",
        "sector": sec,
        "added": added,
        "rules": created_rules,
        "message": f"تم تحميل {added} بنود من كتالوج {sec_label} بنجاح!" if added else f"بنود كتالوج {sec_label} محملة بالفعل.",
    })

@app.post("/api/memory/import_pdf")
async def import_rules_from_pdf_endpoint(pdf_file: UploadFile = File(...)):
    fname = os.path.basename(pdf_file.filename or "")
    _, ext = os.path.splitext(fname)
    if ext.lower() != ".pdf":
        await pdf_file.close()
        raise HTTPException(status_code=400, detail="يرجى اختيار ملف بصيغة PDF صالحة فقط.")
    try:
        pdf_bytes = await pdf_file.read()
    finally:
        await pdf_file.close()

    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="ملف PDF المرفوع فارغ.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=400, detail="حجم ملف PDF يتجاوز الحد الأقصى (10 ميجابايت).")

    res = extract_rules_from_pdf(pdf_bytes)
    if not res.get("ok"):
        status_code = 429 if res.get("quota_exhausted") else 400
        raise HTTPException(status_code=status_code, detail=res.get("error_ar") or "تعذر استخراج القواعد من ملف PDF.")

    extracted = res.get("rules") or []
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    existing = {r[0] for r in conn.execute("SELECT rule_text FROM agent_memory").fetchall()}
    conn.close()

    saved_rules = []
    for item in extracted:
        r_txt = (item.get("rule_text") or "").strip()
        if not r_txt or r_txt in existing:
            continue
        saved = insert_agent_memory_rule(
            r_txt,
            zone_name=item.get("zone_name") or "عام",
            source="pdf_import",
            rule_type=item.get("rule_type") or "hse_rule",
            action_on_violation=item.get("action_on_violation") or "telegram_escalate",
        )
        if saved:
            saved_rules.append(saved)
            existing.add(r_txt)

    return JSONResponse({
        "status": "ok",
        "extracted_count": len(extracted),
        "saved_count": len(saved_rules),
        "rules": saved_rules,
        "model_used": res.get("model_used", ""),
        "message": f"تم استخراج {len(extracted)} قاعدة من ملف PDF وحفظ {len(saved_rules)} قاعدة جديدة في الكتالوج!" if extracted else "لم يتم العثور على قواعد سلامة أو تشغيل واضحة داخل الملف.",
    })

SAMPLE_POLICY_TEMPLATES = {
    "warehouse_hse": {
        "filename": "warehouse_hse_policy.pdf",
        "title_ar": "لائحة السلامة المهنية والمستودعات (HSE & SOP)",
        "fallback_rules": [
            {
                "rule_type": "hse_rule",
                "zone_name": "صالات التخزين ومناطق التحميل",
                "rule_text": "يجب على جميع العاملين والفنيين ارتداء خوذة الأمان والسترة العاكسة عالية الوضوح طوال فترة التواجد داخل منطقة العمل.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "sop_rule",
                "zone_name": "مسار الرافعات الشوكية",
                "rule_text": "يُحظر سير الأفراد أو وقوفهم داخل المسار المخصص للرافعات الشوكية أثناء حركتها أو تحميلها.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "hse_rule",
                "zone_name": "مناطق عمل الرافعات الشوكية",
                "rule_text": "يجب الحفاظ على مسافة أمان لا تقل عن مترين بين أي عامل والرافعة الشوكية، ويُمنع المرور أسفل شوكة الرافعة وهي مرفوعة.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "hse_rule",
                "zone_name": "ممرات الإخلاء ومخارج الطوارئ",
                "rule_text": "يُمنع وضع الكراتين أو الطبالي أو المعدات أمام مخارج الطوارئ أو طفايات الحريق أو إعاقة ممرات الإخلاء.",
                "action_on_violation": "pending_review",
            },
            {
                "rule_type": "exception",
                "zone_name": "منطقة الاستراحة ومكتب الاستلام الإداري",
                "rule_text": "يُسمح للعاملين بخلع خوذة الأمان والسترة العاكسة داخل منطقة الاستراحة ومكتب الاستلام الإداري فقط.",
                "action_on_violation": "no_alert",
            },
        ],
    },
    "night_security": {
        "filename": "night_security_policy.pdf",
        "title_ar": "لائحة أمن المنشآت ومنع السرقة (SEC)",
        "fallback_rules": [
            {
                "rule_type": "sec_rule",
                "zone_name": "المخازن والمناطق المحظورة",
                "rule_text": "يُمنع منعاً باتاً التسلل الليلي أو الدخول غير المصرح به إلى المخازن والمناطق المحظورة خارج ساعات العمل.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "sec_rule",
                "zone_name": "منطقة التخزين والكراتين",
                "rule_text": "يُمنع سحب أو حمل أو نقل أي كراتين أو بضائع بدون إذن رسمي، ويُصنَّف ذلك كمحاولة سرقة أو اختراق أمني.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "sec_rule",
                "zone_name": "بوابات التحميل والمنشأة",
                "rule_text": "يُحظر العبث بالأقفال أو البوابات أو محاولة تغطية وحجب كاميرات المراقبة داخل المنشأة.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "sec_rule",
                "zone_name": "نطاق الكاميرا العام",
                "rule_text": "يُمنع حمل أي أدوات حادة أو أسلحة غير مصرح بها داخل المنشأة أو مناطق التخزين.",
                "action_on_violation": "telegram_escalate",
            },
        ],
    },
    "emergency_fire": {
        "filename": "emergency_fire_policy.pdf",
        "title_ar": "لائحة الطوارئ والحرائق (Life-Safety 24/7)",
        "fallback_rules": [
            {
                "rule_type": "hse_rule",
                "zone_name": "عام",
                "rule_text": "عند رصد أي حريق أو دخان كثيف أو لهب أو شرر خطير في أي نقطة بالكادر، يُفعَّل إنذار الإخلاء وبروتوكول الطوارئ IoT تلقائياً 24/7.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "hse_rule",
                "zone_name": "عام",
                "rule_text": "عند رصد سقوط عامل أو إغمائه أو انهياره داخل الموقع، يُرفع بلاغ طوارئ حرج فوري ويُستدعى فريق الإسعاف والطوارئ.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "hse_rule",
                "zone_name": "عام",
                "rule_text": "عند رصد تصادم رافعة شوكية أو مركبة أو سقوط حمولة ثقيلة على الأرض أو الأفراد، يتم تفعيل الإيقاف والإخلاء الفوري.",
                "action_on_violation": "telegram_escalate",
            },
            {
                "rule_type": "hse_rule",
                "zone_name": "عام",
                "rule_text": "تظل طبقة حماية الأرواح الطارئة نشطة على مدار الساعة على كامل مجال الكاميرا بدون الحاجة لرسم مناطق محددة.",
                "action_on_violation": "telegram_escalate",
            },
        ],
    },
}

class SamplePdfImportPayload(BaseModel):
    policy_key: str

@app.post("/api/memory/import_sample_pdf")
def import_sample_policy_pdf_endpoint(payload: SamplePdfImportPayload):
    pkey = (payload.policy_key or "").strip()
    tpl = SAMPLE_POLICY_TEMPLATES.get(pkey)
    if not tpl:
        raise HTTPException(status_code=400, detail="معرّف اللائحة التجريبية غير صالح.")
    pdf_path = os.path.join(SAMPLE_POLICIES_DIR, tpl["filename"])
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="ملف PDF التجريبي غير موجود على الخادم.")
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    res = extract_rules_from_pdf(pdf_bytes)
    fallback_used = False
    model_used = res.get("model_used", "") if isinstance(res, dict) else ""
    if isinstance(res, dict) and res.get("ok") and (res.get("rules") or []):
        extracted = res.get("rules") or []
    else:
        extracted = list(tpl["fallback_rules"])
        fallback_used = True
        model_used = "structured_policy_fallback"

    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    existing = {r[0] for r in conn.execute("SELECT rule_text FROM agent_memory").fetchall()}
    conn.close()

    saved_rules = []
    for item in extracted:
        r_txt = (item.get("rule_text") or "").strip()
        if not r_txt or r_txt in existing:
            continue
        saved = insert_agent_memory_rule(
            r_txt,
            zone_name=item.get("zone_name") or "عام",
            source="pdf_import",
            rule_type=item.get("rule_type") or "hse_rule",
            action_on_violation=item.get("action_on_violation") or "telegram_escalate",
        )
        if saved:
            saved_rules.append(saved)
            existing.add(r_txt)

    mode_note = " (عبر القواعد المنظمة الجاهزة)" if fallback_used else ""
    msg = (
        f"تم استيراد {len(extracted)} بنود من «{tpl['title_ar']}» وحفظ {len(saved_rules)} بند جديد{mode_note}!"
        if saved_rules
        else f"تمت قراءة «{tpl['title_ar']}»{mode_note} — جميع البنود ({len(extracted)}) مضافة بالفعل في الكتالوج."
    )
    return JSONResponse({
        "status": "ok",
        "policy_key": pkey,
        "title_ar": tpl["title_ar"],
        "pdf_url": f"/sample_policies/{tpl['filename']}",
        "extracted_count": len(extracted),
        "saved_count": len(saved_rules),
        "rules": saved_rules,
        "model_used": model_used,
        "fallback_used": fallback_used,
        "message": msg,
    })

def _ensure_demo_rule(match_keywords, default_rule: dict, required_rule_type: str = "") -> int:
    rules_map = load_rulebook_map()
    for rid, r in sorted(rules_map.items()):
        if r.get("rule_type") == "exception":
            continue
        if required_rule_type and r.get("rule_type") != required_rule_type:
            continue
        txt_low = (r.get("rule_text") or "").lower()
        if any(kw.lower() in txt_low for kw in match_keywords):
            return int(rid)
    saved = insert_agent_memory_rule(
        default_rule["rule_text"],
        zone_name=default_rule.get("zone_name") or "عام",
        source="demo_scenario",
        rule_type=default_rule.get("rule_type") or "hse_rule",
        action_on_violation=default_rule.get("action_on_violation") or "telegram_escalate",
    )
    return int(saved["id"]) if saved and saved.get("id") is not None else 0

class DemoScenarioPayload(BaseModel):
    scenario_id: str

@app.post("/api/demo/load_scenario")
def load_demo_scenario_endpoint(payload: DemoScenarioPayload):
    sid = (payload.scenario_id or "").strip().lower()
    if sid not in ("hse", "theft", "fire"):
        raise HTTPException(status_code=400, detail="معرّف السيناريو التجريبي غير صالح.")

    if sid == "hse":
        video_name = "demo_hse.mp4"
        sim_time = "08:30"
        title_ar = "السلامة المهنية وممرات الرافعات (HSE / SOP)"
        r_forklift = _ensure_demo_rule(
            ["المسار المخصص للرافعات", "ممر الرافعات", "سير الأفراد أو وقوفهم"],
            {
                "rule_type": "sop_rule",
                "zone_name": "مسار الرافعات الشوكية",
                "rule_text": "يُحظر سير الأفراد أو وقوفهم داخل المسار المخصص للرافعات الشوكية أثناء حركتها أو تحميلها.",
                "action_on_violation": "telegram_escalate",
            },
        )
        r_ppe = _ensure_demo_rule(
            ["خوذة الأمان", "السترة العاكسة"],
            {
                "rule_type": "hse_rule",
                "zone_name": "صالات التخزين ومناطق التحميل",
                "rule_text": "يجب على جميع العاملين والفنيين ارتداء خوذة الأمان والسترة العاكسة عالية الوضوح طوال فترة التواجد داخل منطقة العمل.",
                "action_on_violation": "telegram_escalate",
            },
        )
        r_dist = _ensure_demo_rule(
            ["مسافة أمان", "شوكة الرافعة"],
            {
                "rule_type": "hse_rule",
                "zone_name": "مناطق عمل الرافعات الشوكية",
                "rule_text": "يجب الحفاظ على مسافة أمان لا تقل عن مترين بين أي عامل والرافعة الشوكية أثناء رفع أو إنزال الطبالي والكراتين.",
                "action_on_violation": "telegram_escalate",
            },
        )
        hse_rule_ids = [rid for rid in (r_forklift, r_ppe, r_dist) if rid > 0]
        zones_out = [
            {
                "zone_id": "Z_DEMO_HSE_1",
                "zone_name": "ممر الرافعات الرئيسي",
                "dwell_sec": 0.0,
                "schedule_mode": "always",
                "active_from": "22:00",
                "active_to": "06:00",
                "severity": "critical",
                "zone_mode": "restricted",
                "color": "#ef4444",
                "linked_rule_ids": hse_rule_ids,
                "escalation_action": "telegram_escalate",
                "max_people": 0,
                "policy_ar": "",
                "points": [
                    {"x": 0.102, "y": 0.175},
                    {"x": 0.148, "y": 0.175},
                    {"x": 0.285, "y": 0.485},
                    {"x": 0.365, "y": 0.835},
                    {"x": 0.205, "y": 0.835},
                    {"x": 0.132, "y": 0.525},
                ],
            },
            {
                "zone_id": "Z_DEMO_HSE_2",
                "zone_name": "بوابة التحميل وممر الرافعات",
                "dwell_sec": 0.0,
                "schedule_mode": "always",
                "active_from": "22:00",
                "active_to": "06:00",
                "severity": "critical",
                "zone_mode": "restricted",
                "color": "#f59e0b",
                "linked_rule_ids": hse_rule_ids,
                "escalation_action": "telegram_escalate",
                "max_people": 0,
                "policy_ar": "",
                "points": [
                    {"x": 0.258, "y": 0.445},
                    {"x": 0.495, "y": 0.405},
                    {"x": 0.592, "y": 0.515},
                    {"x": 0.322, "y": 0.602},
                ],
            },
        ]
    elif sid == "theft":
        video_name = "demo_theft.mp4"
        sim_time = "22:45"
        title_ar = "الأمن الليلي ومنع السرقة (SEC)"
        r_sec = _ensure_demo_rule(
            ["التسلل", "سرقة", "سحب ونقل أي كراتين", "نقل أي كراتين"],
            {
                "rule_type": "sec_rule",
                "zone_name": "المخازن والمناطق المحظورة",
                "rule_text": "يُمنع منعاً باتاً التسلل الليلي أو الدخول غير المصرح به أو سحب ونقل أي كراتين وبضائع داخل المخازن والمناطق المحظورة، ويُصنَّف ذلك كمحاولة سرقة أو اختراق أمني.",
                "action_on_violation": "telegram_escalate",
            },
            required_rule_type="sec_rule",
        )
        sec_rule_ids = [r_sec] if r_sec > 0 else []
        zones_out = [
            {
                "zone_id": "Z_DEMO_THEFT_1",
                "zone_name": "المخزن بالكامل (محظور بعد ساعات العمل)",
                "dwell_sec": 0.0,
                "schedule_mode": "always",
                "active_from": "22:00",
                "active_to": "06:00",
                "severity": "critical",
                "zone_mode": "restricted",
                "color": "#ef4444",
                "linked_rule_ids": sec_rule_ids,
                "escalation_action": "telegram_escalate",
                "max_people": 0,
                "policy_ar": "",
                "points": [
                    {"x": 0.01, "y": 0.01},
                    {"x": 0.99, "y": 0.01},
                    {"x": 0.99, "y": 0.99},
                    {"x": 0.01, "y": 0.99},
                ],
            }
        ]
    else:
        video_name = "demo_fire.mp4"
        sim_time = "14:00"
        title_ar = "الطوارئ والحريق التلقائي (Global 24/7 Life-Safety + IoT)"
        _ensure_demo_rule(
            ["حريق", "دخان", "لهب", "سقوط عامل", "تصادم"],
            {
                "rule_type": "hse_rule",
                "zone_name": "عام",
                "rule_text": "عند رصد أي حالة طوارئ حرجة داخل الموقع - مثل اشتعال حريق أو تصاعد دخان، أو سقوط عامل أو إغمائه، أو تصادم رافعة، أو سقوط حمولة ثقيلة - يتم إطلاق إنذار الإخلاء الصوتي وتفعيل بروتوكول الطوارئ IoT تلقائياً 24/7.",
                "action_on_violation": "telegram_escalate",
            },
        )
        zones_out = []

    cfg = load_zones_config()
    cfg["video_source"] = video_name
    cfg["sim_time"] = sim_time
    cfg["fire_drill"] = False
    cfg["auto_anomaly_detect"] = True
    cfg["weapon_detect_enabled"] = False
    cfg["zones"] = zones_out
    with open(ZONES_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    extract_reference_frame(video_name)
    ref_url = f"/test_videos/camera_reference.jpg?t={int(time.time() * 1000)}"
    return JSONResponse({
        "status": "ok",
        "scenario_id": sid,
        "title_ar": title_ar,
        "video_source": video_name,
        "sim_time": sim_time,
        "zones": zones_out,
        "ref_url": ref_url,
        "available_videos": list_available_videos(),
        "message": f"تم تحميل سيناريو «{title_ar}» ({video_name}) بنجاح.",
    })

def _clear_all_memory_rules_db():
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    rows = c.execute("SELECT ref_image_path FROM agent_memory").fetchall()
    c.execute("DELETE FROM agent_memory")
    deleted_cnt = c.rowcount if c.rowcount is not None and c.rowcount >= 0 else len(rows)
    conn.commit()
    conn.close()
    for row in rows:
        ref_rel = (row["ref_image_path"] or "").strip()
        if ref_rel.startswith("/memory_refs/"):
            ref_abs = os.path.join(MEMORY_REFS_DIR, os.path.basename(ref_rel))
            if os.path.exists(ref_abs):
                try:
                    os.remove(ref_abs)
                except OSError:
                    pass
    return JSONResponse({
        "status": "ok",
        "deleted_count": int(deleted_cnt),
        "count": 0,
        "message": "تم حذف جميع بنود الكتالوج والذاكرة بنجاح.",
    })

@app.delete("/api/memory")
def clear_all_memory_rules_delete():
    return _clear_all_memory_rules_db()

@app.post("/api/memory/clear")
def clear_all_memory_rules_post():
    return _clear_all_memory_rules_db()

@app.put("/api/memory/{rule_id}")
def update_memory_rule(rule_id: int, payload: MemoryCreatePayload):
    clean_text = (payload.rule_text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="نص القاعدة مطلوب.")
    r_type = normalize_rule_type(payload.rule_type, "exception")
    act_pol = normalize_action_policy(payload.action_on_violation, "telegram_escalate")
    z_name = (payload.zone_name or "").strip() or "عام"

    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    exists = c.execute("SELECT id FROM agent_memory WHERE id = ?", (rule_id,)).fetchone()
    if not exists:
        conn.close()
        raise HTTPException(status_code=404, detail="البند غير موجود في الكتالوج.")
    c.execute(
        """
        UPDATE agent_memory
        SET rule_text = ?, zone_name = ?, rule_type = ?, action_on_violation = ?
        WHERE id = ?
        """,
        (clean_text, z_name, r_type, act_pol, rule_id),
    )
    conn.commit()
    row = c.execute(
        "SELECT id, rule_text, zone_name, source, ref_image_path, rule_type, action_on_violation, created_at FROM agent_memory WHERE id = ?",
        (rule_id,),
    ).fetchone()
    conn.close()
    updated_rule = dict(row)
    updated_rule["rule_type"] = normalize_rule_type(updated_rule.get("rule_type"), "exception")
    updated_rule["action_on_violation"] = normalize_action_policy(updated_rule.get("action_on_violation"), "telegram_escalate")
    return JSONResponse({
        "status": "ok",
        "rule": updated_rule,
        "message": "تم حفظ تعديل البند بنجاح",
    })

@app.delete("/api/memory/{memory_id}")
def delete_memory_rule(memory_id: int):
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    row = c.execute("SELECT ref_image_path FROM agent_memory WHERE id = ?", (memory_id,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="القاعدة غير موجودة.")
    ref_rel = (row["ref_image_path"] or "").strip()
    c.execute("DELETE FROM agent_memory WHERE id = ?", (memory_id,))
    conn.commit()
    conn.close()
    if ref_rel.startswith("/memory_refs/"):
        ref_abs = os.path.join(MEMORY_REFS_DIR, os.path.basename(ref_rel))
        if os.path.exists(ref_abs):
            try:
                os.remove(ref_abs)
            except OSError:
                pass
    return JSONResponse({
        "status": "ok",
        "deleted_id": memory_id,
        "message": "تم حذف القاعدة من ذاكرة الوكيل."
    })

@app.post("/api/zones")
def save_zones(payload: MultiZonePayload):
    safe_video = os.path.basename(payload.video_source or "test_6_people.mp4") or "test_6_people.mp4"
    data = {
        "video_source": safe_video,
        "sim_time": payload.sim_time,
        "fire_drill": payload.fire_drill,
        "auto_anomaly_detect": payload.auto_anomaly_detect,
        "weapon_detect_enabled": payload.weapon_detect_enabled,
        "webcam_agent_enabled": payload.webcam_agent_enabled,
        "tamper_watchdog_enabled": payload.tamper_watchdog_enabled,
        "webhook_url": payload.webhook_url,
        "zones": serialize_zones(payload.zones)
    }
    with open(ZONES_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    run_video_analysis(safe_video)
    unified_z = compute_unified_incident_summary(
        DB_PATH,
        SCENE_INCIDENTS,
        FIRE_ALERT_STATUS,
        extra_dismissed=int(LAST_RUN_STATS.get("dismissed_ai_count") or 0),
        total_detected_persons=int(LAST_RUN_STATS.get("total_detected_count") or 0),
    )
    b_cnt = unified_z["counts"]["confirmed_count"]
    active_tot = unified_z["counts"]["active_total_count"]
    return JSONResponse({
        "status": "ok",
        "message": f"تم الفحص بنجاح ({safe_video})! إجمالي الحالات النشطة: ({active_tot}) — المؤكدة: ({b_cnt}).",
        "active_total_count": active_tot,
        "breach_count": b_cnt,
        "compliance_rate_pct": unified_z["counts"]["compliance_rate_pct"],
        "fire_alert": FIRE_ALERT_STATUS,
        "scene_incidents": SCENE_INCIDENTS,
        "ai_status": get_engine_ai_status(),
    })

@app.post("/api/zones/persist")
def persist_zones(payload: ZonesPersistPayload):
    cfg = load_zones_config()
    cfg["sim_time"] = payload.sim_time
    cfg["zones"] = serialize_zones(payload.zones)
    with open(ZONES_FILE, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return JSONResponse({"status": "ok", "count": len(cfg["zones"])})

def apply_incident_decision(
    source_type: str,
    item_id: str,
    decision: str,
    feedback_reason: str = "",
    zone_name: str = "عام",
    dispatch_on_approve: bool = True,
):
    if decision not in ("approve", "dismiss"):
        raise HTTPException(status_code=400, detail="قرار غير صالح.")
    if source_type not in ("person", "scene"):
        raise HTTPException(status_code=400, detail="نوع المصدر غير صالح.")

    if source_type == "scene":
        target_inc = None
        for inc in SCENE_INCIDENTS:
            if str(inc.get("id")) == str(item_id):
                target_inc = inc
                break
        if target_inc is None:
            raise HTTPException(status_code=404, detail="البلاغ غير موجود.")

        suspect_ids = [int(x) for x in target_inc.get("suspect_track_ids", []) if str(x).isdigit()]
        if decision == "approve":
            sent = bool(target_inc.get("telegram_sent"))
            if dispatch_on_approve:
                sent = dispatch_telegram_alert(
                    image_path=target_inc.get("snapshot", ""),
                    severity=target_inc.get("ai_severity") or "High",
                    incident_type_ar=target_inc.get("type") or "مخالفة لائحة السلامة مؤكدة",
                    arabic_summary=target_inc.get("ai_summary") or target_inc.get("details") or "",
                    recommended_action=target_inc.get("ai_action") or "التوجه فوراً للموقع وتطبيق الإجراء التصحيحي.",
                    time_sec=float(target_inc.get("time_sec") or 0.0),
                    camera_id=CAMERA_ID,
                    force=True,
                    violated_policy_ar=target_inc.get("violated_policy_ar") or "",
                    source_type="scene",
                    item_id=str(item_id),
                    zone_name=target_inc.get("zone_name") or "الموقع العام",
                    review_status="approved",
                )
            target_inc["review_status"] = "approved"
            target_inc["ai_is_threat"] = True
            target_inc["telegram_sent"] = bool(sent)
            if suspect_ids:
                conn = sqlite3.connect(DB_PATH, timeout=30.0)
                c = conn.cursor()
                for tid in suspect_ids:
                    c.execute(
                        "UPDATE person_events SET review_status='approved', ai_is_threat=1, zone_breach=1, telegram_sent=?, status_label=? WHERE track_id=?",
                        (1 if sent else 0, target_inc.get("type") or "مخالفة لائحة مؤكدة", tid),
                    )
                conn.commit()
                conn.close()
            return {
                "status": "ok",
                "review_status": "approved",
                "telegram_sent": bool(sent),
                "memory_saved": False,
                "message": "تم اعتماد المخالفة وإرسال البلاغ إلى تليجرام بنجاح!" if (sent and dispatch_on_approve) else "تم تأكيد وتصعيد المخالفة بنجاح!",
            }
        else:
            target_inc["review_status"] = "dismissed_human"
            target_inc["ai_is_threat"] = False
            if suspect_ids:
                conn = sqlite3.connect(DB_PATH, timeout=30.0)
                c = conn.cursor()
                for tid in suspect_ids:
                    c.execute(
                        "UPDATE person_events SET review_status='dismissed_human', ai_is_threat=0, zone_breach=0, status_label='بلاغ مستبعد (قرار المشرف)' WHERE track_id=?",
                        (tid,),
                    )
                conn.commit()
                conn.close()
            mem_saved = False
            reason = (feedback_reason or "").strip()
            if reason:
                z_lbl = (zone_name or "").strip() or target_inc.get("zone_name") or "عام"
                insert_agent_memory_rule(reason, zone_name=z_lbl, source="human_feedback")
                mem_saved = True
            return {
                "status": "ok",
                "review_status": "dismissed_human",
                "telegram_sent": False,
                "memory_saved": mem_saved,
                "message": "تم استبعاد البلاغ وحفظ القاعدة في ذاكرة الوكيل بنجاح!" if mem_saved else "تم استبعاد البلاغ وتوثيق الحالة كمطابقة.",
            }

    try:
        tid = int(item_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="معرّف الشخص غير صالح.")

    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    row = c.execute("SELECT * FROM person_events WHERE track_id = ?", (tid,)).fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="السجل غير موجود.")

    if decision == "approve":
        sent = bool(row["telegram_sent"])
        if dispatch_on_approve:
            sent = dispatch_telegram_alert(
                image_path=row["incident_snapshot"] or row["evidence_image"] or "",
                severity=row["ai_severity"] or "High",
                incident_type_ar=row["status_label"] or "مخالفة نطاق محظور",
                arabic_summary=row["ai_summary"] or row["evidence_notes"] or "",
                recommended_action=row["ai_action"] or "التوجه فوراً للموقع وتطبيق الإجراء التصحيحي.",
                time_sec=float(row["breach_time_sec"] or row["first_seen_sec"] or 0.0),
                camera_id=row["camera_id"] or CAMERA_ID,
                force=True,
                violated_policy_ar=row["violated_policy_ar"] or "",
                source_type="person",
                item_id=str(tid),
                zone_name=row["breached_zones"] or "عام",
                review_status="approved",
            )
        c.execute(
            "UPDATE person_events SET review_status='approved', ai_is_threat=1, zone_breach=1, telegram_sent=?, status_label='مخالفة لائحة مؤكدة (قرار المشرف)' WHERE track_id=?",
            (1 if sent else 0, tid),
        )
        conn.commit()
        conn.close()
        return {
            "status": "ok",
            "review_status": "approved",
            "telegram_sent": bool(sent),
            "memory_saved": False,
            "message": "تم اعتماد المخالفة وإرسال التقرير إلى تليجرام بنجاح!" if (sent and dispatch_on_approve) else "تم تأكيد المخالفة وتوثيقها في السجل!",
        }
    else:
        c.execute(
            "UPDATE person_events SET review_status='dismissed_human', ai_is_threat=0, zone_breach=0, status_label='بلاغ مستبعد (قرار المشرف)' WHERE track_id=?",
            (tid,),
        )
        conn.commit()
        conn.close()
        mem_saved = False
        reason = (feedback_reason or "").strip()
        if reason:
            z_lbl = (zone_name or "").strip() or (row["breached_zones"] or "عام")
            insert_agent_memory_rule(reason, zone_name=z_lbl, source="human_feedback")
            mem_saved = True
        return {
            "status": "ok",
            "review_status": "dismissed_human",
            "telegram_sent": False,
            "memory_saved": mem_saved,
            "message": "تم استبعاد البلاغ وحفظ السبب في ذاكرة الوكيل الذاتية!" if mem_saved else "تم استبعاد البلاغ وتسجيله كحالة مطابقة.",
        }

def handle_telegram_callback_action(action: str, source_type: str, item_id: str, actor_name: str = "المشرف") -> dict:
    try:
        if action == "confirm":
            res = apply_incident_decision(source_type, item_id, "approve", dispatch_on_approve=False)
            return {
                "status": "ok",
                "message": f"✅ تم تأكيد وتصعيد المخالفة (#{item_id}) بواسطة {actor_name}.\n{res.get('message', '')}",
            }
        if action == "dismiss":
            auto_reason = f"بلاغ مستبعد عبر تليجرام ({source_type} #{item_id}) بواسطة {actor_name}"
            if source_type == "scene":
                for inc in SCENE_INCIDENTS:
                    if str(inc.get("id")) == str(item_id):
                        inc_lbl = inc.get("type") or inc.get("incident_type_ar") or "بلاغ"
                        auto_reason = f"حالة آمنة مستبعدة عبر تليجرام بواسطة {actor_name}: {inc_lbl} عند {inc.get('time_sec', 0)}ث"
                        break
            elif source_type == "person" and str(item_id).isdigit():
                conn = sqlite3.connect(DB_PATH, timeout=15.0)
                conn.row_factory = sqlite3.Row
                r = conn.execute("SELECT status_label, clothing_color, breached_zones FROM person_events WHERE track_id = ?", (int(item_id),)).fetchone()
                conn.close()
                if r:
                    auto_reason = f"استثناء متعلّم عبر تليجرام بواسطة {actor_name}: الشخص #{item_id} ({r['clothing_color']}) غير مخالف ({r['status_label']})"
            apply_incident_decision(source_type, item_id, "dismiss", feedback_reason=auto_reason, dispatch_on_approve=False)
            return {
                "status": "ok",
                "message": f"❌ تم استبعاد البلاغ (#{item_id}) وحفظ الدرس في ذاكرة الوكيل.\n🧠 القاعدة المسجلة: {auto_reason}",
            }
        return {"status": "error", "message": "إجراء غير معروف."}
    except HTTPException as he:
        return {"status": "error", "message": f"⚠️ تعذر تنفيذ العملية: {he.detail}"}
    except Exception as e:
        return {"status": "error", "message": f"⚠️ خطأ غير متوقع: {type(e).__name__}"}

def _fmt_sec_span_ar(first_sec, last_sec) -> str:
    def _clk(val):
        s = max(0, int(round(float(val or 0.0))))
        return f"{s // 60}:{s % 60:02d}"
    t0 = float(first_sec or 0.0)
    t1 = float(last_sec if last_sec is not None else t0)
    if abs(t1 - t0) < 0.5:
        return f"عند الثانية {t0:.1f}ث ({_clk(t0)})"
    return f"من {t0:.1f}ث ({_clk(t0)}) إلى {t1:.1f}ث ({_clk(t1)})"

def _iot_status_ar_summary() -> str:
    iot = get_iot_state_snapshot()
    pa_txt = "مفعّلة الآن (بث صوتي للطوارئ)" if iot["pa_alarm_active"] else "في وضع الاستعداد"
    sup_map = {
        "standby": "في وضع الاستعداد (Standby)",
        "armed": "جاهزة للتشغيل — بانتظار تأكيد المشرف (Fail-Safe)",
        "activated": "مفعّلة الآن (تم إطلاق الإطفاء بموافقة المشرف)",
    }
    sup_txt = sup_map.get(iot["suppression_status"], iot["suppression_status"])
    return f"سماعات الطوارئ (PA): {pa_txt} | منظومة الإطفاء الآلي (IoT): {sup_txt}"

def build_incident_report_payload(source_type: str, item_id: str) -> dict:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    video_src = LAST_RUN_STATS.get("video_source") or load_zones_config().get("video_source") or CAMERA_ID
    iot_line = _iot_status_ar_summary()

    if source_type == "fire":
        t_sec = FIRE_ALERT_STATUS.get("first_sec") or 0.0
        sev_ar = SEVERITY_AR.get(FIRE_ALERT_STATUS.get("ai_severity") or "Critical", "حرجة")
        rev_ar = REVIEW_STATUS_AR.get(FIRE_ALERT_STATUS.get("review_status") or "auto_dispatched", "تصعيد تلقائي مؤكد")
        snap = (FIRE_ALERT_STATUS.get("snapshot") or "").strip()
        imgs = [snap] if snap else []
        title = "🚨 ملف توثيق حادث وطوارئ رسمي (جاهز للتحقيق) — SafeGuard HSE"
        txt = (
            f"{title}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"🆔 رقم البلاغ: #FIRE-01\n"
            f"🕒 التوقيت الدقيق للحادث: {_fmt_sec_span_ar(t_sec, t_sec)} | وقت التسجيل: {now_str}\n"
            f"📹 مصدر الكاميرا / الفيديو: {CAMERA_ID} / {video_src} | 📍 الموقع: الموقع العام\n"
            f"⚠️ التصنيف والخطورة: طوارئ حريق ودخان ({sev_ar})\n"
            f"🔍 التسلسل الزمني والوصف البصري الموثق (AI Forensic Summary):\n{FIRE_ALERT_STATUS.get('ai_summary') or 'تم رصد مؤشر حريق/دخان مؤكد في الموقع.'}\n"
            f"⚖️ الإجراء التصحيحي والتوصية: {FIRE_ALERT_STATUS.get('ai_action') or 'إخلاء الموقع وتأكيد منظومة الإطفاء.'}\n"
            f"🏭 إجراءات الطوارئ الميدانية (IoT): {iot_line}\n"
            f"📌 حالة المراجعة: {rev_ar}\n"
            f"🖼️ الأدلة المصورة المرفقة: {', '.join(imgs) if imgs else 'لا توجد لقطة مرفقة'}\n"
            f"━━━━━━━━━━━━━━━━━━━━"
        )
        return {"ok": True, "is_critical_emergency": True, "title": title, "report_text": txt, "evidence_images": imgs}

    if source_type == "scene":
        rules_map = load_rulebook_map()
        for inc_raw in SCENE_INCIDENTS:
            if str(inc_raw.get("id")) == str(item_id):
                inc = enrich_violation_record(inc_raw, rules_map, is_person=False)
                is_crit = bool(inc.get("is_critical_emergency")) or (inc.get("crime_category") in ("fire_smoke", "workplace_accident"))
                title = (
                    "🚨 ملف توثيق حادث وطوارئ رسمي (جاهز للتحقيق) — SafeGuard HSE"
                    if is_crit
                    else "📋 تقرير مخالفة سلامة وتشغيل — SafeGuard HSE"
                )
                sev_ar = SEVERITY_AR.get(inc.get("ai_severity") or "High", "عالية")
                rev_ar = REVIEW_STATUS_AR.get(inc.get("review_status") or "auto_dispatched", "قيد المتابعة")
                zone_lbl = inc.get("zone_name") or "الموقع العام"
                v_title = inc.get("violation_title") or inc.get("type") or "مخالفة سلامة وتشغيل"
                clauses_txt = " | ".join(
                    f"بند #{c['clause_id']}: {c['clause_text']}"
                    for c in (inc.get("violated_clauses") or [])
                )
                policy_lbl = clauses_txt or inc.get("violated_policy_ar") or v_title
                t0 = inc.get("first_seen_sec") if inc.get("first_seen_sec") is not None else (inc.get("time_sec") or 0.0)
                t1 = inc.get("last_seen_sec") if inc.get("last_seen_sec") is not None else t0
                imgs = [x for x in [inc.get("violator_crop"), inc.get("snapshot")] if x]
                txt = (
                    f"{title}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📌 نوع المخالفة: {v_title}\n"
                    f"🕒 التوقيت الدقيق للحادث: {_fmt_sec_span_ar(t0, t1)} | وقت التسجيل: {now_str}\n"
                    f"📹 مصدر الكاميرا / الفيديو: {CAMERA_ID} / {video_src} | 📍 الموقع: {zone_lbl}\n"
                    f"⚠️ مستوى الخطورة: {sev_ar} | 📜 البند المخالَف: {policy_lbl}\n"
                    f"👁️ الإثبات المرئي الموثق:\n{inc.get('visual_evidence') or inc.get('ai_summary') or inc.get('details')}\n"
                    f"⚖️ الإجراء التصحيحي: {inc.get('ai_action') or 'المتابعة الميدانية وتطبيق اشتراطات السلامة.'}\n"
                    f"🏭 إجراءات الطوارئ الميدانية (IoT): {iot_line}\n"
                    f"📌 حالة المراجعة: {rev_ar}\n"
                    f"🖼️ الأدلة المصورة المرفقة: {', '.join(imgs) if imgs else 'لا توجد لقطة مرفقة'}\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                return {"ok": True, "is_critical_emergency": is_crit, "title": title, "report_text": txt, "evidence_images": imgs}
        return {"ok": False, "is_critical_emergency": False, "title": "تنبيه", "report_text": "⚠️ لم يتم العثور على تفاصيل هذه المخالفة في الجلسة الحالية.", "evidence_images": []}

    if source_type == "person" and str(item_id).isdigit():
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
        conn.row_factory = sqlite3.Row
        r = conn.execute("SELECT * FROM person_events WHERE track_id = ?", (int(item_id),)).fetchone()
        conn.close()
        if not r:
            return {"ok": False, "is_critical_emergency": False, "title": "تنبيه", "report_text": "⚠️ لم يتم العثور على سجل هذا البلاغ.", "evidence_images": []}
        rules_map = load_rulebook_map()
        ev = enrich_violation_record(dict(r), rules_map, is_person=True)
        is_crit = bool(ev.get("is_critical_emergency"))
        title = (
            "🚨 ملف توثيق حادث وطوارئ رسمي (جاهز للتحقيق) — SafeGuard HSE"
            if is_crit
            else "📋 تقرير مخالفة سلامة وتشغيل — SafeGuard HSE"
        )
        sev_ar = SEVERITY_AR.get(ev.get("ai_severity") or "High", "عالية")
        rev_ar = REVIEW_STATUS_AR.get(ev.get("review_status") or "none", "قيد المتابعة")
        zone_lbl = ev.get("breached_zones") or "عام"
        v_title = ev.get("violation_title") or ev.get("status_label") or "مخالفة لائحة السلامة"
        clauses_txt = " | ".join(
            f"بند #{c['clause_id']}: {c['clause_text']}"
            for c in (ev.get("violated_clauses") or [])
        )
        policy_lbl = clauses_txt or ev.get("violated_policy_ar") or v_title
        t0 = ev.get("breach_time_sec") if ev.get("breach_time_sec") is not None else ev.get("first_seen_sec")
        t1 = ev.get("last_seen_sec") if ev.get("last_seen_sec") is not None else t0
        p_vid = (ev.get("video_source") or video_src)
        imgs = [x for x in [ev.get("evidence_image"), ev.get("incident_snapshot")] if x]
        txt = (
            f"{title}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"📌 نوع المخالفة: {v_title}\n"
            f"🕒 التوقيت الدقيق للحادث: {_fmt_sec_span_ar(t0, t1)} | وقت التسجيل: {now_str}\n"
            f"📹 مصدر الكاميرا / الفيديو: {ev.get('camera_id') or CAMERA_ID} / {p_vid} | 📍 الموقع: {zone_lbl}\n"
            f"⚠️ مستوى الخطورة: {sev_ar} | 📜 البند المخالَف: {policy_lbl}\n"
            f"👁️ الإثبات المرئي الموثق:\n{ev.get('visual_evidence') or ev.get('ai_summary') or ev.get('evidence_notes')}\n"
            f"⚖️ الإجراء التصحيحي: {ev.get('ai_action') or 'التحقق الميداني الفوري وتطبيق الإجراء التصحيحي.'}\n"
            f"🏭 إجراءات الطوارئ الميدانية (IoT): {iot_line}\n"
            f"📌 حالة المراجعة: {rev_ar}\n"
            f"🖼️ الأدلة المصورة المرفقة: {', '.join(imgs) if imgs else 'لا توجد لقطة مرفقة'}\n"
            f"━━━━━━━━━━━━━━━━━━━━"
        )
        return {"ok": True, "is_critical_emergency": is_crit, "title": title, "report_text": txt, "evidence_images": imgs}

    return {"ok": False, "is_critical_emergency": False, "title": "تنبيه", "report_text": "⚠️ معرّف التقرير غير صالح.", "evidence_images": []}

def build_formal_incident_report(source_type: str, item_id: str) -> str:
    return build_incident_report_payload(source_type, item_id)["report_text"]

@app.get("/api/incidents/report")
def get_incident_report_endpoint(source_type: str = Query(...), item_id: str = Query(...)):
    res = build_incident_report_payload(source_type, item_id)
    if not res.get("ok"):
        raise HTTPException(status_code=404, detail=res.get("report_text") or "غير موجود")
    return JSONResponse({
        "status": "ok",
        "is_critical_emergency": bool(res.get("is_critical_emergency")),
        "title": res.get("title") or "",
        "report_text": res.get("report_text") or "",
        "evidence_images": res.get("evidence_images") or [],
    })

def handle_telegram_query(q_text: str) -> dict:
    return investigate_security_db((q_text or "").strip(), DB_PATH, SCENE_INCIDENTS, FIRE_ALERT_STATUS)

@app.on_event("startup")
def _start_background_services():
    start_telegram_bot_polling(
        handle_telegram_callback_action,
        build_formal_incident_report,
        handle_telegram_query,
    )

@app.post("/api/incidents/review")
def review_incident(payload: IncidentReviewPayload):
    res = apply_incident_decision(
        payload.source_type,
        payload.item_id,
        payload.decision,
        feedback_reason=payload.feedback_reason,
        zone_name=payload.zone_name,
        dispatch_on_approve=True,
    )
    return JSONResponse(res)

@app.post("/api/test_telegram")
def test_telegram():
    test_img = REF_IMG_PATH if os.path.exists(REF_IMG_PATH) else ""
    if not test_img and os.path.exists(INCIDENTS_DIR):
        jpgs = [f for f in os.listdir(INCIDENTS_DIR) if f.lower().endswith(".jpg")]
        if jpgs:
            test_img = os.path.join(INCIDENTS_DIR, jpgs[0])
    sent = dispatch_telegram_alert(
        image_path=test_img,
        severity="High",
        incident_type_ar="اختبار اتصال لوحة متابعة السلامة والتشغيل (Telegram Test)",
        arabic_summary="هذه رسالة اختبار للتأكد من اتصال بوت متابعة السلامة التشغيلية بنجاح.",
        recommended_action="لا يلزم اتخاذ إجراء — الربط يعمل بنجاح.",
        time_sec=0.0,
        camera_id=CAMERA_ID,
        force=True,
        zone_name="نظام SafeGuard HSE",
        review_status="auto_dispatched",
    )
    return JSONResponse({
        "status": "ok" if sent else "error",
        "sent": sent,
        "message": "تم إرسال تنبيه الاختبار إلى تليجرام بنجاح!" if sent else "تعذر الإرسال إلى تليجرام. تأكد من إعدادات البوت في ملف .env."
    })

@app.get("/api/ask")
def ask_security_assistant(q: str = Query(...)):
    result = investigate_security_db(q.strip(), DB_PATH, SCENE_INCIDENTS, FIRE_ALERT_STATUS)
    return JSONResponse({
        "answer": result["answer"],
        "answer_ar": result["answer_ar"],
        "referenced_violation_ids": result["referenced_violation_ids"],
        "referenced_evidence": result["referenced_evidence"],
        "matched_track_ids": result["matched_track_ids"],
        "evidence_images": result["evidence_images"],
    })

HTML_PAGE = """<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>SafeGuard HSE | رقيب السلامة</title>
<style>
:root {
  --bg:#0b101b; --side:#0e1525; --card:#131a29; --panel:#192236;
  --accent:#5E4AF5; --accent-dark:#322699; --cyan:#38bdf8;
  --border:rgba(148,163,184,0.16); --txt:#f1f5f9; --muted:#94a3b8;
  --green:#10b981; --red:#ef4444; --amber:#f59e0b;
}
* { box-sizing:border-box; margin:0; padding:0; font-family:'Segoe UI',Tahoma,sans-serif; }
body { background:var(--bg); color:var(--txt); display:flex; height:100vh; overflow:hidden; }
.sidebar { width:260px; background:var(--side); border-left:1px solid var(--border); padding:20px 14px; display:flex; flex-direction:column; justify-content:space-between; flex-shrink:0; }
.nav-item { padding:11px 14px; border-radius:10px; cursor:pointer; margin-bottom:6px; border:1px solid transparent; transition:0.18s; font-size:0.88rem; display:flex; justify-content:space-between; align-items:center; color:#cbd5e1; }
.nav-item:hover { background:rgba(94,74,245,0.12); color:#fff; }
.nav-item.active { background:linear-gradient(135deg, rgba(94,74,245,0.28), rgba(50,38,153,0.28)); color:#fff; border-color:rgba(94,74,245,0.65); font-weight:600; }
.nav-badge { background:var(--panel); border:1px solid var(--border); color:#e2e8f0; border-radius:999px; padding:1px 8px; font-size:0.72rem; }
.main { flex:1; display:flex; flex-direction:column; overflow:hidden; }
.topbar { background:var(--side); border-bottom:1px solid var(--border); padding:11px 20px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
.pill { background:var(--card); border:1px solid var(--border); padding:5px 11px; border-radius:8px; display:inline-flex; align-items:center; gap:5px; margin-left:6px; font-size:0.8rem; color:#cbd5e1; }
.alarm-banner { background:rgba(239,68,68,0.18); border-bottom:1px solid var(--red); color:#fff; padding:10px 20px; display:none; justify-content:space-between; align-items:center; gap:10px; }
.content { flex:1; overflow-y:auto; padding:18px 20px; }
.tab { display:none; } .tab.active { display:block; }
.grid2 { display:grid; grid-template-columns:1.5fr 1fr; gap:18px; align-items:start; }
@media (max-width:1100px){ .grid2 { grid-template-columns:1fr; } }
.box { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:16px; }
.title { color:#f8fafc; font-weight:600; font-size:0.95rem; margin-bottom:12px; padding-bottom:10px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
.btn { background:linear-gradient(135deg, var(--accent), var(--accent-dark)); color:#fff; border:none; padding:9px 16px; border-radius:8px; font-weight:600; cursor:pointer; font-size:0.84rem; transition:0.15s; }
.btn:hover { opacity:0.92; }
.btn:disabled { opacity:0.55; cursor:not-allowed; }
.btn-red { background:var(--red); color:#fff; border:none; padding:8px 14px; border-radius:8px; font-weight:600; cursor:pointer; font-size:0.83rem; }
.btn-green { background:var(--green); color:#052e16; border:none; padding:8px 14px; border-radius:8px; font-weight:700; cursor:pointer; font-size:0.83rem; }
.btn-g { background:var(--panel); color:#e2e8f0; border:1px solid var(--border); padding:6px 12px; border-radius:7px; cursor:pointer; font-size:0.8rem; transition:0.15s; }
.btn-g:hover { border-color:var(--accent); color:#fff; }
.btn-g.active-tool { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:600; }
.btn-del { background:rgba(239,68,68,0.14); color:#fca5a5; border:1px solid rgba(239,68,68,0.4); padding:5px 10px; border-radius:6px; cursor:pointer; font-size:0.78rem; }
.btn-del:hover { background:rgba(239,68,68,0.25); color:#fff; }
.editor-wrap { position:relative; width:100%; border:1px solid var(--border); border-radius:10px; overflow:hidden; user-select:none; background:#050811; }
.editor-wrap img { width:100%; display:block; pointer-events:none; }
.editor-wrap svg { position:absolute; top:0; left:0; width:100%; height:100%; cursor:crosshair; }
.form-group { display:flex; flex-direction:column; gap:5px; font-size:0.81rem; }
.form-group label { color:#cbd5e1; font-weight:600; }
select, input[type=text], input[type=number], input[type=time], textarea {
  background:#0b101b; color:#f1f5f9; border:1px solid var(--border);
  padding:8px 10px; border-radius:8px; font-size:0.84rem; outline:none;
}
select:focus, input[type=text]:focus, input[type=number]:focus, textarea:focus { border-color:var(--accent); }
textarea { resize:vertical; line-height:1.5; }
.zone-item { background:var(--panel); border:1px solid var(--border); border-radius:9px; padding:10px 12px; margin-bottom:8px; display:flex; flex-direction:column; gap:8px; }
.zone-item-head { display:flex; justify-content:space-between; align-items:flex-start; gap:10px; width:100%; }
.zone-rules-toggle { background:rgba(56,189,248,0.12); color:#7dd3fc; border:1px solid rgba(56,189,248,0.38); padding:2px 8px; border-radius:999px; font-size:0.70rem; font-weight:600; cursor:pointer; display:inline-flex; align-items:center; gap:4px; transition:0.15s; }
.zone-rules-toggle:hover, .zone-rules-toggle.is-open { background:rgba(56,189,248,0.22); border-color:rgba(56,189,248,0.68); color:#e0f2fe; }
.zone-actions-row { display:flex; gap:5px; align-items:center; flex-wrap:wrap; flex-shrink:0; }
.btn-zone-rules { background:rgba(56,189,248,0.12); color:#7dd3fc; border:1px solid rgba(56,189,248,0.45); padding:4px 9px; border-radius:6px; cursor:pointer; font-size:0.72rem; font-weight:600; display:inline-flex; align-items:center; gap:4px; transition:0.15s; white-space:nowrap; }
.btn-zone-rules:hover, .btn-zone-rules.is-open { background:rgba(56,189,248,0.24); border-color:rgba(56,189,248,0.8); color:#fff; }
.zone-arrow { font-size:0.86rem; line-height:1; display:inline-block; }
.zone-rules-drawer { background:#0b101b; border:1px solid var(--border); border-radius:8px; padding:9px 10px; display:flex; flex-direction:column; gap:8px; width:100%; }
.zone-rules-scroll { max-height:185px; overflow-y:auto; display:flex; flex-direction:column; gap:5px; padding-left:2px; }
.zone-rule-row { display:flex; align-items:flex-start; gap:8px; background:var(--panel); border:1px solid var(--border); border-radius:7px; padding:6px 8px; cursor:pointer; font-size:0.76rem; line-height:1.45; }
.zone-rule-row:hover { border-color:var(--accent); }
.zone-rule-row.is-linked { border-color:rgba(56,189,248,0.45); background:rgba(56,189,248,0.08); }
.zone-props { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; display:flex; flex-direction:column; gap:12px; }
.type-cards { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; }
@media (max-width:720px){ .type-cards { grid-template-columns:1fr; } }
.type-card { background:#0b101b; border:1px solid var(--border); border-radius:9px; padding:9px 10px; cursor:pointer; transition:0.15s; text-align:right; }
.type-card:hover { border-color:rgba(94,74,245,0.55); }
.type-card.tc-blue.selected { border-color:#3b82f6; background:rgba(59,130,246,0.16); }
.type-card.tc-red.selected { border-color:#ef4444; background:rgba(239,68,68,0.14); }
.type-card.tc-amber.selected { border-color:#f59e0b; background:rgba(245,158,11,0.14); }
.color-swatches { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.color-swatch { width:26px; height:26px; border-radius:999px; border:2px solid rgba(255,255,255,0.22); cursor:pointer; transition:0.14s; padding:0; }
.color-swatch:hover { transform:scale(1.08); }
.color-swatch.active { border-color:#fff; box-shadow:0 0 0 2px var(--accent); transform:scale(1.1); }
.rule-pick-list { max-height:155px; overflow-y:auto; display:flex; flex-direction:column; gap:6px; background:#0b101b; border:1px solid var(--border); border-radius:8px; padding:8px; }
.rule-pick-item { display:flex; align-items:flex-start; gap:8px; background:var(--panel); border:1px solid var(--border); border-radius:7px; padding:6px 8px; cursor:pointer; font-size:0.77rem; line-height:1.45; }
.rule-pick-item:hover { border-color:var(--accent); }
#memEditorForm { transition: all 0.2s ease; }
#memEditorForm.mem-spotlight-box { position:relative; z-index:40; border-color:var(--accent) !important; box-shadow:0 0 0 2px rgba(94,74,245,0.65), 0 18px 44px rgba(0,0,0,0.72); background:#131c31 !important; }
.mem-dimmed { opacity:0.22; filter:blur(1.4px); pointer-events:none; user-select:none; transition:opacity 0.2s ease, filter 0.2s ease; }
.chip-row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
.chip { background:#0b101b; color:#cbd5e1; border:1px solid var(--border); padding:5px 11px; border-radius:999px; cursor:pointer; font-size:0.78rem; transition:0.15s; }
.chip:hover { border-color:var(--accent); color:#fff; }
.chip.active-chip { background:#f59e0b; color:#000; border-color:#f59e0b; font-weight:bold; }
.sched-toggle { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(195px, 1fr)); gap:12px; margin-bottom:16px; }
.kpi-card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
.kpi-label { color:var(--muted); font-size:0.78rem; margin-bottom:4px; }
.kpi-val { font-size:1.35rem; font-weight:700; color:#f8fafc; }
.cards { display:grid; grid-template-columns:repeat(auto-fill, minmax(265px, 1fr)); gap:14px; }
.ecard { background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; height:100%; }
.ecard.breach { border-color:rgba(239,68,68,0.75); }
.ecard img { width:100%; height:190px; object-fit:contain; background:#050811; cursor:zoom-in; }
.ev-split { display:grid; grid-template-columns:1fr 1.45fr; gap:6px; background:#050811; padding:6px; border-bottom:1px solid var(--border); }
.ev-split-col { display:flex; flex-direction:column; gap:3px; text-align:center; }
.ev-split-col img { width:100%; height:155px; object-fit:contain; border-radius:6px; background:#0b101b; cursor:zoom-in; border:1px solid rgba(148,163,184,0.18); }
.ev-split-lbl { font-size:0.7rem; color:#cbd5e1; font-weight:600; }
.vcard-body { padding:12px; font-size:0.81rem; flex:1; display:flex; flex-direction:column; gap:7px; }
.vcard-title { font-size:0.93rem; font-weight:700; line-height:1.45; }
.clause-wrap { display:flex; flex-direction:column; gap:5px; background:rgba(94,74,245,0.09); border:1px solid rgba(139,92,246,0.3); border-radius:8px; padding:6px 8px; }
.clause-badge-row { display:flex; align-items:center; justify-content:space-between; gap:6px; flex-wrap:nowrap; }
.clause-primary-slot { flex:1; min-width:0; display:flex; align-items:center; gap:5px; }
.clause-pill-main { margin:0; max-width:100%; border-color:rgba(139,92,246,0.45); color:#ddd6fe; background:rgba(94,74,245,0.14); font-size:0.72rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; display:inline-block; vertical-align:middle; }
.clause-chip { font-size:0.74rem; color:#ddd6fe; font-weight:600; line-height:1.4; }
.clause-toggle-btn { background:rgba(15,23,42,0.85); color:#c4b5fd; border:1px solid rgba(139,92,246,0.45); border-radius:6px; padding:2px 8px; font-size:0.71rem; font-weight:600; cursor:pointer; width:auto; flex-shrink:0; }
.clause-toggle-btn:hover { background:rgba(94,74,245,0.22); color:#fff; }
.clause-full-box { display:none; font-size:0.75rem; color:#e2e8f0; background:#090e19; border:1px solid var(--border); border-radius:6px; padding:6px 8px; line-height:1.55; }
.vcard-meta-line { font-size:0.76rem; color:#93c5fd; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.vcard-ev-line { font-size:0.8rem; color:var(--txt); line-height:1.5; }
.vcard-act-line { font-size:0.77rem; color:var(--cyan); line-height:1.45; }
.iot-logs-details { margin-top:4px; }
.iot-logs-details summary { display:inline-flex; align-items:center; gap:6px; cursor:pointer; background:#0b101b; border:1px solid var(--border); color:#cbd5e1; padding:6px 12px; border-radius:8px; font-size:0.78rem; font-weight:600; list-style:none; user-select:none; }
.iot-logs-details summary::-webkit-details-marker { display:none; }
.iot-logs-details summary:hover { border-color:var(--cyan); color:#fff; }
.iot-logs-details[open] summary { border-color:var(--cyan); color:var(--cyan); margin-bottom:8px; }
.info-tip { position:relative; display:inline-flex; align-items:center; justify-content:center; width:16px; height:16px; border-radius:50%; background:rgba(56,189,248,0.18); border:1px solid rgba(56,189,248,0.5); color:#7dd3fc; font-size:0.68rem; font-weight:700; cursor:help; margin-right:4px; vertical-align:middle; }
.info-tip::after { content:attr(data-tip); position:absolute; bottom:calc(100% + 8px); left:50%; transform:translateX(-50%); min-width:230px; max-width:290px; white-space:normal; background:#090e19; color:#e2e8f0; border:1px solid rgba(56,189,248,0.55); border-radius:8px; padding:8px 10px; font-size:0.73rem; font-weight:500; line-height:1.55; box-shadow:0 10px 28px rgba(0,0,0,0.65); opacity:0; visibility:hidden; pointer-events:none; transition:0.15s ease; z-index:200; text-align:right; }
.info-tip:hover::after, .info-tip:focus::after { opacity:1; visibility:visible; }
.lightbox { position:fixed; inset:0; background:rgba(3,7,18,0.88); z-index:10000; display:none; justify-content:center; align-items:center; padding:24px; }
.lightbox-inner { max-width:92vw; max-height:90vh; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px; display:flex; flex-direction:column; gap:8px; align-items:center; }
.lightbox-inner img { max-width:88vw; max-height:78vh; object-fit:contain; border-radius:8px; background:#000; }
.mem-card { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; display:flex; justify-content:space-between; align-items:flex-start; gap:12px; margin-bottom:10px; }
.chat-shell { height:calc(100vh - 155px); min-height:460px; display:flex; flex-direction:column; background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
.chat-header { background:var(--side); border-bottom:1px solid var(--border); padding:12px 16px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }
.chat-messages { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:12px; background:#090e19; }
.msg-row { display:flex; width:100%; }
.msg-row.user { justify-content:flex-start; }
.msg-row.ai { justify-content:flex-end; }
.msg-bubble { max-width:78%; padding:11px 14px; border-radius:14px; line-height:1.75; font-size:0.88rem; word-wrap:break-word; }
.msg-bubble.user { background:linear-gradient(135deg, var(--accent), var(--accent-dark)); color:#fff; border-top-right-radius:4px; white-space:pre-line; }
.msg-bubble.ai { background:var(--panel); border:1px solid var(--border); color:var(--txt); border-top-left-radius:4px; white-space:normal; }
.msg-bubble.ai p { margin:0 0 8px 0; }
.msg-bubble.ai p:last-child { margin-bottom:0; }
.msg-bubble.ai h1, .msg-bubble.ai h2, .msg-bubble.ai h3, .msg-bubble.ai h4 { color:#f8fafc; font-size:0.94rem; font-weight:700; margin:6px 0 6px 0; }
.msg-bubble.ai ul, .msg-bubble.ai ol { margin:6px 0 8px 0; padding-right:20px; }
.msg-bubble.ai li { margin-bottom:5px; line-height:1.7; }
.msg-bubble.ai li > ul, .msg-bubble.ai li > ol { margin-top:4px; margin-bottom:2px; }
.msg-bubble.ai strong { color:#f8fafc; font-weight:700; }
.msg-bubble.ai code { background:rgba(56,189,248,0.12); color:var(--cyan); padding:1px 6px; border-radius:5px; font-size:0.81rem; }
.msg-bubble.ai .vid-chip { display:inline-block; background:rgba(94,74,245,0.18); color:#c4b5fd; border:1px solid rgba(139,92,246,0.4); border-radius:6px; padding:0 6px; font-size:0.81rem; font-weight:700; }
.msg-time { font-size:0.7rem; color:rgba(241,245,249,0.58); margin-top:6px; text-align:left; }
.chat-evidence { display:flex; gap:8px; flex-wrap:wrap; margin-top:10px; }
.chat-thumb-card { background:#0b101b; border:1px solid var(--border); border-radius:8px; overflow:hidden; width:124px; text-decoration:none; color:var(--cyan); transition:0.15s; }
.chat-thumb-card:hover { border-color:var(--accent); transform:translateY(-1px); }
.chat-thumb { width:124px; height:86px; object-fit:cover; background:#000; display:block; }
.chat-footer { background:var(--side); border-top:1px solid var(--border); padding:12px 14px; display:flex; flex-direction:column; gap:8px; }
@keyframes pulseDot { 0%, 100% { opacity:0.35; } 50% { opacity:1; } }
.typing-bubble { display:inline-flex; align-items:center; gap:8px; animation:pulseDot 1.2s infinite ease-in-out; color:var(--cyan); }
.top-status-btn { background:var(--panel); border:1px solid var(--border); color:#cbd5e1; padding:5px 12px; border-radius:999px; font-size:0.78rem; font-weight:600; display:inline-flex; align-items:center; gap:7px; cursor:pointer; transition:0.15s; }
.top-status-btn:hover { border-color:rgba(148,163,184,0.45); color:#f8fafc; }
.status-dot { width:7px; height:7px; border-radius:50%; display:inline-block; background:#10b981; flex-shrink:0; }
.settings-grid { display:grid; grid-template-columns:1fr; gap:16px; }
.settings-toggle-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:10px; margin-bottom:14px; }
.settings-toggle { cursor:pointer; background:var(--panel); border:1px solid var(--border); padding:10px 12px; border-radius:8px; color:#e2e8f0; display:flex; align-items:center; gap:8px; font-size:0.82rem; transition:0.15s; }
.settings-toggle:hover { border-color:rgba(148,163,184,0.4); }
.btn-demo { background:rgba(245,158,11,0.18); color:#fef3c7; border:1px solid rgba(245,158,11,0.72); border-radius:8px; padding:7px 14px; font-size:0.83rem; font-weight:700; cursor:pointer; transition:0.15s; width:auto; }
.btn-demo:hover { background:rgba(245,158,11,0.3); border-color:#fbbf24; color:#fff; }
.demo-hub-panel { background:var(--panel); border:1px solid rgba(56,189,248,0.32); border-radius:10px; padding:12px; margin-bottom:12px; }
.demo-hub-head { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; font-size:0.86rem; font-weight:700; color:#e0f2fe; }
.demo-guide-bar { display:flex; justify-content:space-between; align-items:center; gap:10px; background:rgba(15,23,42,0.85); border:1px solid rgba(94,74,245,0.35); border-radius:8px; padding:7px 10px; margin-bottom:10px; font-size:0.76rem; color:#cbd5e1; line-height:1.5; }
.demo-guide-close { background:transparent; border:1px solid var(--border); color:var(--muted); border-radius:6px; padding:1px 7px; font-size:0.75rem; cursor:pointer; width:auto; flex-shrink:0; }
.demo-guide-close:hover { color:#fff; border-color:#94a3b8; }
.demo-cards-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(215px, 1fr)); gap:9px; }
.demo-card { background:#0b101b; border:1px solid var(--border); border-radius:9px; padding:10px 11px; display:flex; flex-direction:column; gap:7px; }
.demo-card:hover { border-color:rgba(148,163,184,0.45); }
.demo-card-head { display:flex; justify-content:space-between; align-items:flex-start; gap:6px; font-size:0.82rem; font-weight:700; color:#f8fafc; line-height:1.4; }
.demo-tag { font-size:0.68rem; font-weight:700; padding:2px 7px; border-radius:999px; white-space:nowrap; direction:ltr; }
.demo-tag-hse { background:rgba(14,165,233,0.16); color:#7dd3fc; border:1px solid rgba(14,165,233,0.4); }
.demo-tag-sec { background:rgba(245,158,11,0.15); color:#fde68a; border:1px solid rgba(245,158,11,0.4); }
.demo-tag-fire { background:rgba(239,68,68,0.15); color:#fca5a5; border:1px solid rgba(239,68,68,0.4); }
.demo-card-desc { font-size:0.74rem; color:var(--muted); line-height:1.5; flex:1; }
.demo-card-actions { display:flex; gap:6px; flex-wrap:wrap; margin-top:2px; }
.demo-card-actions button { flex:1; min-width:110px; padding:6px 8px; font-size:0.74rem; }
.sample-pdf-bar { background:rgba(245,158,11,0.09); border:1px solid rgba(245,158,11,0.52); border-right:4px solid #f59e0b; border-radius:10px; padding:12px 14px; margin-bottom:14px; }
.sample-pdf-title { font-size:0.84rem; font-weight:700; color:#fef3c7; margin-bottom:9px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }
.sample-pdf-badge { background:rgba(245,158,11,0.2); color:#fde68a; border:1px solid rgba(245,158,11,0.55); border-radius:999px; padding:2px 9px; font-size:0.71rem; font-weight:700; }
.sample-pdf-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(235px, 1fr)); gap:8px; }
.sample-pdf-item { background:#0b101b; border:1px solid var(--border); border-radius:8px; padding:9px 10px; display:flex; flex-direction:column; gap:6px; }
.sample-pdf-item-title { font-size:0.78rem; font-weight:700; color:#f1f5f9; }
.sample-pdf-item-acts { display:flex; gap:8px; align-items:center; justify-content:space-between; flex-wrap:wrap; }
.sample-pdf-link { color:var(--cyan); font-size:0.73rem; text-decoration:none; border-bottom:1px dashed rgba(56,189,248,0.45); }
.sample-pdf-link:hover { color:#fff; border-bottom-color:#fff; }
</style>
</head>
<body>
<aside class="sidebar">
  <div>
    <h2 style="color:#fff; font-size:1.08rem; margin-bottom:4px;">SafeGuard HSE — رقيب السلامة</h2>
    <p style="color:var(--muted); font-size:0.74rem; margin-bottom:18px;">وكيل امتثال السلامة المهنية والتشغيل للمصانع والمخازن</p>
    <div class="nav-item active" onclick="openTab('t-monitor', this)"><span>1. المراقبة واللوائح</span></div>
    <div class="nav-item" onclick="openTab('t-incidents', this)"><span>2. سجل المخالفات والمراجعة</span><span id="navPendingBadge" class="nav-badge" style="display:none;">0</span></div>
    <div class="nav-item" onclick="openTab('t-memory', this)"><span>3. كتالوج القوانين والذاكرة</span><span id="navMemBadge" class="nav-badge">0</span></div>
    <div class="nav-item" onclick="openTab('t-chat', this)"><span>4. مساعد مراجعة المخالفات (HSE)</span></div>
    <div class="nav-item" id="navSettingsBtn" onclick="openTab('t-settings', this)"><span>5. إعدادات النظام</span></div>
  </div>
  <div style="background:var(--card); padding:12px; border-radius:10px; border:1px solid var(--border); font-size:0.75rem; line-height:1.75; color:#cbd5e1;">
    <div style="color:var(--green); font-weight:600; margin-bottom:4px;">● تخزين بالأحداث فقط (Event-Driven)</div>
    <div>✓ تدقيق الخوذة والفيست وإجراءات SOP</div>
    <div>✓ ذاكرة بصرية ونصية تتعلّم من المشرف</div>
    <div>✓ تقارير سلامة ثنائية الاتجاه على تليجرام</div>
  </div>
</aside>

<div class="main">
  <div id="alarmBanner" class="alarm-banner">
    <div>
      <strong id="alarmTitle" style="font-size:0.94rem;">🚨 طوارئ وحادث عمل حرج!</strong>
      <div id="alarmDesc" style="font-size:0.8rem; color:#fecaca;">تم توثيق حالة الطوارئ الحرجة بالوقت واللقطات في ملف التحقيق الرسمي وتفعيل بروتوكول IoT.</div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap;">
      <button type="button" class="btn-red" onclick="toggleSirenSound()" id="sirenBtn">تشغيل صوت التنبيه</button>
      <button type="button" class="btn-g" onclick="stopSirenSound()">كتم الصوت</button>
      <button type="button" class="btn-green" onclick="acknowledgeAndResetEmergency()">إسكات وإنهاء حالة الطوارئ</button>
    </div>
  </div>

  <div class="topbar">
    <div>
      <span class="pill">إجمالي الحالات: <strong id="topTotalActiveCnt" style="color:var(--cyan);">0</strong></span>
      <span class="pill">مخالفات مؤكدة: <strong id="brCnt" style="color:#f87171;">0</strong></span>
      <span class="pill">بانتظار المراجعة: <strong id="topPendingCnt" style="color:var(--amber);">0</strong></span>
      <span class="pill">نسبة الالتزام: <strong id="topCompliancePct" style="color:var(--green);">100%</strong><span class="info-tip" tabindex="0" data-tip="تُحسب نسبة الالتزام كالتالي: 100% − (المخالفات المؤكدة ÷ إجمالي المرصودين). عند وجود 0 مخالفات مؤكدة تكون نسبة الالتزام 100%، ولا تُخصم الحالات قيد المراجعة إلا بعد تأكيدها.">ⓘ</span></span>
      <span class="pill">توفير التخزين: <strong id="topSavedPct" style="color:var(--green);">0%</strong></span>
      <span class="pill">بنود الكتالوج: <strong id="topMemCnt" style="color:var(--cyan);">0</strong></span>
    </div>
    <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
      <button type="button" id="topEnginesStatusBtn" class="top-status-btn" onclick="openSystemSettingsTab()" title="الانتقال إلى إعدادات محركات الذكاء الاصطناعي">
        <span id="topEnginesDot" class="status-dot"></span>
        <span id="topEnginesTxt">المحركات نشطة</span>
      </button>
      <button type="button" id="topIotStatusBtn" class="top-status-btn" onclick="openSystemSettingsTab()" title="الانتقال إلى إعدادات أنظمة الطوارئ IoT/PLC">
        <span id="topIotDot" class="status-dot"></span>
        <span id="topIotTxt">IoT جاهز</span>
      </button>
    </div>
  </div>

  <div class="content">
    <!-- Tab 1: Monitoring & Policies -->
    <div id="t-monitor" class="tab active">
      <div id="quotaBanner1" style="display:none; background:rgba(245,158,11,0.14); border:1px solid rgba(245,158,11,0.45); border-right:4px solid #f59e0b; color:#fde68a; padding:10px 14px; border-radius:8px; margin-bottom:12px; font-size:0.83rem;"></div>
      <div class="grid2">
        <div>
          <div class="box">
            <div class="title">
              <span>مصدر الفيديو والعرض</span>
              <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
                <button type="button" id="openDemoHubBtn" class="btn-demo" onclick="toggleDemoHubPanel()">جرّب النظام الآن (3 سيناريوهات) <span id="demoHubArrow" style="display:inline-block; margin-right:4px; font-size:0.88rem;">▾</span></button>
                <select id="vidSel" onchange="onVideoSourceChange()"></select>
                <input type="file" id="vidUploadInp" accept=".mp4,.avi,.mov,.mkv" style="display:none" onchange="uploadSelectedVideo()">
                <button type="button" id="uploadBtn" class="btn-green" onclick="document.getElementById('vidUploadInp').click()">رفع فيديو</button>
                <button type="button" class="btn-g" onclick="loadData()">تحديث</button>
              </div>
            </div>

            <div id="demoHubPanel" class="demo-hub-panel" style="display:none;">
              <div class="demo-hub-head">
                <span>مركز التجربة السريعة — سيناريوهات كاميرات جاهزة</span>
                <button type="button" class="demo-guide-close" onclick="toggleDemoHubPanel(false)">إغلاق</button>
              </div>
              <div id="demoQuickGuideBar" class="demo-guide-bar">
                <span>1. اختر سيناريو كاميرا مصنع ← 2. عدّل أو ارسم منطقة (اختياري) ← 3. فعّل المراقبة وجرّب الشات بوت والطوارئ</span>
                <button type="button" class="demo-guide-close" onclick="dismissDemoGuide()" title="إخفاء الشريط الإرشادي">×</button>
              </div>
              <div class="demo-cards-grid">
                <div class="demo-card">
                  <div class="demo-card-head">
                    <span>1. السلامة المهنية وممرات الرافعات</span>
                    <span class="demo-tag demo-tag-hse">HSE / SOP</span>
                  </div>
                  <div class="demo-card-desc">كاميرا مستودع بمناطق ممر الرافعات مربوطة ببنود السلامة المهنية والسترة والخوذة (<code>demo_hse.mp4</code>).</div>
                  <div class="demo-card-actions">
                    <button type="button" class="btn-demo-act btn-green" onclick="loadDemoScenario('hse', true)">تشغيل المراقبة فوراً</button>
                    <button type="button" class="btn-demo-act btn-g" onclick="loadDemoScenario('hse', false)">تخصيص المناطق أولاً</button>
                  </div>
                </div>
                <div class="demo-card">
                  <div class="demo-card-head">
                    <span>2. الأمن الليلي ومنع السرقة</span>
                    <span class="demo-tag demo-tag-sec">SEC</span>
                  </div>
                  <div class="demo-card-desc">منطقة تخزين محظورة مربوطة ببند [SEC] منع التسلل وسرقة البضائع بدون تفعيل مخالفات خوذة عشوائية (<code>demo_theft.mp4</code>).</div>
                  <div class="demo-card-actions">
                    <button type="button" class="btn-demo-act btn-green" onclick="loadDemoScenario('theft', true)">تشغيل المراقبة فوراً</button>
                    <button type="button" class="btn-demo-act btn-g" onclick="loadDemoScenario('theft', false)">تخصيص المناطق أولاً</button>
                  </div>
                </div>
                <div class="demo-card">
                  <div class="demo-card-head">
                    <span>3. الطوارئ والحريق التلقائي</span>
                    <span class="demo-tag demo-tag-fire">Global 24/7 + IoT</span>
                  </div>
                  <div class="demo-card-desc">بدون أي مناطق مرسومة: يختبر طبقة حماية الأرواح الشاملة 24/7 وتفعيل إنذار الحريق وIoT تلقائياً (<code>demo_fire.mp4</code>).</div>
                  <div class="demo-card-actions">
                    <button type="button" class="btn-demo-act btn-green" onclick="loadDemoScenario('fire', true)">تشغيل المراقبة فوراً</button>
                    <button type="button" class="btn-demo-act btn-g" onclick="loadDemoScenario('fire', false)">تخصيص المناطق أولاً</button>
                  </div>
                </div>
              </div>
            </div>

            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
              <div style="display:flex; gap:6px; flex-wrap:wrap;">
                <button type="button" id="viewDrawBtn" class="btn-g active-tool" onclick="setMonitorView('draw')">رسم المناطق</button>
                <button type="button" id="viewRecordedBtn" class="btn-g" onclick="setMonitorView('recorded')">مشاهدة التحليل المباشر</button>
                <button type="button" id="viewWebcamBtn" class="btn-g" onclick="setMonitorView('webcam')">الكاميرا المباشرة (Webcam)</button>
              </div>
              <span id="draftInfo" style="color:var(--cyan); font-size:0.8rem; font-weight:600;">مضلع حر — 0 نقاط</span>
            </div>

            <div id="drawStage">
              <div id="zoneCanvasModeBanner" style="display:none; background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.5); border-radius:8px; padding:7px 10px; margin-bottom:8px; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; font-size:0.79rem; color:#e0f2fe;">
                <span id="zoneCanvasModeText"></span>
                <button type="button" class="btn-del" style="padding:3px 9px; font-size:0.74rem;" onclick="cancelZoneCanvasMode()">إلغاء</button>
              </div>
              <div style="background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:8px 10px; margin-bottom:10px; display:flex; gap:6px; flex-wrap:wrap; align-items:center;">
                <button type="button" id="toolPoly" class="btn-g active-tool" onclick="setDrawTool('polygon')">مضلع</button>
                <button type="button" id="toolRect" class="btn-g" onclick="setDrawTool('rect')">مستطيل</button>
                <button type="button" id="toolCircle" class="btn-g" onclick="setDrawTool('circle')">دائرة</button>
                <button type="button" id="finishZoneTopBtn" class="btn-green" style="padding:6px 12px; font-size:0.8rem;" onclick="finishZone()">إنهاء المنطقة</button>
                <button type="button" class="btn-g" onclick="undoDraftPoint()">تراجع</button>
                <button type="button" class="btn-del" onclick="clearDraftZone()">مسح الرسم</button>
                <button type="button" class="btn-del" onclick="clearAllZones()">مسح كل المناطق</button>
              </div>
              <div class="editor-wrap">
                <img id="refImg" src="/test_videos/camera_reference.jpg" alt="Camera Reference">
                <svg id="zoneSvg" viewBox="0 0 1000 1000" preserveAspectRatio="none"></svg>
              </div>
            </div>

            <div id="streamStage" style="display:none;">
              <div id="liveSourceBar" style="display:none; background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:8px 10px; margin-bottom:10px; gap:8px; align-items:center; flex-wrap:wrap;">
                <span style="color:var(--muted); font-size:0.78rem; font-weight:600;">مصدر البث الحي:</span>
                <input type="text" id="liveStreamSource" value="0" dir="ltr" style="flex:1; min-width:220px;" placeholder="0 أو http://192.168.1.x:4747/video أو rtsp://..." onkeydown="if(event.key==='Enter'){connectLiveStream();}">
                <button type="button" class="btn-green" style="padding:6px 12px; font-size:0.8rem;" onclick="connectLiveStream()">اتصال بالبث</button>
                <button type="button" id="captureLiveBgBtn" class="btn" style="padding:6px 12px; font-size:0.8rem;" onclick="captureLiveSnapshotForDrawing()">التقاط خلفية للرسم</button>
              </div>
              <img id="streamImg" src="" style="width:100%; max-height:500px; object-fit:contain; background:#050811; border:1px solid var(--border); border-radius:10px;">
            </div>

            <div id="statusMsg" style="display:none; padding:10px 12px; background:var(--panel); border-right:4px solid var(--green); border-radius:8px; margin-top:10px; font-size:0.84rem;"></div>
          </div>

          <div class="box">
            <div class="title">
              <span>المناطق المحفوظة (<span id="zonesCountBadge">0</span>)</span>
              <button type="button" class="btn-del" onclick="clearAllZones()">مسح الكل</button>
            </div>
            <div style="margin:-2px 0 10px 0; padding:7px 10px; border-radius:8px; background:rgba(239,68,68,0.08); border:1px solid rgba(239,68,68,0.22); color:#fca5a5; font-size:0.75rem; line-height:1.5;">
              طبقة الطوارئ الشاملة (حريق، دخان، سقوط، تصادم) نشطة تلقائياً 24/7 على كامل الكادر بدون الحاجة لرسم مناطق.
            </div>
            <div id="zonesList"><p style="color:var(--muted); font-size:0.82rem;">لا توجد مناطق مرسومة حالياً.</p></div>
          </div>
        </div>

        <div>
          <div class="box">
            <div class="title">
              <span>تشغيل التحليل الشامل</span>
              <button type="button" id="applyAllBtn" class="btn" onclick="saveAllZonesToServer()">تفعيل المراقبة على هذه الكاميرا</button>
            </div>
            <p style="color:var(--muted); font-size:0.79rem; line-height:1.6;">لا يتم استهلاك أي حصة Gemini عند التشغيل أو الرسم — يبدأ الفحص الذكي فقط عند الضغط على «تفعيل المراقبة على هذه الكاميرا».</p>
          </div>

          <div class="box">
            <div class="title"><span>خصائص المنطقة وربط اللائحة</span></div>
            <div class="zone-props">
              <div class="form-group">
                <label>1. اسم المنطقة</label>
                <input type="text" id="zoneNameInp" placeholder="مثال: استراحة العمال، منطقة الماكينات، ممر الرافعات">
              </div>

              <div class="form-group">
                <label>2. تصنيف المنطقة ومدى الخطورة</label>
                <div class="type-cards">
                  <button type="button" id="cardSafe" class="type-card tc-blue" onclick="selectZoneMode('safe')">
                    <div style="color:#60a5fa; font-weight:700; font-size:0.82rem;">منطقة آمنة / استراحة</div>
                    <div style="color:var(--muted); font-size:0.72rem;">مسموح بخلع الفيست والخوذة</div>
                  </button>
                  <button type="button" id="cardWarning" class="type-card tc-amber" onclick="selectZoneMode('warning')">
                    <div style="color:#fbbf24; font-weight:700; font-size:0.82rem;">منطقة مراقبة / تحذير</div>
                    <div style="color:var(--muted); font-size:0.72rem;">مراقبة SOP / مدة بقاء</div>
                  </button>
                  <button type="button" id="cardCritical" class="type-card tc-red selected" onclick="selectZoneMode('restricted')">
                    <div style="color:#f87171; font-weight:700; font-size:0.82rem;">منطقة خطرة / محظورة</div>
                    <div style="color:var(--muted); font-size:0.72rem;">تطبيق صارم للسلامة</div>
                  </button>
                </div>
              </div>

              <div class="form-group">
                <label>3. لون المنطقة على الكاميرا</label>
                <div class="color-swatches">
                  <button type="button" class="color-swatch" data-color="#3b82f6" style="background:#3b82f6;" title="أزرق" onclick="selectZoneColor('#3b82f6')"></button>
                  <button type="button" class="color-swatch" data-color="#10b981" style="background:#10b981;" title="أخضر" onclick="selectZoneColor('#10b981')"></button>
                  <button type="button" class="color-swatch" data-color="#f59e0b" style="background:#f59e0b;" title="أصفر" onclick="selectZoneColor('#f59e0b')"></button>
                  <button type="button" class="color-swatch active" data-color="#ef4444" style="background:#ef4444;" title="أحمر" onclick="selectZoneColor('#ef4444')"></button>
                  <button type="button" class="color-swatch" data-color="#8b5cf6" style="background:#8b5cf6;" title="بنفسجي" onclick="selectZoneColor('#8b5cf6')"></button>
                  <input type="color" id="zoneColorPicker" value="#ef4444" title="اختيار لون مخصص" onchange="selectZoneColor(this.value)" style="width:36px; height:26px; border:1px solid var(--border); background:#0b101b; border-radius:6px; cursor:pointer; padding:1px;">
                </div>
              </div>

              <div id="dwellSection" class="form-group" style="display:none;">
                <label style="color:#fbbf24;">مدة البقاء بالثواني قبل تسجيل المخالفة</label>
                <div class="chip-row">
                  <button type="button" class="chip active-chip" data-sec="5" onclick="setDwellPreset(5)">5 ث</button>
                  <button type="button" class="chip" data-sec="10" onclick="setDwellPreset(10)">10 ث</button>
                  <button type="button" class="chip" data-sec="20" onclick="setDwellPreset(20)">20 ث</button>
                  <button type="button" class="chip" data-sec="30" onclick="setDwellPreset(30)">30 ث</button>
                  <input type="number" id="zoneDwellInp" min="1" step="1" value="5" style="width:72px;" oninput="onCustomDwellInput()">
                </div>
              </div>

              <div class="form-group">
                <label>4. ربط بنود اللائحة بهذه المنطقة (من الكتالوج)</label>
                <input type="text" id="zoneRuleSearch" dir="rtl" placeholder="🔍 ابحث في بنود اللائحة (مثل: خوذة، رافعة، حريق، استراحة)..." oninput="filterZoneRulebookList()" style="margin-bottom:6px; font-size:0.79rem; padding:7px 10px;">
                <div id="zoneRulebookPicker" class="rule-pick-list">
                  <span style="color:var(--muted); font-size:0.76rem;">جاري تحميل بنود كتالوج القوانين...</span>
                </div>
                <label style="margin-top:6px; font-weight:500; color:var(--muted);">ملاحظة أو قاعدة إضافية مخصصة (اختياري)</label>
                <textarea id="zonePolicyInp" rows="2" placeholder="مثال: ممنوع دخول منطقة الإنتاج بدون خوذة أمان (Hardhat) وفيست عاكس (Safety Vest)"></textarea>
                <div class="chip-row" style="margin-top:4px;">
                  <button type="button" id="secBtnFactory" class="btn-g active-tool" style="padding:3px 9px; font-size:0.72rem;" onclick="selectPolicySector('factory')">المصانع</button>
                  <button type="button" id="secBtnWarehouse" class="btn-g" style="padding:3px 9px; font-size:0.72rem;" onclick="selectPolicySector('warehouse')">المخازن</button>
                  <button type="button" id="secBtnEnergy" class="btn-g" style="padding:3px 9px; font-size:0.72rem;" onclick="selectPolicySector('energy')">الطاقة والوقود</button>
                </div>
                <div id="sectorPolicyChips" class="chip-row" style="margin-top:4px;"></div>
              </div>

              <div class="form-group">
                <label>5. مستوى التصعيد والإجراء عند المخالفة</label>
                <select id="zoneEscalationSel">
                  <option value="telegram_escalate">تصعيد فوري لتليجرام + تقرير رسمي</option>
                  <option value="pending_review">تحويل لمراجعة المشرف أولاً</option>
                  <option value="log_only">توثيق في السجل فقط</option>
                  <option value="no_alert">بدون إنذار — منطقة آمنة</option>
                </select>
              </div>

              <div class="form-group">
                <label>6. وقت التفعيل</label>
                <div class="sched-toggle">
                  <button type="button" id="schedAlwaysBtn" class="btn-g active-tool" onclick="selectScheduleMode('always')">طوال اليوم (24/7)</button>
                  <button type="button" id="schedCustomBtn" class="btn-g" onclick="selectScheduleMode('scheduled')">أوقات محددة</button>
                </div>
                <div id="scheduleTimeWrap" style="display:none; gap:8px; align-items:center; margin-top:6px;">
                  <span style="color:var(--muted); font-size:0.8rem;">من:</span>
                  <input type="time" id="zoneFromInp" value="22:00">
                  <span style="color:var(--muted); font-size:0.8rem;">إلى:</span>
                  <input type="time" id="zoneToInp" value="06:00">
                </div>
              </div>

              <label style="display:flex; align-items:center; gap:8px; cursor:pointer; font-size:0.83rem; color:#e2e8f0; background:rgba(15,23,42,0.55); border:1px solid var(--border); padding:8px 10px; border-radius:8px;">
                <input type="checkbox" id="keepZoneSettingsChk" checked style="width:auto; accent-color:#22c55e;">
                <span>الاحتفاظ بالإعدادات للمنطقة التالية (النوع، اللون، البنود، التصعيد)</span>
              </label>

              <button type="button" id="finishZoneFormBtn" class="btn-green" onclick="finishZone()">إضافة المنطقة للقائمة</button>
            </div>
          </div>

          <div class="box">
            <div class="title"><span style="color:#f87171;">أحدث المخالفات المؤكدة</span></div>
            <div id="breachList" style="display:flex; flex-direction:column; gap:8px;"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- Tab 2: HSE Violations & Review -->
    <div id="t-incidents" class="tab">
      <div id="quotaBanner2" style="display:none; background:rgba(245,158,11,0.14); border:1px solid rgba(245,158,11,0.45); border-right:4px solid #f59e0b; color:#fde68a; padding:10px 14px; border-radius:8px; margin-bottom:12px; font-size:0.83rem;"></div>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">إجمالي الحالات النشطة</div>
          <div class="kpi-val" id="kpiTotalActive" style="color:var(--cyan);">0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">مخالفات مؤكدة (Telegram)</div>
          <div class="kpi-val" id="kpiConfirmed" style="color:#f87171;">0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">بانتظار مراجعة المشرف</div>
          <div class="kpi-val" id="kpiPending" style="color:var(--amber);">0</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">نسبة الالتزام بالسلامة <span class="info-tip" tabindex="0" data-tip="المعادلة: (1 − المخالفات المؤكدة ÷ إجمالي المرصودين) × 100. عندما تكون المخالفات المؤكدة = 0 تصبح نسبة الالتزام 100%، والحالات بانتظار المراجعة لا تُخصم حتى يتم تأكيدها.">ⓘ</span></div>
          <div class="kpi-val" id="kpiComplianceRate" style="color:var(--green);">100%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">حالات مستبعدة تلقائياً (AI)</div>
          <div class="kpi-val" id="kpiDismissed" style="color:#94a3b8;">0</div>
          <div style="font-size:0.72rem; color:var(--muted); margin-top:2px;">مدمج لمنع التكرار: <strong id="kpiDedupCount" style="color:var(--cyan);">0</strong> • توفير التخزين: <strong id="kpiStorageSaved" style="color:var(--green);">0%</strong> (<span id="kpiStorageSub">0 مسجّل من أصل 0 مرصود</span>)</div>
        </div>
      </div>

      <div class="box">
        <div class="title">
          <span>سجل المخالفات والمراجعة (مخالفات اللوائح والعمليات فقط)</span>
          <div style="display:flex; gap:8px; flex-wrap:wrap;">
            <button type="button" class="btn-del" id="clearOldBtn" onclick="clearOldEvents()">مسح السجل القديم</button>
            <button type="button" class="btn-g" onclick="loadData()">تحديث</button>
          </div>
        </div>
        <div id="emergencyGrid" class="cards"></div>
      </div>
    </div>

    <!-- Tab 3: Zero-Code SOP & HSE Rulebook & Agent Memory -->
    <div id="t-memory" class="tab">
      <div class="box">
        <div id="memHeaderRow" class="title">
          <span>كتالوج القوانين والذاكرة الذاتية (Zero-Code HSE &amp; SOP Rulebook)</span>
          <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
            <input type="file" id="pdfRuleInp" accept=".pdf" style="display:none" onchange="importRulesFromPdf()">
            <button type="button" id="importPdfBtn" class="btn" onclick="document.getElementById('pdfRuleInp').click()">استيراد لائحة من ملف PDF</button>
            <button type="button" id="seedFactoryBtn" class="btn-g" onclick="seedHseMemory('factory')">تحميل كتالوج المصانع</button>
            <button type="button" id="seedGasBtn" class="btn-g" onclick="seedHseMemory('gas_station')">تحميل كتالوج محطات الغاز</button>
            <button type="button" id="clearAllMemBtn" class="btn-del" onclick="clearAllMemoryRules()">مسح كل البنود</button>
            <span class="pill">إجمالي البنود: <strong id="memCountBadge" style="color:var(--cyan);">0</strong></span>
          </div>
        </div>
        <p id="memIntroText" style="color:var(--muted); font-size:0.83rem; line-height:1.7; margin-bottom:14px;">
          أضف قوانين السلامة المهنية (HSE)، إجراءات التشغيل القياسية (SOP) متعددة الخطوات، أو استورد لائحة كاملة من ملف PDF — مع تحديد الإجراء المخصص عند المخالفة. تُحقن هذه البنود تلقائياً داخل عقل مدقق السلامة والعمليات (SafeGuard HSE) في كل فحص.
        </p>
        <div id="samplePdfBar" class="sample-pdf-bar">
          <div class="sample-pdf-title">
            <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
              <span>جرّب استيراد لائحة PDF جاهزة</span>
              <span class="sample-pdf-badge">تجربة فورية</span>
            </div>
            <span style="font-size:0.73rem; font-weight:400; color:#fde68a;">مستندات PDF حقيقية تُرسل مباشرة لمحرك الاستخراج مع مسار احتياطي فوري</span>
          </div>
          <div class="sample-pdf-grid">
            <div class="sample-pdf-item">
              <div class="sample-pdf-item-title">1. لائحة السلامة المهنية والمستودعات (HSE &amp; SOP)</div>
              <div class="sample-pdf-item-acts">
                <button type="button" class="btn" style="padding:5px 10px; font-size:0.74rem;" onclick="importSamplePolicyPdf('warehouse_hse', this)">استيراد اللائحة</button>
                <a class="sample-pdf-link" href="/sample_policies/warehouse_hse_policy.pdf" target="_blank" rel="noopener">معاينة / تحميل PDF</a>
              </div>
            </div>
            <div class="sample-pdf-item">
              <div class="sample-pdf-item-title">2. لائحة أمن المنشآت ومنع السرقة (SEC)</div>
              <div class="sample-pdf-item-acts">
                <button type="button" class="btn" style="padding:5px 10px; font-size:0.74rem;" onclick="importSamplePolicyPdf('night_security', this)">استيراد اللائحة</button>
                <a class="sample-pdf-link" href="/sample_policies/night_security_policy.pdf" target="_blank" rel="noopener">معاينة / تحميل PDF</a>
              </div>
            </div>
            <div class="sample-pdf-item">
              <div class="sample-pdf-item-title">3. لائحة الطوارئ والحرائق (Life-Safety 24/7)</div>
              <div class="sample-pdf-item-acts">
                <button type="button" class="btn" style="padding:5px 10px; font-size:0.74rem;" onclick="importSamplePolicyPdf('emergency_fire', this)">استيراد اللائحة</button>
                <a class="sample-pdf-link" href="/sample_policies/emergency_fire_policy.pdf" target="_blank" rel="noopener">معاينة / تحميل PDF</a>
              </div>
            </div>
          </div>
        </div>
        <div id="memEditorForm" style="background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px; display:grid; grid-template-columns:1.6fr 0.85fr 1fr; gap:10px; align-items:end; margin-bottom:16px;">
          <div id="memEditBanner" style="display:none; grid-column:1 / -1; background:rgba(94,74,245,0.16); border:1px solid var(--accent); color:#c4b5fd; padding:8px 12px; border-radius:8px; font-size:0.81rem; font-weight:600;">✏️ وضع تعديل البند نشط — عدّل الحقول أدناه ثم اضغط «حفظ التعديل» أو «إلغاء» (Esc)</div>
          <div class="form-group" style="grid-column:1 / -1;">
            <label>نص القانون / الإجراء التشغيلي (SOP) / الاستثناء</label>
            <input type="text" id="memRuleInp" placeholder="مثال: يجب على العامل فتح صندوق السيارة الخلفي وفحصه قبل بدء تموين الغاز أو الوقود">
          </div>
          <div class="form-group">
            <label>نوع البند</label>
            <select id="memTypeSel">
              <option value="hse_rule">قانون سلامة مهنية (HSE)</option>
              <option value="sop_rule">إجراء تشغيلي (SOP)</option>
              <option value="sec_rule">أمن ومنشآت (SEC)</option>
              <option value="exception">استثناء / ذاكرة ذاتية</option>
            </select>
          </div>
          <div class="form-group">
            <label>الإجراء عند المخالفة</label>
            <select id="memActionSel">
              <option value="telegram_escalate">تصعيد فوري لتليجرام + تقرير</option>
              <option value="pending_review">تحويل لمراجعة المشرف</option>
              <option value="log_only">توثيق في السجل فقط</option>
            </select>
          </div>
          <div class="form-group">
            <label>نطاق المنطقة</label>
            <input type="text" id="memZoneInp" value="عام" placeholder="عام أو اسم المنطقة">
          </div>
          <div class="form-group" style="grid-column:1 / 3;">
            <label>صورة مرجعية للزي / المعدة — اختياري</label>
            <input type="file" id="memFileInp" accept=".jpg,.jpeg,.png,.webp" style="background:#0b101b; color:#cbd5e1; border:1px solid var(--border); padding:6px 8px; border-radius:8px; font-size:0.78rem;">
          </div>
          <div style="display:flex; gap:8px; align-items:center;">
            <button type="button" id="memSaveBtn" class="btn" style="flex:1;" onclick="addMemoryRule()">حفظ في الكتالوج</button>
            <button type="button" id="memCancelBtn" class="btn-g" style="display:none; padding:9px 14px;" onclick="cancelEditMemoryRule()">إلغاء</button>
          </div>
        </div>
        <div id="memListHeaderBar" style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; padding:8px 12px; margin-bottom:10px; background:var(--panel); border:1px solid var(--border); border-radius:9px;">
          <div style="display:flex; align-items:center; gap:8px; font-size:0.86rem; font-weight:700; color:#f8fafc;">
            <span>قائمة البنود المحفوظة</span>
            <span class="pill" style="margin:0; font-size:0.75rem;"><strong id="memListCountBadge" style="color:var(--cyan);">0</strong> بند</span>
          </div>
          <button type="button" id="clearAllMemListBtn" class="btn-del" onclick="clearAllMemoryRules()">حذف الكل</button>
        </div>
        <div id="memoryList"></div>
      </div>
    </div>

    <!-- Tab 4: HSE Violation Review Assistant -->
    <div id="t-chat" class="tab">
      <div class="chat-shell">
        <div class="chat-header">
          <div>
            <strong style="color:#f8fafc; font-size:0.95rem;">مساعد مراجعة المخالفات (HSE — SafeGuard HSE)</strong>
            <div style="color:var(--muted); font-size:0.75rem;">استعلام فوري عن مخالفات السلامة المهنية، إجراءات التشغيل، ولائحة الموقع</div>
          </div>
          <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
            <span id="tgStatusBadge" class="pill">Telegram: جاهز</span>
            <button type="button" id="testTgBtn" class="btn-green" onclick="testTelegramAlert()">اختبار إرسال تليجرام</button>
            <button type="button" class="btn-del" onclick="clearChatHistory()">مسح المحادثة</button>
          </div>
        </div>
        <div id="tgStatusMsg" style="display:none; padding:9px 14px; background:var(--panel); border-bottom:1px solid var(--border); font-size:0.82rem;"></div>
        <div id="chatMessages" class="chat-messages"></div>
        <div class="chat-footer">
          <div class="chip-row">
            <span style="color:var(--muted); font-size:0.76rem;">اقتراحات سريعة:</span>
            <button type="button" class="chip" onclick="askQ('لخصلي أخطر مخالفات السلامة والتشغيل المؤكدة')">لخصلي أخطر المخالفات</button>
            <button type="button" class="chip" onclick="askQ('هل في عامل بدون خوذة أو فيست سلامة؟')">مخالفات الخوذة والفيست؟</button>
            <button type="button" class="chip" onclick="askQ('مين خالف لائحة المنطقة؟')">مين خالف اللائحة؟</button>
            <button type="button" class="chip" onclick="askQ('ما هي البنود والاستثناءات المسجلة في الكتالوج؟')">بنود الكتالوج والذاكرة</button>
          </div>
          <div style="display:flex; gap:8px; align-items:center;">
            <input type="text" id="qInp" style="flex:1; min-width:200px; padding:10px 12px;" placeholder="اكتب سؤالك هنا واضغط Enter..." onkeydown="if(event.key==='Enter'){askQ(this.value);}">
            <button type="button" id="chatSendBtn" class="btn" onclick="askQ(document.getElementById('qInp').value)">إرسال</button>
          </div>
        </div>
      </div>
    </div>

    <!-- Tab 5: System Settings -->
    <div id="t-settings" class="tab">
      <div class="settings-grid">
        <div class="box">
          <div class="title">
            <span>محركات الذكاء الاصطناعي والمراقبة (AI &amp; Vision Engines)</span>
            <div style="display:flex; align-items:center; gap:8px; font-size:0.78rem; color:var(--muted);">
              <span>وقت المحاكاة:</span>
              <input type="time" id="simTimeInput" value="23:30" title="وقت المحاكاة">
            </div>
          </div>
          <div class="settings-toggle-grid">
            <label class="settings-toggle">
              <input type="checkbox" id="autoAnomalyChk" checked>
              <span>تدقيق معدات السلامة والتشغيل (HSE AI)</span>
            </label>
            <label class="settings-toggle">
              <input type="checkbox" id="weaponDetectChk">
              <span>كشف الأدوات الخطرة (اختياري)</span>
            </label>
            <label class="settings-toggle">
              <input type="checkbox" id="webcamAgentChk" checked onchange="toggleWebcamAgent(this.checked)">
              <span>تدقيق البث الحي (Live AI Agent)</span>
            </label>
            <label class="settings-toggle">
              <input type="checkbox" id="tamperWatchdogChk" checked onchange="toggleTamperWatchdog(this.checked)">
              <span>كاشف عطل وحجب الكاميرا (Watchdog)</span>
            </label>
            <label class="settings-toggle">
              <input type="checkbox" id="showDemoToolsChk" checked onchange="toggleDemoToolsVisibility(this.checked)">
              <span>إظهار أدوات التجربة والسيناريوهات الجاهزة (وضع العرض)</span>
            </label>
          </div>
          <div style="font-size:0.77rem; color:var(--muted); margin-bottom:8px;">حالة المحركات والنماذج النشطة:</div>
          <div id="aiStatusStrip1" style="display:flex; gap:8px; flex-wrap:wrap;"></div>
        </div>

        <div class="box">
          <div class="title">
            <span>أنظمة الطوارئ والتحكم الميداني (IoT / PLC — Fail-Safe)</span>
            <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
              <span id="iotCleanStatusPill" class="pill" style="font-size:0.75rem; border-color:#10b981; color:#6ee7b7; background:rgba(16,185,129,0.12);">● متصل / جاهز</span>
              <span id="iotModeBadge" class="pill" style="font-size:0.74rem; border-color:var(--border); color:#cbd5e1;">وضع المحاكاة الصناعية (PLC/MQTT)</span>
              <button type="button" class="btn-g" style="padding:5px 10px; font-size:0.76rem;" onclick="triggerIotDevice('arm_fire_demo')">محاكاة طوارئ حريق (للعرض)</button>
              <button type="button" class="btn-g" style="padding:5px 10px; font-size:0.76rem;" onclick="triggerIotDevice('reset')">إعادة ضبط (Standby)</button>
            </div>
          </div>
          <div style="display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-bottom:10px;">
            <div style="flex:1; min-width:250px; background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
              <div>
                <div style="font-size:0.76rem; color:var(--muted); margin-bottom:4px;">سماعات الطوارئ (PA)</div>
                <span id="iotPaPill" class="pill" style="border-color:rgba(148,163,184,0.4); color:#cbd5e1;">سماعات الطوارئ (PA): في وضع الاستعداد</span>
              </div>
              <button type="button" id="iotPaBtn" class="btn-g" onclick="triggerIotDevice('pa_alarm')">تشغيل/إيقاف سماعات الطوارئ</button>
            </div>
            <div style="flex:1.4; min-width:300px; background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px; display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
              <div>
                <div style="font-size:0.76rem; color:var(--muted); margin-bottom:4px;">منظومة الإطفاء الآلي (Fail-Safe)</div>
                <span id="iotSupPill" class="pill" style="border-color:rgba(148,163,184,0.4); color:#cbd5e1;">منظومة الإطفاء: في وضع الاستعداد</span>
              </div>
              <button type="button" id="iotSupBtn" class="btn-red" onclick="confirmActivateSuppression()">تفعيل الإطفاء الآلي (تأكيد المشرف)</button>
            </div>
          </div>
          <div style="margin-top:4px;">
            <button type="button" id="iotTechLogsToggleBtn" class="btn-g" style="padding:6px 12px; font-size:0.78rem;" onclick="toggleIotTechLogs()">⚙️ سجل الإجراءات التلقائية (IoT/MQTT)</button>
            <div id="iotTechLogsDrawer" style="display:none; margin-top:8px;">
              <div id="iotLogLine" style="font-size:0.76rem; color:#94a3b8; margin-bottom:6px;">لا توجد أوامر PLC مرسلة في الجلسة الحالية حتى الآن.</div>
              <pre id="iotPayloadPreview" dir="ltr" style="background:#070b14; border:1px solid var(--border); border-radius:8px; padding:8px 10px; font-size:0.74rem; color:#7dd3fc; overflow-x:auto; margin:0; max-height:130px;">{"status": "standby", "protocol": "MQTT/Webhook-Bridge-v1"}</pre>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</div>
<div id="imgLightbox" class="lightbox" onclick="if(event.target===this) closeLightbox()">
  <div class="lightbox-inner">
    <div style="width:100%; display:flex; justify-content:space-between; align-items:center; gap:10px;">
      <strong id="lightboxCaption" style="color:#f8fafc; font-size:0.9rem;">معاينة الدليل</strong>
      <button type="button" class="btn-del" onclick="closeLightbox()">إغلاق</button>
    </div>
    <img id="lightboxImg" src="" alt="Evidence Zoom">
  </div>
</div>
<div id="reportModal" class="lightbox" onclick="if(event.target===this) closeReportModal()">
  <div style="width:min(760px,95vw); max-height:90vh; overflow-y:auto; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; display:flex; flex-direction:column; gap:12px;">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;">
      <strong id="reportModalTitle" style="color:#f8fafc; font-size:0.95rem;">ملف التحقيق الرسمي</strong>
      <div style="display:flex; gap:6px;">
        <button type="button" class="btn-g" onclick="copyReportText()">نسخ نص التقرير</button>
        <button type="button" class="btn-del" onclick="closeReportModal()">إغلاق</button>
      </div>
    </div>
    <pre id="reportModalBody" style="white-space:pre-wrap; font-family:inherit; line-height:1.75; background:#0b101b; border:1px solid var(--border); border-radius:8px; padding:14px; color:#e2e8f0; margin:0; font-size:0.84rem;"></pre>
    <div id="reportModalImgs" style="display:flex; gap:10px; flex-wrap:wrap;"></div>
  </div>
</div>
<div id="toastBox" style="position:fixed; bottom:20px; left:20px; z-index:9999; display:none; padding:12px 18px; border-radius:10px; font-size:0.86rem; font-weight:600; box-shadow:0 8px 24px rgba(0,0,0,0.45); max-width:440px; background:var(--panel); border:1px solid var(--accent); color:var(--txt);"></div>

<script>
var audioCtx = null, sirenInterval = null, toastTimer = null;
var savedZones = [], draftPoints = [], currentMonitorView = 'draw', hasProcessedStream = false;
var drawTool = 'polygon', isDragging = false, dragStart = null;
var movingZoneIdx = -1, moveStartPt = null, moveOrigPoints = null, justMovedZone = false;
var redrawZoneIndex = -1, cloneSourceName = '', openZoneRulesIdx = -1;
var selectedSeverity = 'critical', selectedZoneMode = 'restricted', selectedZoneColor = '#ef4444';
var selectedDwellSec = 0, selectedScheduleMode = 'always', cachedRulebookRules = [];

function hexToRgba(hex, alpha) {
  var s = String(hex || '#ef4444').replace('#', '').trim();
  if(s.length === 3) s = s[0]+s[0]+s[1]+s[1]+s[2]+s[2];
  if(!/^[0-9a-fA-F]{6}$/.test(s)) s = 'ef4444';
  var r = parseInt(s.slice(0, 2), 16), g = parseInt(s.slice(2, 4), 16), b = parseInt(s.slice(4, 6), 16);
  return 'rgba(' + r + ',' + g + ',' + b + ',' + (alpha || 0.24) + ')';
}

function showToast(message, isError) {
  var t = document.getElementById('toastBox');
  if(!t) return;
  t.style.display = 'block';
  t.style.borderColor = isError ? '#ef4444' : '#10b981';
  t.style.background = isError ? 'rgba(127,29,29,0.95)' : 'rgba(6,78,59,0.95)';
  t.style.color = '#fff';
  t.innerText = message;
  if(toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.style.display = 'none'; }, 4500);
}

function escHtml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function toggleSirenSound() {
  if(sirenInterval) { stopSirenSound(); return; }
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  document.getElementById('sirenBtn').innerText = 'إيقاف صوت الإنذار';
  var high = true;
  sirenInterval = setInterval(() => {
    if(!audioCtx) return;
    var osc = audioCtx.createOscillator();
    var gain = audioCtx.createGain();
    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(high ? 880 : 580, audioCtx.currentTime);
    gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
    osc.connect(gain); gain.connect(audioCtx.destination);
    osc.start(); osc.stop(audioCtx.currentTime + 0.35);
    high = !high;
  }, 380);
}

function stopSirenSound() {
  if(sirenInterval) { clearInterval(sirenInterval); sirenInterval = null; }
  if(audioCtx) { audioCtx.close(); audioCtx = null; }
  var btn = document.getElementById('sirenBtn');
  if(btn) btn.innerText = 'تشغيل صوت الإنذار';
}

function openTab(id, el) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  var target = document.getElementById(id);
  if(target) target.classList.add('active');
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  if(el) el.classList.add('active');

  var img = document.getElementById('streamImg');
  if(id !== 't-monitor' && img) {
    img.src = '';
  } else if(id === 't-monitor' && currentMonitorView === 'recorded' && hasProcessedStream && img && !img.getAttribute('src')) {
    setMonitorView('recorded');
  }
  if(id === 't-memory') {
    loadMemory();
  }
}

function openSystemSettingsTab() {
  openTab('t-settings', document.getElementById('navSettingsBtn'));
}

var lastLiveSnapBlobUrl = null;

function connectLiveStream() {
  setMonitorView('webcam');
}

async function toggleWebcamAgent(isEnabled) {
  try {
    var res = await fetch('/api/webcam_agent/toggle', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: Boolean(isEnabled) })
    });
    var d = await res.json();
    showToast(d.message || 'تم تحديث حالة وكيل البث الحي.', !res.ok);
    await loadData();
  } catch(e) {
    showToast('تعذر تحديث إعداد وكيل البث الحي.', true);
  }
}

async function toggleTamperWatchdog(isEnabled) {
  try {
    var res = await fetch('/api/tamper_watchdog/toggle', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled: Boolean(isEnabled) })
    });
    var d = await res.json();
    showToast(d.message || 'تم تحديث حالة كاشف عطل وحجب الكاميرا.', !res.ok);
    await loadData();
  } catch(e) {
    showToast('تعذر تحديث إعداد كاشف الكاميرا.', true);
  }
}

async function captureLiveSnapshotForDrawing() {
  var btn = document.getElementById('captureLiveBgBtn');
  var srcInp = document.getElementById('liveStreamSource');
  var srcVal = (srcInp && srcInp.value.trim()) ? srcInp.value.trim() : '0';
  if(btn) btn.disabled = true;
  try {
    var resp = await fetch('/api/live_snapshot?source=' + encodeURIComponent(srcVal) + '&t=' + Date.now());
    if(!resp.ok) {
      var errMsg = 'تعذر التقاط خلفية من البث الحي — تأكد من الاتصال بالكاميرا أولاً.';
      try {
        var errJson = await resp.json();
        if(errJson && errJson.message) errMsg = errJson.message;
      } catch(je) {}
      showToast(errMsg, true);
      return;
    }
    var blob = await resp.blob();
    if(lastLiveSnapBlobUrl) {
      try { URL.revokeObjectURL(lastLiveSnapBlobUrl); } catch(re) {}
    }
    lastLiveSnapBlobUrl = URL.createObjectURL(blob);
    var refImg = document.getElementById('refImg');
    if(refImg) {
      refImg.onload = function() {
        renderZonesSvg();
      };
      refImg.src = lastLiveSnapBlobUrl;
    }
    setMonitorView('draw');
    showToast('تم التقاط خلفية الكاميرا الحية — يمكنك الآن رسم المناطق بدقة ثم العودة للبث الحي', false);
  } catch(e) {
    showToast('حدث خطأ أثناء التقاط خلفية البث الحي: ' + (e.message || e), true);
  } finally {
    if(btn) btn.disabled = false;
  }
}

function isDemoToolsEnabled() {
  try {
    return localStorage.getItem('sg_show_demo_tools') !== '0';
  } catch(_) {
    return true;
  }
}

function updateDemoHubButtonArrow(isOpen) {
  var arr = document.getElementById('demoHubArrow');
  if(arr) arr.innerText = isOpen ? '▴' : '▾';
}

function applyDemoToolsVisibility(enabled) {
  var on = Boolean(enabled);
  var chk = document.getElementById('showDemoToolsChk');
  var openBtn = document.getElementById('openDemoHubBtn');
  var panel = document.getElementById('demoHubPanel');
  var sampleBar = document.getElementById('samplePdfBar');
  if(chk) chk.checked = on;
  if(openBtn) openBtn.style.display = on ? '' : 'none';
  if(sampleBar) sampleBar.style.display = on ? '' : 'none';
  if(panel) {
    if(!on) {
      panel.style.display = 'none';
      updateDemoHubButtonArrow(false);
    } else {
      var closed = false;
      try { closed = (sessionStorage.getItem('sg_demo_hub_closed') === '1'); } catch(_) {}
      var shouldShow = !closed;
      panel.style.display = shouldShow ? 'block' : 'none';
      updateDemoHubButtonArrow(shouldShow);
    }
  }
}

function toggleDemoToolsVisibility(enabled) {
  var on = Boolean(enabled);
  try { localStorage.setItem('sg_show_demo_tools', on ? '1' : '0'); } catch(_) {}
  applyDemoToolsVisibility(on);
  showToast(on ? 'تم إظهار أدوات التجربة والسيناريوهات الجاهزة.' : 'تم إخفاء أدوات التجربة (وضع التشغيل الفعلي).', false);
}

function initDemoHubVisibility() {
  applyDemoToolsVisibility(isDemoToolsEnabled());
}

function toggleDemoHubPanel(forceState) {
  var panel = document.getElementById('demoHubPanel');
  if(!panel) return;
  if(!isDemoToolsEnabled()) {
    panel.style.display = 'none';
    updateDemoHubButtonArrow(false);
    return;
  }
  var show = (typeof forceState === 'boolean') ? forceState : (panel.style.display === 'none' || panel.style.display === '');
  panel.style.display = show ? 'block' : 'none';
  updateDemoHubButtonArrow(show);
  try {
    if(show) sessionStorage.removeItem('sg_demo_hub_closed');
    else sessionStorage.setItem('sg_demo_hub_closed', '1');
  } catch(_) {}
}

function dismissDemoGuide() {
  var bar = document.getElementById('demoQuickGuideBar');
  if(bar) bar.style.display = 'none';
}

async function loadDemoScenario(scenarioId, autoRun) {
  var btns = document.querySelectorAll('.btn-demo-act');
  btns.forEach(b => { b.disabled = true; });
  var msg = document.getElementById('statusMsg');
  if(msg) {
    msg.style.display = 'block';
    msg.style.borderRightColor = 'var(--cyan)';
    msg.innerText = 'جاري تجهيز سيناريو الكاميرا التجريبية...';
  }
  try {
    var res = await fetch('/api/demo/load_scenario', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario_id: scenarioId })
    });
    var d = null;
    try { d = await res.json(); } catch(_) {}
    if(!res.ok || !d) {
      throw new Error((d && (d.detail || d.message)) || 'تعذر تحميل السيناريو التجريبي.');
    }
    var vSel = document.getElementById('vidSel');
    if(vSel) {
      if(Array.isArray(d.available_videos) && d.available_videos.length) {
        vSel.innerHTML = d.available_videos.map(v => '<option value="'+escHtml(v)+'" '+(v===d.video_source?'selected':'')+'>'+escHtml(v)+'</option>').join('');
      }
      vSel.value = d.video_source;
    }
    var simEl = document.getElementById('simTimeInput');
    if(simEl && d.sim_time) simEl.value = d.sim_time;
    savedZones = Array.isArray(d.zones) ? d.zones : [];
    draftPoints = [];
    openZoneRulesIdx = -1;
    var refImg = document.getElementById('refImg');
    if(refImg && d.ref_url) refImg.src = d.ref_url;
    await loadMemory();
    renderZonesSvg();
    renderZonesList();
    toggleDemoHubPanel(false);
    if(autoRun) {
      await saveAllZonesToServer();
    } else {
      setMonitorView('draw');
      if(msg) {
        msg.style.display = 'block';
        msg.style.borderRightColor = 'var(--green)';
        msg.innerText = (d.message || 'تم تجهيز السيناريو.') + ' يمكنك تعديل المناطق الآن ثم الضغط على «تفعيل المراقبة على هذه الكاميرا».';
      }
      showToast('تم تحميل السيناريو للتخصيص — عدّل المناطق ثم فعّل المراقبة.', false);
    }
  } catch(err) {
    var errMsg = (err && err.message) ? err.message : 'حدث خطأ أثناء تحميل السيناريو.';
    if(msg) {
      msg.style.display = 'block';
      msg.style.borderRightColor = '#ef4444';
      msg.innerText = errMsg;
    }
    showToast(errMsg, true);
  } finally {
    document.querySelectorAll('.btn-demo-act').forEach(b => { b.disabled = false; });
  }
}

function setMonitorView(mode, startSec) {
  currentMonitorView = mode;
  var drawBtn = document.getElementById('viewDrawBtn');
  var recBtn = document.getElementById('viewRecordedBtn');
  var camBtn = document.getElementById('viewWebcamBtn');
  if(drawBtn) drawBtn.classList.toggle('active-tool', mode === 'draw');
  if(recBtn) recBtn.classList.toggle('active-tool', mode === 'recorded');
  if(camBtn) camBtn.classList.toggle('active-tool', mode === 'webcam');

  var dStage = document.getElementById('drawStage');
  var sStage = document.getElementById('streamStage');
  var liveBar = document.getElementById('liveSourceBar');
  var sImg = document.getElementById('streamImg');
  if(mode === 'draw') {
    if(dStage) dStage.style.display = 'block';
    if(sStage) sStage.style.display = 'none';
    if(liveBar) liveBar.style.display = 'none';
    if(sImg) sImg.src = '';
  } else {
    if(dStage) dStage.style.display = 'none';
    if(sStage) sStage.style.display = 'block';
    if(liveBar) liveBar.style.display = (mode === 'webcam') ? 'flex' : 'none';
    if(sImg) {
      var ts = Date.now();
      if(mode === 'webcam') {
        var srcInp = document.getElementById('liveStreamSource');
        var srcVal = (srcInp && srcInp.value.trim()) ? srcInp.value.trim() : '0';
        sImg.src = '/api/stream_webcam?source=' + encodeURIComponent(srcVal) + '&t=' + ts;
      } else {
        var secParam = (typeof startSec === 'number') ? ('start_sec=' + startSec + '&') : '';
        sImg.src = '/api/stream_tracked?' + secParam + 't=' + ts;
      }
    }
  }
}

async function onVideoSourceChange() {
  var vidSel = document.getElementById('vidSel');
  if(!vidSel || !vidSel.value) return;
  try {
    var res = await fetch('/api/ref_frame?video=' + encodeURIComponent(vidSel.value));
    var d = await res.json();
    var refImg = document.getElementById('refImg');
    if(refImg && d && d.ref_url) {
      refImg.src = d.ref_url;
    }
  } catch(e) {}
}

function setDrawTool(tool) {
  drawTool = tool;
  isDragging = false;
  dragStart = null;
  draftPoints = [];
  document.getElementById('toolPoly').classList.toggle('active-tool', tool === 'polygon');
  document.getElementById('toolRect').classList.toggle('active-tool', tool === 'rect');
  document.getElementById('toolCircle').classList.toggle('active-tool', tool === 'circle');
  renderZonesSvg();
}

function selectZoneMode(mode) {
  selectedZoneMode = (mode === 'safe' || mode === 'warning') ? mode : 'restricted';
  selectedSeverity = (selectedZoneMode === 'safe') ? 'safe' : ((selectedZoneMode === 'warning') ? 'warning' : 'critical');
  var cSafe = document.getElementById('cardSafe');
  var cWarn = document.getElementById('cardWarning');
  var cCrit = document.getElementById('cardCritical');
  if(cSafe) cSafe.classList.toggle('selected', selectedZoneMode === 'safe');
  if(cWarn) cWarn.classList.toggle('selected', selectedZoneMode === 'warning');
  if(cCrit) cCrit.classList.toggle('selected', selectedZoneMode === 'restricted');

  var dwellSecEl = document.getElementById('dwellSection');
  if(selectedZoneMode === 'warning') {
    if(dwellSecEl) dwellSecEl.style.display = 'flex';
    setDwellPreset(selectedDwellSec > 0 ? selectedDwellSec : 5);
  } else {
    selectedDwellSec = 0;
    if(dwellSecEl) dwellSecEl.style.display = 'none';
  }

  var defColor = (selectedZoneMode === 'safe') ? '#3b82f6' : ((selectedZoneMode === 'warning') ? '#f59e0b' : '#ef4444');
  var defEsc = (selectedZoneMode === 'safe') ? 'no_alert' : ((selectedZoneMode === 'warning') ? 'pending_review' : 'telegram_escalate');
  selectZoneColor(defColor);
  var escSel = document.getElementById('zoneEscalationSel');
  if(escSel) escSel.value = defEsc;
  renderZonesSvg();
}

function selectZoneType(sev) {
  selectZoneMode(sev === 'safe' ? 'safe' : (sev === 'warning' ? 'warning' : 'restricted'));
}

function selectZoneColor(hex) {
  var clean = /^#[0-9a-fA-F]{6}$/.test(String(hex || '').trim()) ? String(hex).trim().toLowerCase() : '#ef4444';
  selectedZoneColor = clean;
  var picker = document.getElementById('zoneColorPicker');
  if(picker) picker.value = clean;
  document.querySelectorAll('.color-swatch').forEach(btn => {
    var bc = String(btn.getAttribute('data-color') || '').toLowerCase();
    btn.classList.toggle('active', bc === clean);
  });
  renderZonesSvg();
}

function normalizeArabicSearch(s) {
  return String(s || '')
    .toLowerCase()
    .replace(/[أإآٱ]/g, 'ا')
    .replace(/ة/g, 'ه')
    .replace(/ى/g, 'ي')
    .replace(/[\u064B-\u065F\u0670]/g, '')
    .trim();
}

function filterZoneRulebookList() {
  var box = document.getElementById('zoneRulebookPicker');
  var inp = document.getElementById('zoneRuleSearch');
  if(!box) return;
  var q = normalizeArabicSearch(inp ? inp.value : '');
  var items = box.querySelectorAll('.rule-pick-item');
  var visibleCnt = 0;
  items.forEach(item => {
    var hay = item.getAttribute('data-search') || normalizeArabicSearch(item.textContent || '');
    var show = (!q) || (hay.indexOf(q) !== -1);
    item.style.display = show ? 'flex' : 'none';
    if(show) visibleCnt += 1;
  });
  var noMatchEl = document.getElementById('zoneRuleNoMatch');
  if(noMatchEl) {
    noMatchEl.style.display = (items.length > 0 && visibleCnt === 0) ? 'block' : 'none';
  }
}

function renderZoneRulebookPicker(rules) {
  var box = document.getElementById('zoneRulebookPicker');
  if(!box) return;
  var checkedMap = {};
  box.querySelectorAll('.zone-rule-cb:checked').forEach(cb => {
    checkedMap[String(cb.value)] = true;
  });
  var active = (Array.isArray(rules) ? rules : []).filter(r => r && (r.rule_type === 'hse_rule' || r.rule_type === 'sop_rule' || r.rule_type === 'sec_rule'));
  box.innerHTML = '';
  if(!active.length) {
    var empty = document.createElement('span');
    empty.style.color = 'var(--muted)';
    empty.style.fontSize = '0.76rem';
    empty.textContent = 'لا توجد بنود نشطة في الكتالوج — أضف بنوداً أو استورد PDF من التبويب 3 أو اكتب قاعدة مخصصة بالأسفل.';
    box.appendChild(empty);
    return;
  }
  active.forEach(r => {
    var lbl = document.createElement('label');
    lbl.className = 'rule-pick-item';
    var rtTag = (r.rule_type === 'sop_rule') ? '[SOP] إجراء تشغيلي' : ((r.rule_type === 'sec_rule') ? '[SEC] أمن ومنشآت' : ((r.rule_type === 'hse_rule') ? '[HSE] سلامة مهنية' : '[استثناء]'));
    var zText = r.zone_name || 'عام';
    lbl.setAttribute('data-search', normalizeArabicSearch(r.rule_text + ' ' + rtTag + ' ' + r.rule_type + ' ' + zText));
    var cb = document.createElement('input');
    cb.type = 'checkbox';
    cb.className = 'zone-rule-cb';
    cb.value = String(r.id);
    if(checkedMap[String(r.id)]) cb.checked = true;
    cb.style.marginTop = '3px';
    var txtWrap = document.createElement('div');
    txtWrap.style.flex = '1';
    var badge = document.createElement('span');
    badge.style.fontSize = '0.69rem';
    badge.style.fontWeight = '700';
    badge.style.marginLeft = '6px';
    badge.style.color = (r.rule_type === 'sop_rule') ? '#38bdf8' : ((r.rule_type === 'sec_rule') ? '#fb923c' : '#f87171');
    badge.textContent = (r.rule_type === 'sop_rule') ? '[SOP]' : ((r.rule_type === 'sec_rule') ? '[SEC]' : '[HSE]');
    var span = document.createElement('span');
    span.style.color = '#e2e8f0';
    span.textContent = r.rule_text;
    txtWrap.appendChild(badge);
    txtWrap.appendChild(span);
    if(zText && zText !== 'عام') {
      var zSpan = document.createElement('span');
      zSpan.style.color = 'var(--muted)';
      zSpan.style.fontSize = '0.69rem';
      zSpan.style.marginRight = '6px';
      zSpan.textContent = '(' + zText + ')';
      txtWrap.appendChild(zSpan);
    }
    lbl.appendChild(cb);
    lbl.appendChild(txtWrap);
    box.appendChild(lbl);
  });
  var noMatch = document.createElement('div');
  noMatch.id = 'zoneRuleNoMatch';
  noMatch.style.display = 'none';
  noMatch.style.color = 'var(--muted)';
  noMatch.style.fontSize = '0.76rem';
  noMatch.style.padding = '6px 4px';
  noMatch.style.textAlign = 'center';
  noMatch.textContent = 'لا توجد بنود مطابقة للبحث';
  box.appendChild(noMatch);
  filterZoneRulebookList();
}

function setDwellPreset(sec) {
  var val = Math.max(1, parseFloat(sec) || 5);
  selectedDwellSec = val;
  document.getElementById('zoneDwellInp').value = val;
  document.querySelectorAll('#dwellSection .chip').forEach(ch => {
    ch.classList.toggle('active-chip', Number(ch.getAttribute('data-sec')) === val);
  });
}

function onCustomDwellInput() {
  var val = parseFloat(document.getElementById('zoneDwellInp').value);
  selectedDwellSec = (!isNaN(val) && val > 0) ? val : 5;
  document.querySelectorAll('#dwellSection .chip').forEach(ch => {
    ch.classList.toggle('active-chip', Number(ch.getAttribute('data-sec')) === selectedDwellSec);
  });
}

function openLightboxFromEl(el) {
  if(!el) return;
  openLightbox(el.getAttribute('data-img') || el.getAttribute('src'), el.getAttribute('data-cap') || 'معاينة الدليل');
}

function openLightbox(url, caption) {
  var lb = document.getElementById('imgLightbox');
  var img = document.getElementById('lightboxImg');
  var cap = document.getElementById('lightboxCaption');
  if(!lb || !img || !url) return;
  img.src = url;
  if(cap) cap.innerText = caption || 'معاينة الدليل';
  lb.style.display = 'flex';
}

function closeLightbox() {
  var lb = document.getElementById('imgLightbox');
  var img = document.getElementById('lightboxImg');
  if(lb) lb.style.display = 'none';
  if(img) img.src = '';
}

var HSE_SECTOR_POLICIES = {
  factory: [
    'ممنوع دخول منطقة الإنتاج بدون خوذة أمان (Hardhat) وفيست عاكس (Safety Vest)',
    'منطقة ماكينات خطرة — ممنوع اقتراب الأفراد أثناء التشغيل'
  ],
  warehouse: [
    'ممر رافعات شوكية — ممنوع وقوف أو مرور العاملين',
    'مخزن مغلق — ممنوع التواجد خارج مواعيد العمل الرسمية'
  ],
  energy: [
    'منطقة محطة/خزانات حساسة — ممنوع التدخين أو وجود شرر/حريق أو دخول غير مصرح',
    'ممنوع دخول منطقة الإنتاج بدون خوذة أمان (Hardhat) وفيست عاكس (Safety Vest)'
  ]
};

function selectPolicySector(secKey) {
  var mapIds = { factory: 'secBtnFactory', warehouse: 'secBtnWarehouse', energy: 'secBtnEnergy' };
  Object.keys(mapIds).forEach(k => {
    var b = document.getElementById(mapIds[k]);
    if(b) b.classList.toggle('active-tool', k === secKey);
  });
  var box = document.getElementById('sectorPolicyChips');
  if(!box) return;
  var items = HSE_SECTOR_POLICIES[secKey] || HSE_SECTOR_POLICIES.factory;
  box.innerHTML = '';
  items.forEach(pol => {
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'chip';
    btn.textContent = pol;
    btn.onclick = () => setPolicyPreset(pol);
    box.appendChild(btn);
  });
}

function setPolicyPreset(txt) {
  var polInp = document.getElementById('zonePolicyInp');
  if(polInp && txt) polInp.value = txt;
}

function selectScheduleMode(mode) {
  selectedScheduleMode = (mode === 'scheduled') ? 'scheduled' : 'always';
  document.getElementById('schedAlwaysBtn').classList.toggle('active-tool', selectedScheduleMode === 'always');
  document.getElementById('schedCustomBtn').classList.toggle('active-tool', selectedScheduleMode === 'scheduled');
  document.getElementById('scheduleTimeWrap').style.display = (selectedScheduleMode === 'scheduled') ? 'flex' : 'none';
}

async function persistZonesQuietly() {
  try {
    var simEl = document.getElementById('simTimeInput');
    var simT = (simEl && simEl.value) ? simEl.value : '23:30';
    var res = await fetch('/api/zones/persist', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sim_time: simT, zones: savedZones })
    });
    return Boolean(res && res.ok);
  } catch(e) {
    return false;
  }
}

function getNormCoords(evt, svgEl) {
  var rect = svgEl.getBoundingClientRect();
  if(!rect.width || !rect.height) return null;
  var x = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
  var y = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height));
  return { x: Number(x.toFixed(4)), y: Number(y.toFixed(4)), rect: rect };
}

var zoneSvgEl = document.getElementById('zoneSvg');

zoneSvgEl.addEventListener('click', function(evt) {
  if(justMovedZone) { justMovedZone = false; return; }
  if(evt.target && evt.target.closest && evt.target.closest('.zone-move-handle')) return;
  if(drawTool !== 'polygon') return;
  var pt = getNormCoords(evt, this);
  if(!pt) return;
  draftPoints.push({ x: pt.x, y: pt.y });
  renderZonesSvg();
});

zoneSvgEl.addEventListener('dblclick', function(evt) {
  if(evt.target && evt.target.closest && evt.target.closest('.zone-move-handle')) return;
  if(drawTool !== 'polygon') return;
  evt.preventDefault();
  if(draftPoints.length >= 2) {
    var last = draftPoints[draftPoints.length - 1];
    var prev = draftPoints[draftPoints.length - 2];
    if(Math.hypot(last.x - prev.x, last.y - prev.y) < 0.008) {
      draftPoints.pop();
    }
  }
  if(draftPoints.length >= 3) {
    finishZone();
  }
});

zoneSvgEl.addEventListener('mousedown', function(evt) {
  var moveHandle = (evt.target && evt.target.closest) ? evt.target.closest('.zone-move-handle') : null;
  if(moveHandle) {
    var zIdx = parseInt(moveHandle.getAttribute('data-zidx'), 10);
    var mPt = getNormCoords(evt, this);
    if(!isNaN(zIdx) && zIdx >= 0 && zIdx < savedZones.length && mPt && Array.isArray(savedZones[zIdx].points)) {
      evt.preventDefault();
      evt.stopPropagation();
      movingZoneIdx = zIdx;
      moveStartPt = { x: mPt.x, y: mPt.y };
      moveOrigPoints = savedZones[zIdx].points.map(p => ({ x: p.x, y: p.y }));
      justMovedZone = false;
      return;
    }
  }
  if(drawTool !== 'rect' && drawTool !== 'circle') return;
  evt.preventDefault();
  var pt = getNormCoords(evt, this);
  if(!pt) return;
  isDragging = true;
  dragStart = { x: pt.x, y: pt.y };
  draftPoints = [];
  renderZonesSvg();
});

zoneSvgEl.addEventListener('mousemove', function(evt) {
  if(movingZoneIdx >= 0 && moveStartPt && moveOrigPoints && savedZones[movingZoneIdx]) {
    var mPt = getNormCoords(evt, this);
    if(!mPt) return;
    var xsOrig = moveOrigPoints.map(p => p.x);
    var ysOrig = moveOrigPoints.map(p => p.y);
    var minX = Math.min.apply(null, xsOrig), maxX = Math.max.apply(null, xsOrig);
    var minY = Math.min.apply(null, ysOrig), maxY = Math.max.apply(null, ysOrig);
    var dx = Math.max(-minX, Math.min(1 - maxX, mPt.x - moveStartPt.x));
    var dy = Math.max(-minY, Math.min(1 - maxY, mPt.y - moveStartPt.y));
    savedZones[movingZoneIdx].points = moveOrigPoints.map(p => ({
      x: Number((p.x + dx).toFixed(4)),
      y: Number((p.y + dy).toFixed(4))
    }));
    if(Math.hypot(dx, dy) > 0.002) justMovedZone = true;
    renderZonesSvg();
    return;
  }
  if(!isDragging || !dragStart) return;
  var pt = getNormCoords(evt, this);
  if(!pt) return;
  if(drawTool === 'rect') {
    var x1 = Math.min(dragStart.x, pt.x), x2 = Math.max(dragStart.x, pt.x);
    var y1 = Math.min(dragStart.y, pt.y), y2 = Math.max(dragStart.y, pt.y);
    draftPoints = [
      { x: Number(x1.toFixed(4)), y: Number(y1.toFixed(4)) },
      { x: Number(x2.toFixed(4)), y: Number(y1.toFixed(4)) },
      { x: Number(x2.toFixed(4)), y: Number(y2.toFixed(4)) },
      { x: Number(x1.toFixed(4)), y: Number(y2.toFixed(4)) }
    ];
    renderZonesSvg();
  } else if(drawTool === 'circle') {
    var rPx = Math.hypot((pt.x - dragStart.x) * pt.rect.width, (pt.y - dragStart.y) * pt.rect.height);
    var rx = rPx / pt.rect.width;
    var ry = rPx / pt.rect.height;
    var pts = [];
    var segs = 16;
    for(var i = 0; i < segs; i++) {
      var ang = (2 * Math.PI * i) / segs;
      var cx = Math.max(0, Math.min(1, dragStart.x + rx * Math.cos(ang)));
      var cy = Math.max(0, Math.min(1, dragStart.y + ry * Math.sin(ang)));
      pts.push({ x: Number(cx.toFixed(4)), y: Number(cy.toFixed(4)) });
    }
    draftPoints = pts;
    renderZonesSvg();
  }
});

window.addEventListener('mouseup', function() {
  if(movingZoneIdx >= 0) {
    var didMove = justMovedZone;
    movingZoneIdx = -1;
    moveStartPt = null;
    moveOrigPoints = null;
    if(didMove) {
      renderZonesList();
      persistZonesQuietly();
      setTimeout(function() { justMovedZone = false; }, 60);
    }
    return;
  }
  if(!isDragging) return;
  isDragging = false;
  if(drawTool === 'rect' && draftPoints.length === 4) {
    var wSpan = Math.abs(draftPoints[1].x - draftPoints[0].x);
    var hSpan = Math.abs(draftPoints[2].y - draftPoints[0].y);
    if(wSpan < 0.01 || hSpan < 0.01) draftPoints = [];
  } else if(drawTool === 'circle' && draftPoints.length >= 16) {
    var xs = draftPoints.map(p => p.x), ys = draftPoints.map(p => p.y);
    if((Math.max.apply(null, xs) - Math.min.apply(null, xs)) < 0.015) draftPoints = [];
  }
  dragStart = null;
  renderZonesSvg();
});

function renderZonesSvg() {
  var svg = document.getElementById('zoneSvg');
  var html = '';
  savedZones.forEach((z, idx) => {
    if(!z.points || z.points.length < 3) return;
    var isRedrawingThis = (idx === redrawZoneIndex);
    var ptsAttr = z.points.map(p => (p.x * 1000).toFixed(1) + ',' + (p.y * 1000).toFixed(1)).join(' ');
    var zMode = z.zone_mode || (z.severity === 'safe' ? 'safe' : (z.severity === 'warning' ? 'warning' : 'restricted'));
    var stroke = z.color || (zMode === 'safe' ? '#3b82f6' : (zMode === 'warning' ? '#f59e0b' : '#ef4444'));
    var fill = hexToRgba(stroke, isRedrawingThis ? 0.08 : 0.24);
    var dashAttr = isRedrawingThis ? ' stroke-dasharray="10,6" opacity="0.55"' : '';
    html += '<polygon points="'+ptsAttr+'" fill="'+fill+'" stroke="'+stroke+'" stroke-width="4"'+dashAttr+' />';
    if(!isRedrawingThis && z.points.length <= 8) {
      z.points.forEach(p => {
        html += '<circle cx="'+(p.x*1000).toFixed(1)+'" cy="'+(p.y*1000).toFixed(1)+'" r="6" fill="'+stroke+'" />';
      });
    }
    var maxPtX = Math.max.apply(null, z.points.map(p => p.x * 1000));
    var lxNum = (z.points[0].x < 0.10) ? Math.min(980, maxPtX - 14) : (z.points[0].x * 1000);
    var lx = lxNum.toFixed(1);
    var ly = ((z.points[0].y < 0.05) ? Math.max(30, z.points[0].y * 1000 + 28) : Math.max(26, z.points[0].y * 1000 - 10)).toFixed(1);
    var lblTxt = (z.zone_name || ('Zone '+(idx+1))) + (isRedrawingThis ? ' (قيد إعادة الرسم)' : '');
    html += '<text x="'+lx+'" y="'+ly+'" fill="#fff" font-size="24" font-weight="bold"'+(isRedrawingThis ? ' opacity="0.65"' : '')+'>'+escHtml(lblTxt)+'</text>';
    if(!isRedrawingThis) {
      var sumX = 0, sumY = 0;
      z.points.forEach(p => { sumX += p.x * 1000; sumY += p.y * 1000; });
      var cx = sumX / z.points.length;
      var cy = sumY / z.points.length;
      html += '<g class="zone-move-handle" data-zidx="'+idx+'" style="cursor:move;"><title>اسحب لتحريك المنطقة</title>' +
        '<circle cx="'+cx.toFixed(1)+'" cy="'+cy.toFixed(1)+'" r="18" fill="rgba(15,23,42,0.85)" stroke="'+stroke+'" stroke-width="3" />' +
        '<text x="'+cx.toFixed(1)+'" y="'+(cy + 7).toFixed(1)+'" text-anchor="middle" fill="#fff" font-size="18" font-weight="bold" style="pointer-events:none;">✥</text></g>';
    }
  });

  var dStroke = selectedZoneColor || '#ef4444';
  var dFill = hexToRgba(dStroke, 0.22);

  if(draftPoints.length > 0) {
    var dPts = draftPoints.map(p => (p.x * 1000).toFixed(1) + ',' + (p.y * 1000).toFixed(1)).join(' ');
    if(draftPoints.length >= 3) {
      html += '<polygon points="'+dPts+'" fill="'+dFill+'" stroke="'+dStroke+'" stroke-width="4" stroke-dasharray="12,8" />';
    } else {
      html += '<polyline points="'+dPts+'" fill="none" stroke="'+dStroke+'" stroke-width="4" stroke-dasharray="10,6" />';
    }
    if(drawTool === 'polygon') {
      draftPoints.forEach((p, i) => {
        html += '<circle cx="'+(p.x*1000).toFixed(1)+'" cy="'+(p.y*1000).toFixed(1)+'" r="9" fill="'+dStroke+'" stroke="#000" stroke-width="2" />';
        html += '<text x="'+(p.x*1000+12).toFixed(1)+'" y="'+(p.y*1000-8).toFixed(1)+'" fill="#fff" font-size="20" font-weight="bold">'+(i+1)+'</text>';
      });
    }
  }
  svg.replaceChildren();
  svg.innerHTML = html;

  var infoTxt = '';
  if(drawTool === 'polygon') infoTxt = 'مضلع حر — ' + draftPoints.length + ' نقاط';
  else if(drawTool === 'rect') infoTxt = draftPoints.length >= 4 ? 'مستطيل — جاهز للإضافة (4 نقاط)' : 'مستطيل — اضغط واسحب على الصورة';
  else infoTxt = draftPoints.length >= 16 ? 'دائرة — جاهزة للإضافة (16 نقطة)' : 'دائرة — اسحب من المركز للخارج';
  document.getElementById('draftInfo').innerText = infoTxt;
}

function suggestNextZoneName(baseName) {
  var raw = String(baseName || '').trim() || ('منطقة ' + savedZones.length);
  var m = raw.match(/^(.*?)(\d+)\s*$/);
  var prefix = m ? m[1] : (raw + ' ');
  var num = m ? (parseInt(m[2], 10) + 1) : 2;
  var used = {};
  savedZones.forEach(z => {
    if(z && z.zone_name) used[String(z.zone_name).trim()] = true;
  });
  var candidate = prefix + num;
  while(used[candidate]) {
    num += 1;
    candidate = prefix + num;
  }
  return candidate;
}

function loadZoneSettingsIntoForm(z, preserveExactName, skipFocus) {
  if(!z) return;
  var zMode = z.zone_mode || (z.severity === 'safe' ? 'safe' : (z.severity === 'warning' ? 'warning' : 'restricted'));
  selectZoneMode(zMode);
  if(zMode === 'warning') {
    setDwellPreset(Number(z.dwell_sec) > 0 ? Number(z.dwell_sec) : 5);
  }
  if(z.color) selectZoneColor(z.color);
  var escSel = document.getElementById('zoneEscalationSel');
  if(escSel && z.escalation_action) escSel.value = z.escalation_action;
  selectScheduleMode(z.schedule_mode === 'scheduled' ? 'scheduled' : 'always');
  var fromInp = document.getElementById('zoneFromInp');
  var toInp = document.getElementById('zoneToInp');
  if(fromInp && z.active_from) fromInp.value = z.active_from;
  if(toInp && z.active_to) toInp.value = z.active_to;
  var linked = Array.isArray(z.linked_rule_ids) ? z.linked_rule_ids.map(x => Number(x)) : [];
  document.querySelectorAll('.zone-rule-cb').forEach(cb => {
    var val = parseInt(cb.value, 10);
    cb.checked = linked.indexOf(val) !== -1;
  });
  var polInp = document.getElementById('zonePolicyInp');
  if(polInp) polInp.value = z.policy_ar || '';
  var nameInp = document.getElementById('zoneNameInp');
  if(nameInp) {
    nameInp.value = preserveExactName ? (z.zone_name || '') : suggestNextZoneName(z.zone_name || '');
    if(!skipFocus) nameInp.focus();
  }
}

function updateZoneCanvasModeUI() {
  var banner = document.getElementById('zoneCanvasModeBanner');
  var txtEl = document.getElementById('zoneCanvasModeText');
  var topBtn = document.getElementById('finishZoneTopBtn');
  var formBtn = document.getElementById('finishZoneFormBtn');
  if(redrawZoneIndex >= 0 && savedZones[redrawZoneIndex]) {
    var zTarget = savedZones[redrawZoneIndex];
    if(txtEl) txtEl.innerText = '✏️ إعادة رسم الشكل للمنطقة: "' + (zTarget.zone_name || ('منطقة ' + (redrawZoneIndex + 1))) + '" — ارسم المضلع الجديد على الصورة مع الاحتفاظ بجميع القواعد والإعدادات.';
    if(banner) banner.style.display = 'flex';
    if(topBtn) topBtn.innerText = 'حفظ الشكل الجديد';
    if(formBtn) formBtn.innerText = 'حفظ الشكل الجديد';
  } else if(cloneSourceName) {
    if(txtEl) txtEl.innerText = '📋 وضع نسخ القواعد من "' + cloneSourceName + '" — ارسم المضلع الجديد في المكان المطلوب ثم اضغط (إنهاء المنطقة).';
    if(banner) banner.style.display = 'flex';
    if(topBtn) topBtn.innerText = 'إنهاء المنطقة';
    if(formBtn) formBtn.innerText = 'إضافة المنطقة للقائمة';
  } else {
    if(banner) banner.style.display = 'none';
    if(txtEl) txtEl.innerText = '';
    if(topBtn) topBtn.innerText = 'إنهاء المنطقة';
    if(formBtn) formBtn.innerText = 'إضافة المنطقة للقائمة';
  }
}

function cancelZoneCanvasMode() {
  redrawZoneIndex = -1;
  cloneSourceName = '';
  isDragging = false;
  dragStart = null;
  draftPoints = [];
  updateZoneCanvasModeUI();
  renderZonesSvg();
}

function cloneAndRedrawZone(evt, idx) {
  if(evt && evt.stopPropagation) { evt.stopPropagation(); evt.preventDefault(); }
  var i = Number(idx);
  if(isNaN(i) || i < 0 || i >= savedZones.length) return;
  var src = savedZones[i];
  redrawZoneIndex = -1;
  cloneSourceName = src.zone_name || ('منطقة ' + (i + 1));
  loadZoneSettingsIntoForm(src, false, true);
  var tmplSel = document.getElementById('zoneTemplateSel');
  if(tmplSel) tmplSel.value = String(i);
  setMonitorView('draw');
  setDrawTool('polygon');
  updateZoneCanvasModeUI();
  var stage = document.getElementById('drawStage');
  if(stage && stage.scrollIntoView) {
    try { stage.scrollIntoView({ behavior: 'smooth', block: 'center' }); } catch(e) {}
  }
  showToast('تم نسخ قواعد وإعدادات "' + cloneSourceName + '" — ارسم المضلع الجديد الآن على الصورة', false);
}

function startRedrawZoneShape(evt, idx) {
  if(evt && evt.stopPropagation) { evt.stopPropagation(); evt.preventDefault(); }
  var i = Number(idx);
  if(isNaN(i) || i < 0 || i >= savedZones.length) return;
  var src = savedZones[i];
  cloneSourceName = '';
  redrawZoneIndex = i;
  loadZoneSettingsIntoForm(src, true, true);
  setMonitorView('draw');
  setDrawTool('polygon');
  updateZoneCanvasModeUI();
  var stage = document.getElementById('drawStage');
  if(stage && stage.scrollIntoView) {
    try { stage.scrollIntoView({ behavior: 'smooth', block: 'center' }); } catch(e) {}
  }
  showToast('ارسم الشكل الجديد للمنطقة "' + (src.zone_name || ('منطقة ' + (i + 1))) + '" ثم اضغط حفظ الشكل الجديد', false);
}

function applyZoneTemplateFromSelect(idxStr) {
  if(idxStr === '' || idxStr === null || idxStr === undefined) return;
  var idx = parseInt(idxStr, 10);
  if(!isNaN(idx) && idx >= 0 && idx < savedZones.length) {
    loadZoneSettingsIntoForm(savedZones[idx]);
  }
}

function cloneZoneSettings(evt, idx) {
  if(evt && evt.stopPropagation) { evt.stopPropagation(); evt.preventDefault(); }
  var i = Number(idx);
  if(isNaN(i) || i < 0 || i >= savedZones.length) return;
  loadZoneSettingsIntoForm(savedZones[i]);
  var tmplSel = document.getElementById('zoneTemplateSel');
  if(tmplSel) tmplSel.value = String(i);
}

function duplicateZoneShape(evt, idx) {
  if(evt && evt.stopPropagation) { evt.stopPropagation(); evt.preventDefault(); }
  var i = Number(idx);
  if(isNaN(i) || i < 0 || i >= savedZones.length) return;
  var src = savedZones[i];
  if(!src || !Array.isArray(src.points) || src.points.length < 3) return;
  var xs = src.points.map(p => p.x), ys = src.points.map(p => p.y);
  var maxX = Math.max.apply(null, xs), minX = Math.min.apply(null, xs);
  var maxY = Math.max.apply(null, ys), minY = Math.min.apply(null, ys);
  var dx = (maxX + 0.04 <= 0.99) ? 0.04 : ((minX - 0.04 >= 0.01) ? -0.04 : (0.99 - maxX));
  var dy = (maxY + 0.04 <= 0.99) ? 0.04 : ((minY - 0.04 >= 0.01) ? -0.04 : (0.99 - maxY));
  var shiftedPts = src.points.map(p => ({
    x: Number(Math.max(0.01, Math.min(0.99, p.x + dx)).toFixed(4)),
    y: Number(Math.max(0.01, Math.min(0.99, p.y + dy)).toFixed(4))
  }));
  var clonedZone = {
    zone_id: 'Z' + (savedZones.length + 1) + '_' + (Date.now() % 10000),
    zone_name: suggestNextZoneName(src.zone_name || ('منطقة ' + (i + 1))),
    dwell_sec: Number(src.dwell_sec || 0),
    schedule_mode: src.schedule_mode || 'always',
    active_from: src.active_from || '22:00',
    active_to: src.active_to || '06:00',
    severity: src.severity || 'critical',
    zone_mode: src.zone_mode || 'restricted',
    color: src.color || '#ef4444',
    linked_rule_ids: Array.isArray(src.linked_rule_ids) ? src.linked_rule_ids.slice() : [],
    escalation_action: src.escalation_action || 'telegram_escalate',
    max_people: Number(src.max_people || 0),
    policy_ar: src.policy_ar || '',
    points: shiftedPts
  };
  savedZones.push(clonedZone);
  renderZonesSvg();
  renderZonesList();
  persistZonesQuietly();
}

function renderZoneRulesDrawerHtml(z, idx) {
  var linkedSet = {};
  (Array.isArray(z && z.linked_rule_ids) ? z.linked_rule_ids : []).forEach(rid => {
    var n = parseInt(rid, 10);
    if(!isNaN(n) && n > 0) linkedSet[String(n)] = true;
  });
  var activeRules = (Array.isArray(cachedRulebookRules) ? cachedRulebookRules : []).filter(
    r => r && (r.rule_type === 'hse_rule' || r.rule_type === 'sop_rule' || r.rule_type === 'sec_rule')
  );
  if(!activeRules.length) {
    return '<div class="zone-rules-drawer">' +
      '<div style="font-size:0.76rem; color:var(--muted);">لا توجد بنود نشطة في الكتالوج حالياً — أضف بنوداً من تبويب «كتالوج القوانين والذاكرة».</div>' +
      '<div style="display:flex; justify-content:flex-end;">' +
        '<button type="button" class="btn-g" style="padding:4px 10px; font-size:0.73rem;" onclick="toggleZoneRulesPanel(event, ' + idx + ')">إغلاق</button>' +
      '</div>' +
    '</div>';
  }
  var linkedList = [];
  var otherList = [];
  activeRules.forEach(r => {
    if(linkedSet[String(r.id)]) linkedList.push(r);
    else otherList.push(r);
  });
  var orderedRules = linkedList.concat(otherList);
  var rowsHtml = orderedRules.map(r => {
    var isChk = Boolean(linkedSet[String(r.id)]);
    var typeTag = (r.rule_type === 'sop_rule') ? '[SOP]' : ((r.rule_type === 'sec_rule') ? '[SEC]' : '[HSE]');
    var typeCol = (r.rule_type === 'sop_rule') ? '#38bdf8' : ((r.rule_type === 'sec_rule') ? '#fb923c' : '#f87171');
    var zLabel = (r.zone_name && r.zone_name !== 'عام') ? (' <span style="color:var(--muted); font-size:0.69rem;">(' + escHtml(r.zone_name) + ')</span>') : '';
    return '<label class="zone-rule-row' + (isChk ? ' is-linked' : '') + '">' +
      '<input type="checkbox" class="zone-inline-rule-cb" data-zidx="' + idx + '" value="' + escHtml(String(r.id)) + '"' + (isChk ? ' checked' : '') + ' style="width:auto; margin-top:3px; accent-color:#38bdf8;">' +
      '<div style="flex:1;">' +
        '<span style="color:' + typeCol + '; font-weight:700; font-size:0.69rem; margin-left:5px;">' + typeTag + '</span>' +
        '<span style="color:#e2e8f0;">' + escHtml(r.rule_text || '') + '</span>' + zLabel +
      '</div>' +
    '</label>';
  }).join('');
  return '<div class="zone-rules-drawer">' +
    '<div style="display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:0.75rem; color:var(--muted);">' +
      '<span>البنود المرتبطة بالمنطقة (المحددة أولاً):</span>' +
      '<span style="color:#7dd3fc; font-weight:600;">' + linkedList.length + ' / ' + orderedRules.length + '</span>' +
    '</div>' +
    '<div class="zone-rules-scroll">' + rowsHtml + '</div>' +
    '<div style="display:flex; justify-content:flex-end; gap:6px;">' +
      '<button type="button" class="btn-g" style="padding:4px 10px; font-size:0.73rem;" onclick="toggleZoneRulesPanel(event, ' + idx + ')">إغلاق</button>' +
      '<button type="button" class="btn-green" style="padding:4px 12px; font-size:0.73rem;" onclick="saveZoneInlineRules(event, ' + idx + ')">حفظ البنود</button>' +
    '</div>' +
  '</div>';
}

async function toggleZoneRulesPanel(evt, idx) {
  if(evt && evt.stopPropagation) { evt.stopPropagation(); evt.preventDefault(); }
  var i = Number(idx);
  if(isNaN(i) || i < 0 || i >= savedZones.length) return;
  if(openZoneRulesIdx === i) {
    openZoneRulesIdx = -1;
    renderZonesList();
    return;
  }
  openZoneRulesIdx = i;
  if(!Array.isArray(cachedRulebookRules) || !cachedRulebookRules.length) {
    await loadMemory();
  }
  renderZonesList();
}

async function saveZoneInlineRules(evt, idx) {
  if(evt && evt.stopPropagation) { evt.stopPropagation(); evt.preventDefault(); }
  var i = Number(idx);
  if(isNaN(i) || i < 0 || i >= savedZones.length) return;
  var selectedIds = [];
  document.querySelectorAll('.zone-inline-rule-cb[data-zidx="' + i + '"]:checked').forEach(cb => {
    var v = parseInt(cb.value, 10);
    if(!isNaN(v) && v > 0 && selectedIds.indexOf(v) === -1) selectedIds.push(v);
  });
  savedZones[i].linked_rule_ids = selectedIds;
  openZoneRulesIdx = -1;
  renderZonesList();
  var ok = await persistZonesQuietly();
  if(ok) {
    showToast('تم حفظ بنود «' + (savedZones[i].zone_name || ('منطقة ' + (i + 1))) + '» (' + selectedIds.length + ' بند)', false);
  } else {
    showToast('تم تحديث البنود محلياً، تعذر الحفظ على الخادم.', true);
  }
}

function renderZonesList() {
  var listEl = document.getElementById('zonesList');
  var badgeEl = document.getElementById('zonesCountBadge');
  var tmplSel = document.getElementById('zoneTemplateSel');
  if(badgeEl) badgeEl.innerText = savedZones.length;
  if(tmplSel) {
    var prevVal = tmplSel.value;
    var optsHtml = '<option value="">-- اختر منطقة لنسخ إعداداتها (اختياري) --</option>';
    savedZones.forEach((z, idx) => {
      optsHtml += '<option value="'+idx+'">'+escHtml(z.zone_name || ('منطقة '+(idx+1)))+'</option>';
    });
    tmplSel.innerHTML = optsHtml;
    if(prevVal !== '' && Number(prevVal) < savedZones.length) tmplSel.value = prevVal;
  }
  if(!savedZones.length) {
    openZoneRulesIdx = -1;
    listEl.innerHTML = '<p style="color:var(--muted); font-size:0.82rem;">لا توجد مناطق مرسومة حالياً.</p>';
    return;
  }
  var escLabels = {
    telegram_escalate: 'تصعيد فوري لتليجرام',
    pending_review: 'مراجعة المشرف أولاً',
    log_only: 'توثيق في السجل فقط',
    no_alert: 'بدون إنذار'
  };
  listEl.innerHTML = savedZones.map((z, idx) => {
    var schedTxt = z.schedule_mode === 'scheduled' ? ('مجدول ' + escHtml(z.active_from) + '–' + escHtml(z.active_to)) : '24/7';
    var zMode = z.zone_mode || (z.severity === 'safe' ? 'safe' : (z.severity === 'warning' ? 'warning' : 'restricted'));
    var zColor = z.color || (zMode === 'safe' ? '#3b82f6' : (zMode === 'warning' ? '#f59e0b' : '#ef4444'));
    var modeBg = hexToRgba(zColor, 0.16);
    var modeLabel = (zMode === 'safe') ? 'منطقة آمنة / استراحة' : ((zMode === 'warning') ? 'مراقبة وتحذير' : 'خطرة / محظورة');
    var dwellTxt = (zMode === 'safe') ? 'معفى' : ((Number(z.dwell_sec) === 0) ? 'فوري' : (z.dwell_sec + 'ث'));
    var escTxt = escLabels[z.escalation_action] || 'تصعيد فوري لتليجرام';
    var linkedCnt = Array.isArray(z.linked_rule_ids) ? z.linked_rule_ids.length : 0;
    var isDrawerOpen = (openZoneRulesIdx === idx);
    var arrowChar = isDrawerOpen ? '▴' : '▾';
    var polTxt = z.policy_ar || (linkedCnt ? ('مرتبطة بـ ' + linkedCnt + ' بند من الكتالوج') : 'لائحة السلامة العامة');
    var drawerHtml = isDrawerOpen ? renderZoneRulesDrawerHtml(z, idx) : '';
    var editRulesBtnLbl = isDrawerOpen
      ? ('إخفاء البنود <span class="zone-arrow">▴</span>')
      : ('تعديل البنود (' + linkedCnt + ') <span class="zone-arrow">▾</span>');
    return '<div class="zone-item" style="border-right:4px solid '+escHtml(zColor)+';">' +
      '<div class="zone-item-head">' +
        '<div style="flex:1;">' +
          '<div style="display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-bottom:4px;">' +
            '<span style="width:10px; height:10px; border-radius:999px; display:inline-block; background:'+escHtml(zColor)+';"></span>' +
            '<strong style="color:#f8fafc;">'+escHtml(z.zone_name)+'</strong>' +
            '<span style="background:'+modeBg+'; color:'+escHtml(zColor)+'; border:1px solid '+escHtml(zColor)+'; padding:1px 7px; border-radius:999px; font-size:0.70rem; font-weight:600;">'+modeLabel+'</span>' +
            '<span style="background:rgba(255,255,255,0.05); color:#cbd5e1; border:1px solid var(--border); padding:1px 7px; border-radius:999px; font-size:0.69rem;">⚡ '+escTxt+'</span>' +
            '<button type="button" class="zone-rules-toggle'+(isDrawerOpen ? ' is-open' : '')+'" onclick="toggleZoneRulesPanel(event, '+idx+')" title="عرض وتعديل بنود اللائحة المرتبطة">'+linkedCnt+' بند لائحة <span class="zone-arrow">'+arrowChar+'</span></button>' +
            '<span style="font-size:0.72rem; color:var(--muted);">'+dwellTxt+' | '+schedTxt+'</span>' +
          '</div>' +
          '<div style="font-size:0.77rem; color:#cbd5e1; cursor:pointer;" onclick="toggleZoneRulesPanel(event, '+idx+')" title="اضغط لعرض وتعديل البنود">📜 '+escHtml(polTxt)+' <span class="zone-arrow" style="color:#7dd3fc;">'+arrowChar+'</span></div>' +
        '</div>' +
        '<div class="zone-actions-row">' +
          '<button type="button" class="btn-zone-rules'+(isDrawerOpen ? ' is-open' : '')+'" onclick="toggleZoneRulesPanel(event, '+idx+')">'+editRulesBtnLbl+'</button>' +
          '<button type="button" class="btn-g" style="padding:4px 8px; font-size:0.72rem; white-space:nowrap;" onclick="cloneAndRedrawZone(event, '+idx+')">نسخ ورسم جديد</button>' +
          '<button type="button" class="btn-g" style="padding:4px 8px; font-size:0.72rem; white-space:nowrap;" onclick="startRedrawZoneShape(event, '+idx+')">إعادة رسم</button>' +
          '<button type="button" class="btn-del" style="padding:4px 8px; font-size:0.72rem; white-space:nowrap;" onclick="deleteZone(event, '+idx+')">حذف</button>' +
        '</div>' +
      '</div>' +
      drawerHtml +
      '</div>';
  }).join('');
}

function finishZone(skipPersist) {
  if(draftPoints.length < 3) {
    if(!skipPersist) alert('يرجى رسم منطقة على الصورة أولاً (3 نقاط على الأقل أو سحب مستطيل/دائرة).');
    return false;
  }
  var nameInp = document.getElementById('zoneNameInp');
  var dwellInp = document.getElementById('zoneDwellInp');
  var polInp = document.getElementById('zonePolicyInp');
  var escSel = document.getElementById('zoneEscalationSel');
  var fromInp = document.getElementById('zoneFromInp');
  var toInp = document.getElementById('zoneToInp');

  if(redrawZoneIndex >= 0 && savedZones[redrawZoneIndex]) {
    var targetZone = savedZones[redrawZoneIndex];
    targetZone.points = draftPoints.slice();
    var updatedName = targetZone.zone_name || ('منطقة ' + (redrawZoneIndex + 1));
    redrawZoneIndex = -1;
    cloneSourceName = '';
    draftPoints = [];
    isDragging = false;
    dragStart = null;
    updateZoneCanvasModeUI();
    renderZonesSvg();
    renderZonesList();
    if(!skipPersist) {
      persistZonesQuietly();
      showToast('تم تحديث شكل "' + updatedName + '" مع الاحتفاظ بجميع القواعد والإعدادات', false);
    }
    return true;
  }

  var zMode = selectedZoneMode || 'restricted';
  var sev = (zMode === 'safe') ? 'safe' : ((zMode === 'warning') ? 'warning' : 'critical');
  var defaultName = (zMode === 'safe') ? ('استراحة ' + (savedZones.length + 1)) : ('منطقة ' + (savedZones.length + 1));
  var name = (nameInp ? nameInp.value.trim() : '') || defaultName;
  var dwell = (zMode === 'warning') ? (parseFloat(dwellInp ? dwellInp.value : '') || selectedDwellSec || 5.0) : 0.0;
  var linkedIds = [];
  document.querySelectorAll('.zone-rule-cb:checked').forEach(cb => {
    var v = parseInt(cb.value, 10);
    if(!isNaN(v) && v > 0 && linkedIds.indexOf(v) === -1) linkedIds.push(v);
  });
  var defaultPol = (zMode === 'safe') ? 'منطقة آمنة / استراحة — مسموح بخلع الخوذة والفيست العاكس (بدون إنذار)' : ((zMode === 'warning') ? 'مراقبة الالتزام بإجراءات السلامة والتشغيل' : 'ممنوع دخول المنطقة بدون الالتزام بمعدات الوقاية واللائحة');
  var policyAr = (polInp ? polInp.value.trim() : '') || (linkedIds.length ? '' : defaultPol);
  var escAct = (escSel && escSel.value) ? escSel.value : ((zMode === 'safe') ? 'no_alert' : ((zMode === 'warning') ? 'pending_review' : 'telegram_escalate'));
  if(zMode === 'safe') escAct = 'no_alert';
  var zCol = selectedZoneColor || ((zMode === 'safe') ? '#3b82f6' : ((zMode === 'warning') ? '#f59e0b' : '#ef4444'));
  var sched = selectedScheduleMode;
  var aFrom = (fromInp && fromInp.value) ? fromInp.value : '22:00';
  var aTo = (toInp && toInp.value) ? toInp.value : '06:00';

  savedZones.push({
    zone_id: 'Z' + (savedZones.length + 1) + '_' + (Date.now() % 10000),
    zone_name: name,
    dwell_sec: dwell,
    schedule_mode: sched,
    active_from: aFrom,
    active_to: aTo,
    severity: sev,
    zone_mode: zMode,
    color: zCol,
    linked_rule_ids: linkedIds,
    escalation_action: escAct,
    max_people: 0,
    policy_ar: policyAr,
    points: draftPoints.slice()
  });
  var keepChk = document.getElementById('keepZoneSettingsChk');
  var keepCfg = keepChk ? Boolean(keepChk.checked) : true;
  cloneSourceName = '';
  draftPoints = [];
  isDragging = false;
  dragStart = null;
  if(keepCfg) {
    if(nameInp) nameInp.value = suggestNextZoneName(name);
  } else {
    if(nameInp) nameInp.value = '';
    if(polInp) polInp.value = '';
    document.querySelectorAll('.zone-rule-cb').forEach(cb => { cb.checked = false; });
  }
  var ruleSearchInp = document.getElementById('zoneRuleSearch');
  if(ruleSearchInp) ruleSearchInp.value = '';
  filterZoneRulebookList();
  updateZoneCanvasModeUI();
  renderZonesSvg();
  renderZonesList();
  if(!skipPersist) persistZonesQuietly();
  return true;
}

function undoDraftPoint() {
  if(drawTool !== 'polygon') {
    clearDraftZone();
    return;
  }
  if(draftPoints.length > 0) {
    draftPoints.pop();
    renderZonesSvg();
  }
}

function clearDraftZone() {
  isDragging = false;
  dragStart = null;
  draftPoints = [];
  renderZonesSvg();
}

function deleteZone(evt, idx) {
  if(evt && evt.stopPropagation) {
    evt.stopPropagation();
    evt.preventDefault();
  }
  var i = Number(idx);
  if(!isNaN(i) && i >= 0 && i < savedZones.length) {
    if(redrawZoneIndex === i) redrawZoneIndex = -1;
    else if(redrawZoneIndex > i) redrawZoneIndex -= 1;
    if(openZoneRulesIdx === i) openZoneRulesIdx = -1;
    else if(openZoneRulesIdx > i) openZoneRulesIdx -= 1;
    savedZones.splice(i, 1);
    updateZoneCanvasModeUI();
    renderZonesSvg();
    renderZonesList();
    persistZonesQuietly();
  }
}

function clearAllZones() {
  savedZones = [];
  draftPoints = [];
  isDragging = false;
  dragStart = null;
  redrawZoneIndex = -1;
  openZoneRulesIdx = -1;
  cloneSourceName = '';
  updateZoneCanvasModeUI();
  renderZonesSvg();
  renderZonesList();
  persistZonesQuietly();
}

async function uploadSelectedVideo() {
  var inp = document.getElementById('vidUploadInp');
  if(!inp.files || !inp.files.length) return;
  var btn = document.getElementById('uploadBtn');
  var msg = document.getElementById('statusMsg');
  var fd = new FormData();
  fd.append('file', inp.files[0]);

  btn.disabled = true; btn.innerText = 'جاري الرفع...';
  msg.style.display = 'block'; msg.innerText = 'جاري رفع الفيديو...';

  try {
    var res = await fetch('/api/upload_video', { method: 'POST', body: fd });
    var d = await res.json();
    if(!res.ok) {
      msg.innerText = d.detail || 'فشل رفع الفيديو.';
    } else {
      msg.innerText = d.message;
      var vSel = document.getElementById('vidSel');
      if(d.available_videos) {
        vSel.innerHTML = d.available_videos.map(v => '<option value="'+escHtml(v)+'" '+(v===d.filename?'selected':'')+'>'+escHtml(v)+'</option>').join('');
      }
      vSel.value = d.filename;
      await onVideoSourceChange();
    }
  } catch(e) {
    msg.innerText = 'حدث خطأ أثناء رفع الفيديو.';
  } finally {
    btn.disabled = false; btn.innerText = 'رفع فيديو';
    inp.value = '';
  }
}

async function saveAllZonesToServer() {
  if(Array.isArray(draftPoints) && draftPoints.length >= 3) {
    finishZone(true);
  }

  var btn = document.getElementById('applyAllBtn');
  var msg = document.getElementById('statusMsg');
  var vidSel = document.getElementById('vidSel');
  var autoChk = document.getElementById('autoAnomalyChk');
  var weaponChk = document.getElementById('weaponDetectChk');
  var liveAgentChk = document.getElementById('webcamAgentChk');
  var tamperChk = document.getElementById('tamperWatchdogChk');
  var simInp = document.getElementById('simTimeInput');

  var vs = (vidSel && vidSel.value) ? vidSel.value : 'test_6_people.mp4';
  var autoAn = autoChk ? Boolean(autoChk.checked) : true;
  var weaponEn = weaponChk ? Boolean(weaponChk.checked) : false;
  var liveAgentEn = liveAgentChk ? Boolean(liveAgentChk.checked) : true;
  var tamperEn = tamperChk ? Boolean(tamperChk.checked) : true;
  var simT = (simInp && simInp.value) ? simInp.value : '23:30';

  var payloadZones = (Array.isArray(savedZones) ? savedZones : [])
    .filter(z => z && Array.isArray(z.points) && z.points.length >= 3)
    .map((z, idx) => {
      var zMode = z.zone_mode || (z.severity === 'safe' ? 'safe' : (z.severity === 'warning' ? 'warning' : 'restricted'));
      var zSev = (zMode === 'safe') ? 'safe' : ((zMode === 'warning') ? 'warning' : 'critical');
      return {
        zone_id: String(z.zone_id || ('Z' + (idx + 1))),
        zone_name: String(z.zone_name || ('منطقة ' + (idx + 1))),
        dwell_sec: Number(z.dwell_sec) || 0.0,
        schedule_mode: (z.schedule_mode === 'scheduled') ? 'scheduled' : 'always',
        active_from: String(z.active_from || '22:00'),
        active_to: String(z.active_to || '06:00'),
        severity: zSev,
        zone_mode: zMode,
        color: String(z.color || ''),
        linked_rule_ids: Array.isArray(z.linked_rule_ids) ? z.linked_rule_ids.map(x => parseInt(x, 10)).filter(x => !isNaN(x) && x > 0) : [],
        escalation_action: String(z.escalation_action || ''),
        max_people: parseInt(z.max_people, 10) || 0,
        policy_ar: String(z.policy_ar || ''),
        points: z.points.map(p => ({ x: Number(p.x) || 0, y: Number(p.y) || 0 }))
      };
    });

  if(btn) { btn.disabled = true; btn.innerText = 'جاري الفحص والتحليل...'; }
  if(msg) {
    msg.style.display = 'block';
    msg.style.borderRightColor = 'var(--accent)';
    msg.innerText = 'جاري فحص الامتثال لكتالوج السلامة وتشغيل المناطق...';
  }

  try {
    var res = await fetch('/api/zones', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        video_source: vs,
        sim_time: simT,
        fire_drill: false,
        auto_anomaly_detect: autoAn,
        weapon_detect_enabled: weaponEn,
        webcam_agent_enabled: liveAgentEn,
        tamper_watchdog_enabled: tamperEn,
        webhook_url: '',
        zones: payloadZones
      })
    });

    var rawText = await res.text();
    var d = null;
    try { d = JSON.parse(rawText); } catch(_) {}

    if(!res.ok) {
      var errDetail = (d && (d.detail || d.message)) ? (typeof d.detail === 'string' ? d.detail : JSON.stringify(d.detail)) : (rawText || ('HTTP ' + res.status));
      throw new Error('فشل التحليل (' + res.status + '): ' + errDetail);
    }

    var okMsg = (d && d.message) ? d.message : 'تم الفحص الشامل بنجاح!';
    if(msg) {
      msg.style.borderRightColor = 'var(--green)';
      msg.innerText = okMsg;
    }
    showToast(okMsg, false);

    await loadData();

    var ts = Date.now();
    var refImg = document.getElementById('refImg');
    if(refImg) refImg.src = '/test_videos/camera_reference.jpg?t=' + ts;
    setMonitorView('recorded');
  } catch(err) {
    var errMsg = (err && err.message) ? err.message : 'حدث خطأ غير متوقع أثناء تشغيل الفحص الشامل.';
    if(msg) {
      msg.style.display = 'block';
      msg.style.borderRightColor = '#ef4444';
      msg.innerText = errMsg;
    }
    showToast(errMsg, true);
  } finally {
    if(btn) { btn.disabled = false; btn.innerText = 'تفعيل المراقبة على هذه الكاميرا'; }
  }
}

async function clearOldEvents() {
  var btn = document.getElementById('clearOldBtn');
  if(btn) btn.disabled = true;
  try {
    var res = await fetch('/api/events/clear', { method: 'POST' });
    var d = await res.json();
    if(!res.ok) {
      showToast(d.detail || 'تعذر مسح السجل القديم.', true);
    } else {
      showToast(d.message || 'تم مسح السجل القديم بنجاح.', false);
      await loadData();
    }
  } catch(e) {
    showToast('حدث خطأ أثناء مسح السجل القديم.', true);
  } finally {
    if(btn) btn.disabled = false;
  }
}

function goTrack(sec) {
  openTab('t-monitor', document.querySelectorAll('.nav-item')[0]);
  setMonitorView('recorded', Number(sec) || 0);
}

async function loadData() {
  var res = await fetch('/api/events');
  var d = await res.json();
  hasProcessedStream = Boolean(d.has_processed_stream);

  var vSel = document.getElementById('vidSel');
  var curVal = vSel.value || (d.config && d.config.video_source) || 'test_6_people.mp4';
  if(d.available_videos) {
    vSel.innerHTML = d.available_videos.map(v => '<option value="'+escHtml(v)+'" '+(v===curVal?'selected':'')+'>'+escHtml(v)+'</option>').join('');
  }
  if(d.config) {
    savedZones = Array.isArray(d.config.zones) ? d.config.zones : [];
    var simTimeEl = document.getElementById('simTimeInput');
    if(simTimeEl && d.config.sim_time) simTimeEl.value = d.config.sim_time;
    var aChk = document.getElementById('autoAnomalyChk');
    if(aChk) aChk.checked = d.config.auto_anomaly_detect !== false;
    var wChk = document.getElementById('weaponDetectChk');
    if(wChk) wChk.checked = Boolean(d.config.weapon_detect_enabled);
    var laChk = document.getElementById('webcamAgentChk');
    if(laChk) laChk.checked = d.config.webcam_agent_enabled !== false;
    var twChk = document.getElementById('tamperWatchdogChk');
    if(twChk) twChk.checked = d.config.tamper_watchdog_enabled !== false;
    renderZonesSvg();
    renderZonesList();
  }

  var brCount = Number(d.confirmed_count != null ? d.confirmed_count : (d.breach_count || 0));
  var penCount = Number(d.pending_review_count || 0);
  var disCount = Number(d.dismissed_count || 0);
  var activeTotal = Number(d.active_total_count != null ? d.active_total_count : (brCount + penCount + Number(d.logged_only_count || 0)));
  var compRate = (typeof d.compliance_rate_pct === 'number') ? d.compliance_rate_pct : (brCount === 0 ? 100 : 0);
  var memCount = Number(d.memory_count || 0);
  var totalDet = Number(d.total_detected_count || 0);
  var savedEv = Number(d.saved_event_count != null ? d.saved_event_count : activeTotal);
  var dedupCount = Number(d.deduplicated_count || 0);
  var savedPct = (typeof d.storage_saved_pct === 'number') ? d.storage_saved_pct : 0;

  var topActEl = document.getElementById('topTotalActiveCnt');
  if(topActEl) topActEl.innerText = activeTotal;
  document.getElementById('brCnt').innerText = brCount;
  document.getElementById('topPendingCnt').innerText = penCount;
  var topCompEl = document.getElementById('topCompliancePct');
  if(topCompEl) topCompEl.innerText = compRate + '%';
  document.getElementById('topSavedPct').innerText = savedPct + '%';
  document.getElementById('topMemCnt').innerText = memCount;

  var navPen = document.getElementById('navPendingBadge');
  if(navPen) {
    navPen.innerText = activeTotal;
    navPen.style.display = activeTotal > 0 ? 'inline-block' : 'none';
  }
  var navMem = document.getElementById('navMemBadge');
  if(navMem) navMem.innerText = memCount;

  var kpiTotEl = document.getElementById('kpiTotalActive');
  if(kpiTotEl) kpiTotEl.innerText = activeTotal;
  document.getElementById('kpiConfirmed').innerText = brCount;
  document.getElementById('kpiPending').innerText = penCount;
  var kpiCompEl = document.getElementById('kpiComplianceRate');
  if(kpiCompEl) kpiCompEl.innerText = compRate + '%';
  document.getElementById('kpiDismissed').innerText = disCount;
  var kpiDedupEl = document.getElementById('kpiDedupCount');
  if(kpiDedupEl) kpiDedupEl.innerText = dedupCount;
  document.getElementById('kpiStorageSaved').innerText = savedPct + '%';
  document.getElementById('kpiStorageSub').innerText = savedEv + ' مسجّل من أصل ' + totalDet + ' مرصود';

  var aiSt = d.ai_status || {};
  var ppeLoaded = Boolean(aiSt.ppe_model_loaded);
  var ppeClasses = Array.isArray(aiSt.ppe_model_classes) ? aiSt.ppe_model_classes : [];
  var wLoaded = Boolean(aiSt.weapon_model_loaded);
  var wEnabled = Boolean(d.config && d.config.weapon_detect_enabled);
  var gModel = aiSt.gemini_model_used || '';
  var qExhausted = Boolean(aiSt.quota_exhausted);

  var ppePill = ppeLoaded
    ? '<span class="pill" style="border-color:rgba(16,185,129,0.35); color:#6ee7b7;">PPE: نشط ('+escHtml(ppeClasses.slice(0, 5).join(', '))+'...)</span>'
    : '<span class="pill" style="border-color:var(--border); color:#cbd5e1;">PPE: عبر Gemini Vision</span>';
  var gPill = qExhausted
    ? '<span class="pill" style="border-color:rgba(245,158,11,0.45); color:#fcd34d;">Gemini HSE AI: تحذير حصة API (429)</span>'
    : (gModel
        ? '<span class="pill" style="border-color:rgba(16,185,129,0.35); color:#6ee7b7;">Gemini HSE AI: نشط ('+escHtml(gModel)+')</span>'
        : '<span class="pill" style="border-color:var(--border); color:#cbd5e1;">Gemini HSE AI: جاهز</span>');
  var indLoaded = Boolean(aiSt.industrial_model_loaded);
  var indBackend = aiSt.industrial_model_backend || '';
  var indPill = indLoaded
    ? '<span class="pill" style="border-color:var(--border); color:#e2e8f0;">YOLO-World: نشط (معدات ومركبات)</span>'
    : '<span class="pill" style="border-color:var(--border); color:#cbd5e1;">YOLO-World: احتياطي ('+escHtml(indBackend || 'COCO/PPE')+')</span>';
  var wPill = (wEnabled && wLoaded)
    ? '<span class="pill" style="border-color:rgba(245,158,11,0.4); color:#fcd34d;">كشف الأسلحة: مفعّل</span>'
    : '';
  var ePill = '<span class="pill" style="border-color:var(--border); color:#cbd5e1;">Event-Driven: توفير '+savedPct+'%</span>';
  var laSt = d.live_agent_status || {};
  var laEnabled = (laSt.enabled !== undefined) ? Boolean(laSt.enabled) : true;
  var laPill = laEnabled
    ? '<span class="pill" style="border-color:rgba(56,189,248,0.35); color:#7dd3fc;">Live Agent: نشط ('+Number(laSt.calls_used || 0)+'/'+Number(laSt.max_calls || 12)+')</span>'
    : '<span class="pill" style="border-color:var(--border); color:#94a3b8;">Live Agent: متوقف</span>';
  var twSt = d.tamper_watchdog_status || {};
  var twEnabled = (twSt.enabled !== undefined) ? Boolean(twSt.enabled) : true;
  var twPill = twEnabled
    ? '<span class="pill" style="border-color:rgba(16,185,129,0.35); color:#6ee7b7;">OpenCV Watchdog: نشط</span>'
    : '<span class="pill" style="border-color:var(--border); color:#94a3b8;">OpenCV Watchdog: متوقف</span>';

  ['aiStatusStrip1', 'aiStatusStrip2'].forEach(sid => {
    var sEl = document.getElementById(sid);
    if(sEl) sEl.innerHTML = ppePill + indPill + gPill + laPill + twPill + ePill + wPill;
  });

  var topEngTxt = document.getElementById('topEnginesTxt');
  var topEngDot = document.getElementById('topEnginesDot');
  var anyEngineOn = ppeLoaded || indLoaded || laEnabled || twEnabled || Boolean(gModel);
  if(topEngTxt) {
    topEngTxt.innerText = qExhausted ? 'المحركات (تنبيه حصة)' : (anyEngineOn ? 'المحركات نشطة' : 'المحركات متوقفة');
  }
  if(topEngDot) {
    topEngDot.style.background = qExhausted ? '#f59e0b' : (anyEngineOn ? '#10b981' : '#64748b');
  }

  var tgBot = d.telegram_bot || {};
  var tgBadge = document.getElementById('tgStatusBadge');
  if(tgBadge) {
    if(tgBot.running) {
      tgBadge.innerText = 'Telegram: بوت تفاعلي ثنائي الاتجاه (نشط)';
      tgBadge.style.borderColor = 'rgba(16,185,129,0.5)';
      tgBadge.style.color = '#6ee7b7';
    } else {
      tgBadge.innerText = 'Telegram: غير نشط (تحقق من .env)';
      tgBadge.style.borderColor = 'rgba(245,158,11,0.5)';
      tgBadge.style.color = '#fcd34d';
    }
  }

  var qMsg = '⚠️ تنبيه: تم بلوغ الحد المجاني لحصة Gemini API (429 RESOURCE_EXHAUSTED). محرك كشف معدات السلامة والمناطق المحلي ما زال يعمل بدقة.';
  ['quotaBanner1', 'quotaBanner2'].forEach(bid => {
    var bEl = document.getElementById(bid);
    if(bEl) {
      bEl.style.display = qExhausted ? 'block' : 'none';
      if(qExhausted) bEl.innerText = qMsg;
    }
  });

  var banner = document.getElementById('alarmBanner');
  var critEmergencies = Array.isArray(d.active_critical_emergencies) ? d.active_critical_emergencies : [];
  if(critEmergencies.length > 0) {
    banner.style.display = 'flex';
    var em0 = critEmergencies[0];
    var isFireEm = (em0.type === 'fire_smoke');
    var isTamperEm = (em0.type === 'camera_tampering');
    var emZone = em0.zone_name || 'الموقع العام';
    var emTimeTxt = em0.time_sec ? (' — عند الثانية ' + em0.time_sec + 'ث') : '';
    if(isTamperEm) {
      document.getElementById('alarmTitle').innerText = '🚨 تنبيه حرج: عطل أو حجب الكاميرا — ' + (em0.title_ar || 'Camera Tampering') + emTimeTxt;
    } else {
      document.getElementById('alarmTitle').innerText = isFireEm
        ? ('🚨 طوارئ حريق مؤكدة — ' + emZone + emTimeTxt)
        : ('🚨 رصد حادث عمل حرج — توثيق فوري — ' + emZone + emTimeTxt);
    }
    document.getElementById('alarmDesc').innerText = em0.summary || 'تم تفعيل بروتوكول الطوارئ الميداني وتوثيق الحادث في ملف التحقيق الرسمي.';
  } else {
    banner.style.display = 'none';
    stopSirenSound();
  }
  renderIotControlStrip(d.iot_state || {});

  function formatSecClock(sec) {
    var s = Math.max(0, Math.round(Number(sec) || 0));
    var m = Math.floor(s / 60);
    var r = s % 60;
    return m + ':' + (r < 10 ? '0' + r : r);
  }

  function renderCorrelationBadge(occCount, firstSec, lastSec) {
    var cnt = Number(occCount) || 1;
    if(cnt <= 1) return '';
    var spanTxt = formatSecClock(firstSec) + ' - ' + formatSecClock(lastSec);
    return '<div style="font-size:0.73rem; color:#fde68a; background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.35); padding:3px 8px; border-radius:6px;">🔗 مرتبط: '+cnt+' رصدات متتالية ('+spanTxt+')</div>';
  }

  function renderActionBadge(execAct) {
    if(!execAct) return '';
    var map = {
      telegram_escalate: { lbl: 'إجراء المدير: تصعيد فوري لتليجرام', col: '#f87171', bg: 'rgba(239,68,68,0.12)' },
      pending_review: { lbl: 'إجراء المدير: تحويل لمراجعة المشرف', col: '#fbbf24', bg: 'rgba(245,158,11,0.12)' },
      log_only: { lbl: 'إجراء المدير: توثيق في السجل فقط', col: '#7dd3fc', bg: 'rgba(56,189,248,0.12)' }
    };
    var info = map[execAct];
    if(!info) return '';
    return '<div style="font-size:0.73rem; color:'+info.col+'; background:'+info.bg+'; border:1px solid '+info.col+'; padding:3px 8px; border-radius:6px;">⚡ '+info.lbl+'</div>';
  }

  function renderAiBadges(aiVer, isThreat, sev, tgSent, confScore, revStatus) {
    var out = '<div style="display:flex; gap:5px; flex-wrap:wrap; margin:6px 0;">';
    if(typeof confScore === 'number' && confScore > 0) {
      var cCol = confScore >= 85 ? '#10b981' : (confScore >= 60 ? '#f59e0b' : '#94a3b8');
      out += '<span style="background:rgba(255,255,255,0.05); color:'+cCol+'; border:1px solid '+cCol+'; padding:2px 7px; border-radius:999px; font-size:0.71rem; font-weight:600;">ثقة '+confScore+'%</span>';
    }
    if(revStatus === 'auto_dispatched' || revStatus === 'approved') {
      out += '<span style="background:rgba(16,185,129,0.16); color:#6ee7b7; border:1px solid #10b981; padding:2px 7px; border-radius:999px; font-size:0.71rem; font-weight:600;">تصعيد مؤكد (Telegram)</span>';
    } else if(revStatus === 'pending_review') {
      out += '<span style="background:rgba(245,158,11,0.16); color:#fcd34d; border:1px solid #f59e0b; padding:2px 7px; border-radius:999px; font-size:0.71rem; font-weight:600;">بانتظار مراجعة المشرف</span>';
    } else if(revStatus === 'logged_only') {
      out += '<span style="background:rgba(56,189,248,0.14); color:#7dd3fc; border:1px solid #38bdf8; padding:2px 7px; border-radius:999px; font-size:0.71rem; font-weight:600;">توثيق في السجل (بدون تصعيد)</span>';
    } else if(revStatus === 'dismissed_ai' || revStatus === 'dismissed_human' || (aiVer && !isThreat)) {
      out += '<span style="background:rgba(148,163,184,0.16); color:#cbd5e1; border:1px solid #64748b; padding:2px 7px; border-radius:999px; font-size:0.71rem; font-weight:600;">مستبعد (مطابق للائحة / الذاكرة)</span>';
    }
    if(sev) {
      var sevArMap = { Critical: 'خطورة حرجة', High: 'خطورة عالية', Medium: 'خطورة متوسطة', Low: 'منخفضة' };
      var sCol = sev === 'Critical' ? '#ef4444' : (sev === 'High' ? '#f97316' : (sev === 'Medium' ? '#f59e0b' : '#10b981'));
      out += '<span style="background:rgba(255,255,255,0.05); color:'+sCol+'; border:1px solid '+sCol+'; padding:2px 7px; border-radius:999px; font-size:0.71rem; font-weight:600;">'+(sevArMap[sev] || escHtml(sev))+'</span>';
    }
    if(tgSent) {
      out += '<span style="background:rgba(56,189,248,0.14); color:#7dd3fc; border:1px solid #38bdf8; padding:2px 7px; border-radius:999px; font-size:0.71rem; font-weight:600;">Telegram ✓</span>';
    }
    out += '</div>';
    return out;
  }

  function renderReviewActions(sourceType, itemId, revStatus, zoneName) {
    var safeKey = escHtml(sourceType + '_' + itemId);
    var cleanZone = cleanArDisplayText(zoneName) || 'عام';
    var canReview = (revStatus === 'pending_review');
    var canTeach = (revStatus !== 'dismissed_ai' && revStatus !== 'dismissed_human');
    if(!canReview && !canTeach) return '';
    var h = '<div style="display:flex; flex-direction:column; gap:6px; margin-top:8px;">';
    if(canReview) {
      h += '<button type="button" class="btn-green" style="width:100%; font-size:0.79rem;" data-src="'+escHtml(sourceType)+'" data-id="'+escHtml(itemId)+'" data-dec="approve" onclick="reviewIncidentFromBtn(this)">تأكيد وإرسال تقرير تليجرام</button>';
    }
    if(canTeach) {
      h += '<button type="button" class="btn-del" style="width:100%; padding:6px 10px; font-size:0.79rem;" data-fbkey="'+safeKey+'" onclick="toggleDismissForm(this)">استبعاد وتعليم الوكيل</button>' +
        '<div id="fbBox_'+safeKey+'" style="display:none; background:#0b101b; border:1px solid var(--border); border-radius:8px; padding:8px; flex-direction:column; gap:6px;">' +
          '<input type="text" id="fbInp_'+safeKey+'" placeholder="اكتب سبب الاستبعاد ليتعلمه الوكيل (مثال: فني الصيانة بالقميص الأزرق)" style="width:100%; font-size:0.78rem;">' +
          '<button type="button" class="btn" style="padding:6px 10px; font-size:0.78rem;" data-src="'+escHtml(sourceType)+'" data-id="'+escHtml(itemId)+'" data-zone="'+escHtml(cleanZone)+'" data-fbkey="'+safeKey+'" onclick="submitDismissWithMemory(this)">حفظ في الذاكرة واستبعاد</button>' +
        '</div>';
    }
    h += '</div>';
    return h;
  }

  function renderEvidenceVisual(violatorImg, fullSceneImg, cacheTs, titleTxt) {
    var v = (violatorImg || '').trim();
    var f = (fullSceneImg || '').trim();
    if(v && f && v !== f) {
      var vUrl = escHtml(v) + '?t=' + cacheTs;
      var fUrl = escHtml(f) + '?t=' + cacheTs;
      return '<div class="ev-split">' +
        '<div class="ev-split-col"><span class="ev-split-lbl">صورة المخالف</span><img src="'+vUrl+'" data-img="'+vUrl+'" data-cap="صورة المخالف — '+escHtml(titleTxt)+'" onclick="openLightboxFromEl(this)"></div>' +
        '<div class="ev-split-col"><span class="ev-split-lbl">موقع المخالفة</span><img src="'+fUrl+'" data-img="'+fUrl+'" data-cap="موقع المخالفة — '+escHtml(titleTxt)+'" onclick="openLightboxFromEl(this)"></div>' +
        '</div>';
    }
    var single = f || v;
    if(!single) return '';
    var sUrl = escHtml(single) + '?t=' + cacheTs;
    return '<img src="'+sUrl+'" data-img="'+sUrl+'" data-cap="'+escHtml(titleTxt)+'" onclick="openLightboxFromEl(this)">';
  }

  function cleanArDisplayText(raw) {
    return String(raw == null ? '' : raw)
      .replace(/\\[Rule\\s*ID\\s*#\\d+\\]\\s*/gi, ' ')
      .replace(/\\s*[\\(\\[]\\s*(?:Z\\d+(?:_\\d+)?|zone[_-]?\\d+)\\s*[\\)\\]]/gi, '')
      .replace(/\\bZ\\d+_\\d+\\b/gi, ' ')
      .replace(/(?:الشخص|شخص|المعني|العامل)?\\s*\\(?\\s*(?:SUSPECT\\s*)?\\bID\\s*[_#:\\-]?\\s*\\d+\\b\\s*\\)?/gi, ' ')
      .replace(/\\bID_\\d+\\b/gi, ' ')
      .replace(/\\s*[—–\\-|]\\s*(?=[—–\\-|]|$)/g, ' ')
      .replace(/^[\\s—–\\-|:،]+/, '')
      .replace(/\\s{2,}/g, ' ')
      .trim();
  }

  var ts = Date.now();
  var rulesCatMap = (d && d.rules_catalog && typeof d.rules_catalog === 'object') ? d.rules_catalog : {};

  function resolveCardClauses(rawItem) {
    var item = rawItem && typeof rawItem === 'object' ? rawItem : {};
    var out = [];
    if(Array.isArray(item.violated_clauses) && item.violated_clauses.length) {
      item.violated_clauses.forEach(c => {
        if(c && (c.clause_title || c.clause_text)) {
          var metaHit = rulesCatMap[String(c.clause_id || '')] || {};
          out.push({
            clause_id: Number(c.clause_id || 0),
            rule_type: String(c.rule_type || metaHit.rule_type || ''),
            clause_title: cleanArDisplayText(c.clause_title || c.clause_text),
            clause_text: cleanArDisplayText(c.clause_text || c.clause_title)
          });
        }
      });
    } else {
      var cidList = [];
      if(Array.isArray(item.violated_clause_ids)) {
        cidList = item.violated_clause_ids;
      } else if(typeof item.violated_clause_ids === 'string' && item.violated_clause_ids.trim()) {
        try {
          var parsedCids = JSON.parse(item.violated_clause_ids);
          if(Array.isArray(parsedCids)) cidList = parsedCids;
        } catch(_e) {}
      }
      cidList.forEach(cid => {
        var meta = rulesCatMap[String(cid)];
        if(meta) {
          out.push({
            clause_id: Number(meta.clause_id || cid),
            rule_type: String(meta.rule_type || ''),
            clause_title: cleanArDisplayText(meta.clause_title || meta.clause_text),
            clause_text: cleanArDisplayText(meta.clause_text || meta.clause_title)
          });
        }
      });
    }
    if(!out.length && item.violated_policy_ar) {
      var polClean = cleanArDisplayText(item.violated_policy_ar);
      if(polClean) {
        var firstSeg = polClean.split('|')[0].trim();
        var shortT = firstSeg.length > 52 ? (firstSeg.slice(0, 50) + '…') : firstSeg;
        out.push({ clause_id: 0, rule_type: '', clause_title: shortT, clause_text: polClean });
      }
    }
    return out;
  }

  function renderClauseSectionHtml(clauses) {
    if(!Array.isArray(clauses) || !clauses.length) {
      return '<div class="clause-wrap"><div class="clause-badge-row"><span class="clause-chip">📜 البند المخالَف: السلامة المهنية العامة</span></div></div>';
    }
    var primary = clauses[0];
    var pIdNum = Number(primary && primary.clause_id ? primary.clause_id : 0);
    var pType = String(primary && primary.rule_type ? primary.rule_type : '');
    var pTypeTag = (pType === 'sec_rule') ? '[SEC] ' : ((pType === 'sop_rule') ? '[SOP] ' : ((pType === 'hse_rule') ? '[HSE] ' : ''));
    var pIdTag = (pIdNum > 0 && pIdNum < 90000) ? ('بند #' + pIdNum + ': ') : '';
    var pLabel = cleanArDisplayText(pIdTag + (primary.clause_title || primary.clause_text || 'بند السلامة'));
    var extraSuffix = clauses.length > 1 ? (' (+' + (clauses.length - 1) + ')') : '';
    var pillStyle = (pType === 'sec_rule') ? ' style="border-color:rgba(251,146,60,0.55); color:#fed7aa; background:rgba(249,115,22,0.14);"' : '';
    var badgeHtml = '<span class="pill clause-pill-main"' + pillStyle + ' title="' + escHtml(pTypeTag + pLabel) + '">📜 ' + escHtml(pTypeTag + pLabel + extraSuffix) + '</span>';
    var fullTexts = clauses.map(c => {
      var idNum = Number(c && c.clause_id ? c.clause_id : 0);
      var cType = String(c && c.rule_type ? c.rule_type : '');
      var cTag = (cType === 'sec_rule') ? '[SEC] ' : ((cType === 'sop_rule') ? '[SOP] ' : ((cType === 'hse_rule') ? '[HSE] ' : ''));
      var idTag = (idNum > 0 && idNum < 90000) ? ('بند #' + idNum + ' — ') : '';
      return '• ' + cTag + cleanArDisplayText(idTag + (c.clause_text || c.clause_title || ''));
    }).join('\\n');
    var closedLbl = clauses.length > 1 ? ('عرض البنود المرتبطة (' + clauses.length + ')') : 'عرض نص البند';
    var openLbl = clauses.length > 1 ? 'إخفاء البنود المرتبطة' : 'إخفاء نص البند';
    return '<div class="clause-wrap">' +
      '<div class="clause-badge-row">' +
        '<div class="clause-primary-slot">' + badgeHtml + '</div>' +
        '<button type="button" class="clause-toggle-btn" data-closed-lbl="' + escHtml(closedLbl) + '" data-open-lbl="' + escHtml(openLbl) + '" onclick="toggleClauseFullBox(this)">' + escHtml(closedLbl) + '</button>' +
      '</div>' +
      '<div class="clause-full-box" style="white-space:pre-line;">' + escHtml(fullTexts) + '</div>' +
    '</div>';
  }

  function renderCompactViolationCard(opts) {
    var o = opts && typeof opts === 'object' ? opts : {};
    var raw = o.raw && typeof o.raw === 'object' ? o.raw : {};
    var cacheTs = o.cacheTs || ts || Date.now();
    var titleTxt = cleanArDisplayText(o.title || raw.violation_title || raw.status_label || raw.incident_type_ar || raw.type) || 'مخالفة سلامة مهنية';
    var evTxt = cleanArDisplayText(o.visualEvidence || raw.visual_evidence || raw.ai_summary || raw.evidence_notes || raw.details) || titleTxt;
    var actTxt = cleanArDisplayText(o.recommendedAction || raw.recommended_action || raw.ai_action) || 'متابعة ميدانية لتطبيق اشتراطات السلامة.';
    var zoneTxt = cleanArDisplayText(o.zoneName || raw.breached_zones || raw.zone_name) || 'الموقع العام';
    var timeTxt = formatSecClock(o.timeSec != null ? o.timeSec : (raw.breach_time_sec || raw.time_sec || raw.first_seen_sec || 0));
    var clauses = resolveCardClauses(raw);
    var cardCls = o.cardClass || 'ecard';
    var titleCol = o.titleColor || '#f87171';
    var dlUrl = String(o.downloadUrl || o.snapImg || o.cropImg || '').trim();
    var reportSrc = String(o.srcType || 'person');
    var reportId = String(o.itemId || '');

    return '<div class="' + cardCls + '">' +
      renderEvidenceVisual(o.cropImg || '', o.snapImg || '', cacheTs, titleTxt) +
      '<div class="vcard-body">' +
        '<div style="display:flex; justify-content:space-between; align-items:flex-start; gap:6px;">' +
          '<div class="vcard-title" style="color:' + titleCol + ';">' + escHtml(titleTxt) + '</div>' +
          (o.isCrit ? '<span style="background:rgba(239,68,68,0.2); color:#fca5a5; border:1px solid #ef4444; padding:2px 7px; border-radius:999px; font-size:0.69rem; font-weight:700; flex-shrink:0;">🚨 طارئ حرج</span>' : '') +
        '</div>' +
        renderAiBadges(o.aiVerified, o.isThreat, o.severity, o.tgSent, o.confidence, o.revStatus) +
        renderClauseSectionHtml(clauses) +
        '<div class="vcard-meta-line">' +
          '<span>⏱ ' + escHtml(timeTxt) + '</span>' +
          '<span>•</span>' +
          '<span>📍 ' + escHtml(zoneTxt) + '</span>' +
        '</div>' +
        '<div class="vcard-ev-line"><strong>👁️ الإثبات:</strong> ' + escHtml(evTxt) + '</div>' +
        '<div class="vcard-act-line"><strong>⚖️ الإجراء:</strong> ' + escHtml(actTxt) + '</div>' +
        (o.reviewActionsHtml || '') +
        '<div style="display:flex; gap:6px; margin-top:auto; padding-top:4px; flex-wrap:wrap;">' +
          (reportId ? '<button type="button" class="' + (o.isCrit ? 'btn-red' : 'btn-g') + '" style="flex:1; padding:6px 8px; font-size:0.75rem;" data-src="' + escHtml(reportSrc) + '" data-id="' + escHtml(reportId) + '" onclick="openIncidentReportModalFromBtn(this)">' + (o.isCrit ? '📋 ملف التحقيق الرسمي' : '📋 تقرير رسمي') + '</button>' : '') +
          (hasProcessedStream ? '<button type="button" class="btn-g" style="flex:1;" onclick="goTrack(' + (Number(o.timeSec) || 0) + ')">مشاهدة في البث</button>' : '') +
          (dlUrl ? '<a href="' + escHtml(dlUrl) + '" download="' + escHtml(o.downloadName || 'Violation.jpg') + '" class="btn-g" style="flex:1; text-align:center; text-decoration:none;">حفظ الدليل</a>' : '') +
        '</div>' +
      '</div>' +
    '</div>';
  }

  var bHtml = '', emHtml = '';
  var sceneSnaps = {};

  if(d && d.fire_alert && d.fire_alert.snapshot) {
    try {
      var fa = d.fire_alert;
      var fRev = fa.review_status || (fa.detected ? 'auto_dispatched' : 'dismissed_ai');
      var fThreat = (fRev !== 'dismissed_ai' && fRev !== 'dismissed_human' && fa.ai_is_threat !== false);
      emHtml += renderCompactViolationCard({
        raw: fa,
        cacheTs: ts,
        title: fa.violation_title || fa.incident_type_ar || '🔥 رصد طوارئ حريق',
        visualEvidence: fa.visual_evidence || fa.ai_summary || 'مؤشر لهب أو دخان مرصود في الموقع.',
        recommendedAction: fa.recommended_action || fa.ai_action || 'تفعيل نظام الإطفاء والإنذار الصوتي فوراً وإخلاء القطاع.',
        zoneName: 'الموقع العام',
        timeSec: fa.first_sec || 0,
        cropImg: '',
        snapImg: fa.snapshot,
        cardClass: 'ecard ' + (fThreat && fRev !== 'pending_review' ? 'breach' : ''),
        titleColor: fThreat ? '#f87171' : '#94a3b8',
        isCrit: Boolean(fa.detected),
        aiVerified: fa.ai_verified,
        isThreat: fThreat,
        severity: fa.ai_severity,
        tgSent: fa.telegram_sent,
        confidence: fa.ai_confidence,
        revStatus: fRev,
        srcType: 'fire',
        itemId: 'fire_1',
        downloadUrl: fa.snapshot,
        downloadName: 'Fire_Incident.jpg'
      });
    } catch(fireErr) { console.error('Fire card render error:', fireErr); }
  }

  (Array.isArray(d && d.scene_incidents) ? d.scene_incidents : []).forEach((inc, idx) => {
    try {
      if(!inc) return;
      if(inc.snapshot) sceneSnaps[inc.snapshot] = true;
      var sRev = inc.review_status || (inc.ai_is_threat === false ? 'dismissed_ai' : 'auto_dispatched');
      var sThreat = (sRev !== 'dismissed_ai' && sRev !== 'dismissed_human' && inc.ai_is_threat !== false);
      var sEscalated = (sRev === 'auto_dispatched' || sRev === 'approved');
      var sId = inc.id || ('scene_' + (idx + 1));
      var sCrit = Boolean(inc.is_critical_emergency);
      var sTitleClean = cleanArDisplayText(inc.violation_title || inc.incident_type_ar || inc.type) || 'مخالفة سلامة مهنية';
      var sEvClean = cleanArDisplayText(inc.visual_evidence || inc.ai_summary || inc.details) || sTitleClean;

      if(sEscalated) {
        bHtml += '<div style="background:rgba(239,68,68,0.14); border-right:4px solid #ef4444; padding:10px; border-radius:8px; display:flex; justify-content:space-between; align-items:center; gap:8px;">' +
          '<div><strong style="color:#f87171;">🚨 ' + escHtml(sTitleClean) + ' (' + formatSecClock(inc.time_sec) + ')</strong><br><span style="font-size:0.77rem; color:#cbd5e1;">' + escHtml(sEvClean) + '</span></div>' +
          (hasProcessedStream ? '<button type="button" class="btn-g" onclick="goTrack(' + (Number(inc.time_sec) || 0) + ')">مشاهدة</button>' : '') + '</div>';
      }

      if(inc.snapshot || inc.violator_crop) {
        emHtml += renderCompactViolationCard({
          raw: inc,
          cacheTs: ts,
          title: sTitleClean,
          visualEvidence: sEvClean,
          recommendedAction: inc.recommended_action || inc.ai_action || '',
          zoneName: inc.zone_name || 'الموقع العام',
          timeSec: inc.time_sec || 0,
          cropImg: inc.violator_crop || '',
          snapImg: inc.snapshot || '',
          cardClass: sEscalated ? 'ecard breach' : 'ecard',
          titleColor: (sRev === 'pending_review') ? '#fbbf24' : (sEscalated ? '#f87171' : '#94a3b8'),
          isCrit: sCrit,
          aiVerified: inc.ai_verified,
          isThreat: sThreat,
          severity: inc.ai_severity,
          tgSent: inc.telegram_sent,
          confidence: inc.ai_confidence,
          revStatus: sRev,
          reviewActionsHtml: renderReviewActions('scene', sId, sRev, inc.zone_name || 'عام'),
          srcType: 'scene',
          itemId: sId,
          downloadUrl: inc.snapshot || inc.violator_crop || '',
          downloadName: 'Violation.jpg'
        });
      }
    } catch(scErr) { console.error('Scene card render error:', scErr); }
  });

  (Array.isArray(d && d.events) ? d.events : []).forEach(ev => {
    try {
      if(!ev) return;
      var pRev = ev.review_status || 'none';
      var isBreach = ev.zone_breach === 1 && (pRev === 'auto_dispatched' || pRev === 'approved' || pRev === 'none');
      var isPending = (pRev === 'pending_review');
      var isFalse = (pRev === 'dismissed_ai' || pRev === 'dismissed_human' || (ev.ai_verified === 1 && ev.ai_is_threat === 0));
      var tSec = ev.breach_time_sec || ev.first_seen_sec || 0;
      var pCrit = Number(ev.is_critical_emergency || 0) === 1;
      var pTitleClean = cleanArDisplayText(ev.violation_title || ev.status_label) || 'مخالفة لائحة السلامة';
      var pEvClean = cleanArDisplayText(ev.visual_evidence || ev.ai_summary || ev.evidence_notes) || pTitleClean;

      if(isBreach) {
        bHtml += '<div style="background:rgba(239,68,68,0.14); border-right:4px solid #ef4444; padding:10px; border-radius:8px; display:flex; justify-content:space-between; align-items:center; gap:8px;">' +
          '<div><strong style="color:#f87171;">' + escHtml(pTitleClean) + ' (' + formatSecClock(tSec) + ')</strong><br><span style="font-size:0.77rem; color:#cbd5e1;">' + escHtml(pEvClean) + '</span></div>' +
          (hasProcessedStream ? '<button type="button" class="btn-g" onclick="goTrack(' + (Number(tSec) || 0) + ')">مشاهدة</button>' : '') + '</div>';
      }

      var snapUrl = ev.incident_snapshot || ev.evidence_image || '';
      var dupScene = Boolean(ev.incident_snapshot && sceneSnaps[ev.incident_snapshot]);
      if(!dupScene) {
        var eThreat = !(isFalse);
        emHtml += renderCompactViolationCard({
          raw: ev,
          cacheTs: ts,
          title: pTitleClean,
          visualEvidence: pEvClean,
          recommendedAction: ev.recommended_action || ev.ai_action || '',
          zoneName: (ev.breached_zones && ev.breached_zones !== '—') ? ev.breached_zones : 'نطاق العمل العام',
          timeSec: tSec,
          cropImg: ev.evidence_image || '',
          snapImg: ev.incident_snapshot || '',
          cardClass: isBreach ? 'ecard breach' : 'ecard',
          titleColor: isPending ? '#fbbf24' : (eThreat ? '#f87171' : '#94a3b8'),
          isCrit: pCrit,
          aiVerified: ev.ai_verified === 1,
          isThreat: eThreat,
          severity: ev.ai_severity,
          tgSent: ev.telegram_sent === 1,
          confidence: ev.ai_confidence,
          revStatus: pRev,
          reviewActionsHtml: renderReviewActions('person', String(ev.track_id || ''), pRev, ev.breached_zones || 'عام'),
          srcType: 'person',
          itemId: String(ev.track_id || ''),
          downloadUrl: snapUrl,
          downloadName: 'Evidence.jpg'
        });
      }
    } catch(evErr) { console.error('Event card render error:', evErr); }
  });

  document.getElementById('breachList').innerHTML = bHtml || '<p style="color:#6ee7b7; font-size:0.82rem;">لا توجد مخالفات مؤكدة حالياً.</p>';
  document.getElementById('emergencyGrid').innerHTML = emHtml || '<p style="color:var(--muted); font-size:0.85rem;">لا توجد مخالفات مسجلة حالياً — العاملون الملتزمون والمارة لا يشغلون مساحة التخزين.</p>';
}

function renderIotControlStrip(iot) {
  var st = iot || {};
  var cleanPill = document.getElementById('iotCleanStatusPill');
  var paPill = document.getElementById('iotPaPill');
  var paBtn = document.getElementById('iotPaBtn');
  var supPill = document.getElementById('iotSupPill');
  var supBtn = document.getElementById('iotSupBtn');
  var modeBadge = document.getElementById('iotModeBadge');
  var logLine = document.getElementById('iotLogLine');
  var preview = document.getElementById('iotPayloadPreview');

  var paOn = Boolean(st.pa_alarm_active);
  var supSt = st.suppression_status || 'standby';

  if(cleanPill) {
    if(paOn || supSt === 'activated') {
      cleanPill.innerText = '● طوارئ مفعّلة';
      cleanPill.style.borderColor = '#ef4444';
      cleanPill.style.color = '#fca5a5';
      cleanPill.style.background = 'rgba(239,68,68,0.14)';
    } else if(supSt === 'armed') {
      cleanPill.innerText = '● جاهز للتفعيل (انتظار تأكيد)';
      cleanPill.style.borderColor = '#f59e0b';
      cleanPill.style.color = '#fde68a';
      cleanPill.style.background = 'rgba(245,158,11,0.14)';
    } else {
      cleanPill.innerText = '● متصل / جاهز';
      cleanPill.style.borderColor = '#10b981';
      cleanPill.style.color = '#6ee7b7';
      cleanPill.style.background = 'rgba(16,185,129,0.12)';
    }
  }
  if(paPill) {
    paPill.innerText = paOn ? 'سماعات الطوارئ (PA): مفعّلة الآن 🔊' : 'سماعات الطوارئ (PA): في وضع الاستعداد';
    paPill.style.borderColor = paOn ? '#ef4444' : 'rgba(148,163,184,0.4)';
    paPill.style.color = paOn ? '#fca5a5' : '#cbd5e1';
  }
  if(paBtn) {
    paBtn.innerText = paOn ? 'إيقاف سماعات الطوارئ' : 'تشغيل سماعات الطوارئ';
  }
  if(supPill) {
    if(supSt === 'activated') {
      supPill.innerText = 'منظومة الإطفاء الآلي (Fail-Safe): تم تفعيل الإطفاء ✅';
      supPill.style.borderColor = '#ef4444';
      supPill.style.color = '#fca5a5';
    } else if(supSt === 'armed') {
      supPill.innerText = 'منظومة الإطفاء الآلي (Fail-Safe): جاهز للتشغيل — بانتظار تأكيد المشرف ⚠️';
      supPill.style.borderColor = '#f59e0b';
      supPill.style.color = '#fde68a';
    } else {
      supPill.innerText = 'منظومة الإطفاء الآلي (Fail-Safe): في وضع الاستعداد';
      supPill.style.borderColor = 'rgba(148,163,184,0.4)';
      supPill.style.color = '#cbd5e1';
    }
  }
  if(supBtn) {
    supBtn.disabled = (supSt === 'activated');
    supBtn.innerText = (supSt === 'activated') ? 'منظومة الإطفاء مفعّلة' : 'تفعيل الإطفاء الآلي (تأكيد المشرف)';
  }
  if(modeBadge) {
    modeBadge.innerText = st.webhook_configured ? 'ربط مباشر: IOT_EMERGENCY_WEBHOOK_URL' : 'وضع المحاكاة الصناعية (PLC/MQTT)';
  }
  var logs = Array.isArray(st.iot_logs) ? st.iot_logs : [];
  if(logLine) {
    logLine.innerText = logs.length
      ? ('آخر إجراء ميداني [' + logs[0].timestamp + ']: ' + logs[0].label_ar)
      : 'لا توجد أوامر PLC مرسلة في الجلسة الحالية حتى الآن.';
  }
  if(preview) {
    var pl = st.last_iot_payload && Object.keys(st.last_iot_payload).length
      ? st.last_iot_payload
      : { protocol: 'MQTT/Webhook-Bridge-v1', status: 'standby', pa_alarm_active: paOn, suppression_status: supSt };
    preview.innerText = JSON.stringify(pl, null, 2);
  }
  var topIotTxt = document.getElementById('topIotTxt');
  var topIotDot = document.getElementById('topIotDot');
  if(topIotTxt) {
    topIotTxt.innerText = (paOn || supSt === 'activated') ? 'IoT طوارئ مفعّلة' : (supSt === 'armed' ? 'IoT بانتظار التأكيد' : 'IoT جاهز');
  }
  if(topIotDot) {
    topIotDot.style.background = (paOn || supSt === 'activated') ? '#ef4444' : (supSt === 'armed' ? '#f59e0b' : '#10b981');
  }
}

function toggleIotTechLogs() {
  var drawer = document.getElementById('iotTechLogsDrawer');
  var btn = document.getElementById('iotTechLogsToggleBtn');
  if(!drawer) return;
  var isOpen = (drawer.style.display === 'block');
  drawer.style.display = isOpen ? 'none' : 'block';
  if(btn) {
    btn.innerText = isOpen ? '⚙️ سجل الإجراءات التلقائية (IoT/MQTT)' : '⚙️ إخفاء سجل الإجراءات التلقائية (IoT/MQTT)';
  }
}
window.toggleIotTechLogs = toggleIotTechLogs;

function toggleClauseFullBox(btn) {
  var box = btn && btn.parentElement ? btn.parentElement.nextElementSibling : null;
  if(!box) return;
  var isOpen = box.style.display === 'block';
  box.style.display = isOpen ? 'none' : 'block';
  var closedLbl = (btn && btn.getAttribute('data-closed-lbl')) || 'عرض نص البند';
  var openLbl = (btn && btn.getAttribute('data-open-lbl')) || 'إخفاء نص البند';
  btn.innerText = isOpen ? closedLbl : openLbl;
}
window.toggleClauseFullBox = toggleClauseFullBox;

async function triggerIotDevice(device, zone, reason) {
  try {
    var r = await fetch('/api/iot/trigger', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ device: device, zone: zone || 'الموقع العام', reason: reason || '' })
    });
    var d = await r.json();
    if(!r.ok) throw new Error(d.detail || 'فشل تنفيذ أمر الطوارئ');
    showToast(d.message || 'تم تحديث حالة أنظمة الطوارئ الميدانية.');
    await loadData();
  } catch(e) {
    showToast('تعذر تنفيذ أمر IoT: ' + (e.message || e), true);
  }
}

function confirmActivateSuppression() {
  if(!confirm('تأكيد المشرف المزدوج (Fail-Safe): هل تريد فعلاً إطلاق منظومة الإطفاء الآلي الآن وإرسال تأكيد رسمي لتليجرام؟')) return;
  triggerIotDevice('fire_suppression');
}

async function acknowledgeAndResetEmergency() {
  stopSirenSound();
  await triggerIotDevice('reset', 'الموقع العام', 'إسكات وإنهاء حالة الطوارئ من المشرف');
}

function openIncidentReportModalFromBtn(btn) {
  if(!btn) return;
  openIncidentReportModal(btn.getAttribute('data-src'), btn.getAttribute('data-id'));
}

async function openIncidentReportModal(sourceType, itemId) {
  try {
    var r = await fetch('/api/incidents/report?source_type=' + encodeURIComponent(sourceType) + '&item_id=' + encodeURIComponent(itemId));
    var d = await r.json();
    if(!r.ok) throw new Error(d.detail || 'تعذر تحميل التقرير');
    var modal = document.getElementById('reportModal');
    var titleEl = document.getElementById('reportModalTitle');
    var bodyEl = document.getElementById('reportModalBody');
    var imgsEl = document.getElementById('reportModalImgs');
    if(titleEl) {
      titleEl.innerText = d.title || 'التقرير الرسمي';
      titleEl.style.color = d.is_critical_emergency ? '#fca5a5' : '#f8fafc';
    }
    if(bodyEl) bodyEl.innerText = d.report_text || '';
    if(imgsEl) {
      var imgs = Array.isArray(d.evidence_images) ? d.evidence_images : [];
      var tsNow = Date.now();
      imgsEl.innerHTML = imgs.map(u => {
        var imgUrl = escHtml(u) + '?t=' + tsNow;
        return '<img src="'+imgUrl+'" data-img="'+imgUrl+'" data-cap="دليل التحقيق" style="height:110px; border-radius:8px; border:1px solid var(--border); cursor:pointer;" onclick="openLightboxFromEl(this)">';
      }).join('');
    }
    if(modal) modal.classList.add('open');
  } catch(e) {
    showToast('تعذر فتح ملف التقرير: ' + (e.message || e), true);
  }
}

function closeReportModal() {
  var modal = document.getElementById('reportModal');
  if(modal) modal.classList.remove('open');
}

async function copyReportText() {
  var bodyEl = document.getElementById('reportModalBody');
  if(!bodyEl) return;
  try {
    await navigator.clipboard.writeText(bodyEl.innerText || '');
    showToast('تم نسخ نص ملف التحقيق الرسمي إلى الحافظة.');
  } catch(e) {
    showToast('تعذر النسخ التلقائي — يمكنك التحديد والنسخ يدوياً.', true);
  }
}

function toggleDismissForm(btn) {
  if(!btn) return;
  var key = btn.getAttribute('data-fbkey');
  var box = document.getElementById('fbBox_' + key);
  if(box) box.style.display = (box.style.display === 'flex') ? 'none' : 'flex';
}

function submitDismissWithMemory(btn) {
  if(!btn) return;
  var key = btn.getAttribute('data-fbkey');
  var inp = document.getElementById('fbInp_' + key);
  var reason = inp ? inp.value.trim() : '';
  reviewIncident(
    btn.getAttribute('data-src'),
    btn.getAttribute('data-id'),
    'dismiss',
    btn,
    reason,
    btn.getAttribute('data-zone') || 'عام'
  );
}

function reviewIncidentFromBtn(btn) {
  if(!btn) return;
  reviewIncident(
    btn.getAttribute('data-src'),
    btn.getAttribute('data-id'),
    btn.getAttribute('data-dec') || 'approve',
    btn,
    '',
    'عام'
  );
}

async function reviewIncident(sourceType, itemId, decision, btnEl, feedbackReason, zoneName) {
  if(btnEl) btnEl.disabled = true;
  try {
    var res = await fetch('/api/incidents/review', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        source_type: sourceType,
        item_id: String(itemId),
        decision: decision,
        feedback_reason: feedbackReason || '',
        zone_name: zoneName || 'عام'
      })
    });
    var d = await res.json();
    if(!res.ok) {
      showToast(d.detail || 'فشل تحديث قرار المراجعة.', true);
    } else {
      showToast(d.message || 'تم تحديث حالة التنبيه بنجاح.', false);
      await loadData();
      if(d.memory_saved) await loadMemory();
    }
  } catch(e) {
    showToast('حدث خطأ أثناء إرسال قرار المراجعة.', true);
  } finally {
    if(btnEl) btnEl.disabled = false;
  }
}

async function loadMemory() {
  try {
    var res = await fetch('/api/memory');
    var d = await res.json();
    var rules = Array.isArray(d.rules) ? d.rules : [];
    cachedRulebookRules = rules;
    renderZoneRulebookPicker(rules);
    if(openZoneRulesIdx >= 0) renderZonesList();
    var cntEl = document.getElementById('memCountBadge');
    var listCntEl = document.getElementById('memListCountBadge');
    var topCntEl = document.getElementById('topMemCnt');
    var navCntEl = document.getElementById('navMemBadge');
    if(cntEl) cntEl.innerText = rules.length;
    if(listCntEl) listCntEl.innerText = rules.length;
    if(topCntEl) topCntEl.innerText = rules.length;
    if(navCntEl) navCntEl.innerText = rules.length;

    var listEl = document.getElementById('memoryList');
    if(!listEl) return;
    if(!rules.length) {
      listEl.innerHTML = '<p style="color:var(--muted); font-size:0.83rem;">لا توجد بنود في الكتالوج حالياً. استورد لائحة من PDF أو حمّل كتالوج المصانع/محطات الغاز أو أضف بنداً يدوياً.</p>';
      return;
    }
    var typeMeta = {
      hse_rule: { lbl: 'قانون سلامة (HSE)', col: '#f87171', bg: 'rgba(239,68,68,0.12)' },
      sop_rule: { lbl: 'إجراء تشغيلي (SOP)', col: '#38bdf8', bg: 'rgba(56,189,248,0.12)' },
      sec_rule: { lbl: 'أمن ومنشآت (SEC)', col: '#fb923c', bg: 'rgba(249,115,22,0.14)' },
      exception: { lbl: 'استثناء / ذاكرة ذاتية', col: '#34d399', bg: 'rgba(16,185,129,0.12)' }
    };
    var actMeta = {
      telegram_escalate: { lbl: 'تصعيد فوري لتليجرام + تقرير', col: '#fca5a5' },
      pending_review: { lbl: 'تحويل لمراجعة المشرف', col: '#fcd34d' },
      log_only: { lbl: 'توثيق في السجل فقط', col: '#94a3b8' }
    };
    var srcMeta = {
      pdf_import: { lbl: 'مستورد من PDF', col: '#c4b5fd' },
      human_feedback: { lbl: 'تعلّم من تصحيح المشرف', col: '#6ee7b7' },
      sector_preset: { lbl: 'كتالوج قطاع قياسي', col: '#7dd3fc' },
      manual: { lbl: 'إضافة يدوية', col: '#a5b4fc' }
    };
    listEl.innerHTML = rules.map(r => {
      var tInfo = typeMeta[r.rule_type] || typeMeta.exception;
      var aInfo = actMeta[r.action_on_violation] || actMeta.telegram_escalate;
      var sInfo = srcMeta[r.source] || srcMeta.manual;
      var refImg = (r.ref_image_path || '').trim();
      var refThumbHtml = refImg
        ? '<img src="'+escHtml(refImg)+'" data-img="'+escHtml(refImg)+'" data-cap="صورة مرجعية: '+escHtml(r.rule_text)+'" onclick="openLightboxFromEl(this)" style="width:74px; height:58px; object-fit:cover; border-radius:8px; border:1px solid var(--border); cursor:zoom-in; background:#050811;">'
        : '';
      return '<div class="mem-card">' +
        refThumbHtml +
        '<div style="flex:1;">' +
          '<div style="display:flex; gap:6px; flex-wrap:wrap; align-items:center; margin-bottom:6px;">' +
            '<span style="background:'+tInfo.bg+'; color:'+tInfo.col+'; border:1px solid '+tInfo.col+'; padding:1px 8px; border-radius:999px; font-size:0.72rem; font-weight:700;">'+tInfo.lbl+'</span>' +
            '<span style="background:rgba(255,255,255,0.05); color:'+aInfo.col+'; border:1px solid '+aInfo.col+'; padding:1px 8px; border-radius:999px; font-size:0.72rem; font-weight:600;">⚡ '+aInfo.lbl+'</span>' +
            '<span style="background:rgba(255,255,255,0.04); color:'+sInfo.col+'; border:1px solid rgba(148,163,184,0.3); padding:1px 8px; border-radius:999px; font-size:0.71rem;">'+sInfo.lbl+'</span>' +
            '<span class="pill" style="margin:0; padding:1px 8px; font-size:0.71rem;">نطاق: '+escHtml(r.zone_name || 'عام')+'</span>' +
            (refImg ? '<span style="background:rgba(56,189,248,0.14); color:#7dd3fc; border:1px solid rgba(56,189,248,0.4); padding:1px 7px; border-radius:999px; font-size:0.7rem;">صورة مرجعية ✓</span>' : '') +
            '<span style="color:var(--muted); font-size:0.71rem;">'+escHtml(r.created_at || '')+'</span>' +
          '</div>' +
          '<div style="color:#f8fafc; font-size:0.86rem; line-height:1.55;">'+escHtml(r.rule_text)+'</div>' +
        '</div>' +
        '<div style="display:flex; gap:6px; align-items:center; flex-shrink:0;">' +
          '<button type="button" class="btn-g" style="padding:5px 10px; font-size:0.78rem;" data-memid="'+r.id+'" onclick="startEditMemoryRuleBtn(this)">تعديل</button>' +
          '<button type="button" class="btn-del" data-memid="'+r.id+'" onclick="deleteMemoryRuleBtn(this)">حذف</button>' +
        '</div>' +
        '</div>';
    }).join('');
  } catch(e) {}
}

async function seedHseMemory(sectorKey) {
  var b1 = document.getElementById('seedFactoryBtn');
  var b2 = document.getElementById('seedGasBtn');
  if(b1) b1.disabled = true;
  if(b2) b2.disabled = true;
  try {
    var res = await fetch('/api/memory/seed_hse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sector: sectorKey || 'factory' })
    });
    var d = await res.json();
    showToast(d.message || 'تم تحديث كتالوج القطاع القياسي.', !res.ok);
    await loadMemory();
  } catch(e) {
    showToast('حدث خطأ أثناء تحميل الكتالوج القياسي.', true);
  } finally {
    if(b1) b1.disabled = false;
    if(b2) b2.disabled = false;
  }
}

async function importRulesFromPdf() {
  var inp = document.getElementById('pdfRuleInp');
  var btn = document.getElementById('importPdfBtn');
  if(!inp || !inp.files || !inp.files.length) return;
  var fileObj = inp.files[0];
  var origTxt = btn ? btn.innerText : 'استيراد لائحة من ملف PDF';
  if(btn) { btn.disabled = true; btn.innerText = 'جاري استخراج القواعد من PDF...'; }
  try {
    var fd = new FormData();
    fd.append('pdf_file', fileObj);
    var res = await fetch('/api/memory/import_pdf', { method: 'POST', body: fd });
    var d = null;
    try { d = await res.json(); } catch(_) {}
    if(!res.ok) {
      showToast((d && d.detail) ? d.detail : 'تعذر استخراج القواعد من ملف PDF.', true);
    } else {
      showToast((d && d.message) ? d.message : 'تم استيراد اللوائح بنجاح!', false);
      await loadMemory();
    }
  } catch(e) {
    showToast('حدث خطأ أثناء رفع ملف PDF.', true);
  } finally {
    if(btn) { btn.disabled = false; btn.innerText = origTxt; }
    if(inp) inp.value = '';
  }
}

async function importSamplePolicyPdf(policyKey, btnEl) {
  var origTxt = btnEl ? btnEl.innerText : 'استيراد اللائحة';
  if(btnEl) { btnEl.disabled = true; btnEl.innerText = 'جاري استخراج البنود...'; }
  try {
    var res = await fetch('/api/memory/import_sample_pdf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ policy_key: policyKey })
    });
    var d = null;
    try { d = await res.json(); } catch(_) {}
    if(!res.ok) {
      showToast((d && d.detail) ? d.detail : 'تعذر استيراد اللائحة الجاهزة.', true);
    } else {
      showToast((d && d.message) ? d.message : 'تم استيراد اللائحة بنجاح!', false);
      await loadMemory();
    }
  } catch(e) {
    showToast('حدث خطأ أثناء استيراد اللائحة الجاهزة.', true);
  } finally {
    if(btnEl) { btnEl.disabled = false; btnEl.innerText = origTxt; }
  }
}

var editingRuleId = null;

function setMemorySpotlight(isOn) {
  var formBox = document.getElementById('memEditorForm');
  var listEl = document.getElementById('memoryList');
  var listHdrEl = document.getElementById('memListHeaderBar');
  var hdrEl = document.getElementById('memHeaderRow');
  var introEl = document.getElementById('memIntroText');
  var sampleBar = document.getElementById('samplePdfBar');
  var bannerEl = document.getElementById('memEditBanner');
  var saveBtn = document.getElementById('memSaveBtn');
  var cancelBtn = document.getElementById('memCancelBtn');
  if(formBox) formBox.classList.toggle('mem-spotlight-box', Boolean(isOn));
  if(listEl) listEl.classList.toggle('mem-dimmed', Boolean(isOn));
  if(listHdrEl) listHdrEl.classList.toggle('mem-dimmed', Boolean(isOn));
  if(hdrEl) hdrEl.classList.toggle('mem-dimmed', Boolean(isOn));
  if(introEl) introEl.classList.toggle('mem-dimmed', Boolean(isOn));
  if(sampleBar) sampleBar.classList.toggle('mem-dimmed', Boolean(isOn));
  if(bannerEl) bannerEl.style.display = isOn ? 'block' : 'none';
  if(saveBtn) saveBtn.innerText = isOn ? 'حفظ التعديل' : 'حفظ في الكتالوج';
  if(cancelBtn) cancelBtn.style.display = isOn ? 'inline-block' : 'none';
}

function startEditMemoryRuleBtn(btn) {
  if(!btn) return;
  startEditMemoryRule(btn.getAttribute('data-memid'));
}

function startEditMemoryRule(id) {
  var targetId = Number(id);
  var ruleObj = (cachedRulebookRules || []).find(r => Number(r.id) === targetId);
  if(!ruleObj) {
    showToast('تعذر العثور على بيانات البند للتعديل.', true);
    return;
  }
  editingRuleId = targetId;
  var rInp = document.getElementById('memRuleInp');
  var tSel = document.getElementById('memTypeSel');
  var aSel = document.getElementById('memActionSel');
  var zInp = document.getElementById('memZoneInp');
  var fInp = document.getElementById('memFileInp');
  if(rInp) rInp.value = ruleObj.rule_text || '';
  if(tSel) tSel.value = ruleObj.rule_type || 'exception';
  if(aSel) aSel.value = ruleObj.action_on_violation || 'telegram_escalate';
  if(zInp) zInp.value = ruleObj.zone_name || 'عام';
  if(fInp) fInp.value = '';
  setMemorySpotlight(true);
  var formBox = document.getElementById('memEditorForm');
  if(formBox && formBox.scrollIntoView) {
    formBox.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
  if(rInp) rInp.focus();
}

function cancelEditMemoryRule() {
  editingRuleId = null;
  setMemorySpotlight(false);
  var rInp = document.getElementById('memRuleInp');
  var tSel = document.getElementById('memTypeSel');
  var aSel = document.getElementById('memActionSel');
  var zInp = document.getElementById('memZoneInp');
  var fInp = document.getElementById('memFileInp');
  if(rInp) rInp.value = '';
  if(tSel) tSel.value = 'hse_rule';
  if(aSel) aSel.value = 'telegram_escalate';
  if(zInp) zInp.value = 'عام';
  if(fInp) fInp.value = '';
}

document.addEventListener('keydown', function(evt) {
  if(evt.key === 'Escape' && editingRuleId !== null) {
    cancelEditMemoryRule();
  }
});

async function clearAllMemoryRules() {
  var cnt = Array.isArray(cachedRulebookRules) ? cachedRulebookRules.length : 0;
  if(cnt === 0) {
    showToast('كتالوج القوانين فارغ بالفعل.', false);
    return;
  }
  if(!confirm('تحذير: هل أنت متأكد من مسح كل البنود (' + cnt + ' بند) من كتالوج القوانين والذاكرة نهائياً؟ لا يمكن التراجع عن هذا الإجراء.')) return;
  var btn = document.getElementById('clearAllMemBtn');
  var listBtn = document.getElementById('clearAllMemListBtn');
  if(btn) btn.disabled = true;
  if(listBtn) listBtn.disabled = true;
  try {
    var res = await fetch('/api/memory', { method: 'DELETE' });
    var d = await res.json();
    if(!res.ok) {
      showToast(d.detail || 'فشل حذف بنود الكتالوج.', true);
    } else {
      cancelEditMemoryRule();
      showToast(d.message || 'تم حذف جميع بنود الكتالوج والذاكرة بنجاح.', false);
      await loadMemory();
      await loadData();
    }
  } catch(e) {
    showToast('حدث خطأ أثناء حذف الكتالوج.', true);
  } finally {
    if(btn) btn.disabled = false;
    if(listBtn) listBtn.disabled = false;
  }
}

async function addMemoryRule() {
  var rInp = document.getElementById('memRuleInp');
  var tSel = document.getElementById('memTypeSel');
  var aSel = document.getElementById('memActionSel');
  var zInp = document.getElementById('memZoneInp');
  var fInp = document.getElementById('memFileInp');
  var btn = document.getElementById('memSaveBtn');
  var ruleText = rInp ? rInp.value.trim() : '';
  var ruleType = (tSel && tSel.value) ? tSel.value : 'exception';
  var actionOnViol = (aSel && aSel.value) ? aSel.value : 'telegram_escalate';
  var zoneName = (zInp && zInp.value.trim()) ? zInp.value.trim() : 'عام';
  if(!ruleText) {
    showToast('اكتب نص القاعدة أو الإجراء أو الاستثناء أولاً.', true);
    return;
  }
  if(btn) btn.disabled = true;
  try {
    if(editingRuleId !== null) {
      var uRes = await fetch('/api/memory/' + encodeURIComponent(editingRuleId), {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rule_text: ruleText,
          rule_type: ruleType,
          action_on_violation: actionOnViol,
          zone_name: zoneName,
          source: 'manual'
        })
      });
      var uData = await uRes.json();
      if(!uRes.ok) {
        showToast(uData.detail || 'تعذر حفظ تعديل البند.', true);
      } else {
        cancelEditMemoryRule();
        showToast('تم حفظ تعديل البند بنجاح', false);
        await loadMemory();
        await loadData();
      }
      return;
    }

    var fd = new FormData();
    fd.append('rule_text', ruleText);
    fd.append('rule_type', ruleType);
    fd.append('action_on_violation', actionOnViol);
    fd.append('zone_name', zoneName);
    fd.append('source', 'manual');
    if(fInp && fInp.files && fInp.files.length > 0) {
      fd.append('ref_image', fInp.files[0]);
    }
    var res = await fetch('/api/memory/upload', { method: 'POST', body: fd });
    var d = await res.json();
    if(!res.ok) {
      showToast(d.detail || 'تعذر حفظ البند.', true);
    } else {
      if(rInp) rInp.value = '';
      if(fInp) fInp.value = '';
      showToast(d.message || 'تم حفظ البند في الكتالوج.', false);
      await loadMemory();
      await loadData();
    }
  } catch(e) {
    showToast('حدث خطأ أثناء الاتصال بالخادم.', true);
  } finally {
    if(btn) btn.disabled = false;
  }
}

function deleteMemoryRuleBtn(btn) {
  if(!btn) return;
  deleteMemoryRule(btn.getAttribute('data-memid'), btn);
}

async function deleteMemoryRule(id, btn) {
  if(!id) return;
  if(btn) btn.disabled = true;
  try {
    var res = await fetch('/api/memory/' + encodeURIComponent(id), { method: 'DELETE' });
    var d = await res.json();
    if(!res.ok) {
      showToast(d.detail || 'فشل حذف القاعدة.', true);
    } else {
      if(editingRuleId !== null && Number(id) === Number(editingRuleId)) {
        cancelEditMemoryRule();
      }
      showToast(d.message || 'تم حذف القاعدة.', false);
      await loadMemory();
      await loadData();
    }
  } catch(e) {
    showToast('حدث خطأ أثناء الحذف.', true);
  } finally {
    if(btn) btn.disabled = false;
  }
}

async function testTelegramAlert() {
  var btn = document.getElementById('testTgBtn');
  var msg = document.getElementById('tgStatusMsg');
  var badge = document.getElementById('tgStatusBadge');
  btn.disabled = true; btn.innerText = 'جاري الإرسال...';
  msg.style.display = 'block'; msg.innerText = 'جاري إرسال رسالة اختبار إلى تليجرام...';
  try {
    var res = await fetch('/api/test_telegram', { method: 'POST' });
    var d = await res.json();
    msg.style.borderRight = d.sent ? '4px solid var(--green)' : '4px solid var(--red)';
    msg.innerText = d.message || (d.sent ? 'تم الإرسال بنجاح' : 'فشل الإرسال');
    if(badge) badge.innerText = d.sent ? 'Telegram: متصل ✓' : 'Telegram: تعذر الاتصال';
  } catch(e) {
    msg.style.borderRight = '4px solid var(--red)';
    msg.innerText = 'تعذر الاتصال بالخادم لإرسال اختبار تليجرام.';
  } finally {
    btn.disabled = false; btn.innerText = 'اختبار إرسال تليجرام';
  }
}

var chatHistory = [], chatLoading = false;

function formatChatTime() {
  var now = new Date();
  return String(now.getHours()).padStart(2, '0') + ':' + String(now.getMinutes()).padStart(2, '0');
}

function escMdHtml(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function formatInlineMd(safeStr) {
  var out = String(safeStr || '');
  out = out.replace(/`([^`]+)`/g, '<code>$1</code>');
  out = out.replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>');
  out = out.replace(/__(.+?)__/g, '<strong>$1</strong>');
  out = out.replace(/(^|[^\\*])\\*([^\\*\\n]+?)\\*(?!\\*)/g, '$1<em>$2</em>');
  out = out.replace(/((?:مخالفة\\s*)?#\\d+\\b)/g, '<span class="vid-chip">$1</span>');
  return out;
}

function renderSafeMarkdown(rawText) {
  var norm = String(rawText == null ? '' : rawText).replace(/\\r\\n/g, '\\n').replace(/\\r/g, '\\n');
  var lines = norm.split('\\n');
  var htmlParts = [];
  var paraBuf = [];
  var listTag = null;
  var openLi = false;
  var subListOpen = false;

  function flushPara() {
    if(!paraBuf.length) return;
    htmlParts.push('<p>' + paraBuf.join('<br>') + '</p>');
    paraBuf = [];
  }

  function closeAllLists() {
    if(subListOpen) {
      htmlParts.push('</ul>');
      subListOpen = false;
    }
    if(openLi) {
      htmlParts.push('</li>');
      openLi = false;
    }
    if(listTag) {
      htmlParts.push('</' + listTag + '>');
      listTag = null;
    }
  }

  for(var i = 0; i < lines.length; i++) {
    var rawLine = lines[i];
    if(!rawLine.trim()) {
      flushPara();
      closeAllLists();
      continue;
    }

    var safeLine = escMdHtml(rawLine);

    var hMatch = safeLine.match(/^\\s*#{1,4}\\s+(.+)$/);
    if(hMatch) {
      flushPara();
      closeAllLists();
      htmlParts.push('<h4>' + formatInlineMd(hMatch[1].trim()) + '</h4>');
      continue;
    }

    var subBullet = safeLine.match(/^(\\s{2,})[-*•]\\s+(.+)$/);
    if(subBullet && listTag && openLi) {
      if(!subListOpen) {
        htmlParts.push('<ul>');
        subListOpen = true;
      }
      htmlParts.push('<li>' + formatInlineMd(subBullet[2].trim()) + '</li>');
      continue;
    }

    var ulMatch = safeLine.match(/^\\s*[-*•]\\s+(.+)$/);
    if(ulMatch) {
      flushPara();
      if(subListOpen) {
        htmlParts.push('</ul>');
        subListOpen = false;
      }
      if(openLi) {
        htmlParts.push('</li>');
        openLi = false;
      }
      if(listTag && listTag !== 'ul') {
        htmlParts.push('</' + listTag + '>');
        listTag = null;
      }
      if(!listTag) {
        htmlParts.push('<ul>');
        listTag = 'ul';
      }
      htmlParts.push('<li>' + formatInlineMd(ulMatch[1].trim()));
      openLi = true;
      continue;
    }

    var olMatch = safeLine.match(/^\\s*\\d+[.)]\\s+(.+)$/);
    if(olMatch) {
      flushPara();
      if(subListOpen) {
        htmlParts.push('</ul>');
        subListOpen = false;
      }
      if(openLi) {
        htmlParts.push('</li>');
        openLi = false;
      }
      if(listTag && listTag !== 'ol') {
        htmlParts.push('</' + listTag + '>');
        listTag = null;
      }
      if(!listTag) {
        htmlParts.push('<ol>');
        listTag = 'ol';
      }
      htmlParts.push('<li>' + formatInlineMd(olMatch[1].trim()));
      openLi = true;
      continue;
    }

    closeAllLists();
    paraBuf.push(formatInlineMd(safeLine.trim()));
  }

  flushPara();
  closeAllLists();
  return htmlParts.join('');
}

function renderChatMessages() {
  var container = document.getElementById('chatMessages');
  if(!container) return;
  var ts = Date.now();
  var html = '';

  if(!chatHistory.length && !chatLoading) {
    html += '<div class="msg-row ai"><div class="msg-bubble ai">' +
      '<strong style="color:var(--cyan); display:block; margin-bottom:4px;">🦺 مساعد مراجعة المخالفات (HSE) — SafeGuard HSE | رقيب السلامة</strong>' +
      '<p>مرحباً بك! أنا جاهز للإجابة المباشرة على استفساراتك حول مخالفات السلامة المهنية (الخوذة/الفيست)، الحوادث الطارئة، إجراءات التشغيل القياسية (SOP)، ولائحة الموقع.</p>' +
      '<p>اكتب سؤالك بالأسفل أو اختر أحد الاقتراحات السريعة.</p>' +
      '<div class="msg-time">' + formatChatTime() + '</div>' +
      '</div></div>';
  }

  chatHistory.forEach(msg => {
    var roleCls = (msg.role === 'user') ? 'user' : 'ai';
    var bodyHtml = (msg.role === 'ai') ? renderSafeMarkdown(msg.text) : escHtml(msg.text);
    var evHtml = '';
    if(
      msg.role === 'ai' &&
      Array.isArray(msg.referenced_violation_ids) &&
      msg.referenced_violation_ids.length > 0 &&
      Array.isArray(msg.referenced_evidence) &&
      msg.referenced_evidence.length > 0
    ) {
      var allowedIds = {};
      msg.referenced_violation_ids.forEach(idVal => { allowedIds[Number(idVal)] = true; });
      var filteredEv = msg.referenced_evidence.filter(evObj => evObj && evObj.image && allowedIds[Number(evObj.violation_id)]);
      if(filteredEv.length > 0) {
        evHtml = '<div class="chat-evidence">' + filteredEv.map(evObj => {
          var vid = Number(evObj.violation_id);
          var lbl = 'دليل مخالفة #' + vid;
          var fullUrl = escHtml(evObj.image) + '?t=' + ts;
          return '<div class="chat-thumb-card" style="cursor:zoom-in;" data-img="' + fullUrl + '" data-cap="' + escHtml(lbl) + '" onclick="openLightboxFromEl(this)">' +
            '<img class="chat-thumb" src="' + fullUrl + '">' +
            '<div style="padding:4px 6px; font-size:0.72rem; font-weight:700; text-align:center;">' + escHtml(lbl) + '</div></div>';
        }).join('') + '</div>';
      }
    }
    html += '<div class="msg-row ' + roleCls + '"><div class="msg-bubble ' + roleCls + '">' +
      bodyHtml + evHtml +
      '<div class="msg-time">' + escHtml(msg.time || '') + '</div>' +
      '</div></div>';
  });

  if(chatLoading) {
    html += '<div class="msg-row ai"><div class="msg-bubble ai"><span class="typing-bubble">⏳ جاري البحث والتحليل في قاعدة البيانات...</span></div></div>';
  }

  container.innerHTML = html;
  container.scrollTop = container.scrollHeight;
}

function clearChatHistory() {
  chatHistory = [];
  chatLoading = false;
  renderChatMessages();
}

async function askQ(q) {
  var text = (q || '').trim();
  if(!text || chatLoading) return;
  var inp = document.getElementById('qInp');
  var sendBtn = document.getElementById('chatSendBtn');
  if(inp) inp.value = '';
  if(sendBtn) sendBtn.disabled = true;

  chatHistory.push({ role: 'user', text: text, time: formatChatTime(), referenced_violation_ids: [], referenced_evidence: [] });
  chatLoading = true;
  renderChatMessages();

  try {
    var res = await fetch('/api/ask?q=' + encodeURIComponent(text));
    var d = await res.json();
    var answerText = d.answer || d.answer_ar || 'لم يتم العثور على إجابة.';
    var refIds = Array.isArray(d.referenced_violation_ids) ? d.referenced_violation_ids : [];
    var refEv = Array.isArray(d.referenced_evidence) ? d.referenced_evidence : [];
    chatHistory.push({
      role: 'ai',
      text: answerText,
      time: formatChatTime(),
      referenced_violation_ids: refIds,
      referenced_evidence: refEv
    });
  } catch(e) {
    chatHistory.push({
      role: 'ai',
      text: 'حدث خطأ أثناء الاتصال بمساعد مراجعة المخالفات (HSE).',
      time: formatChatTime(),
      referenced_violation_ids: [],
      referenced_evidence: []
    });
  } finally {
    chatLoading = false;
    if(sendBtn) sendBtn.disabled = false;
    renderChatMessages();
  }
}

initDemoHubVisibility();
selectPolicySector('factory');
renderChatMessages();
loadData();
loadMemory();
</script>
</body></html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE

if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        port = int(os.getenv("PORT", "8000"))
    except Exception:
        port = 8000
    print("\n" + "="*65)
    print("UNIVERSAL HYBRID ENGINE READY!")
    _kd = get_gemini_keys_diagnostics()
    _kmasks = ", ".join(item["masked"] for item in _kd.get("masked_keys", []))
    print(f"GeminiFailoverManager Active: {_kd.get('active_keys_count', 0)} unique API keys loaded ({_kmasks}) | models={_kd.get('models', [])}")
    print(f"Open http://{host}:{port} and press Ctrl+F5")
    print("="*65 + "\n")
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    except KeyboardInterrupt:
        pass