"""Canonical Machine-Core Hybrid Triage Engine (v5_canonical).

Architecture:
  1. Pre-Gate (0 ms): Deterministic lock for short, anchor-free vague reports.
  2. Local LLM (Ollama): Strict ASCII JSON schema with canonical enums & signal codes.
  3. Post-Gate (0 ms): Mathematical set-difference signal filtering + boundary calibration.
  4. Edge Localization: Maps canonical machine codes to TR/EN display text & GitHub labels.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Set, Tuple

CANONICAL_CATEGORIES = ("BUG", "FEATURE", "QUESTION", "NEEDS_INFO")
CANONICAL_PRIORITIES = ("HIGH", "MEDIUM", "LOW", "UNKNOWN")
CANONICAL_SIGNALS = (
    "ENV",
    "OS",
    "SERVER",
    "ERROR_CODE",
    "TIMEOUT",
    "VERSION",
    "BROWSER",
    "FILE_FORMAT",
    "DATABASE",
    "FILE_SIZE",
    "COMPONENT",
    "REPRO_STEPS",
    "LOGS",
)

# Edge localization dictionaries (presentation layer only)
DISPLAY_MAP: Dict[str, Dict[str, Dict[str, str]]] = {
    "tr": {
        "category": {
            "BUG": "Hata (Bug)",
            "FEATURE": "Özellik İsteği",
            "QUESTION": "Soru",
            "NEEDS_INFO": "Eksik Bilgi",
        },
        "priority": {
            "HIGH": "Yüksek",
            "MEDIUM": "Orta",
            "LOW": "Düşük",
            "UNKNOWN": "Belirsiz",
        },
        "signal": {
            "ENV": "Çalışma ortamı bilgisi (canlı / test / yerel)",
            "OS": "İşletim sistemi bilgisi",
            "SERVER": "Sunucu / altyapı bilgisi",
            "ERROR_CODE": "Tam hata mesajı veya HTTP/hata kodu",
            "TIMEOUT": "Zaman aşımı (timeout) süresi",
            "VERSION": "Uygulama veya bileşen sürüm numarası",
            "BROWSER": "Tarayıcı adı ve sürümü",
            "FILE_FORMAT": "İlgili dosya formatı / uzantısı",
            "DATABASE": "Kullanılan veritabanı türü ve sürümü",
            "FILE_SIZE": "İşlenen dosya boyutu bilgisi",
            "COMPONENT": "Etkilenen modül, sayfa veya bileşen adı",
            "REPRO_STEPS": "Sorunu yeniden oluşturma adımları",
            "LOGS": "İlgili log çıktısı veya stack trace",
        },
    },
    "en": {
        "category": {
            "BUG": "Bug",
            "FEATURE": "Feature Request",
            "QUESTION": "Question",
            "NEEDS_INFO": "Needs Info",
        },
        "priority": {
            "HIGH": "High",
            "MEDIUM": "Medium",
            "LOW": "Low",
            "UNKNOWN": "Unknown",
        },
        "signal": {
            "ENV": "Execution environment (production / staging / local)",
            "OS": "Operating system details",
            "SERVER": "Server / runtime infrastructure details",
            "ERROR_CODE": "Exact error message or HTTP/error code",
            "TIMEOUT": "Timeout duration details",
            "VERSION": "Application or component version",
            "BROWSER": "Browser name and version",
            "FILE_FORMAT": "Target file format / extension",
            "DATABASE": "Database engine and version",
            "FILE_SIZE": "File size details",
            "COMPONENT": "Affected module, page, or component",
            "REPRO_STEPS": "Steps to reproduce the issue",
            "LOGS": "Relevant log output or stack trace",
        },
    },
}

GITHUB_LABEL_MAP: Dict[str, str] = {
    "BUG": "bug",
    "FEATURE": "enhancement",
    "QUESTION": "question",
    "NEEDS_INFO": "needs-info",
}

# Reverse lookup for backward compatibility with TR/EN evaluation datasets
CATEGORY_TO_CANONICAL: Dict[str, str] = {
    "BUG": "BUG",
    "Bug": "BUG",
    "Hata (Bug)": "BUG",
    "FEATURE": "FEATURE",
    "Feature Request": "FEATURE",
    "Özellik İsteği": "FEATURE",
    "QUESTION": "QUESTION",
    "Question": "QUESTION",
    "Soru": "QUESTION",
    "NEEDS_INFO": "NEEDS_INFO",
    "Needs Info": "NEEDS_INFO",
    "Eksik Bilgi": "NEEDS_INFO",
}

PRIORITY_TO_CANONICAL: Dict[str, str] = {
    "HIGH": "HIGH",
    "High": "HIGH",
    "Yüksek": "HIGH",
    "MEDIUM": "MEDIUM",
    "Medium": "MEDIUM",
    "Orta": "MEDIUM",
    "LOW": "LOW",
    "Low": "LOW",
    "Düşük": "LOW",
    "UNKNOWN": "UNKNOWN",
    "Unknown": "UNKNOWN",
    "Belirsiz": "UNKNOWN",
}


def normalize_lower(text: str) -> Tuple[str, str]:
    """Return (turkish_aware_lower, ascii_lower) pair for dual-script matching."""
    tr_low = text.replace("I", "ı").replace("İ", "i").lower()
    asc_low = text.lower()
    return tr_low, asc_low


# ---------------------------------------------------------------------------
# Signal Extraction (Input -> Canonical Signal Set)
# ---------------------------------------------------------------------------
def extract_present_signals(title: str, body: str) -> Set[str]:
    """Deterministically detect which technical signals already exist in the input."""
    raw = f"{title}\n{body}"
    text_tr, text_asc = normalize_lower(raw)
    present: Set[str] = set()

    if re.search(
        r"canlı ortam|canlıda|\bprod(uction)?\b|\bstaging\b|test ortam|geliştirme ortam|\blocal(host)?\b|\bdev\s+env\b",
        text_tr,
    ) or re.search(r"\b(prod|production|staging|localhost|dev\s+env)\b", text_asc):
        present.add("ENV")

    if re.search(r"\b(ubuntu|debian|centos|alpine|linux|windows|macos|ios|android)\b", text_asc):
        present.add("OS")

    if re.search(r"sunucu(da|su)?\b|\b(ubuntu|docker|kubernetes|k8s|nginx|apache|iis)\b", text_tr) or re.search(
        r"\b(server|ubuntu|docker|kubernetes|k8s|nginx|apache|iis)\b", text_asc
    ):
        present.add("SERVER")

    if re.search(r"\b[45]\d{2}\b|http\s*\d{3}|hata\s*kodu\s*[:#]?\s*\w+", text_tr) or re.search(
        r"\b[45]\d{2}\b|http\s*\d{3}|\w*exception\b|err[_-]\w+|error\s*code\s*[:#]?\s*\w+",
        text_asc,
    ):
        present.add("ERROR_CODE")

    if (
        re.search(r"\b\d+\s*(saniye|sn|dakika|dk|ms|milisaniye|sec|seconds?|min|minutes?)\b", text_tr)
        or re.search(r"\b\d+\s*(s|sec|seconds?|ms|min|minutes?)\b", text_asc)
    ) and (re.search(r"timeout|timed\s*out|zaman\s*aşım", text_tr) or re.search(r"timeout|timed\s*out", text_asc)):
        present.add("TIMEOUT")

    if re.search(r"\bv?\d+\.\d+(?:\.\d+)?\b|\bv[1-9]\d*\b", text_asc):
        present.add("VERSION")

    if re.search(r"\b(chrome|firefox|safari|edge|opera|brave)\b", text_asc):
        present.add("BROWSER")

    if re.search(
        r"\b(png|jpg|jpeg|gif|webp|svg|pdf|xlsx|xls|csv|json|xml|sql|zip|yaml|yml)\b|\.xlsx\b",
        text_asc,
    ):
        present.add("FILE_FORMAT")

    if re.search(
        r"\b(postgresql|postgres|mysql|mariadb|sqlite|mongodb|mssql|oracle|redis)\b",
        text_asc,
    ):
        present.add("DATABASE")

    if re.search(r"\b\d+(?:[.,]\d+)?\s*(kb|mb|gb|tb|bayt|bytes?)\b", text_asc):
        present.add("FILE_SIZE")

    return present


# ---------------------------------------------------------------------------
# Pre-Gate: Zero-latency deterministic lock for vague/anchor-free reports
# ---------------------------------------------------------------------------
TECHNICAL_ANCHOR_PATTERNS = [
    r"\b[45]\d{2}\b",
    r"\bhttp\s*\d{3}\b",
    r"hata\s*kodu\s*[:#]?\s*\w+",
    r"error\s*code\s*[:#]?\s*\w+",
    r"\w*exception\b",
    r"\berr[_-]\w+\b",
    r"\b(traceback|stack\s*trace|segfault|timeout|timed\s*out)\b",
    r"\bv?\d+\.\d+(?:\.\d+)?\b",
    r"\bv[1-9]\d*\b",
    (
        r"\b(webhook|api|endpoint|port|ports|portları|docker|docker-compose|kubernetes|k8s|"
        r"postgresql|postgres|mysql|mariadb|sqlite|mongodb|mssql|redis|sql|"
        r"veritabanı|database|şema|şemasına|schema|migrate|migration|ubuntu|linux|"
        r"windows|macos|chrome|firefox|safari|edge|png|jpg|jpeg|pdf|xlsx|xls|"
        r"csv|json|xml|ssl|tls|oauth|jwt|token|rate\s*limit|hmac|sha256|log|loglar|"
        r"loglarda|sunucu|server|canlı ortam|prod|production|staging|ödeme|payment|checkout|"
        r"sipariş|order|giriş ekran|login|auth|profil|profile|ayarlar|settings|fatura|invoice|"
        r"rapor|raporları|report|toplu silme|silme işlemi|bulk|checkbox|seçim kutusu|buton|butonu|"
        r"button|karanlık mod|dark\s*mode|light\s*mode|karanlık tema|tema|theme|sidebar|kenar çubuğu)\b"
    ),
    (
        r"\b(eklensin|eklenebilir|eklenmesini|eklenirse|desteği|desteklensin|"
        r"özellik|öneriyorum|talep|hızlanır|dışa aktarma|export|feature|support\s+for|add\s+option)\b"
    ),
    (
        r"\b(nasıl\s+(yapılır|aktarılır|kurulur|çalışır|kullanılır|ayarlanır|"
        r"edilir|migrate|taşınır|doğrulanır)|hangi\s+(port|portları|sürüm|versiyon|ortam|komut|"
        r"endpoint|dosya)|var\s+mı|nedir|kaç\s+(istek|saniye|dakika|mb|gb)|"
        r"gerekli\s+mi|gerekiyor\s+mu|how\s+(do\s+i|to|can\s+i)|which\s+ports?|what\s+is\s+the|is\s+there\s+a)\b"
    ),
]


def check_pre_lock(title: str, body: str) -> Optional[Dict[str, Any]]:
    """Lock short, anchor-free vague inputs as NEEDS_INFO / UNKNOWN in 0 ms."""
    raw = f"{title}\n{body}".strip()
    if len(raw.split()) > 20:
        return None

    text_tr, text_asc = normalize_lower(raw)
    for pat in TECHNICAL_ANCHOR_PATTERNS:
        if re.search(pat, text_tr) or re.search(pat, text_asc):
            return None

    summary_src = f"{title.strip()}: {body.strip()}" if body.strip() else title.strip()
    if len(summary_src) > 120:
        summary_src = summary_src[:117].rstrip() + "..."

    return {
        "summary": [f"Vague report lacking technical anchors: '{summary_src}'."],
        "missing_signals": ["COMPONENT", "ERROR_CODE", "REPRO_STEPS"],
        "category": "NEEDS_INFO",
        "priority": "UNKNOWN",
        "source": "pre_gate",
    }


# ---------------------------------------------------------------------------
# Canonical LLM Payload (Concise English Prompt + Strict ASCII Enum Schema)
# ---------------------------------------------------------------------------
CANONICAL_SYSTEM_PROMPT = (
    "You are a deterministic software issue triage engine. Rely strictly on the input text; never invent facts.\n"
    "CATEGORY RULES:\n"
    "- BUG: Concrete malfunction, HTTP/error code (4xx/5xx), exception, crash, timeout, or broken output.\n"
    "- FEATURE: System works; user requests new capability, export, bulk action, UI control, or theme/dark mode.\n"
    "- QUESTION: Setup, ports, rate limits, docs, migration steps, or how-to / is-there inquiry.\n"
    "- NEEDS_INFO: Short vague complaint with no technical anchor (component, error code, version, or feature request).\n"
    "PRIORITY RULES:\n"
    "- HIGH: Production outage, payment/login blocker, crash affecting all users.\n"
    "- MEDIUM: Partial bug, workflow-accelerating feature (export, bulk action), or database/schema migration question.\n"
    "- LOW: Cosmetic/theme request or simple usage/port/limit/docs question.\n"
    "- UNKNOWN: Always use for NEEDS_INFO.\n"
    "CONSTRAINTS:\n"
    "- summary: 1 to 3 concise factual items.\n"
    "- missing_signals: 0 to 3 canonical codes ONLY from the allowed enum. Never include signals already present in the input."
)

CANONICAL_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "array", "items": {"type": "string"}},
        "missing_signals": {
            "type": "array",
            "items": {"type": "string", "enum": list(CANONICAL_SIGNALS)},
        },
        "category": {"type": "string", "enum": list(CANONICAL_CATEGORIES)},
        "priority": {"type": "string", "enum": list(CANONICAL_PRIORITIES)},
    },
    "required": ["summary", "missing_signals", "category", "priority"],
}


def build_canonical_payload(title: str, body: str, model: str = "gemma3:4b") -> Dict[str, Any]:
    return {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 350},
        "format": CANONICAL_SCHEMA,
        "messages": [
            {"role": "system", "content": CANONICAL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Title: {title}\n\nBody: {body}\n\nReturn the canonical triage JSON.",
            },
        ],
    }


# ---------------------------------------------------------------------------
# Post-Gate: Mathematical Set-Difference Filtering & Boundary Calibration
# ---------------------------------------------------------------------------
def apply_canonical_post_processing(title: str, body: str, parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Apply deterministic set-difference signal filter and boundary calibration."""
    if not isinstance(parsed, dict):
        return parsed

    raw = f"{title}\n{body}".strip()
    text_tr, text_asc = normalize_lower(raw)

    is_theme = bool(
        re.search(
            r"\b(karanlık mod|dark\s*mode|karanlık tema|açık tema|light\s*mode|tema seçeneği|renk teması|kompakt görünüm)\b",
            text_tr,
        )
        or re.search(r"\b(dark\s*mode|light\s*mode|color\s*theme|compact\s*view)\b", text_asc)
    )
    has_bug_signal = bool(
        re.search(
            r"\b([45]\d{2}|http\s*\d{3}|timeout|timed\s*out|çöküyor|bozuk|fırlatıyor|ters dönüyor|hata veriyor)\b",
            text_tr,
        )
        or re.search(r"\b(\w*exception|crash(es|ing)?|broken|corrupt(ed)?|fails?\s+with|5\d{2}|4\d{2})\b", text_asc)
    )
    has_feature_cue = bool(
        re.search(
            r"\b(eklensin|eklenebilir|eklenmesini|eklenirse|öneriyorum|özellik isteği|dışa aktarma|toplu silme|toplu etiket|çoklu seçim)\b",
            text_tr,
        )
        or re.search(
            r"\b(checkbox|export|feature\s+request|please\s+add|would\s+be\s+great|bulk\s+(delete|edit|tag|action))\b",
            text_asc,
        )
    )
    has_workflow_cue = bool(
        re.search(
            r"\b(hızlanır|zaman alıyor|tek tek|toplu|çoklu|dışa aktarma|rapor|raporları|fatura|muhasebe|ekip|buton|butonu|otomasyon)\b",
            text_tr,
        )
        or re.search(
            r"\b(checkbox|export|excel|xlsx|bulk|workflow|accounting|team|automation|one\s+by\s+one|saves?\s+time)\b",
            text_asc,
        )
    )
    has_question_cue = bool(
        re.search(
            r"(nasıl\s+\w+|var\s+mı\b|nedir\b|hangi\s+\w+|gerekli\s+mi\b|gerekiyor\s+mu\b|kaç\s+\w+)",
            text_tr,
        )
        or re.search(
            r"\b(how\s+(do\s+i|to|can\s+i)|is\s+there\s+a|what\s+is\s+the|which\s+\w+|do\s+we\s+need)\b",
            text_asc,
        )
    )
    is_migration = bool(
        re.search(r"\b(migrate|migration|aktarılır|şema|şemasına|veritabanı yedeği|geçiş|taşınır)\b", text_tr)
        or re.search(r"\b(migrate|migration|schema\s+upgrade|database\s+backup)\b", text_asc)
    )
    has_high_bug_signal = bool(
        re.search(
            r"\b5\d{2}\b|http\s*5\d{2}|çöküyor|çöktü|kapanıyor|kesinti|erişilemiyor|"
            r"tüm kullanıcı|sisteme giremiyor|ödeme\b.*(onaylanmıyor|alınamıyor|yapılamıyor|durdu|tamamlanamıyor)|"
            r"giriş\b.*(yapılamıyor|edilemiyor|blokaj)",
            text_tr,
        )
        or re.search(
            r"\b(crash(es|ed|ing)?|fatal|panic|segfault|traceback|\w*exception|outage|down\s+in\s+prod|all\s+users)\b|stack\s*trace",
            text_asc,
        )
    )

    category = CATEGORY_TO_CANONICAL.get(str(parsed.get("category", "")), "NEEDS_INFO")
    priority = PRIORITY_TO_CANONICAL.get(str(parsed.get("priority", "")), "UNKNOWN")

    # Deterministic boundary calibration (explicit branch precedence)
    if is_theme and not has_bug_signal:
        category = "FEATURE"
        priority = "LOW"
    elif has_question_cue and not has_bug_signal and not has_feature_cue:
        category = "QUESTION"
        if is_migration:
            priority = "MEDIUM"
        elif priority in ("UNKNOWN", "HIGH"):
            priority = "LOW"
    elif (has_feature_cue or category == "FEATURE") and not has_bug_signal:
        category = "FEATURE"
        if has_workflow_cue:
            priority = "MEDIUM"

    if category == "BUG" and not has_high_bug_signal:
        priority = "MEDIUM"

    if category == "NEEDS_INFO":
        priority = "UNKNOWN"

    # Mathematical set difference for missing_signals (zero free-text regex on LLM output)
    present_signals = extract_present_signals(title, body)
    raw_missing = parsed.get("missing_signals") or []
    cleaned_signals: List[str] = []
    seen: Set[str] = set()
    for sig in raw_missing:
        if not isinstance(sig, str):
            continue
        code = sig.strip().upper()
        if code in CANONICAL_SIGNALS and code not in present_signals and code not in seen:
            seen.add(code)
            cleaned_signals.append(code)
        if len(cleaned_signals) >= 3:
            break

    if category == "NEEDS_INFO" and not cleaned_signals:
        cleaned_signals = ["COMPONENT", "REPRO_STEPS"]

    summary = [x.strip() for x in (parsed.get("summary") or []) if isinstance(x, str) and x.strip()][:3]
    if not summary:
        summary = [title.strip() or "Summary unavailable."]

    return {
        "summary": summary,
        "missing_signals": cleaned_signals,
        "category": category,
        "priority": priority,
        "detected_signals": sorted(present_signals),
        "source": "local_hybrid",
    }


# ---------------------------------------------------------------------------
# Ollama Client & End-to-End Pipeline
# ---------------------------------------------------------------------------
def call_ollama(payload: Dict[str, Any], ollama_url: str = "http://localhost:11434/api/chat") -> Tuple[Optional[Dict[str, Any]], Optional[str], float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        ollama_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return None, f"HTTP Error {e.code}: {e.read().decode('utf-8', errors='replace')}", time.monotonic() - t0
    except Exception as e:
        return None, f"Connection Error: {e}", time.monotonic() - t0
    elapsed = time.monotonic() - t0

    try:
        outer = json.loads(raw)
        content = outer.get("message", {}).get("content", "")
        parsed = json.loads(content)
        return parsed, None, elapsed
    except Exception as e:
        return None, f"JSON Parse Error: {e}", elapsed


def run_canonical_triage(
    title: str,
    body: str,
    model: str = "gemma3:4b",
    ollama_url: str = "http://localhost:11434/api/chat",
) -> Tuple[Optional[Dict[str, Any]], Optional[str], float]:
    """Run full 3-layer canonical pipeline: Pre-Gate -> Ollama -> Post-Gate."""
    locked = check_pre_lock(title, body)
    if locked is not None:
        return locked, None, 0.0

    payload = build_canonical_payload(title, body, model=model)
    parsed, err, elapsed = call_ollama(payload, ollama_url=ollama_url)
    if err or not isinstance(parsed, dict):
        return None, err or "Empty response", elapsed

    result = apply_canonical_post_processing(title, body, parsed)
    return result, None, elapsed


# ---------------------------------------------------------------------------
# Edge Localization & Markdown Renderer
# ---------------------------------------------------------------------------
def render_localized(canonical: Dict[str, Any], lang: str = "tr") -> Dict[str, Any]:
    """Project canonical machine result to localized human-readable fields."""
    loc = DISPLAY_MAP.get(lang, DISPLAY_MAP["en"])
    cat_code = canonical.get("category", "NEEDS_INFO")
    pri_code = canonical.get("priority", "UNKNOWN")
    sig_codes = canonical.get("missing_signals") or []

    return {
        "canonical": {
            "category": cat_code,
            "priority": pri_code,
            "missing_signals": sig_codes,
            "detected_signals": canonical.get("detected_signals", []),
            "source": canonical.get("source", "local_hybrid"),
        },
        "github_label": GITHUB_LABEL_MAP.get(cat_code, "needs-info"),
        "category_display": loc["category"].get(cat_code, cat_code),
        "priority_display": loc["priority"].get(pri_code, pri_code),
        "summary": canonical.get("summary") or [],
        "missing_display": [loc["signal"].get(s, s) for s in sig_codes],
    }


def render_markdown_comment(canonical: Dict[str, Any], model: str, lang: str = "tr") -> str:
    proj = render_localized(canonical, lang=lang)
    summary_md = "\n".join(f"- {item}" for item in proj["summary"])
    if proj["missing_display"]:
        missing_md = "\n".join(f"- {item}" for item in proj["missing_display"])
    else:
        missing_md = "- Kritik eksik bilgi tespit edilmedi." if lang == "tr" else "- No critical missing signals detected."

    if lang == "tr":
        return (
            "### 🤖 Otomatik Teknik Ön Analiz\n\n"
            f"- **Kategori:** {proj['category_display']} (`{proj['canonical']['category']}`)\n"
            f"- **Tahmini Öncelik:** {proj['priority_display']} (`{proj['canonical']['priority']}`)\n\n"
            f"#### Özet\n{summary_md}\n\n"
            f"#### Eksik Bilgiler\n{missing_md}\n\n"
            f"---\n*Yerel model (`{model}`) ile API bağımsız (`v5_canonical` | `{proj['canonical']['source']}`) olarak üretildi.*\n"
        )
    return (
        "### 🤖 Automated Technical Triage\n\n"
        f"- **Category:** {proj['category_display']} (`{proj['canonical']['category']}`)\n"
        f"- **Estimated Priority:** {proj['priority_display']} (`{proj['canonical']['priority']}`)\n\n"
        f"#### Summary\n{summary_md}\n\n"
        f"#### Missing Signals\n{missing_md}\n\n"
        f"---\n*Generated locally via `{model}` (`v5_canonical` | `{proj['canonical']['source']}`), zero external APIs.*\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical Hybrid Issue Triage CLI")
    parser.add_argument("--title", default=os.environ.get("ISSUE_TITLE", ""))
    parser.add_argument("--body", default=os.environ.get("ISSUE_BODY", ""))
    parser.add_argument("--model", default=os.environ.get("MODEL_NAME", "gemma3:4b"))
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat"))
    parser.add_argument("--lang", choices=["tr", "en"], default=os.environ.get("OUTPUT_LANG", "tr"))
    parser.add_argument("--out-comment", default="comment.md")
    parser.add_argument("--out-json", default="triage-result.json")
    args = parser.parse_args()

    body = args.body or ("Açıklama girilmedi." if args.lang == "tr" else "No description provided.")
    result, err, elapsed = run_canonical_triage(args.title, body, model=args.model, ollama_url=args.ollama_url)
    if err or result is None:
        print(f"Triage failed: {err}", file=sys.stderr)
        sys.exit(1)

    comment = render_markdown_comment(result, model=args.model, lang=args.lang)
    with open(args.out_comment, "w", encoding="utf-8") as f:
        f.write(comment)

    localized = render_localized(result, lang=args.lang)
    localized["elapsed_sec"] = round(elapsed, 2)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(localized, f, ensure_ascii=False, indent=2)

    print(f"Done in {elapsed:.2f}s | {result['category']} / {result['priority']} ({result['source']})")


if __name__ == "__main__":
    main()
