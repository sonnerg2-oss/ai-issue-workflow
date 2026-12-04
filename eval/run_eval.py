import json
import os
import re
import time
import urllib.request
from collections import Counter

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL_NAME = os.environ.get("MODEL_NAME", "gemma3:4b")
PROMPT_VERSION = os.environ.get("PROMPT_VERSION", "v2_baseline")
CASES_PATH = os.environ.get("CASES_PATH", "eval/cases.json")

VALID_CATEGORIES = ["Hata (Bug)", "Özellik İsteği", "Soru", "Eksik Bilgi"]
VALID_PRIORITIES = ["Yüksek", "Orta", "Düşük", "Belirsiz"]


def tr_lower(text: str) -> str:
    return text.replace("I", "ı").replace("İ", "i").lower()


def build_payload(title: str, body: str, model: str, version: str) -> dict:
    if version == "v2_baseline":
        system_prompt = (
            "Kısa, net ve dürüst teknik analiz yapan bir yazılım asistanısın. "
            "Yalnızca verilen başlık ve açıklamaya dayan; metinde olmayan detayları kesinlikle uydurma. "
            "Bilgi yetersizse bunu eksik_bilgiler listesinde açıkça belirt. Doğal ve hatasız Türkçe kullan."
        )
        user_prompt = (
            f"Başlık: {title}\n\nAçıklama: {body}\n\n"
            "Görev:\n"
            "1. Uygun kategori ve tahmini önceliği seç.\n"
            "2. Sorunu en fazla 3 kısa ve net maddede özetle.\n"
            "3. Eksik teknik bilgileri (hata kodu, ortam, tekrar adımları vb.) maddeler halinde listele."
        )
        schema = {
            "type": "object",
            "properties": {
                "kategori": {"type": "string", "enum": VALID_CATEGORIES},
                "oncelik": {"type": "string", "enum": VALID_PRIORITIES},
                "ozet": {"type": "array", "items": {"type": "string"}},
                "eksik_bilgiler": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["kategori", "oncelik", "ozet", "eksik_bilgiler"],
        }
    else:
        system_prompt = (
            "Sen deterministik bir yazılım issue triyaj motorusun. Sadece verilen metne dayan, uydurma yapma.\n"
            "KATEGORİ KURALLARI (kesin uygula):\n"
            "- 'Hata (Bug)': Somut bir arıza, hata kodu (500/502 vb.), çökme, timeout veya bozuk çalışma anlatılıyorsa.\n"
            "- 'Özellik İsteği': Sistem çalışıyor ama yeni bir özellik, format, tema veya geliştirme isteniyorsa.\n"
            "- 'Soru': Bilgi, kurulum, port, limit veya nasıl yapılır sorusu soruluyorsa.\n"
            "- 'Eksik Bilgi': Metin çok kısaysa ('test', 'çalışmıyor', 'hata veriyor' gibi) ve hangi bileşende/ne olduğu anlaşılmıyorsa.\n"
            "ÖNCELİK KURALLARI:\n"
            "- 'Yüksek': Canlı ortam kesintisi, ödeme/giriş blokajı, tüm kullanıcıları etkileyen çökme.\n"
            "- 'Orta': Kısmi bozukluk, iş akışını yavaşlatan geliştirme veya teknik geçiş sorusu.\n"
            "- 'Düşük': Kozmetik istek (dark mode vb.) veya basit kullanım/dokümantasyon sorusu.\n"
            "- 'Belirsiz': Eksik Bilgi kategorisindeki veya etkisi anlaşılamayan kayıtlar.\n"
            "KESİN KISITLAR:\n"
            "- 'ozet' en az 1, en fazla 3 kısa maddeden oluşmalı.\n"
            "- 'eksik_bilgiler' en fazla 3 kritik maddeden oluşmalı.\n"
            "- Metinde ZATEN verilmiş bilgileri (ortam, sürüm, hata kodu, tarayıcı, veritabanı, süre vb.) eksik_bilgiler listesinde KESİNLİKLE tekrar sorma."
        )
        user_prompt = (
            f"Başlık: {title}\n\nAçıklama: {body}\n\n"
            "Önce özeti ve eksikleri çıkar, sonra kurallara göre kategori ve önceliği belirle."
        )
        schema = {
            "type": "object",
            "properties": {
                "ozet": {"type": "array", "items": {"type": "string"}},
                "eksik_bilgiler": {"type": "array", "items": {"type": "string"}},
                "kategori": {"type": "string", "enum": VALID_CATEGORIES},
                "oncelik": {"type": "string", "enum": VALID_PRIORITIES},
            },
            "required": ["ozet", "eksik_bilgiler", "kategori", "oncelik"],
        }

    return {
        "model": model,
        "stream": False,
        "options": {"temperature": 0.1, "num_predict": 400},
        "format": schema,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }


def call_ollama(payload: dict):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            raw = resp.read().decode("utf-8")
    except Exception as e:
        return None, f"HTTP/Bağlantı Hatası: {e}", time.monotonic() - t0
    elapsed = time.monotonic() - t0

    try:
        outer = json.loads(raw)
        content = outer.get("message", {}).get("content", "")
        parsed = json.loads(content)
        return parsed, None, elapsed
    except Exception as e:
        return None, f"JSON Ayrıştırma Hatası: {e}", elapsed


def evaluate_case(case: dict, parsed, err) -> dict:
    if err or not isinstance(parsed, dict):
        return {
            "schema_ok": False,
            "category_ok": False,
            "priority_ok": False,
            "format_ok": False,
            "context_ok": False,
            "score": 0,
            "notes": [err or "Boş yanıt"],
        }

    notes = []
    kategori = parsed.get("kategori")
    oncelik = parsed.get("oncelik")
    ozet = parsed.get("ozet")
    eksikler = parsed.get("eksik_bilgiler")

    schema_ok = (
        kategori in VALID_CATEGORIES
        and oncelik in VALID_PRIORITIES
        and isinstance(ozet, list)
        and all(isinstance(x, str) and x.strip() for x in ozet)
        and isinstance(eksikler, list)
        and all(isinstance(x, str) and x.strip() for x in eksikler)
    )
    if not schema_ok:
        notes.append("Şema/tip ihlali")

    category_ok = kategori == case["expected_category"]
    if not category_ok:
        notes.append(f"Kategori yanlış ({kategori} != {case['expected_category']})")

    priority_ok = oncelik == case["expected_priority"]
    if not priority_ok:
        notes.append(f"Öncelik yanlış ({oncelik} != {case['expected_priority']})")

    ozet_len = len(ozet) if isinstance(ozet, list) else 0
    eksik_len = len(eksikler) if isinstance(eksikler, list) else 0
    format_ok = (1 <= ozet_len <= 3) and (eksik_len <= 3)
    if case["expected_category"] == "Eksik Bilgi" and eksik_len == 0:
        format_ok = False
    if not format_ok:
        notes.append(f"Madde sayısı sınırı aşıldı (özet={ozet_len}, eksik={eksik_len})")

    context_ok = True
    if isinstance(eksikler, list) and case.get("forbidden_missing_patterns"):
        joined = tr_lower(" ".join(eksikler))
        for pat in case["forbidden_missing_patterns"]:
            if re.search(pat, joined, re.IGNORECASE):
                context_ok = False
                notes.append(f"Verilen bilgiyi tekrar sordu (kural: '{pat}')")
                break

    score = (
        (20 if schema_ok else 0)
        + (35 if category_ok else 0)
        + (20 if priority_ok else 0)
        + (10 if format_ok else 0)
        + (15 if context_ok else 0)
    )

    return {
        "schema_ok": schema_ok,
        "category_ok": category_ok,
        "priority_ok": priority_ok,
        "format_ok": format_ok,
        "context_ok": context_ok,
        "score": score,
        "notes": notes,
    }


def main():
    with open(CASES_PATH, "r", encoding="utf-8") as f:
        cases = json.load(f)

    results = []
    confusion = Counter()
    total_time = 0.0

    for idx, case in enumerate(cases, 1):
        print(f"[{idx}/{len(cases)}] Test ediliyor: {case['id']} - {case['title']}", flush=True)
        payload = build_payload(case["title"], case["body"], MODEL_NAME, PROMPT_VERSION)
        parsed, err, elapsed = call_ollama(payload)
        total_time += elapsed
        ev = evaluate_case(case, parsed, err)

        got_cat = parsed.get("kategori", "HATA") if isinstance(parsed, dict) else "HATA"
        got_pri = parsed.get("oncelik", "HATA") if isinstance(parsed, dict) else "HATA"
        if not ev["category_ok"]:
            confusion[(case["expected_category"], got_cat)] += 1

        results.append({
            "id": case["id"],
            "title": case["title"],
            "expected_category": case["expected_category"],
            "got_category": got_cat,
            "expected_priority": case["expected_priority"],
            "got_priority": got_pri,
            "elapsed_sec": round(elapsed, 1),
            "eval": ev,
            "raw_output": parsed,
        })

    n = len(results)
    avg_score = sum(r["eval"]["score"] for r in results) / n
    schema_rate = sum(r["eval"]["schema_ok"] for r in results) / n * 100
    cat_rate = sum(r["eval"]["category_ok"] for r in results) / n * 100
    pri_rate = sum(r["eval"]["priority_ok"] for r in results) / n * 100
    fmt_rate = sum(r["eval"]["format_ok"] for r in results) / n * 100
    ctx_rate = sum(r["eval"]["context_ok"] for r in results) / n * 100
    perfect = sum(1 for r in results if r["eval"]["score"] == 100)

    lines = [
        f"# 🧪 Yerel LLM Doğruluk Raporu (`{MODEL_NAME}` | `{PROMPT_VERSION}`)",
        "",
        f"- **Genel Ağırlıklı Başarı Puanı:** **%{avg_score:.1f}**",
        f"- **Tam İsabet (100/100 Puan):** **{perfect}/{n}** (%{perfect / n * 100:.1f})",
        f"- **Toplam / Ortalama Süre:** {total_time:.1f} sn / {total_time / n:.1f} sn",
        "",
        "## Metrik Bazlı Başarı Dağılımı",
        "| Metrik | Ağırlık | Başarılı | Oran |",
        "| :--- | :---: | :---: | :---: |",
        f"| JSON Şema Uyumu | 20 | {sum(r['eval']['schema_ok'] for r in results)}/{n} | %{schema_rate:.1f} |",
        f"| Kategori İsabeti | 35 | {sum(r['eval']['category_ok'] for r in results)}/{n} | %{cat_rate:.1f} |",
        f"| Öncelik İsabeti | 20 | {sum(r['eval']['priority_ok'] for r in results)}/{n} | %{pri_rate:.1f} |",
        f"| Kısıt Uyumu (≤3 madde) | 10 | {sum(r['eval']['format_ok'] for r in results)}/{n} | %{fmt_rate:.1f} |",
        f"| Bağlam Sadakati (Tekrar Yasağı) | 15 | {sum(r['eval']['context_ok'] for r in results)}/{n} | %{ctx_rate:.1f} |",
        "",
        "## Vaka Bazlı Sonuçlar",
        "| ID | Beklenen → Üretilen (Kat.) | Beklenen → Üretilen (Önc.) | Puan | Süre | Tespit Edilen Eksikler |",
        "| :--- | :--- | :--- | :---: | :---: | :--- |",
    ]

    for r in results:
        ev = r["eval"]
        icon = "✅" if ev["score"] == 100 else ("⚠️" if ev["score"] >= 70 else "❌")
        notes_str = "; ".join(ev["notes"]) if ev["notes"] else "Sorun yok"
        lines.append(
            f"| {icon} {r['id']} | {r['expected_category']} → {r['got_category']} | "
            f"{r['expected_priority']} → {r['got_priority']} | **{ev['score']}** | {r['elapsed_sec']}s | {notes_str} |"
        )

    lines.append("")
    lines.append("## 🔍 Özet Eksik Analizi")
    if confusion:
        lines.append("### En Sık Kategori Karışıklıkları")
        for (exp, got), cnt in confusion.most_common():
            lines.append(f"- **{exp}** olması gerekirken **{got}** seçildi: **{cnt} kez**")
    else:
        lines.append("- Kategori sınıflandırmasında hata tespit edilmedi.")

    ctx_fails = [r for r in results if not r["eval"]["context_ok"]]
    if ctx_fails:
        lines.append("### Bağlam İhlalleri (Verilen Bilgiyi Tekrar Sorma)")
        for r in ctx_fails:
            lines.append(f"- `{r['id']}` ({r['title']}): {'; '.join(r['eval']['notes'])}")

    fmt_fails = [r for r in results if not r["eval"]["format_ok"]]
    if fmt_fails:
        lines.append("### Format / Madde Sınırı Aşımları")
        for r in fmt_fails:
            lines.append(f"- `{r['id']}`: {'; '.join(r['eval']['notes'])}")

    report = "\n".join(lines) + "\n"

    with open("eval-report.md", "w", encoding="utf-8") as f:
        f.write(report)
    with open("eval-results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write(report)

    print("\n" + report)


if __name__ == "__main__":
    main()
