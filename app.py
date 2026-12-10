"""
app.py — Website chatbot informasi hukum (RAG Klinik Hukumonline), Gradio.

Halaman: Beranda · Tanya hukum · Cara kerja · Tentang & evaluasi
Navigasi lewat sidebar navy; pengaturan eksperimen di accordion tertutup di halaman Tanya.

Desain: cangkang aplikasi selebar layar (sidebar + area kerja), referensi pola dari juro.com
(sapaan, kotak tanya besar, riwayat percakapan, dan sumber di bawah chat). Palet navy, putih,
kuning emas. Font Source Serif 4 (judul) + Public Sans (isi). Pipeline RAG tidak diubah:
semua logika ada di rag_core.py dan fungsi answer() di bawah.

Menjalankan:
  cp .env.example .env      # isi OPENROUTER_API_KEY milik sendiri
  python app.py             # http://127.0.0.1:7860
  python app.py --share     # link publik sementara (mis. dari Colab)
Tanpa key, app tetap jalan sebagai pencarian artikel (tanpa jawaban otomatis).
"""
from __future__ import annotations

import argparse
import base64
import html
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import gradio as gr

import rag_core

# ------------------------------------------------------------------ pilihan
MODEL_CHOICES = [
    "(default: Gemma gratis + fallback)",
    "google/gemma-4-26b-a4b-it:free",
    "google/gemma-4-26b-a4b-it",
    "google/gemma-4-31b-it",
    "qwen/qwen3.6-35b-a3b",
    "openai/gpt-6-luna",
]
METHODS = {
    # E5 menjadi default karena paling akurat pada uji berredaksi baru (R@1 0,65 vs hybrid 0,52).
    "Kemiripan makna (e5, default)": "dense",
    "Gabungan makna + kata kunci (hybrid)": "hybrid",
    "Kecocokan kata kunci saja (BM25)": "bm25",
}
PROMPTS = {
    "Hanya dari artikel rujukan (default)": "ketat",
    "Instruksi asli notebook (rag.ipynb)": "asli",
}
EXAMPLES = [
    "Gaji lembur tidak dibayar, saya harus lapor ke mana?",
    "Bagaimana cara aman membeli tanah girik?",
    "Kena PHK mendadak tanpa pesangon, apa yang bisa dilakukan?",
    "Belanja online, barang tidak dikirim. Bisa lapor?",
]
PAGES = ["beranda", "tanya", "tentang"]
NAV_LABELS = {"beranda": "Beranda", "tanya": "Tanya Hukum", "tentang": "Tentang & Evaluasi"}

_ASSETS_DIR = Path(__file__).resolve().parent / "images"
_HERO_ASSET = _ASSETS_DIR / "photo-1588580000645-4562a6d2c839.avif"
_HERO_BG_URI = (
    "data:image/avif;base64," + base64.b64encode(_HERO_ASSET.read_bytes()).decode("ascii")
    if _HERO_ASSET.exists() else ""
)


def _profile_photo_uri(stem: str) -> str:
    """Cari foto profil di images/profile/<stem>.* lalu perkecil untuk base64 URI."""
    prof_dir = _ASSETS_DIR / "profile"
    if not prof_dir.exists():
        return ""
    match = next((p for p in prof_dir.iterdir()
                  if p.is_file() and p.stem.lower() == stem.lower()
                  and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")), None)
    if not match:
        return ""
    try:
        from io import BytesIO
        from PIL import Image, ImageOps
        with Image.open(match) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if im.width > 360:
                im = im.resize((360, max(1, round(im.height * 360 / im.width))), Image.Resampling.LANCZOS)
            buf = BytesIO()
            im.save(buf, format="JPEG", quality=86, optimize=True)
            return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        ext = "jpeg" if match.suffix.lower() in (".jpg", ".jpeg") else match.suffix.lower().lstrip(".")
        return f"data:image/{ext};base64," + base64.b64encode(match.read_bytes()).decode("ascii")

DISCLAIMER_SHORT = (
    "Informasi hukum umum, bukan nasihat hukum. Data artikel sampai Agustus 2024, jadi aturan yang lebih baru "
    "(termasuk KUHP baru) belum tentu tercakup. Baca artikel rujukan di atas untuk memastikan."
)
DISCLAIMER_SEARCH = (
    "Informasi hukum umum, bukan nasihat hukum. Artikel dipilih otomatis dan belum tentu sesuai keadaan Anda. "
    "Data sampai Agustus 2024; aturan yang lebih baru belum tentu tercakup."
)
HELP_LINKS = (
    '<a href="https://ylbhi.or.id/kontak/" target="_blank" rel="noopener noreferrer">jaringan LBH YLBHI</a>'
    ' atau <a href="https://lbhapik.or.id/" target="_blank" rel="noopener noreferrer">LBH APIK</a>'
)


# ------------------------------------------------------------------ ikon (SVG garis, satu gaya)
def _icon(paths: str, size: int = 20) -> str:
    return (f'<svg class="ic" aria-hidden="true" focusable="false" width="{size}" height="{size}" '
            f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" '
            f'stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')


IC = {
    "scale": '<path d="M12 3v18"/><path d="M5 21h14"/><path d="M4 7h16"/><path d="M7 7l-3 7a3 3 0 0 0 6 0z"/><path d="M17 7l-3 7a3 3 0 0 0 6 0z"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/>',
    "doc": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h6"/>',
    "chat": '<path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/>',
    "link": '<path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "alert": '<path d="M12 3l9.5 17H2.5z"/><path d="M12 10v4"/><path d="M12 17.5v.01"/>',
    "gavel": '<path d="m14.5 12.5-8 8a2.12 2.12 0 1 1-3-3l8-8"/><path d="m16 16 6-6"/><path d="m8 8 6-6"/><path d="m9 7 8 8"/><path d="m21 11-8-8"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>',
}


# ------------------------------------------------------------------ logika (tidak mengubah pipeline)
SOURCES_EMPTY = (
    '<section class="refs" aria-labelledby="refs-h"><div class="refs-head">'
    '<h2 id="refs-h">Artikel rujukan</h2></div>'
    '<p class="refs-empty">Setelah Anda bertanya, artikel Klinik Hukumonline yang dipakai untuk menjawab '
    'muncul di sini lengkap dengan tautannya.</p></section>'
)


def _sources_html(docs: list[dict], used_by_model: bool) -> str:
    if not docs:
        return SOURCES_EMPTY
    sub = ("Dipakai model sebagai bahan jawaban." if used_by_model
           else "Paling relevan menurut sistem pencarian.")
    items = []
    for i, d in enumerate(docs, 1):
        url = d.get("source", "")
        if not url.startswith(("https://", "http://")):
            url = ""
        host = urlparse(url).netloc.replace("www.", "") if url else "sumber tidak tersedia"
        items.append(
            f'<li class="ref"><a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'<span class="ref-pill">Rujukan {i}</span>'
            f'<span class="ref-title">{html.escape(d["title"])}</span>'
            f'<span class="ref-host">{html.escape(host)} {_icon(IC["link"], 14)}'
            f'<span class="sr-only"> (buka di tab baru)</span></span></a></li>'
        )
    return (f'<section class="refs" aria-labelledby="refs-h"><div class="refs-head">'
            f'<h2 id="refs-h">Artikel rujukan</h2>'
            f'<span class="refs-badge">{len(docs)} sumber</span></div>'
            f'<p class="refs-sub">{sub} Buka artikelnya untuk memastikan.</p>'
            f'<ol class="ref-list">{"".join(items)}</ol></section>')


def _chat_sources_block(docs: list[dict]) -> str:
    """Blok Artikel rujukan yang dapat dibuka/tutup langsung di dalam balasan chatbot."""
    links = []
    for i, d in enumerate(docs or [], 1):
        url = str(d.get("source") or "")
        if not url.startswith(("https://", "http://")):
            continue
        title = html.escape(str(d.get("title") or "Artikel rujukan"))
        host = html.escape(urlparse(url).netloc.replace("www.", ""))
        links.append(
            f'<li><a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">'
            f'<span class="cs-num">{i}.</span> <span class="cs-title">{title}</span> '
            f'<span class="cs-host">{host} ↗</span></a></li>'
        )
    if not links:
        return ""
    return (
        f'\n\n<details class="chat-sources">'
        f'<summary><span>Artikel rujukan ({len(links)} sumber)</span>'
        f'<span class="cs-chev" aria-hidden="true">▾</span></summary>'
        f'<ol class="chat-sources-list">{"".join(links)}</ol>'
        f'</details>'
    )


def _detail_table_html(rows: list[list]) -> str:
    if not rows:
        return "<p class='refs-empty'>Belum ada detail pencarian.</p>"
    trs = []
    for r in rows:
        url = str(r[5] or "")
        link = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">Buka</a>' if url.startswith(("http://", "https://")) else "—"
        score = f"{r[2]:.5f}" if isinstance(r[2], float) else html.escape(str(r[2] or "—"))
        d_rank = html.escape(str(r[3])) if r[3] is not None else "—"
        b_rank = html.escape(str(r[4])) if r[4] is not None else "—"
        trs.append(
            f"<tr><td class='num'>{r[0]}</td><td>{html.escape(str(r[1]))}</td>"
            f"<td class='num'>{score}</td><td class='num'>{d_rank}</td>"
            f"<td class='num'>{b_rank}</td><td>{link}</td></tr>"
        )
    return (
        "<div class='table-scroll'><table class='detail-table'><thead><tr>"
        "<th>#</th><th>Judul artikel</th><th>Skor</th><th>Dense</th><th>BM25</th><th>Sumber</th>"
        f"</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
    )


def _detail(out: dict, has_key: bool) -> tuple[str, str]:
    t, llm = out["timing"], out["llm"]
    lines = [f"**Kueri pencarian:** {html.escape(out['search_query'])}"
             + (" _(hasil query rewriter)_" if out["rewritten_query"] is not None else "")]
    parts = [f"rewriter {t['rewriter']:.1f} dtk" if "rewriter" in t else None,
             f"retrieval {t['retrieval'] * 1000:.0f} ms",
             f"LLM {t['llm']:.1f} dtk" if has_key else None]
    lines.append("**Waktu:** " + ", ".join(p for p in parts if p))
    if llm.model and llm.ok:
        lines.append(f"**Model yang menjawab:** `{llm.model}`")
    if llm.completion_tokens:
        tok = f"**Token:** {llm.prompt_tokens} masuk / {llm.completion_tokens} keluar"
        if llm.cost_usd is not None:
            tok += f", biaya ${llm.cost_usd:.5f}"
        lines.append(tok)
    if llm.finish_reason:
        lines.append(f"**finish_reason:** `{llm.finish_reason}`")
    rows = []
    for i, d in enumerate(out["retrieved_docs"], 1):
        score = d.get("rrf_score", d.get("dense_score", d.get("bm25_score")))
        rows.append([i, d["title"], score, d.get("dense_rank"), d.get("bm25_rank"), d["source"]])
    return "  \n".join(lines), _detail_table_html(rows)


def _label(text: str, kind: str = "ok") -> str:
    if kind == "ok" and text.startswith("§ "):
        return f'<p class="answer-label {kind}"><span class="ans-sig" aria-hidden="true">§</span><span>{html.escape(text[2:])}</span></p>'
    icon = IC["chat"] if kind == "ok" else IC["alert"]
    return f'<p class="answer-label {kind}">{_icon(icon, 18)}<span>{text}</span></p>'


def answer(question, model_choice, method_label, use_rewriter, top_k, prompt_label):
    question = (question or "").strip()
    if not question:
        raise gr.Error("Tulis pertanyaan dulu, lalu tekan Kirim pertanyaan.")
    has_key = bool(rag_core.get_api_key())
    model = None if model_choice.startswith("(default") else model_choice.strip()

    try:
        if has_key:
            out = rag_core.rag_chat(
                question, use_query_rewriter=bool(use_rewriter), top_k=int(top_k), model=model,
                method=METHODS[method_label], prompt_style=PROMPTS[prompt_label],
            )
        else:  # mode cari artikel: retrieval saja, LLM tidak dipanggil
            t0 = time.time()
            docs = rag_core.search(question, method=METHODS[method_label], top_k=int(top_k))
            out = {"search_query": question, "rewritten_query": None, "retrieved_docs": docs,
                   "llm": rag_core.LLMResult("", False), "timing": {"retrieval": time.time() - t0}}
    except Exception as e:
        print(f"[answer] {type(e).__name__}: {e}", flush=True)
        raise gr.Error("Layanan jawaban sedang sibuk. Coba lagi sebentar.")

    llm = out["llm"]
    if not has_key:
        ans = (_label("Jawaban otomatis belum tersedia", "warn") +
               "\n\nSaat ini sistem hanya menampilkan artikel yang paling relevan dengan pertanyaan Anda. "
               "Buka bagian Artikel rujukan di bawah ini.")
    elif not llm.ok:
        ans = (_label("Jawaban belum bisa dibuat", "warn") +
               f"\n\n{html.escape(llm.error or 'Layanan model bahasa tidak merespons.')}\n\n"
               "Artikel yang relevan tetap tersedia pada bagian Artikel rujukan di bawah ini.")
    elif not llm.content:
        ans = (_label("Jawaban kosong", "warn") +
               "\n\nModel tidak mengembalikan jawaban. Kirim ulang pertanyaan, atau buka Artikel rujukan di bawah ini.")
    else:
        ans = _label("§ Ringkasan Asas") + "\n\n" + llm.content
        if llm.finish_reason == "length":
            ans += ("\n\n> **Jawaban terpotong** karena batas panjang keluaran. "
                    "Bagian akhirnya mungkin hilang; lihat Artikel rujukan di bawah ini.")
    ans += _chat_sources_block(out["retrieved_docs"])
    note = DISCLAIMER_SHORT if has_key else DISCLAIMER_SEARCH
    ans += (f"\n\n<div class='note' role='note'><strong>Perlu diingat.</strong> {note} "
            f"Butuh bantuan manusia? {HELP_LINKS}.</div>")

    info, table_html = _detail(out, has_key)
    src = _sources_html(out["retrieved_docs"], used_by_model=has_key and llm.ok)
    n_docs = len(out["retrieved_docs"])
    return gr.update(value=ans, visible=True), src, info, table_html, n_docs


# ------------------------------------------------------------------ tampilan
FONTS_HEAD = (
    '<script>document.documentElement.lang="id";</script>'
    '<meta name="description" content="Asas adalah asisten informasi hukum Indonesia berbasis 7.172 artikel tanya-jawab Klinik Hukumonline lengkap dengan tautan rujukan.">'
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">'
)

CSS = f"""
:root {{
  --hero-bg: #131C26;
  --bg: #FFFFFF;
  --bg-soft: #F7F9FA;
  --surface: #FFFFFF;
  --surface-2: #F1F5F7;
  --surface-3: #E5ECEF;
  --teal-soft: #E9F3F4;
  --teal-border: #C5DCDF;
  --teal: #175B61;
  --teal-hover: #10454A;
  --teal-light: #72CDD3;
  --ink: #131C26;
  --ink-2: #2C3846;
  --muted: #526171;
  --line: #DCE3EA;
  --line-strong: #C2CDD8;
  --accent: #175B61;
  --accent-hover: #10454A;
  --accent-soft: #E9F3F4;
  --accent-border: #B8D8DC;
  --ok: #175B61;
  --warn-bg: #FDF7EA;
  --warn-border: #E5D1A4;
  --warn-ink: #64450E;
  --display: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --serif: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --sans: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  --ease: cubic-bezier(.2, .8, .2, 1);
  --container: 1160px;
}}

html {{ scroll-behavior: smooth; }}
html, body {{
  background: var(--bg);
  color: var(--ink);
  overflow-x: clip;
  scrollbar-color: var(--line-strong) var(--bg);
  caret-color: var(--teal);
}}

::selection {{
  background: var(--teal-soft);
  color: var(--ink);
}}

.gradio-container {{
  --body-background-fill: var(--bg);
  --background-fill-primary: var(--bg);
  --background-fill-secondary: var(--surface-2);
  --block-background-fill: var(--surface);
  --block-border-color: var(--line);
  --border-color-primary: var(--line);
  --block-radius: 8px;
  --block-shadow: none;
  --block-border-width: 1px;
  --body-text-color: var(--ink);
  --body-text-color-subdued: var(--muted);
  --block-label-text-color: var(--muted);
  --block-title-text-color: var(--ink);
  --block-info-text-color: var(--muted);
  --color-accent: var(--teal);
  --color-accent-soft: var(--teal-soft);
  --link-text-color: var(--teal);
  --link-text-color-hover: var(--teal-hover);
  --link-text-color-visited: var(--teal);
  --button-primary-background-fill: var(--teal);
  --button-primary-background-fill-hover: var(--teal-hover);
  --button-primary-text-color: #FFFFFF;
  --button-primary-border-color: var(--teal);
  --button-secondary-background-fill: var(--surface);
  --button-secondary-background-fill-hover: var(--surface-2);
  --button-secondary-text-color: var(--ink);
  --button-secondary-border-color: var(--line-strong);
  --button-large-radius: 6px;
  --button-small-radius: 6px;
  --input-background-fill: var(--surface);
  --input-border-color: var(--line-strong);
  --input-border-color-focus: var(--teal);
  --input-radius: 6px;
  --checkbox-background-color-selected: var(--teal);
  --slider-color: var(--teal);
  --font: var(--sans);
  --body-text-size: 16px;
  max-width: none !important;
  padding: 0 !important;
  margin: 0 !important;
  background: var(--bg) !important;
  font-family: var(--sans) !important;
  overflow-x: clip !important;
}}

.gradio-container,
.gradio-container .prose {{
  font-family: var(--sans);
  font-size: 16px;
  line-height: 1.6;
  color: var(--ink-2);
}}

.gradio-container main,
.gradio-container .main,
.gradio-container .main.fillable {{
  padding: 0 !important;
  max-width: none !important;
  background: var(--bg) !important;
}}

.gradio-container > footer,
footer.svelte-1rjryqp,
footer.svelte-zxu34v {{
  display: none !important;
}}

.ic {{ flex: none; vertical-align: -0.2em; }}
.workspace .html-container,
.workspace .prose {{ padding-left: 0 !important; padding-right: 0 !important; }}
.sr-only {{ position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0; }}
.gradio-container :focus-visible {{ outline: 2px solid var(--teal-light) !important; outline-offset: 2px !important; }}
.gradio-container button, .gradio-container a {{ cursor: pointer; }}
.gradio-container button {{
  font-family: var(--sans) !important;
  box-shadow: none !important;
  transition: background-color 150ms var(--ease), border-color 150ms var(--ease), color 150ms var(--ease), transform 150ms var(--ease) !important;
}}
.gradio-container button:active:not(:disabled) {{ transform: translateY(1px); }}

/* ---------- Shell & Topbar (Integrated in dark hero on Beranda, crisp white bar on other tabs) ---------- */
.shell {{ gap: 0 !important; min-height: 100dvh; background: var(--bg); position: relative; }}
.topbar-wrap {{
  position: sticky; top: 0; z-index: 50;
  background: var(--hero-bg) !important;
  border-bottom: 1px solid rgba(255, 255, 255, 0.14) !important;
  padding: 0 !important; gap: 0 !important;
}}
.shell.is-tanya .topbar-wrap {{ display: none !important; }}
.shell.is-home .topbar-wrap {{
  position: fixed; top: 0; left: 0; right: 0; z-index: 50;
  background: rgba(19, 28, 38, 0.22) !important;
  backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid rgba(255, 255, 255, 0.14) !important;
  transition: background-color 180ms var(--ease), border-color 180ms var(--ease);
}}
.shell.is-home .topbar-wrap.is-scrolled,
.shell:not(.is-home):not(.is-tanya) .topbar-wrap {{
  position: fixed; top: 0; left: 0; right: 0; z-index: 50;
  background: rgba(255, 255, 255, 0.94) !important;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
  border-bottom: 1px solid var(--line) !important;
}}
.topbar {{
  width: 100%; max-width: var(--container); margin-inline: auto !important;
  padding: 0 clamp(20px, 4vw, 48px) !important;
  min-height: 68px !important;
  gap: 16px !important; align-items: stretch !important; flex-wrap: nowrap !important;
  background: transparent !important; border: 0 !important;
}}
.topbar > * {{ flex: 0 0 auto !important; min-width: 0 !important; }}
.topbar .brand-cell {{ flex: 1 1 auto !important; display: flex !important; align-items: center !important; }}
.brand {{
  display: inline-flex; align-items: baseline; gap: 8px;
  cursor: pointer; user-select: none;
  background: transparent; padding: 8px 0;
}}
.brand-glyph {{
  font-family: var(--sans); font-weight: 700; font-size: 1.45rem; line-height: 1;
  color: var(--teal-light); letter-spacing: -0.02em;
}}
.brand-name {{
  font-family: var(--sans); font-size: 1.25rem; font-weight: 700;
  color: #FFFFFF; line-height: 1; letter-spacing: -0.025em; margin: 0; white-space: nowrap;
  text-shadow: 0 1px 12px rgba(10, 16, 24, 0.4);
}}
.shell.is-home .topbar-wrap.is-scrolled .brand-glyph,
.shell:not(.is-home):not(.is-tanya) .topbar-wrap .brand-glyph {{ color: var(--teal); }}
.shell.is-home .topbar-wrap.is-scrolled .brand-name,
.shell:not(.is-home):not(.is-tanya) .topbar-wrap .brand-name {{ color: var(--ink); text-shadow: none; }}

.topnav {{ gap: 4px !important; flex-wrap: nowrap !important; justify-content: flex-end !important; align-items: stretch !important; }}
.topnav > * {{ flex: 0 0 auto !important; min-width: 0 !important; }}
.topbar button.nav-btn {{
  background: transparent !important; border: 0 !important; border-bottom: 2px solid transparent !important;
  color: rgba(240, 246, 250, 0.80) !important; border-radius: 0 !important;
  font-weight: 500 !important; font-size: .94rem !important; min-height: 68px; padding: 0 14px !important;
  white-space: nowrap !important; letter-spacing: -0.01em;
  text-shadow: 0 1px 10px rgba(10, 16, 24, 0.35);
}}
.topbar button.nav-btn:hover {{ color: #FFFFFF !important; background: transparent !important; }}
.topbar button.nav-btn.primary {{
  color: #FFFFFF !important; font-weight: 600 !important;
  border-bottom-color: var(--teal-light) !important; background: transparent !important;
}}
.shell.is-home .topbar-wrap.is-scrolled button.nav-btn,
.shell:not(.is-home):not(.is-tanya) .topbar-wrap button.nav-btn {{
  color: var(--muted) !important; text-shadow: none;
}}
.shell.is-home .topbar-wrap.is-scrolled button.nav-btn:hover,
.shell:not(.is-home):not(.is-tanya) .topbar-wrap button.nav-btn:hover {{ color: var(--ink) !important; }}
.shell.is-home .topbar-wrap.is-scrolled button.nav-btn.primary,
.shell:not(.is-home):not(.is-tanya) .topbar-wrap button.nav-btn.primary {{
  color: var(--ink) !important; border-bottom-color: var(--teal) !important;
}}

.workspace {{
  width: 100%; max-width: none !important; margin: 0 !important; padding: 0 !important;
  min-width: 0 !important; background: transparent !important;
}}
.main-tabs > .tab-wrapper, .main-tabs [role="tablist"] {{ display: none !important; }}
.main-tabs, .main-tabs > .tabitem, .main-tabs .tabitem {{ padding: 0 !important; border: 0 !important; background: transparent !important; gap: 0 !important; }}

/* Inner container for non-Beranda tabs */
.tab-inner {{
  width: 100%; max-width: var(--container); margin-inline: auto !important;
  padding: 28px clamp(20px, 4vw, 48px) 56px !important;
}}
.tab-inner.tanya-inner {{
  max-width: none !important; width: 100% !important; margin: 0 !important; padding: 0 !important;
}}

/* ---------- Beranda 1: Full-Bleed Dark Judicial-Slate Hero ---------- */
@keyframes berandaFadeIn {{
  from {{ opacity: 0; }}
  to {{ opacity: 1; }}
}}
@keyframes heroPhotoPulse {{
  0%, 100% {{ opacity: 0.42; }}
  50% {{ opacity: 0.62; }}
}}
.hero-bleed {{
  position: relative; width: 100%; overflow: hidden;
  background: var(--hero-bg) !important;
  min-height: clamp(640px, 92dvh, 920px);
  display: flex !important; flex-direction: column !important; justify-content: center !important;
  padding: clamp(128px, 16vh, 176px) clamp(20px, 4vw, 48px) clamp(92px, 12vh, 136px) !important;
  gap: 0 !important;
  animation: berandaFadeIn 180ms var(--ease) both;
}}
.hero-bg-layer,
.hero-bg-layer .html-container,
.hero-bg-layer .prose,
.hero-bg-layer .wrap {{
  position: absolute !important; inset: 0 !important; width: 100% !important; height: 100% !important;
  max-width: none !important; margin: 0 !important; padding: 0 !important; border: 0 !important;
  z-index: 0 !important; pointer-events: none !important;
}}
.hero-bg-photo {{
  position: absolute !important; inset: 0 !important; z-index: 0 !important; pointer-events: none;
  background-image: url("{_HERO_BG_URI}") !important;
  background-size: cover !important; background-position: center 45% !important;
  animation: heroPhotoPulse 8s ease-in-out infinite;
}}
.hero-bg-scrim {{
  position: absolute !important; inset: 0 !important; z-index: 1 !important; pointer-events: none;
  background: linear-gradient(180deg, rgba(19, 28, 38, 0.35) 0%, rgba(19, 28, 38, 0.55) 50%, rgba(19, 28, 38, 0.90) 100%) !important;
}}
.hero-inner {{
  position: relative; z-index: 2;
  width: 100%; max-width: var(--container); margin-inline: auto !important;
  display: flex !important; flex-direction: row !important; align-items: flex-start !important;
  gap: clamp(28px, 5vw, 72px) !important;
  background: transparent !important; padding: 0 !important;
}}
.hero-glyph-col {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; background: transparent !important; padding-top: 4px; }}
.hero-glyph {{
  display: block; font-family: var(--sans); font-weight: 700;
  font-size: clamp(104px, 13vw, 176px); line-height: 0.88; letter-spacing: -0.04em;
  color: var(--teal-light); user-select: none;
  background: transparent; border: 0; padding: 0;
}}
.hero-stack-col {{
  flex: 1 1 0% !important; min-width: 0 !important; max-width: 740px;
  gap: 0 !important; background: transparent !important; padding: 0 !important;
}}
.hero-copy-block h1 {{
  font-family: var(--sans); font-weight: 700;
  font-size: clamp(2.4rem, 4.6vw, 3.75rem); line-height: 1.06; letter-spacing: -0.032em;
  color: #FFFFFF; margin: 0 0 22px; max-width: 20ch; text-wrap: balance;
  text-shadow: 0 1px 16px rgba(10, 16, 24, 0.35);
}}
.hero-copy-block p.hero-sub {{
  font-size: clamp(1.06rem, 1.45vw, 1.24rem); font-weight: 400; line-height: 1.64;
  color: #E2ECF3; max-width: 54ch; margin: 0 0 34px;
  text-shadow: 0 1px 12px rgba(10, 16, 24, 0.35);
}}
.hero-ctas {{
  display: flex !important; flex-direction: row !important; gap: 12px !important; flex-wrap: wrap !important;
  align-items: center !important; justify-content: flex-start !important;
  width: fit-content !important; background: transparent !important; padding: 0 !important;
}}
.hero-ctas > *,
.hero-ctas .block {{
  flex: 0 0 auto !important; width: auto !important; min-width: 0 !important;
  background: transparent !important; border: 0 !important; padding: 0 !important; margin: 0 !important;
}}
.hero-ctas button.hero-cta-primary {{
  background: var(--teal) !important; color: #FFFFFF !important;
  border: 1px solid var(--teal) !important; border-radius: 0 !important;
  font-weight: 600 !important; font-size: .98rem !important; letter-spacing: -0.01em;
  min-height: 52px !important; padding: 0 28px !important; white-space: nowrap !important;
}}
.hero-ctas button.hero-cta-primary:hover:not(:disabled) {{
  background: var(--teal-hover) !important; border-color: var(--teal-hover) !important;
}}
a.hero-cta-secondary {{
  display: inline-flex; align-items: center; justify-content: center;
  min-height: 52px; padding: 0 26px;
  background: transparent; color: #FFFFFF !important;
  border: 1px solid rgba(255, 255, 255, 0.46); border-radius: 0;
  font-weight: 500; font-size: .98rem; letter-spacing: -0.01em;
  text-decoration: none !important; white-space: nowrap;
  transition: border-color 150ms var(--ease), background-color 150ms var(--ease);
}}
a.hero-cta-secondary:hover {{
  border-color: #FFFFFF; background: rgba(255, 255, 255, 0.08);
}}

/* ---------- Beranda 2: "Apa itu Asas?" (Crisp white, asymmetric 5 / 7 split) ---------- */
.band-white {{
  width: 100%; background: var(--bg) !important;
  padding: clamp(56px, 7vw, 88px) clamp(20px, 4vw, 48px) !important;
  gap: 0 !important;
}}
.band-inner {{
  width: 100%; max-width: var(--container); margin-inline: auto !important;
  background: transparent !important; padding: 0 !important; gap: 0 !important;
}}
.asym-grid {{
  display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr);
  gap: 24px 56px; align-items: start;
}}
.asym-left h2 {{
  font-family: var(--sans); font-weight: 700;
  font-size: clamp(1.65rem, 2.8vw, 2.25rem); line-height: 1.15; letter-spacing: -0.028em;
  color: var(--ink); margin: 0;
}}
.asym-right p.about-lead {{
  font-size: 1.05rem; line-height: 1.68; color: var(--ink-2);
  margin: 0 0 14px; max-width: 62ch;
}}
.asym-right p.about-sub {{
  font-size: .96rem; line-height: 1.65; color: var(--muted);
  margin: 0; max-width: 62ch;
}}
.metric-strip {{
  margin-top: 32px; padding-top: 24px; border-top: 1px solid var(--line);
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 20px;
}}
.metric-v {{
  display: block; font-size: clamp(1.35rem, 2.2vw, 1.7rem); font-weight: 700;
  letter-spacing: -0.025em; color: var(--ink); line-height: 1.1; font-variant-numeric: tabular-nums;
}}
.metric-l {{ display: block; font-size: .86rem; font-weight: 400; color: var(--muted); margin-top: 5px; }}

/* ---------- Beranda 3: "Sumber Dataset & Metodologi" (Neutral slate 5/7 asymmetric band) ---------- */
.band-slate {{
  width: 100%; background: #F4F6F8 !important;
  border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
  padding: clamp(56px, 7vw, 88px) clamp(20px, 4vw, 48px) !important;
  scroll-margin-top: 72px;
  gap: 0 !important;
}}
.band-teal {{
  width: 100%; background: #EBF3F4 !important;
  border-top: 1px solid var(--teal-border); border-bottom: 1px solid var(--teal-border);
  padding: clamp(56px, 7vw, 88px) clamp(20px, 4vw, 48px) !important;
  gap: 0 !important;
}}
#apa-itu-asas {{ scroll-margin-top: 72px; }}
.method-left-intro {{
  font-size: .98rem; line-height: 1.65; color: var(--muted);
  margin: 14px 0 20px; max-width: 38ch;
}}
.eval-inline {{
  font-size: .92rem; font-weight: 600; color: var(--ink);
  font-variant-numeric: tabular-nums; margin: 0;
  padding-top: 16px; border-top: 1px solid var(--line); max-width: 38ch;
}}
.eval-inline span {{ color: var(--teal); font-weight: 700; }}
.method-stack {{ display: flex; flex-direction: column; gap: 36px; }}
.ruled-block {{
  border-top: 1px solid var(--line-strong); padding-top: 20px;
}}
.ruled-block h3 {{
  font-family: var(--sans); font-size: 1.06rem; font-weight: 700; letter-spacing: -0.015em;
  color: var(--ink); margin: 0 0 10px;
}}
.ruled-block > p {{
  font-size: .95rem; line-height: 1.65; color: var(--ink-2); margin: 0; max-width: 64ch;
}}
.method-cols {{
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 20px 24px;
  margin-top: 14px;
}}
.method-col {{
  border-top: 1px solid var(--line); padding-top: 14px;
}}
.method-col h4 {{
  font-family: var(--sans); font-size: .94rem; font-weight: 700; letter-spacing: -0.01em;
  color: var(--ink); margin: 0 0 8px;
}}
.method-col p {{
  font-size: .9rem; line-height: 1.6; color: var(--muted); margin: 0;
}}

/* ---------- Beranda 4: "Pertanyaan yang paling sering dicari" (White band + hairline list) ---------- */
.band-topics {{
  width: 100%; background: var(--bg) !important;
  padding: clamp(56px, 7vw, 88px) clamp(20px, 4vw, 48px) !important;
  gap: 0 !important;
}}
.topics-split {{
  width: 100%; max-width: var(--container); margin-inline: auto !important;
  padding: 0 !important;
  display: grid !important; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr);
  gap: 28px 56px !important; align-items: start !important;
  background: transparent !important;
}}
.topics-left {{ gap: 14px !important; min-width: 0 !important; background: transparent !important; padding: 0 !important; }}
.topics-left h2 {{
  font-family: var(--sans); font-weight: 700;
  font-size: clamp(1.65rem, 2.8vw, 2.25rem); line-height: 1.15; letter-spacing: -0.028em;
  color: var(--ink); margin: 0 0 12px; max-width: 16ch; text-wrap: balance;
}}
.topics-left p {{
  font-size: .98rem; line-height: 1.62; color: var(--muted); margin: 0 0 8px; max-width: 38ch;
}}
.topics-left button.open-chat-link {{
  align-self: flex-start !important; width: auto !important; min-height: 44px !important;
  padding: 8px 0 !important; margin: 0 !important;
  background: transparent !important; border: 0 !important; border-radius: 0 !important;
  color: var(--teal) !important; font-weight: 600 !important; font-size: .96rem !important;
  letter-spacing: -0.01em; text-align: left !important;
}}
.topics-left button.open-chat-link:hover {{ color: var(--teal-hover) !important; text-decoration: underline; text-underline-offset: 0.2em; }}

.topics-list {{
  gap: 0 !important; min-width: 0 !important; background: transparent !important; padding: 0 !important;
  border-top: 1px solid var(--line);
}}
.topics-list button.topic-row {{
  width: 100% !important; min-height: 60px !important;
  display: grid !important; grid-template-columns: 136px minmax(0, 1fr) 24px !important;
  align-items: center !important; gap: 16px !important;
  text-align: left !important; white-space: normal !important;
  background: transparent !important; border: 0 !important;
  border-bottom: 1px solid var(--line) !important; border-radius: 0 !important;
  padding: 16px 4px !important; color: var(--ink) !important;
  font-weight: 500 !important; font-size: .96rem !important; line-height: 1.42 !important;
}}
.topics-list button.topic-row::before {{
  font-size: .84rem; font-weight: 600; color: var(--teal); letter-spacing: -0.01em;
}}
.topics-list button.topic-row::after {{
  content: "→"; justify-self: end; color: var(--muted); font-size: 1rem;
  transition: transform 150ms var(--ease), color 150ms var(--ease);
}}
.topics-list button.topic-row:hover {{ background: var(--bg-soft) !important; }}
.topics-list button.topic-row:hover::after {{ color: var(--teal); transform: translateX(4px); }}
.t-kerja::before {{ content: "Ketenagakerjaan"; }}
.t-tanah::before {{ content: "Pertanahan"; }}
.t-keluarga::before {{ content: "Keluarga"; }}
.t-konsumen::before {{ content: "Konsumen"; }}
.t-pidana::before {{ content: "Pidana"; }}
.t-utang::before {{ content: "Utang piutang"; }}

/* ---------- Beranda 5: Legal Disclaimer & Footer (Crisp White, Square Hairline Notice) ---------- */
.band-close {{
  width: 100%; background: var(--bg) !important;
  border-top: 1px solid var(--line);
  padding: clamp(48px, 6vw, 72px) clamp(20px, 4vw, 48px) 48px !important;
  gap: 0 !important;
}}
.disclaimer-notice {{
  background: #FFFFFF; border: 1px solid var(--line-strong); border-radius: 0;
  padding: 24px 28px; color: var(--ink-2);
  display: flex; align-items: flex-start; gap: 16px;
}}
.disclaimer-notice > div {{ flex: 1 1 auto; min-width: 0; }}
.disclaimer-icon {{ color: var(--teal); flex: none; margin-top: 2px; }}
.disclaimer-notice h2 {{
  font-family: var(--sans); font-size: 1.02rem; font-weight: 700; letter-spacing: -0.015em;
  color: var(--ink); margin: 0 0 8px;
}}
.disclaimer-notice p {{
  font-size: .93rem; line-height: 1.62; color: var(--ink-2); max-width: none; margin: 0;
}}
.disclaimer-notice a, .side-note a, .note a, .site-foot a {{
  padding: 0 !important; color: var(--ink); font-weight: 600;
  text-decoration: underline; text-underline-offset: 0.16em;
}}
.side-note a, .site-foot a {{ color: var(--teal); }}

/* Shared askbar (Square editorial prompt box with inner icon-only send button) */
.askbar {{
  width: 100%; max-width: 820px; margin-inline: auto !important;
  background: #FFFFFF !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 0 !important;
  padding: 6px 6px 6px 14px !important;
  gap: 8px !important; align-items: center !important; flex-wrap: nowrap !important;
  box-shadow: none !important;
  transition: border-color 140ms var(--ease);
}}
.askbar:focus-within {{
  border-color: var(--teal) !important;
}}
.askbar .block, .askbar label, .askbar .wrap, .askbar .form {{
  background: transparent !important; border: 0 !important; box-shadow: none !important; padding: 0 !important; border-radius: 0 !important;
}}
.askbar textarea, .askbar input {{
  background: transparent !important; border: 0 !important; box-shadow: none !important; border-radius: 0 !important;
  font-family: var(--sans) !important; font-size: .92rem !important; line-height: 1.45 !important; padding: 6px 0 !important; color: var(--ink) !important;
}}
.askbar textarea::placeholder, .askbar input::placeholder {{ color: var(--muted) !important; opacity: 1 !important; }}
.askbar button.send-icon-btn {{
  width: 38px !important; min-width: 38px !important; height: 38px !important; min-height: 38px !important;
  padding: 0 !important; flex: none !important; font-size: 0 !important;
  background: var(--teal) !important; border: 1px solid var(--teal) !important; border-radius: 0 !important;
  position: relative;
}}
.askbar button.send-icon-btn::after {{
  content: ""; position: absolute; inset: 0; margin: auto; width: 17px; height: 17px;
  background: #FFFFFF;
  -webkit-mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='square' stroke-linejoin='miter'><path d='M12 19V5'/><path d='m6 11 6-6 6 6'/></svg>") center / contain no-repeat;
  mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='square' stroke-linejoin='miter'><path d='M12 19V5'/><path d='m6 11 6-6 6 6'/></svg>") center / contain no-repeat;
}}
.askbar button.send-icon-btn:hover:not(:disabled) {{ background: var(--teal-hover) !important; border-color: var(--teal-hover) !important; }}

.site-foot {{
  margin-top: 32px; padding-top: 20px; border-top: 1px solid var(--line);
  display: flex; align-items: center; justify-content: space-between; gap: 12px 24px; flex-wrap: wrap;
  font-size: .88rem; color: var(--muted);
}}
.site-foot .foot-brand {{ font-weight: 700; color: var(--ink); letter-spacing: -0.015em; }}
.site-foot .foot-brand span {{ color: var(--teal); margin-right: 4px; }}
.site-foot .foot-uni {{ color: var(--muted); font-weight: 500; }}

/* ---------- Tanya Hukum (Full-Bleed Edge-to-Edge Workspace) ---------- */
@keyframes chatSideIn {{
  from {{ opacity: 0; }}
  to {{ opacity: 1; }}
}}
@keyframes chatMainIn {{
  from {{ opacity: 0; }}
  to {{ opacity: 1; }}
}}
.chat-shell {{
  --input-radius: 0px;
  background: #FFFFFF !important;
  border: 0 !important;
  border-radius: 0 !important;
  gap: 0 !important; align-items: stretch !important; flex-wrap: nowrap !important;
  min-height: 100dvh;
}}
.chat-side {{
  background: #F4F6F8 !important;
  border: 0 !important; border-right: 1px solid var(--line-strong) !important;
  border-radius: 0 !important; padding: 14px 14px !important; gap: 8px !important;
  flex: 0 0 256px !important; width: 256px; min-height: 100dvh;
  display: flex !important; flex-direction: column !important;
  animation: chatSideIn 210ms var(--ease) both;
}}
.chat-main {{
  animation: chatMainIn 210ms var(--ease) both;
}}
.chat-shell.side-closed .chat-side {{ display: none !important; }}
.side-top {{
  flex-wrap: nowrap !important; align-items: center !important; justify-content: space-between !important;
  gap: 8px !important; padding-bottom: 10px; border-bottom: 1px solid var(--line);
  background: transparent !important;
}}
.side-top > *:first-child {{ flex: 1 1 auto !important; min-width: 0 !important; }}
.side-brand {{ padding: 4px 0; }}
.side-brand .brand-glyph {{ color: var(--teal); font-size: 1.35rem; }}
.side-brand .brand-name {{ color: var(--ink); font-size: 1.18rem; text-shadow: none; }}
button.side-icon-btn {{
  width: 34px !important; min-width: 34px !important; height: 34px !important; min-height: 34px !important;
  padding: 0 !important; flex: none !important; font-size: 0 !important;
  background: transparent !important; border: 1px solid var(--line) !important; border-radius: 0 !important;
  position: relative;
}}
button.side-icon-btn:hover {{
  background: #E6EBEF !important; border-color: var(--line-strong) !important;
}}
button.side-icon-btn::after {{
  content: ""; position: absolute; inset: 0; margin: auto; width: 15px; height: 15px;
  background: var(--ink);
  -webkit-mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='square' stroke-linejoin='miter'><rect x='3' y='3' width='18' height='18'/><line x1='9' y1='3' x2='9' y2='21'/></svg>") center / contain no-repeat;
  mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='square' stroke-linejoin='miter'><rect x='3' y='3' width='18' height='18'/><line x1='9' y1='3' x2='9' y2='21'/></svg>") center / contain no-repeat;
}}

/* Integrated borderless header row inside Right Chat Area */
.chat-topbar {{
  width: 100%; min-height: 68px; padding: 0 clamp(20px, 4vw, 48px) !important;
  display: flex !important; align-items: center !important; justify-content: space-between !important;
  gap: 16px !important; flex-wrap: nowrap !important; background: #FFFFFF !important; border: 0 !important;
}}
.chat-topbar-left {{ flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; display: flex !important; align-items: center !important; background: transparent !important; position: relative; z-index: 2; }}
.chat-topbar-nav {{ gap: 4px !important; flex-wrap: nowrap !important; justify-content: flex-end !important; align-items: stretch !important; flex: 0 0 auto !important; width: auto !important; margin-left: auto !important; }}
.chat-topbar-nav > * {{ flex: 0 0 auto !important; min-width: 0 !important; }}
.chat-topbar button.chat-nav-btn {{
  background: transparent !important; border: 0 !important; border-bottom: 2px solid transparent !important;
  color: var(--muted) !important; border-radius: 0 !important;
  font-weight: 500 !important; font-size: .94rem !important; min-height: 68px; padding: 0 14px !important;
  white-space: nowrap !important; letter-spacing: -0.01em;
}}
.chat-topbar button.chat-nav-btn:hover {{ color: var(--ink) !important; }}
.chat-topbar button.chat-nav-btn.primary {{
  color: var(--ink) !important; font-weight: 600 !important; border-bottom-color: var(--teal) !important;
}}
button.side-reopen-btn {{
  display: none !important; width: 34px !important; min-width: 34px !important; height: 34px !important; min-height: 34px !important;
  padding: 0 !important; flex: none !important; font-size: 0 !important; position: relative;
  background: #F4F6F8 !important; border: 1px solid var(--line-strong) !important; border-radius: 0 !important;
}}
button.side-reopen-btn:hover {{ background: #E9EEF2 !important; border-color: var(--ink) !important; }}
button.side-reopen-btn::after {{
  content: ""; position: absolute; inset: 0; margin: auto; width: 15px; height: 15px;
  background: var(--ink);
  -webkit-mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='square' stroke-linejoin='miter'><rect x='3' y='3' width='18' height='18'/><line x1='9' y1='3' x2='9' y2='21'/></svg>") center / contain no-repeat;
  mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.85' stroke-linecap='square' stroke-linejoin='miter'><rect x='3' y='3' width='18' height='18'/><line x1='9' y1='3' x2='9' y2='21'/></svg>") center / contain no-repeat;
}}
.chat-shell.side-closed button.side-reopen-btn {{ display: inline-flex !important; }}

.chat-side button.side-new {{
  background: #FFFFFF !important; color: var(--teal) !important; border: 1px solid var(--line-strong) !important;
  font-weight: 600 !important; font-size: .8rem !important; min-height: 36px !important; padding: 0 10px !important; border-radius: 0 !important;
}}
.chat-side button.side-new:hover {{ background: var(--teal-soft) !important; border-color: var(--teal) !important; }}
div.block.side-search, .side-search .block, .side-search label, .side-search .wrap, .side-search .form, .side-search .input-container {{
  background: transparent !important; border: 0 !important; padding: 0 !important; box-shadow: none !important;
  border-radius: 0 !important; overflow: visible !important;
}}
.side-search input, .side-search textarea {{
  background: #FFFFFF !important; border: 1px solid var(--line-strong) !important; color: var(--ink) !important;
  border-radius: 0 !important; min-height: 36px !important; padding: 6px 10px !important; font-size: .8rem !important;
  box-shadow: none !important;
}}
.side-search input:focus, .side-search textarea:focus {{ border-color: var(--teal) !important; }}
.side-search input::placeholder, .side-search textarea::placeholder {{ color: var(--muted) !important; opacity: 1 !important; }}
.side-label {{ font-size: .72rem; font-weight: 600; color: var(--muted); margin: 4px 2px 0; }}
.side-hist, .side-hist .wrap, .side-hist fieldset {{ background: transparent !important; border: 0 !important; padding: 0 !important; box-shadow: none !important; border-radius: 0 !important; }}
.side-hist .wrap {{ display: flex !important; flex-direction: column !important; gap: 2px !important; }}
.side-hist label {{
  background: transparent !important; border: 1px solid transparent !important; color: var(--ink-2) !important;
  border-radius: 0 !important; padding: 6px 8px !important; min-height: 32px; margin: 0 !important;
  width: 100%; cursor: pointer; line-height: 1.35; font-size: .79rem !important;
  display: flex !important; align-items: center !important; justify-content: space-between !important; gap: 6px !important;
}}
.side-hist label > span {{ flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; }}
.side-hist label:hover {{ background: #E9EEF2 !important; color: var(--ink) !important; }}
.side-hist label.selected, .side-hist label:has(input:checked) {{
  background: #FFFFFF !important; border-color: var(--teal) !important; color: var(--teal) !important; font-weight: 600 !important;
}}
.side-hist input[type="radio"] {{ position: absolute !important; width: 1px !important; height: 1px !important; margin: -1px !important; padding: 0 !important; border: 0 !important; overflow: hidden !important; clip: rect(0 0 0 0) !important; opacity: 0 !important; }}
.side-hist label:has(input:focus-visible) {{ outline: 2px solid var(--teal) !important; outline-offset: 2px !important; }}
button.hist-bin-btn {{
  flex: none; width: 24px; height: 24px; padding: 0; margin: 0;
  border: 0; border-radius: 0; background: transparent; color: var(--muted);
  display: inline-flex; align-items: center; justify-content: center; cursor: pointer;
  opacity: 0; transition: opacity 120ms var(--ease), color 120ms var(--ease), background-color 120ms var(--ease);
}}
.side-hist label:hover button.hist-bin-btn,
.side-hist label:focus-within button.hist-bin-btn {{ opacity: 1; }}
button.hist-bin-btn:hover {{ color: #B42318; background: rgba(180, 35, 24, 0.08); }}
.del-target-box, .del-trigger-btn {{
  position: absolute !important; left: -9999px !important; width: 1px !important; height: 1px !important;
  overflow: hidden !important; opacity: 0 !important; pointer-events: none !important;
}}
.side-empty {{ color: var(--muted); font-size: .77rem; margin: 2px; line-height: 1.42; }}
.side-scrim {{ display: none; }}

.chat-main {{
  flex: 1 1 0% !important; min-width: 0 !important; position: relative !important;
  padding: 0 !important; gap: 0 !important; background: #FFFFFF !important;
  display: flex !important; flex-direction: column !important; min-height: 100dvh;
}}
.chat-body-wrap {{
  flex: 1 1 auto !important; min-height: 0;
  padding: 12px clamp(20px, 3.5vw, 48px) 28px !important;
  gap: 10px !important; background: #FFFFFF !important;
  display: flex !important; flex-direction: column !important;
}}
.chat-main.is-empty .chat-body-wrap {{ justify-content: center !important; }}
.chat-main.is-empty .chat-history,
.chat-main.is-empty .sources-accordion {{ display: none !important; }}
.chat-welcome-block {{ display: none; text-align: center; margin: 0 auto 10px; }}
.chat-main.is-empty .chat-welcome-block {{ display: block; }}
.chat-welcome-h {{
  font-family: var(--sans); font-weight: 700;
  font-size: clamp(1.5rem, 2.3vw, 1.95rem); line-height: 1.15; letter-spacing: -0.028em;
  color: var(--ink); margin: 0;
}}

button.stop-btn {{
  width: 38px !important; min-width: 38px !important; height: 38px !important; min-height: 38px !important;
  padding: 0 !important; flex: none !important; font-size: 0 !important; position: relative;
  background: #F4F6F8 !important; border: 1px solid var(--line-strong) !important; border-radius: 0 !important;
}}
button.stop-btn::after {{
  content: ""; position: absolute; inset: 0; margin: auto; width: 13px; height: 13px;
  background: var(--ink);
  -webkit-mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='black'><rect x='5' y='5' width='14' height='14'/></svg>") center / contain no-repeat;
  mask: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='black'><rect x='5' y='5' width='14' height='14'/></svg>") center / contain no-repeat;
}}
button.stop-btn:hover {{ border-color: var(--ink) !important; background: #E9EEF2 !important; }}

.chat-history {{
  flex: 1 1 auto !important; min-height: 260px; overflow-y: auto;
  border: 0 !important; border-radius: 0 !important;
  background: #FFFFFF !important; padding: 4px 0 12px !important;
  max-width: 820px; width: 100%; margin-inline: auto !important;
}}
.chat-history .wrapper,
.chat-history .bubble-wrap,
.chat-history .placeholder-content {{
  background: transparent !important; border: 0 !important; box-shadow: none !important;
}}
.chat-history .placeholder-content {{ display: none !important; }}
.chat-history .message {{ font-size: .89rem !important; line-height: 1.54 !important; border-radius: 0 !important; }}
.chat-history .message.user {{
  background: var(--teal) !important; color: #FFFFFF !important;
  border-radius: 0 !important; padding: 10px 14px !important;
}}
.chat-history .message.user, .chat-history .message.user * {{ color: #FFFFFF !important; }}
.chat-history .message.bot {{
  background: #F4F6F8 !important; color: var(--ink) !important;
  border: 1px solid var(--line) !important; border-radius: 0 !important; padding: 12px 16px !important;
}}
.ask-note {{
  color: var(--muted); font-size: .78rem; margin: 2px auto 0;
  max-width: 820px; width: 100%; text-align: center;
}}

.sources-accordion {{
  max-width: 820px; width: 100%; margin: 4px auto 0 !important;
  border: 1px solid var(--line-strong) !important; border-radius: 0 !important; background: #FFFFFF !important;
}}
.sources-accordion button, .sources-accordion .label-wrap {{
  min-height: 44px !important; text-align: left !important; justify-content: space-between !important; gap: 12px !important;
}}
.sources-accordion .label-wrap > span:first-child {{ text-align: left !important; padding-right: 12px !important; }}
.sources-accordion .label-wrap:not(.open) .icon {{ transform: rotate(-90deg) !important; }}

.refs-head {{ display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 6px; }}
.refs-head h2 {{ font-family: var(--sans); font-size: 1rem; font-weight: 700; color: var(--ink); margin: 0; }}
.refs-badge {{ font-size: .78rem; font-weight: 600; color: var(--teal); background: var(--teal-soft); padding: 2px 8px; border-radius: 0; }}
.refs-sub, .refs-empty {{ color: var(--muted); font-size: .88rem; margin: 0 0 10px; }}
.ref-list {{ list-style: none; margin: 0; padding: 0; display: grid; gap: 8px; }}
.ref a {{
  display: flex; flex-direction: column; align-items: flex-start; gap: 4px;
  background: #F4F6F8; border: 1px solid var(--line); border-radius: 0;
  padding: 12px 14px; text-decoration: none !important; color: var(--ink) !important;
}}
.ref a:hover {{ border-color: var(--teal); background: #FFFFFF; }}
.ref-pill {{ background: var(--teal-soft); color: var(--teal); border-radius: 0; padding: 1px 8px; font-size: .74rem; font-weight: 700; }}
.ref-title {{ font-weight: 600; color: var(--ink); line-height: 1.35; }}
.ref-host {{ color: var(--muted); font-size: .8rem; display: inline-flex; gap: 4px; align-items: center; }}

.answer-label {{ display: flex; align-items: center; gap: 8px; font-weight: 700; color: var(--teal); margin: 0 0 4px !important; letter-spacing: -0.01em; }}
.answer-label .ans-sig {{ font-weight: 700; font-size: 1.05rem; color: var(--teal); }}
.answer-label.warn {{ color: var(--warn-ink); }}
.note {{
  background: #FFFFFF; border: 1px solid var(--line-strong); border-radius: 0;
  padding: 10px 14px; color: var(--ink-2); font-size: .86rem; margin-top: 12px;
}}
.note a {{ color: var(--teal); font-weight: 600; text-decoration: underline; }}

details.chat-sources {{
  background: #F4F6F8; border: 1px solid var(--line-strong); border-radius: 0;
  margin-top: 12px;
}}
details.chat-sources > summary {{
  list-style: none; cursor: pointer; user-select: none;
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 9px 14px; font-size: .86rem; font-weight: 600; color: var(--ink);
}}
details.chat-sources > summary::-webkit-details-marker {{ display: none; }}
details.chat-sources > summary:hover {{ background: #EBF0F4; }}
details.chat-sources .cs-chev {{
  display: inline-block; font-size: .88rem; color: var(--muted);
  transition: transform 160ms var(--ease);
}}
details.chat-sources[open] .cs-chev {{ transform: rotate(180deg); }}
details.chat-sources[open] > summary {{ border-bottom: 1px solid var(--line); }}
ol.chat-sources-list {{
  list-style: none; margin: 0 !important; padding: 8px 14px 10px !important;
  display: flex; flex-direction: column; gap: 6px; background: #FFFFFF;
}}
ol.chat-sources-list li {{ margin: 0 !important; padding: 0 !important; }}
ol.chat-sources-list a {{
  display: block; font-size: .85rem; line-height: 1.45;
  color: var(--ink) !important; text-decoration: none !important;
  padding: 4px 0 !important;
}}
ol.chat-sources-list a:hover .cs-title {{ color: var(--teal); text-decoration: underline; }}
ol.chat-sources-list .cs-num {{ color: var(--teal); font-weight: 700; margin-right: 4px; }}
ol.chat-sources-list .cs-title {{ font-weight: 600; }}
ol.chat-sources-list .cs-host {{ color: var(--muted); font-size: .78rem; margin-left: 6px; white-space: nowrap; }}

/* ---------- Tentang & Evaluasi (Integrated Hero + Alternating Full-Bleed Bands) ---------- */
.about-tab-col {{ gap: 0 !important; padding: 0 !important; }}
.about-html-block,
.about-html-block .html-container,
.about-html-block .prose {{ padding: 0 !important; margin: 0 !important; }}
.about-hero-bleed {{
  position: relative; width: 100%; overflow: hidden;
  background: #FFFFFF !important;
  border-bottom: 1px solid var(--line);
  min-height: clamp(360px, 44dvh, 430px);
  display: flex !important; flex-direction: column !important; justify-content: center !important;
  padding: clamp(128px, 14vh, 156px) clamp(20px, 4vw, 48px) clamp(56px, 7vh, 80px) !important;
  gap: 0 !important;
  animation: berandaFadeIn 180ms var(--ease) both;
}}
.about-hero-inner {{ position: relative; z-index: 2; }}
.about-hero-inner h1 {{
  font-family: var(--sans); font-weight: 700;
  font-size: clamp(2.15rem, 3.8vw, 3.05rem); line-height: 1.08;
  letter-spacing: -0.032em; color: var(--ink); margin: 0 0 14px;
}}
.about-hero-lead {{
  color: var(--muted); font-size: clamp(1rem, 1.25vw, 1.1rem); line-height: 1.62;
  max-width: none; margin: 0;
}}

.band-sec-head {{ margin-bottom: clamp(28px, 3.5vw, 40px); }}
.band-sec-head h2 {{
  font-family: var(--sans); font-weight: 700;
  font-size: clamp(1.65rem, 2.6vw, 2.15rem); line-height: 1.14;
  letter-spacing: -0.028em; color: var(--ink); margin: 0 0 10px;
}}
.band-sec-sub {{
  font-size: 1rem; line-height: 1.6; color: var(--muted);
  max-width: none; margin: 0;
}}
.band-sec-sub code {{
  font-family: var(--mono); font-size: .88rem; background: #FFFFFF;
  padding: 1px 6px; border: 1px solid var(--line); color: var(--ink);
}}

.dataset-cols {{
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 28px;
}}
.dataset-col {{
  border-top: 1px solid var(--line-strong); padding-top: 18px;
}}
.dataset-col h3 {{
  font-family: var(--sans); font-size: 1.02rem; font-weight: 700;
  letter-spacing: -0.015em; color: var(--ink); margin: 0 0 10px;
}}
.dataset-col p {{
  font-size: .92rem; line-height: 1.65; color: var(--ink-2); margin: 0;
}}
.dataset-col code {{
  font-family: var(--mono); font-size: .82rem; background: #FFFFFF;
  padding: 1px 5px; border: 1px solid var(--line); color: var(--ink);
}}

.alt-rows {{
  border-top: 1px solid var(--line-strong);
}}
.alt-row {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: clamp(24px, 4vw, 56px); align-items: start;
  padding: clamp(22px, 3vw, 32px) 0;
  border-bottom: 1px solid var(--line);
}}
.alt-row-title {{
  font-family: var(--sans); font-size: 1.08rem; font-weight: 700;
  letter-spacing: -0.018em; color: var(--ink); margin: 0; line-height: 1.35;
}}
.alt-row-num {{
  display: inline-block; font-family: var(--mono); font-size: .84rem;
  font-weight: 700; color: var(--teal); margin-right: 6px; font-variant-numeric: tabular-nums;
}}
.alt-row-desc {{
  font-size: .94rem; line-height: 1.66; color: var(--ink-2); margin: 0;
}}
.alt-row-desc code {{
  font-family: var(--mono); font-size: .83rem; background: #F1F5F8;
  padding: 1px 6px; border: 1px solid var(--line); color: var(--ink);
}}

.eval-alt-list {{ display: flex; flex-direction: column; gap: clamp(32px, 4vw, 48px); }}
.eval-alt-row {{
  display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr);
  gap: clamp(24px, 4vw, 48px); align-items: start;
  border-top: 1px solid var(--line-strong); padding-top: 24px;
}}
.eval-alt-row.is-flipped {{
  grid-template-columns: minmax(0, 1fr) minmax(0, 1.35fr);
}}
.eval-alt-copy h3 {{
  font-family: var(--sans); font-size: 1.06rem; font-weight: 700;
  letter-spacing: -0.015em; color: var(--ink); margin: 0 0 10px;
}}
.eval-alt-copy p {{
  font-size: .92rem; line-height: 1.65; color: var(--ink-2); margin: 0;
}}
.eval-alt-copy code {{
  font-family: var(--mono); font-size: .82rem; background: #FFFFFF;
  padding: 1px 5px; border: 1px solid var(--line); color: var(--ink);
}}
.status-tag {{
  display: inline-block; padding: 2px 8px; border: 1px solid var(--teal-border);
  background: var(--teal-soft); color: var(--teal); font-size: .78rem; font-weight: 600;
  white-space: nowrap; border-radius: 0;
}}

/* ---------- Tim Penyusun (Borderless 2x2 Grid, 3:4 Portrait Frames) ---------- */
.team-grid-2x2 {{
  list-style: none; margin: 0; padding: 0;
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: clamp(24px, 3.5vw, 40px) clamp(28px, 4vw, 56px);
}}
.team-member {{
  display: flex; align-items: center; gap: 20px;
  padding: 6px 0; border: 0; background: transparent;
}}
.team-photo-frame {{
  width: 84px; aspect-ratio: 3 / 4; flex: none;
  border-radius: 0; border: 1px solid var(--line-strong);
  background: #F4F6F8; color: var(--teal);
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px;
  position: relative; overflow: hidden;
}}
.team-photo-frame svg {{ width: 28px; height: 28px; color: var(--muted); opacity: 0.55; }}
.team-photo-frame img {{ width: 100%; height: 100%; object-fit: cover; object-position: center 20%; display: block; }}
.team-photo-init {{
  font-family: var(--sans); font-size: .82rem; font-weight: 700;
  letter-spacing: 0.06em; color: var(--teal);
}}
.team-cohort {{
  display: block; font-size: .78rem; font-weight: 600;
  letter-spacing: 0.02em; color: var(--teal); margin-bottom: 4px;
}}
.team-name {{ display: block; font-size: 1.04rem; font-weight: 700; color: var(--ink); line-height: 1.3; letter-spacing: -0.015em; }}
.team-role {{ display: block; font-size: .88rem; color: var(--muted); margin-top: 4px; }}

/* ---------- Evaluasi & Detail Tables (Sharp Hairline Tables) ---------- */
.table-scroll {{
  width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch;
  background: #FFFFFF; border: 1px solid var(--line-strong); border-radius: 0;
  margin: 0;
}}
.table-scroll table,
.prose .table-scroll table {{
  display: table !important; width: 100% !important; min-width: 480px; border-collapse: collapse;
  border: 0 !important; border-radius: 0 !important; margin: 0 !important;
}}
.table-scroll th, .table-scroll td,
.prose .table-scroll th, .prose .table-scroll td {{
  border: 0 !important; border-bottom: 1px solid var(--line) !important;
  padding: 10px 14px !important; text-align: left; font-size: .87rem;
  font-variant-numeric: tabular-nums;
}}
.table-scroll tr:last-child td {{ border-bottom: 0 !important; }}
.table-scroll th, .prose .table-scroll th {{
  background: #F4F6F8 !important; color: var(--ink) !important;
  font-weight: 700; font-size: .82rem; white-space: nowrap !important;
  border-bottom: 1px solid var(--line-strong) !important;
}}
.table-scroll td.num, .prose .table-scroll td.num {{
  white-space: nowrap !important;
}}
.table-scroll td.status-cell, .prose .table-scroll td.status-cell {{
  white-space: normal !important;
  line-height: 1.5;
}}

/* ---------- Responsive ---------- */
@media (max-width: 1024px) {{
  .dataset-cols {{ grid-template-columns: minmax(0, 1fr); gap: 22px; }}
  .eval-alt-row, .eval-alt-row.is-flipped {{ grid-template-columns: minmax(0, 1fr); gap: 18px; }}
  .asym-grid, .topics-split {{ grid-template-columns: minmax(0, 1fr); gap: 24px !important; }}
  .topics-left h2 {{ max-width: none; }}
}}
@media (max-width: 820px) {{
  .about-hero-bleed {{ min-height: 0; padding: 112px 18px 52px !important; }}
  .alt-row {{ grid-template-columns: minmax(0, 1fr); gap: 10px; }}
  .team-grid-2x2 {{ grid-template-columns: minmax(0, 1fr); gap: 20px; }}
}}
@media (max-width: 820px) {{
  .topbar {{ flex-wrap: wrap !important; gap: 0 12px !important; padding: 10px 18px 0 !important; min-height: 0 !important; }}
  .topbar .brand-cell {{ flex: 1 1 100% !important; }}
  .topnav {{ flex: 1 1 100% !important; justify-content: flex-start !important; gap: 4px !important; overflow-x: auto; }}
  .topbar button.nav-btn {{ padding: 10px 10px !important; font-size: .88rem !important; min-height: 44px !important; }}
  .hero-bleed {{ padding: 124px 18px 56px !important; }}
  .hero-inner {{ flex-direction: column !important; gap: 18px !important; }}
  .hero-glyph {{ font-size: 76px; }}
  .band-white, .band-slate, .band-teal, .band-topics {{ padding: 44px 18px !important; }}
  .about-head {{ padding: 36px 18px 28px !important; }}
  .band-close {{ padding: 40px 18px 36px !important; }}
  .tab-inner {{ padding: 20px 18px 40px !important; }}
  .metric-strip {{ grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
  .method-cols {{ grid-template-columns: 1fr; gap: 16px; }}
  .disclaimer-notice {{ flex-direction: column; gap: 10px; padding: 18px 20px; }}
  .facts, .team-grid, .site-foot {{ grid-template-columns: 1fr; }}
  .chat-topbar {{ padding: 10px 16px !important; flex-wrap: wrap !important; gap: 6px !important; }}
  .chat-topbar-nav {{ overflow-x: auto; }}
  .chat-topbar button.chat-nav-btn {{ padding: 0 8px !important; font-size: .84rem !important; }}
  .chat-side {{
    position: fixed !important; top: 0; left: 0; bottom: 0; max-height: none;
    width: min(84vw, 290px) !important; z-index: 60; border-radius: 0 !important; display: none !important;
    border-right: 1px solid var(--line-strong) !important;
  }}
  .chat-shell.side-open .chat-side {{ display: flex !important; }}
  button.side-reopen-btn {{ display: inline-flex !important; }}
  .chat-shell.side-open .side-scrim {{
    display: block; position: fixed; inset: 0; z-index: 55;
    background: rgba(19, 28, 38, 0.45);
  }}
  .chat-history {{ min-height: 240px !important; }}
}}
@media (max-width: 640px) {{
  .steps {{ grid-template-columns: 1fr; }}
  .metric-strip {{ grid-template-columns: 1fr; gap: 16px; }}
  .topics-list button.topic-row {{
    grid-template-columns: minmax(0, 1fr) 20px !important;
    gap: 4px 12px !important;
  }}
  .topics-list button.topic-row::before {{ grid-column: 1 / -1; }}
  .hero-ctas {{ width: 100%; }}
  .hero-ctas button.hero-cta-primary, a.hero-cta-secondary {{ width: 100%; }}
}}
@media (prefers-reduced-motion: reduce) {{
  html {{ scroll-behavior: auto; }}
  .hero-bg-photo {{ animation: none !important; opacity: 0.50 !important; }}
  .gradio-container *, .gradio-container *::before, .gradio-container *::after {{ animation: none !important; transition: none !important; }}
}}
"""

FORCE_LIGHT_JS = """
() => {
  const u = new URL(window.location);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); return; }
  document.documentElement.lang = 'id';

  const syncA11y = () => {
    const tb = document.querySelector('.topbar-wrap');
    if (tb && !tb.getAttribute('role')) tb.setAttribute('role', 'banner');
    const nav = document.querySelector('.topbar .topnav');
    if (nav && !nav.getAttribute('role')) {
      nav.setAttribute('role', 'navigation');
      nav.setAttribute('aria-label', 'Navigasi utama');
    }
    const shellRoot = document.querySelector('.shell');
    const allNav = document.querySelectorAll('.topbar button.nav-btn');
    if (shellRoot && allNav.length >= 2) {
      const nextHome = allNav[0].classList.contains('primary');
      const nextTanya = allNav[1].classList.contains('primary');
      const prevTanya = shellRoot.classList.contains('is-tanya');
      shellRoot.classList.toggle('is-home', nextHome);
      shellRoot.classList.toggle('is-tanya', nextTanya);
      const flip = window.__navFlip;
      if (flip && flip.wasTanya !== nextTanya) {
        let tries = 0;
        const runFlip = () => {
          const toNav = document.querySelector(nextTanya ? '.chat-topbar-nav' : '.topbar .topnav');
          const toBtn = document.querySelector(nextTanya ? '.chat-topbar-nav button.chat-nav-btn' : '.topbar button.nav-btn');
          const r = toBtn ? toBtn.getBoundingClientRect() : null;
          if (!r || r.width === 0) {
            if (++tries < 25) requestAnimationFrame(runFlip);
            return;
          }
          window.__navFlip = null;
          if (toNav && flip.navRect) {
            const dx = flip.navRect.left - r.left;
            const dy = flip.navRect.top - r.top;
            if (Math.abs(dx) > 1 || Math.abs(dy) > 1) {
              toNav.animate(
                [{ transform: `translate(${dx}px, ${dy}px)` }, { transform: 'translate(0, 0)' }],
                { duration: 360, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
              );
            }
          }
          const toBrand = document.querySelector(nextTanya ? '.side-brand' : '.topbar .brand');
          if (toBrand && flip.brandRect) {
            const br = toBrand.getBoundingClientRect();
            if (br.width > 0) {
              const bdx = flip.brandRect.left - br.left;
              const bdy = flip.brandRect.top - br.top;
              if (Math.abs(bdx) > 1 || Math.abs(bdy) > 1) {
                toBrand.animate(
                  [{ transform: `translate(${bdx}px, ${bdy}px)` }, { transform: 'translate(0, 0)' }],
                  { duration: 360, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
                );
              }
            }
          }
        };
        requestAnimationFrame(runFlip);
      }
    }
    document.querySelectorAll('.topbar button.nav-btn').forEach(b => {
      if (b.classList.contains('primary')) b.setAttribute('aria-current', 'page');
      else b.removeAttribute('aria-current');
    });
    document.querySelectorAll('.sources-accordion .label-wrap, .exp-acc .label-wrap').forEach(btn => {
      btn.setAttribute('aria-expanded', btn.classList.contains('open') ? 'true' : 'false');
    });
    const chat = document.querySelector('.chat-history');
    if (chat && !chat.getAttribute('aria-live')) chat.setAttribute('aria-live', 'polite');
    const chatMain = document.querySelector('.chat-main');
    if (chatMain && chat) {
      const hasMsg = chat.querySelectorAll('.message').length > 0;
      chatMain.classList.toggle('is-empty', !hasMsg);
    }
    const hideBtn = document.querySelector('button.side-icon-btn');
    if (hideBtn && !hideBtn.getAttribute('aria-label')) hideBtn.setAttribute('aria-label', 'Sembunyikan panel riwayat');
    const reopenBtn = document.querySelector('button.side-reopen-btn');
    if (reopenBtn && !reopenBtn.getAttribute('aria-label')) reopenBtn.setAttribute('aria-label', 'Tampilkan panel riwayat');
    const sendBtn = document.querySelector('button.send-icon-btn');
    if (sendBtn && !sendBtn.getAttribute('aria-label')) sendBtn.setAttribute('aria-label', 'Kirim pertanyaan');
    const stopBtn = document.querySelector('button.stop-btn');
    if (stopBtn && !stopBtn.getAttribute('aria-label')) stopBtn.setAttribute('aria-label', 'Hentikan jawaban');
    document.querySelectorAll('.side-hist label').forEach(lbl => {
      if (lbl.querySelector('.hist-bin-btn')) return;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'hist-bin-btn';
      b.setAttribute('aria-label', 'Hapus percakapan');
      b.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14H5V6"/><path d="M9 6V4h6v2"/></svg>';
      lbl.appendChild(b);
    });
    const shell = document.querySelector('.chat-shell');
    if (shell && !shell.querySelector(':scope > .side-scrim')) {
      const scrim = document.createElement('div');
      scrim.className = 'side-scrim';
      scrim.setAttribute('aria-hidden', 'true');
      shell.appendChild(scrim);
    }
    if (shell) {
      const open = window.innerWidth <= 820 ? shell.classList.contains('side-open') : !shell.classList.contains('side-closed');
      if (hideBtn) hideBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
      if (reopenBtn) reopenBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    }
  };
  const syncScrollHeader = () => {
    const tb = document.querySelector('.topbar-wrap');
    const shell = document.querySelector('.shell');
    const hero = document.querySelector(shell && shell.classList.contains('is-home') ? '.hero-bleed' : '.about-hero-bleed');
    if (!tb) return;
    const threshold = hero ? Math.max(120, hero.offsetHeight - 88) : 220;
    tb.classList.toggle('is-scrolled', window.scrollY > threshold);
  };
  syncA11y();
  syncScrollHeader();
  window.addEventListener('scroll', syncScrollHeader, { passive: true });
  window.addEventListener('resize', syncScrollHeader, { passive: true });
  new MutationObserver(() => { syncA11y(); syncScrollHeader(); }).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['class'] });

  // Tangkap posisi header sebelum perpindahan tab untuk transisi FLIP
  document.addEventListener('click', e => {
    if (!e.target.closest('.topbar button.nav-btn, .chat-topbar-nav button.chat-nav-btn, button.hero-cta-primary, button.open-chat-link, button.topic-row, .brand')) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const shell = document.querySelector('.shell');
    if (!shell) return;
    const wasTanya = shell.classList.contains('is-tanya');
    const navEl = document.querySelector(wasTanya ? '.chat-topbar-nav button.chat-nav-btn' : '.topbar button.nav-btn');
    const brandEl = document.querySelector(wasTanya ? '.side-brand' : '.topbar .brand');
    const navRect = navEl ? navEl.getBoundingClientRect() : null;
    const brandRect = brandEl ? brandEl.getBoundingClientRect() : null;
    window.__navFlip = {
      wasTanya,
      navRect: navRect && navRect.width > 0 ? { left: navRect.left, top: navRect.top } : null,
      brandRect: brandRect && brandRect.width > 0 ? { left: brandRect.left, top: brandRect.top } : null,
    };
  }, true);

  // Hapus satu riwayat via ikon tempat sampah saat hover (hentikan propagasi agar tidak membuka chat)
  document.addEventListener('click', e => {
    const bin = e.target.closest('button.hist-bin-btn');
    if (!bin) return;
    e.preventDefault();
    e.stopPropagation();
    const lbl = bin.closest('label');
    const inp = lbl && lbl.querySelector('input[type="radio"]');
    const cid = inp ? inp.value : '';
    const box = document.querySelector('.del-target-box input, .del-target-box textarea');
    const trig = document.querySelector('button.del-trigger-btn');
    if (cid && box && trig) {
      const proto = box.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
      setter.call(box, cid);
      box.dispatchEvent(new Event('input', { bubbles: true }));
      requestAnimationFrame(() => trig.click());
    }
  }, true);

  // Klik brand kembali ke Beranda & toggle sidebar langsung
  document.addEventListener('click', e => {
    if (e.target.closest('button.side-icon-btn, button.side-reopen-btn')) {
      const s = document.querySelector('.chat-shell');
      if (s) {
        if (window.innerWidth <= 820) {
          const opened = s.classList.toggle('side-open');
          const target = opened ? s.querySelector('.chat-side button, .chat-side input') : document.querySelector('button.side-reopen-btn');
          if (target) target.focus();
        } else {
          const closed = s.classList.toggle('side-closed');
          const target = closed ? document.querySelector('button.side-reopen-btn') : document.querySelector('button.side-icon-btn');
          if (target) target.focus();
        }
      }
      return;
    }
    if (e.target.closest('.brand')) {
      const home = document.querySelector('.topbar button.nav-btn');
      if (home) home.click();
    }
    if (e.target.closest('.side-scrim')) {
      const s = document.querySelector('.chat-shell');
      if (s) s.classList.remove('side-open');
      const t = document.querySelector('button.side-reopen-btn');
      if (t) t.focus();
    }
  });

  // Esc menutup drawer riwayat & '/' memfokuskan kotak tanya
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      const s = document.querySelector('.chat-shell');
      if (s && s.classList.contains('side-open')) {
        s.classList.remove('side-open');
        const t = document.querySelector('button.side-reopen-btn');
        if (t) t.focus();
      }
    }
    if (e.key === '/' && !/INPUT|TEXTAREA|SELECT/.test((document.activeElement || {}).tagName || '')) {
      const box = document.querySelector('.chat-main .askbar textarea');
      if (box) { e.preventDefault(); box.focus(); }
    }
  });
}
"""

BRAND_NAME = "Asas"
TAGLINE = "Tanya hukum sehari-hari, langsung dengan sumbernya."

BRAND_HTML = f"""
<div class="brand" aria-label="{BRAND_NAME} — kembali ke Beranda">
  <span class="brand-glyph" aria-hidden="true">§</span>
  <span class="brand-name">{BRAND_NAME}</span>
</div>
"""

SIDE_BRAND_HTML = f"""
<div class="brand side-brand" aria-label="{BRAND_NAME} — kembali ke Beranda">
  <span class="brand-glyph" aria-hidden="true">§</span>
  <span class="brand-name">{BRAND_NAME}</span>
</div>
"""

SIDE_HEAD_HTML = """<p class="side-title">Riwayat percakapan</p>"""

SIDE_NOTE = f"""<div class="side-note"><strong>Panduan awal, bukan nasihat hukum.</strong> Jawaban disusun dari artikel
Klinik Hukumonline. Untuk keputusan penting, konsultasikan dengan advokat atau {HELP_LINKS}.</div>"""

HERO_GLYPH_HTML = """<span class="hero-glyph" aria-hidden="true">§</span>"""

HERO_STACK_HTML = """
<div class="hero-copy-block">
  <h1>Hukum sehari&#8209;hari, dijelaskan dengan sumbernya.</h1>
  <p class="hero-sub">Ringkasan jawaban hukum Indonesia yang ringkas, mudah dipahami, dan selalu ditautkan ke sumber aslinya.</p>
</div>
"""

HERO_SECONDARY_CTA_HTML = """<a href="#apa-itu-asas" class="hero-cta-secondary">Kenali Asas</a>"""

APA_ITU_ASAS_HTML = """
<section id="apa-itu-asas" class="band-white" aria-labelledby="apa-itu-h">
  <div class="band-inner">
    <div class="asym-grid">
      <div class="asym-left">
        <h2 id="apa-itu-h">Apa itu Asas?</h2>
      </div>
      <div class="asym-right">
        <p class="about-lead">Asas adalah asisten informasi hukum Indonesia berbasis <em>Retrieval-Augmented Generation</em> (RAG) yang menelusuri 7.172 artikel tanya-jawab Klinik Hukumonline untuk menjawab persoalan hukum sehari-hari dengan bahasa biasa.</p>
        <p class="about-sub">Alih-alih mengarang dari ingatan model, setiap jawaban dirangkum langsung dari tiga artikel yang paling relevan dan disertai tautan ke sumber aslinya agar Anda dapat memeriksa dasar hukumnya secara mandiri.</p>
        <div class="metric-strip" aria-label="Ringkasan korpus">
          <div><span class="metric-v">7.172</span><span class="metric-l">Artikel tanya-jawab</span></div>
          <div><span class="metric-v">3 rujukan</span><span class="metric-l">Sumber per jawaban</span></div>
          <div><span class="metric-v">Agu 2024</span><span class="metric-l">Pembaruan data</span></div>
        </div>
      </div>
    </div>
  </div>
</section>
"""

DATASET_METODOLOGI_HTML = """
<section id="sumber-metodologi" class="band-slate" aria-labelledby="sumber-metodologi-h">
  <div class="band-inner">
    <div class="asym-grid">
      <div class="asym-left">
        <h2 id="sumber-metodologi-h">Sumber Dataset &amp; Metodologi</h2>
        <p class="method-left-intro">Asas memadukan korpus tanya-jawab hukum Indonesia yang terkurasi dengan pencarian hibrida agar setiap jawaban dapat diverifikasi langsung ke sumber aslinya.</p>
        <p class="eval-inline">Evaluasi retrieval (E5, dipakai aplikasi): <span>R@1 0,65 · MRR 0,732</span></p>
<p class="eval-inline">Hybrid E5 + BM25 pada uji yang sama: <span>R@1 0,52 · MRR 0,602</span></p>
      </div>
      <div class="asym-right method-stack">
        <div class="ruled-block">
          <h3>Sumber Dataset</h3>
          <p>Menggunakan korpus publik <code>biznetgio/indonesia-law-qa-embeddings</code> berisi 7.172 artikel tanya-jawab Klinik Hukumonline yang mencakup 15 bidang hukum, terbanyak pidana serta perusahaan, bisnis, dan investasi (masing-masing sekitar 16%), disusul ketenagakerjaan (12,4%), dengan pembaruan data terakhir pada 6 Agustus 2024.</p>
        </div>
        <div class="ruled-block">
          <h3>Metodologi</h3>
          <div class="method-cols">
            <div class="method-col">
              <h4>1. Embedding</h4>
              <p>Membangun indeks padat FAISS (<code>multilingual-e5-large</code>) untuk kemiripan makna sekaligus indeks jarang BM25 untuk istilah hukum yang tepat.</p>
            </div>
            <div class="method-col">
              <h4>2. Pencarian Makna</h4>
              <p>Menulis ulang pertanyaan ke bahasa baku via LLM, lalu mencari Top-3 artikel dengan kemiripan makna <code>multilingual-e5-large</code>. Hybrid FAISS + BM25 (RRF, <code>k=60</code>) tetap tersedia sebagai pembanding.</p>
            </div>
            <div class="method-col">
              <h4>3. Generation</h4>
              <p>Konteks dan tautan Top-3 artikel dimasukkan ke <em>system prompt</em> LLM agar ringkasan jawaban hanya merujuk sumber yang ditemukan beserta tautan aslinya.</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</section>
"""

TOPICS_LEFT_HTML = """
<div class="topics-left-copy">
  <h2 id="topics-h">Pertanyaan yang paling sering dicari</h2>
  <p>Pilih salah satu persoalan umum di samping untuk langsung melihat ringkasan dan rujukan artikelnya.</p>
</div>
"""

TOPICS = [
    ("t-kerja", "Kena PHK mendadak tanpa pesangon, apa yang bisa dilakukan?"),
    ("t-tanah", "Bagaimana cara aman membeli tanah girik?"),
    ("t-keluarga", "Suami minta cerai, apa yang perlu saya siapkan?"),
    ("t-konsumen", "Belanja online, barang tidak dikirim. Bisa lapor ke mana?"),
    ("t-pidana", "Dipukul orang di jalan, bisa lapor polisi?"),
    ("t-utang", "Teman pinjam uang lalu tidak mau bayar, bisa digugat?"),
]

HOME_FOOT = f"""
<div class="site-foot" role="contentinfo">
  <span class="foot-brand"><span>§</span> {BRAND_NAME}</span>
  <span class="foot-uni">Teknologi Sains Data, Universitas Airlangga</span>
</div>
"""

LEGAL_CLOSE_HTML = f"""
<div class="disclaimer-notice" role="note">
  <span class="disclaimer-icon" aria-hidden="true">{_icon(IC["gavel"], 22)}</span>
  <div>
    <h2>Informasi hukum umum, bukan nasihat hukum</h2>
    <p>Asas merangkum informasi dari arsip Klinik Hukumonline (pembaruan data terakhir <strong>6 Agustus 2024</strong>), sehingga aturan sesudahnya termasuk pemberlakuan KUHP baru (UU 1/2023) efektif <strong>2 Januari 2026</strong> belum tentu tercakup. Untuk sengketa, ancaman pidana, atau tenggat hukum mendesak, hubungi advokat, {HELP_LINKS}, atau Posbakum di pengadilan setempat.</p>
  </div>
</div>
{HOME_FOOT}
"""

GREET_HTML = """<div class="greet-inline"><h1>Tanya hukum</h1><p>Ceritakan persoalan Anda dengan bahasa sehari-hari.</p></div>"""

ASK_NOTE = ("<p class='ask-note'>Enter untuk kirim · Shift+Enter baris baru · Informasi hukum umum, bukan nasihat hukum. "
            "Hindari menulis nama lengkap atau NIK.</p>")

TEAM_MEMBERS = [
    ("semaya", "Angkatan 2023", "SD", "Semaya David Petroes Putra", "Teknologi Sains Data · Universitas Airlangga"),
    ("mentari", "Angkatan 2023", "MF", "Mentari Faiza Kantikinasih", "Teknologi Sains Data · Universitas Airlangga"),
    ("aiko", "Angkatan 2024", "AA", "Anastasia Aiko Gabriela", "Teknologi Sains Data · Universitas Airlangga"),
    ("lintang", "Angkatan 2024", "LG", "Lintang Gilardino Alfathoni", "Teknologi Sains Data · Universitas Airlangga"),
]

_PORTRAIT_SVG = (
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" '
    'stroke-linecap="square" stroke-linejoin="miter" aria-hidden="true">'
    '<circle cx="12" cy="8.5" r="3.5"/><path d="M5 20c0-3.6 3.1-6 7-6s7 2.4 7 6"/></svg>'
)


def _team_frame(stem: str, init: str, name: str) -> str:
    uri = _profile_photo_uri(stem)
    if uri:
        return f'<div class="team-photo-frame"><img src="{uri}" alt="{html.escape(name)}" loading="lazy"></div>'
    return f'<div class="team-photo-frame" aria-hidden="true">{_PORTRAIT_SVG}<span class="team-photo-init">{init}</span></div>'


_TEAM_CARDS = "".join(
    f'<li class="team-member">{_team_frame(stem, init, name)}'
    f'<div><span class="team-cohort">{cohort}</span><span class="team-name">{name}</span>'
    f'<span class="team-role">{role}</span></div></li>'
    for stem, cohort, init, name, role in TEAM_MEMBERS
)

TENTANG_HTML = """
<section class="about-hero-bleed" aria-labelledby="about-h">
  <div class="band-inner about-hero-inner">
    <h1 id="about-h">Tentang &amp; Evaluasi</h1>
    <p class="about-hero-lead">Dokumentasi arsitektur RAG Asas, keputusan model dan pengindeksan, hasil eksperimen akhir, serta profil tim penyusun dari Teknologi Sains Data, Universitas Airlangga.</p>
  </div>
</section>

<section class="band-slate" aria-labelledby="about-dataset-h">
  <div class="band-inner">
    <div class="band-sec-head">
      <h2 id="about-dataset-h">Dataset &amp; Strategi Re-embedding</h2>
      <p class="band-sec-sub">Korpus publik <code>biznetgio/indonesia-law-qa-embeddings</code> (Apache-2.0) berisi arsip tanya-jawab Klinik Hukumonline per 6 Agustus 2024.</p>
    </div>
    <div class="dataset-cols">
      <div class="dataset-col">
        <h3>Skema Korpus &amp; Karakteristik</h3>
        <p>Setiap entri memuat <code>title</code>, <code>question</code> (median 38 kata), <code>summarize</code> (median 129 kata), <code>answer</code> (ulasan hukum lengkap beserta dasar UU/PP/Putusan MA, median 829 kata), dan tautan <code>source</code>. Korpus terdiri dari 97,2% artikel berbahasa Indonesia dan 2,8% berbahasa Inggris (rubrik ekspatriat) dengan istilah serapan seperti <em>Force Majeure</em> dan <em>NDA</em>.</p>
      </div>
      <div class="dataset-col">
        <h3>Alasan Re-embedding</h3>
        <p>Vektor bawaan OpenAI 1536-dim pada dataset asli diganti seluruhnya dengan matriks baru <code>7.172 × 1024</code> memakai <code>intfloat/multilingual-e5-large</code> khusus pada gabungan <code>title + question + summarize</code>. Kolom <code>answer</code> tidak di-embed agar bebas <em>boilerplate</em> navigasi serta menghindari <em>embedding dilution</em> dan pemotongan batas 512 token.</p>
      </div>
      <div class="dataset-col">
        <h3>Batasan Ruang Lingkup</h3>
        <p>Karena arsip berhenti pada <strong>6 Agustus 2024</strong>, perubahan regulasi setelahnya—termasuk pemberlakuan KUHP baru (UU 1/2023) efektif <strong>2 Januari 2026</strong>—belum tentu tercakup. Tiap artikel juga menjawab satu kasus spesifik, sehingga keluaran sistem bersifat informasi hukum umum.</p>
      </div>
    </div>
  </div>
</section>

<section class="band-white" aria-labelledby="about-method-h">
  <div class="band-inner">
    <div class="band-sec-head">
      <h2 id="about-method-h">Arsitektur &amp; Metodologi RAG</h2>
      <p class="band-sec-sub">Empat tahap berurutan dari pertanyaan sehari-hari pengguna hingga jawaban terverifikasi tautan sumber.</p>
    </div>
    <div class="alt-rows">
      <div class="alt-row">
        <div><h3 class="alt-row-title"><span class="alt-row-num">01 ·</span> Query Rewriting — Penulisan Ulang Pra-pencarian</h3></div>
        <div><p class="alt-row-desc">Pertanyaan berbahasa kasual ditulis ulang oleh LLM menjadi 3–8 kata kunci hukum baku agar lebih selaras dengan istilah perundang-undangan di korpus (dapat diaktifkan atau dimatikan saat pengujian).</p></div>
      </div>
      <div class="alt-row">
        <div><h3 class="alt-row-title"><span class="alt-row-num">02 ·</span> Dual Indexing — FAISS <code>multilingual-e5-large</code> + <code>BM25Okapi</code></h3></div>
        <div><p class="alt-row-desc">Indeks padat <code>FAISS IndexFlatIP</code> dibangun dengan <code>intfloat/multilingual-e5-large</code> (prefiks <code>query:</code>/<code>passage:</code>) dan dipasangkan dengan <code>BM25Okapi</code> untuk mode hybrid pembanding yang menangkap kecocokan kata persis, seperti nomor pasal/UU.</p></div>
      </div>
      <div class="alt-row">
        <div><h3 class="alt-row-title"><span class="alt-row-num">03 ·</span> Retrieval — E5 sebagai default, Hybrid RRF sebagai pembanding</h3></div>
        <div><p class="alt-row-desc">Top-3 artikel rujukan dipilih dengan kemiripan makna FAISS + E5. Awalnya Asas memakai hybrid, yaitu FAISS dan BM25 yang digabung lewat <em>Reciprocal Rank Fusion</em> (<code>1 / (60 + rank)</code>). Pada uji berredaksi baru, E5 saja ternyata lebih akurat (R@1 0,65 vs 0,52, uji McNemar p = 0,019) karena BM25 kadang menarik artikel yang keliru, sehingga E5 dijadikan default. Hybrid tetap tersedia sebagai pembanding, dengan BM25 yang kini mengabaikan dokumen berskor nol.</p></div>
      </div>
      <div class="alt-row">
        <div><h3 class="alt-row-title"><span class="alt-row-num">04 ·</span> Grounded Generation — Penyusunan Jawaban &amp; Tautan Rujukan</h3></div>
        <div><p class="alt-row-desc">Konteks gabungan <code>title + summarize + answer[:1500] + source</code> dari Top-3 artikel dikirim ke LLM via OpenRouter (<code>temperature=0.2</code>) dengan <em>system prompt</em> ketat agar hanya menjawab dari sumber yang ditemukan serta menyertakan tautan aslinya.</p></div>
      </div>
    </div>
  </div>
</section>
"""

EVAL_HTML = f"""
<section class="band-slate" aria-labelledby="eval-h">
  <div class="band-inner">
    <div class="band-sec-head">
      <h2 id="eval-h">Evaluasi &amp; Eksperimen</h2>
      <p class="band-sec-sub">Hasil eksperimen akhir: tujuh metode retrieval pada 100 pertanyaan berredaksi baru dan 40 kueri parafrase, serta uji 135 pertanyaan di dalam dan di luar cakupan dataset.</p>
    </div>
    <div class="eval-alt-list">
      <div class="eval-alt-row">
        <div class="table-scroll">
          <table>
            <thead><tr><th>Metode pencarian</th><th>Jenis</th><th>R@1</th><th>R@3</th><th>MRR@10</th></tr></thead>
            <tbody>
              <tr><td>BM25Okapi</td><td>Leksikal</td><td class="num">0,31</td><td class="num">0,49</td><td class="num">0,410</td></tr>
              <tr><td>BM25Plus</td><td>Leksikal</td><td class="num">0,33</td><td class="num">0,48</td><td class="num">0,423</td></tr>
              <tr><td>TF-IDF (1–2 gram)</td><td>Leksikal</td><td class="num">0,17</td><td class="num">0,38</td><td class="num">0,295</td></tr>
              <tr><td><strong>E5-large (FAISS)</strong></td><td>Dense</td><td class="num"><strong>0,65</strong></td><td class="num">0,79</td><td class="num"><strong>0,732</strong></td></tr>
              <tr><td>MPNet multilingual</td><td>Dense</td><td class="num">0,41</td><td class="num">0,55</td><td class="num">0,509</td></tr>
              <tr><td>Hybrid RRF (E5 + BM25)</td><td>Hybrid</td><td class="num">0,52</td><td class="num">0,63</td><td class="num">0,602</td></tr>
              <tr><td>Hybrid RRF + reranker</td><td>Hybrid</td><td class="num">0,63</td><td class="num"><strong>0,80</strong></td><td class="num">0,723</td></tr>
            </tbody>
          </table>
        </div>
        <div class="eval-alt-copy">
          <h3>Tujuh Metode Retrieval · 100 Pertanyaan Redaksi Baru</h3>
          <p>Pertanyaan uji ditulis ulang tanpa frasa yang sama dengan teks indeks. Pada set lama yang disalin dari dataset, semua metode tampak hampir sempurna (E5 R@1 <code>0,97</code>) karena sistem menemukan teksnya sendiri. Dengan redaksi baru, <code>multilingual-e5-large</code> terbaik (R@1 <code>0,65</code>), sedangkan Hybrid RRF justru signifikan lebih rendah (R@1 <code>0,52</code>, uji McNemar p = 0,019) karena BM25 menarik artikel yang keliru. Reranker memulihkan kinerja, tetapi dengan latensi sekitar enam kali lipat.</p>
        </div>
      </div>

      <div class="eval-alt-row is-flipped">
        <div class="eval-alt-copy">
          <h3>40 Kueri Parafrase · Label Relevansi Manual</h3>
          <p>Penilaian lama berbasis kata kunci judul membuat Hybrid tampak terbaik (Hit@1 <code>72,5%</code>), padahal label kata kunci hanya sesuai dengan penilaian manual pada <code>62,9%</code> dari 701 pasangan kueri–artikel. Dengan label manual, Hybrid hanya unggul tipis pada Hit@1 (selisih dua kueri), sedangkan E5 menempatkan artikel relevan di lima teratas untuk 39 dari 40 kueri, jauh di atas Hybrid (33 dari 40).</p>
        </div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Metode</th><th>Hit@1</th><th>Hit@3</th><th>Hit@5</th><th>MRR@5</th></tr></thead>
            <tbody>
              <tr><td>BM25Okapi</td><td class="num">0,250</td><td class="num">0,500</td><td class="num">0,625</td><td class="num">0,384</td></tr>
              <tr><td><strong>E5-large</strong></td><td class="num">0,525</td><td class="num">0,750</td><td class="num"><strong>0,975</strong></td><td class="num">0,667</td></tr>
              <tr><td>Hybrid RRF</td><td class="num">0,575</td><td class="num">0,725</td><td class="num">0,825</td><td class="num">0,665</td></tr>
              <tr><td>Hybrid + reranker</td><td class="num"><strong>0,600</strong></td><td class="num"><strong>0,825</strong></td><td class="num">0,950</td><td class="num"><strong>0,723</strong></td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="eval-alt-row">
        <div class="table-scroll">
          <table>
            <thead><tr><th>Kelompok (40 soal uji)</th><th>Terdeteksi ada di dataset</th><th>Berdasar dokumen</th><th>Menolak jujur</th><th>Halusinasi</th></tr></thead>
            <tbody>
              <tr><td>A · hukum, ada di korpus</td><td class="num">26</td><td class="num"><strong>27</strong></td><td class="num">6</td><td class="num">7</td></tr>
              <tr><td>B · hukum, di luar korpus</td><td class="num">0</td><td class="num">0</td><td class="num"><strong>35</strong></td><td class="num">5</td></tr>
              <tr><td>C · bukan hukum</td><td class="num">0</td><td class="num">0</td><td class="num"><strong>30</strong></td><td class="num">10</td></tr>
            </tbody>
          </table>
        </div>
        <div class="eval-alt-copy">
          <h3>Pertanyaan di Luar Dataset · 120 Soal Uji</h3>
          <p>Skor kemiripan <code>multilingual-e5-large</code> membedakan pertanyaan yang ada dan tidak ada di dataset dengan ROC-AUC <code>0,911</code>; batas <code>0,8675</code> dari 15 soal pengembangan menandai seluruh 80 soal kelompok B dan C sebagai di luar dataset. Halusinasi paling sering muncul ketika artikel yang benar tidak terambil, dan seandainya soal di bawah batas ditolak, 21 dari 22 halusinasi tidak akan muncul. Uji ini memakai LLM terbuka Qwen2.5-3B dengan alur hybrid sebelum perbaikan BM25. LLM-juri dengan model yang sama hanya lemah kesepakatannya dengan label pemeriksaan (kappa <code>0,25</code>).</p>
        </div>
      </div>
    </div>
  </div>
</section>

<section class="band-white" aria-labelledby="team-h">
  <div class="band-inner">
    <div class="band-sec-head">
      <h2 id="team-h">Tim Penyusun</h2>
      <p class="band-sec-sub">Mahasiswa Program Studi Teknologi Sains Data, Universitas Airlangga · Proyek Akhir (UAS) mata kuliah Natural Language Processing.</p>
    </div>
    <ul class="team-grid-2x2">{_TEAM_CARDS}</ul>
  </div>
</section>
"""


PENDING_MSG = "Sedang mencari artikel dan menyusun jawaban…"
MAX_SAVED_CHATS = 30


def _with_sources(answer_md: str, rows) -> str:
    """Sisipkan daftar artikel rujukan (tautan yang bisa diklik) ke dalam jawaban, sebelum catatan 'Perlu diingat'.
    Tautan diambil dari hasil retrieval (rows dari _detail: [no, judul, skor, ..., url]), bukan dari teks model."""
    links = []
    for r in rows or []:
        title, url = str(r[1]), str(r[-1])
        if not url.startswith(("https://", "http://")):
            continue
        safe = title.replace("[", "(").replace("]", ")")
        links.append(f"{r[0]}. [{safe}]({url})")
    if not links:
        return answer_md
    block = "\n\n**Artikel rujukan** (klik untuk membaca artikel aslinya di Klinik Hukumonline):\n\n" + "\n".join(links)
    marker = "\n\n<div class='note'"
    i = answer_md.find(marker)
    return answer_md[:i] + block + answer_md[i:] if i != -1 else answer_md + block


def _msg_text(msg) -> str:
    """Gradio 6 bisa mengembalikan content sebagai string atau daftar potongan {"type","text"}."""
    c = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c or "")


def _msg_role(msg):
    return msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)


def _short_title(first_q: str) -> str:
    """Judul riwayat singkat tanpa panggilan LLM tambahan (mencegah race condition saat menyimpan)."""
    clean = " ".join((first_q or "").split())
    return clean[:58] + ("…" if len(clean) > 58 else "")


def _history_choices(saved):
    """Pilihan menu riwayat: (label tampil, id percakapan), terbaru di atas."""
    return [(c["title"], c["id"]) for c in (saved or [])]


def save_chat(history, cur_id, saved, src_html=SOURCES_EMPTY, src_count=0):
    """Simpan/perbarui percakapan aktif beserta artikel rujukannya ke localStorage."""
    saved = list(saved or [])
    msgs = [{"role": _msg_role(m), "content": _msg_text(m)} for m in (history or [])
            if _msg_role(m) in ("user", "assistant") and PENDING_MSG not in _msg_text(m)]
    if not any(m["role"] == "user" for m in msgs):
        return saved, cur_id, gr.update()
    first_q = next(m["content"] for m in msgs if m["role"] == "user")
    old = next((c for c in saved if cur_id and c.get("id") == cur_id), None)
    cur_id = cur_id or str(time.time_ns())
    title = old["title"] if old else _short_title(first_q)
    entry = {
        "id": cur_id, "title": title, "time": time.strftime("%d/%m %H:%M"),
        "messages": msgs, "sources_html": src_html or SOURCES_EMPTY, "sources_count": int(src_count or 0),
    }
    saved = [entry] + [c for c in saved if c.get("id") != cur_id]
    saved = saved[:MAX_SAVED_CHATS]
    return saved, cur_id, gr.update(choices=_history_choices(saved), value=None)


def open_chat(chat_id, saved):
    """Buka percakapan lama dari menu riwayat beserta artikel rujukannya."""
    for c in saved or []:
        if c.get("id") == chat_id:
            s_html = c.get("sources_html") or SOURCES_EMPTY
            n = int(c.get("sources_count") or 0)
            return c["messages"], chat_id, s_html, n
    return gr.update(), gr.update(), gr.update(), gr.update()


def add_user_turn(question, history):
    """Langkah 1: tampilkan pertanyaan langsung di chat (dengan penanda proses) dan kosongkan kotak tanya."""
    history = list(history or [])
    question = (question or "").strip()
    if not question:
        gr.Warning("Tulis pertanyaan dulu, lalu tekan Kirim pertanyaan.")
        return history, "", ""
    history += [{"role": "user", "content": question}, {"role": "assistant", "content": PENDING_MSG}]
    return history, "", question


def answer_in_chat(question, model_choice, method_label, use_rewriter, top_k, prompt_label, history):
    """Langkah 2: jalankan pipeline dengan pembaruan tahap dan ganti penanda proses dengan jawaban."""
    history = list(history or [])
    if not question:
        yield history, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return

    # Tahap 1: indikasi pencarian aktif
    stage_msg = "Sedang mencari artikel Klinik Hukumonline yang paling relevan…"
    if history and _msg_role(history[-1]) == "assistant" and PENDING_MSG in _msg_text(history[-1]):
        history[-1] = {"role": "assistant", "content": stage_msg}
        yield history, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()

    failed_restore = gr.update()
    try:
        result = answer(question, model_choice, method_label, use_rewriter, top_k, prompt_label)
        answer_md = result[0].get("value", "") if isinstance(result[0], dict) else str(result[0])
        src_html, info_md, table_html, n = result[1], result[2], result[3], result[4]
    except Exception as e:
        answer_md = _label("Jawaban belum bisa dibuat", "warn") + "\n\n" + html.escape(getattr(e, "message", str(e)))
        src_html, info_md, table_html, n = gr.update(), gr.update(), gr.update(), 0
        failed_restore = question  # kembalikan pertanyaan ke kotak input agar mudah dikirim ulang

    last = history[-1] if history else None
    if last is not None and _msg_role(last) == "assistant" and (_msg_text(last) in (PENDING_MSG, stage_msg)):
        history[-1] = {"role": "assistant", "content": answer_md}
    else:
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer_md}]
    yield history, src_html, info_md, table_html, n, failed_restore


def _filter_choices(query, saved):
    """Cari riwayat: cocokkan judul dan isi percakapan (huruf kecil)."""
    q = (query or "").strip().lower()
    items = saved or []
    if q:
        items = [c for c in items if q in c.get("title", "").lower()
                 or any(q in m.get("content", "").lower() for m in c.get("messages", []))]
    return items


def _hist_update(saved, query="", value=None):
    items = _filter_choices(query, saved)
    if not saved:
        info = "<p class='side-empty'>Belum ada riwayat. Percakapan tersimpan otomatis di perangkat ini.</p>"
    elif not items:
        info = "<p class='side-empty'>Tidak ada riwayat yang cocok.</p>"
    else:
        info = ""
    return gr.update(choices=_history_choices(items), value=value), info


# Buka/tutup sidebar riwayat: desktop menyembunyikan kolom, ponsel menggeser panel di atas konten
TOGGLE_SIDE_JS = """
() => {
  const s = document.querySelector('.chat-shell'); if (!s) return;
  if (window.innerWidth <= 820) {
    const opened = s.classList.toggle('side-open');
    if (opened) {
      const target = s.querySelector('.chat-side button, .chat-side input');
      if (target) target.focus();
    } else {
      const t = document.querySelector('button.side-reopen-btn');
      if (t) t.focus();
    }
  } else {
    const closed = s.classList.toggle('side-closed');
    const target = closed ? document.querySelector('button.side-reopen-btn') : document.querySelector('button.side-icon-btn');
    if (target) target.focus();
  }
}
"""
CLOSE_SIDE_MOBILE_JS = """
() => { const s = document.querySelector('.chat-shell'); if (s && window.innerWidth <= 820) s.classList.remove('side-open'); }
"""


def build_ui() -> gr.Blocks:
    default_model = rag_core.get_default_model() or MODEL_CHOICES[0]
    models = MODEL_CHOICES if default_model in MODEL_CHOICES else [default_model] + MODEL_CHOICES
    has_key = bool(rag_core.get_api_key())
    mode_html = "" if has_key else "<span class='mode-pill'>Mode cari artikel</span>"

    with gr.Blocks(title=f"{BRAND_NAME}: asisten informasi hukum", fill_width=True) as demo:
        with gr.Column(elem_classes=["shell", "is-home"]):
            # ---------------- bar atas (terintegrasi di hero pada Beranda, bilah putih pada halaman lain)
            with gr.Column(elem_classes="topbar-wrap"):
                with gr.Row(elem_classes="topbar", equal_height=False):
                    with gr.Column(scale=1, elem_classes="brand-cell"):
                        gr.HTML(BRAND_HTML, padding=False)
                    with gr.Row(elem_classes="topnav"):
                        nav = {
                            "beranda": gr.Button(NAV_LABELS["beranda"], variant="primary", elem_classes="nav-btn", scale=0),
                            "tanya": gr.Button(NAV_LABELS["tanya"], variant="secondary", elem_classes="nav-btn", scale=0),
                            "tentang": gr.Button(NAV_LABELS["tentang"], variant="secondary", elem_classes="nav-btn", scale=0),
                        }

            # ---------------- area kerja
            with gr.Column(elem_classes="workspace"):
                with gr.Tabs(elem_classes="main-tabs") as tabs:
                    # ======== Beranda (1. Dark Judicial-Slate Hero -> 2. Apa itu Asas -> 3. Topik -> 4. Soft Teal Verification -> 5. Disclaimer & Footer)
                    with gr.Tab("Beranda", id="beranda"):
                        with gr.Column(elem_classes="hero-bleed"):
                            gr.HTML('<div class="hero-bg-photo" aria-hidden="true"></div><div class="hero-bg-scrim" aria-hidden="true"></div>',
                                    padding=False, elem_classes="hero-bg-layer")
                            with gr.Row(elem_classes="hero-inner", equal_height=False):
                                with gr.Column(scale=0, elem_classes="hero-glyph-col"):
                                    gr.HTML(HERO_GLYPH_HTML, padding=False)
                                with gr.Column(scale=1, elem_classes="hero-stack-col"):
                                    gr.HTML(HERO_STACK_HTML, padding=False)
                                    with gr.Row(elem_classes="hero-ctas", equal_height=False):
                                        hero_go_btn = gr.Button("Mulai tanya hukum →", variant="primary", elem_classes="hero-cta-primary", scale=0)
                                        gr.HTML(HERO_SECONDARY_CTA_HTML, padding=False)

                        gr.HTML(APA_ITU_ASAS_HTML, padding=False)

                        gr.HTML(DATASET_METODOLOGI_HTML, padding=False)

                        with gr.Column(elem_classes="band-topics"):
                            with gr.Row(elem_classes="topics-split", equal_height=False):
                                with gr.Column(scale=5, elem_classes="topics-left"):
                                    gr.HTML(TOPICS_LEFT_HTML, padding=False)
                                    open_chat_btn = gr.Button("Buka ruang Tanya hukum →", elem_classes="open-chat-link", scale=0)
                                with gr.Column(scale=7, elem_classes="topics-list"):
                                    topic_btns = [gr.Button(text, elem_classes=["topic-row", cls]) for cls, text in TOPICS]

                        with gr.Column(elem_classes="band-close"):
                            with gr.Column(elem_classes="band-inner"):
                                gr.HTML(LEGAL_CLOSE_HTML, padding=False)

                    # ======== Tanya hukum: full-bleed edge-to-edge workspace
                    with gr.Tab("Tanya hukum", id="tanya"):
                        with gr.Column(elem_classes=["tab-inner", "tanya-inner"]):
                            with gr.Row(elem_classes="chat-shell", equal_height=False):
                                with gr.Column(scale=0, min_width=256, elem_classes="chat-side"):
                                    with gr.Row(elem_classes="side-top"):
                                        gr.HTML(SIDE_BRAND_HTML, padding=False)
                                        side_hide = gr.Button(" ", elem_classes="side-icon-btn", scale=0)
                                    new_chat = gr.Button("+ Percakapan baru", elem_classes="side-new")
                                    gr.HTML("<p class='side-label'>Riwayat percakapan</p>", padding=False)
                                    hist = gr.Radio(choices=[], value=None, show_label=False, container=False,
                                                    label="Riwayat percakapan", elem_classes="side-hist")
                                    hist_info = gr.HTML("", padding=False)
                                    del_target = gr.Textbox(show_label=False, container=False, elem_classes="del-target-box")
                                    del_trigger = gr.Button(" ", elem_classes="del-trigger-btn")

                                with gr.Column(scale=1, elem_classes=["chat-main", "is-empty"]):
                                    with gr.Row(elem_classes="chat-topbar", equal_height=False):
                                        with gr.Row(elem_classes="chat-topbar-left"):
                                            side_show = gr.Button(" ", elem_classes="side-reopen-btn", scale=0)
                                        with gr.Row(elem_classes="chat-topbar-nav"):
                                            chat_nav = {
                                                "beranda": gr.Button(NAV_LABELS["beranda"], variant="secondary", elem_classes="chat-nav-btn", scale=0),
                                                "tanya": gr.Button(NAV_LABELS["tanya"], variant="primary", elem_classes="chat-nav-btn", scale=0),
                                                "tentang": gr.Button(NAV_LABELS["tentang"], variant="secondary", elem_classes="chat-nav-btn", scale=0),
                                            }
                                    with gr.Column(elem_classes="chat-body-wrap"):
                                        gr.HTML('<div class="chat-welcome-block"><h1 class="chat-welcome-h">Ajukan pertanyaan Anda.</h1></div>', padding=False)
                                        chat = gr.Chatbot(layout="bubble", show_label=False, sanitize_html=False, elem_classes="chat-history")
                                        with gr.Row(elem_classes="askbar"):
                                            q = gr.Textbox(show_label=False, container=False, lines=1, max_lines=6, scale=1,
                                                           label="Pertanyaan hukum Anda",
                                                           placeholder="Tulis pertanyaan hukum Anda…")
                                            btn = gr.Button(" ", variant="primary", elem_classes="send-icon-btn", scale=0)
                                            stop_btn = gr.Button(" ", variant="secondary", elem_classes="stop-btn", scale=0, visible=False)
                                        src = gr.State(SOURCES_EMPTY)

                                model = gr.State(default_model)
                                method = gr.State(list(METHODS)[0])
                                rewriter = gr.State(True)
                                top_k = gr.State(3)
                                prompt = gr.State(list(PROMPTS)[0])
                                info = gr.State("")
                                detail_table = gr.State("")

                    # ======== Tentang & evaluasi (Editorial Deep-Dive)
                    with gr.Tab("Tentang & evaluasi", id="tentang"):
                        with gr.Column(elem_classes="about-tab-col"):
                            gr.HTML(TENTANG_HTML, padding=False, elem_classes="about-html-block")
                            gr.HTML(EVAL_HTML, padding=False, elem_classes="about-html-block")
                            with gr.Column(elem_classes="band-close"):
                                gr.HTML(LEGAL_CLOSE_HTML, padding=False)

        # ---------------- navigasi (3 tab + hash URL)
        nav_btns = [nav[p] for p in PAGES]

        def go(target):
            return [gr.Tabs(selected=target)] + [
                gr.update(variant="primary" if p == target else "secondary") for p in PAGES]

        nav["beranda"].click(lambda: go("beranda"), None, [tabs] + nav_btns,
                             js="() => { try { history.replaceState(null, '', '#beranda'); window.scrollTo({ top: 0, behavior: 'smooth' }); } catch(e) {} }")
        nav["tanya"].click(lambda: go("tanya"), None, [tabs] + nav_btns,
                           js="() => { try { history.replaceState(null, '', '#tanya'); window.scrollTo(0, 0); } catch(e) {} }")
        nav["tentang"].click(lambda: go("tentang"), None, [tabs] + nav_btns,
                             js="() => { try { history.replaceState(null, '', '#tentang'); window.scrollTo(0, 0); } catch(e) {} }")

        chat_nav["beranda"].click(lambda: go("beranda"), None, [tabs] + nav_btns,
                                  js="() => { try { history.replaceState(null, '', '#beranda'); window.scrollTo(0, 0); } catch(e) {} }")
        chat_nav["tanya"].click(lambda: go("tanya"), None, [tabs] + nav_btns,
                                js="() => { try { history.replaceState(null, '', '#tanya'); window.scrollTo(0, 0); } catch(e) {} }")
        chat_nav["tentang"].click(lambda: go("tentang"), None, [tabs] + nav_btns,
                                  js="() => { try { history.replaceState(null, '', '#tentang'); window.scrollTo(0, 0); } catch(e) {} }")

        # ---------------- tanya (pipeline sama: answer())
        pending = gr.State("")
        cur_id = gr.State("")
        cur_src_count = gr.State(0)
        saved = gr.BrowserState([], storage_key="chatbot_hukum_riwayat",
                                secret=os.getenv("BROWSER_STATE_SECRET", "chatbot-hukum-uas-nlp-riwayat"))
        inputs = [pending, model, method, rewriter, top_k, prompt, chat]
        outputs = [chat, src, info, detail_table, cur_src_count, q]
        busy = lambda: (gr.update(visible=False), gr.update(visible=True))
        idle = lambda: (gr.update(visible=True), gr.update(visible=False))

        def save_and_list(history, cid, s, s_html, s_cnt):
            s, cid, _ = save_chat(history, cid, s, s_html, s_cnt)
            upd, msg = _hist_update(s, "", value=cid or None)
            return s, cid, upd, msg

        gen_events = []

        def ask_chain(event):
            ev = (event.then(busy, None, [btn, stop_btn])
                  .then(add_user_turn, [q, chat], [chat, q, pending], show_progress="hidden")
                  .then(answer_in_chat, inputs, outputs, show_progress="hidden"))
            gen_events.append(ev)
            return (ev.then(idle, None, [btn, stop_btn])
                    .then(save_and_list, [chat, cur_id, saved, src, cur_src_count],
                          [saved, cur_id, hist, hist_info], show_progress="hidden"))

        ask_chain(btn.click(lambda: None, None, None))
        ask_chain(q.submit(lambda: None, None, None))

        hero_go_btn.click(lambda: go("tanya"), None, [tabs] + nav_btns,
                          js="() => { try { history.replaceState(null, '', '#tanya'); window.scrollTo(0, 0); } catch(e) {} }")
        open_chat_btn.click(lambda: go("tanya"), None, [tabs] + nav_btns,
                            js="() => { try { history.replaceState(null, '', '#tanya'); window.scrollTo(0, 0); } catch(e) {} }")
        for b, (_, text) in zip(topic_btns, TOPICS):
            ask_chain(b.click(lambda t=text: [t] + go("tanya"), None, [q, tabs] + nav_btns,
                              js="() => { try { history.replaceState(null, '', '#tanya'); window.scrollTo(0, 0); } catch(e) {} }"))

        # Batalkan proses generasi yang sedang berjalan
        def cancel_gen(history):
            history = list(history or [])
            if history and _msg_role(history[-1]) == "assistant" and ("Sedang mencari" in _msg_text(history[-1])):
                history[-1] = {"role": "assistant", "content": _label("Pencarian dibatalkan", "warn") + "\n\nAnda dapat mengirim pertanyaan lain kapan saja."}
            return history, gr.update(visible=True), gr.update(visible=False)

        stop_btn.click(cancel_gen, [chat], [chat, btn, stop_btn], cancels=gen_events)

        # sidebar riwayat ditangani langsung oleh listener JS instan di FORCE_LIGHT_JS

        def new_conversation(history, cid, s, s_html, s_cnt):
            s, _, _ = save_chat(history, cid, s, s_html, s_cnt)
            upd, msg = _hist_update(s, "", value=None)
            return s, "", upd, msg, "", [], SOURCES_EMPTY, 0, "", "<p class='refs-empty'>Belum ada detail pencarian.</p>"

        (new_chat.click(new_conversation, [chat, cur_id, saved, src, cur_src_count],
                        [saved, cur_id, hist, hist_info, q, chat, src, cur_src_count, info, detail_table],
                        show_progress="hidden")
                 .then(None, None, None, js=CLOSE_SIDE_MOBILE_JS))

        (hist.input(open_chat, [hist, saved], [chat, cur_id, src, cur_src_count], show_progress="hidden")
             .then(None, None, None, js=CLOSE_SIDE_MOBILE_JS))

        def delete_by_id(target_cid, cid, s):
            target_cid = (target_cid or "").strip()
            s = [c for c in (s or []) if c.get("id") != target_cid]
            next_cid = "" if target_cid == cid else cid
            upd, msg = _hist_update(s, "", value=next_cid or None)
            if target_cid == cid:
                return s, "", upd, msg, [], SOURCES_EMPTY, 0
            return s, next_cid, upd, msg, gr.update(), gr.update(), gr.update()

        del_trigger.click(delete_by_id, [del_target, cur_id, saved],
                          [saved, cur_id, hist, hist_info, chat, src, cur_src_count], show_progress="hidden")

        def _load_hist(s):
            print(f"[riwayat] dimuat saat halaman dibuka: {len(s or [])} percakapan", flush=True)
            return _hist_update(s, "")

        demo.load(_load_hist, [saved], [hist, hist_info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="buat link publik sementara (Gradio)")
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", 7860)))
    args = ap.parse_args()

    print("Memuat data, indeks, dan model embedding (sekali di awal)…")
    res = rag_core.load_resources()
    print(f"Siap: {len(res.docs)} dokumen, device embedding = {res.device}. "
          + ("Kunci API terdeteksi." if rag_core.get_api_key() else "Kunci API BELUM di-set: mode cari artikel saja."))
    build_ui().queue(default_concurrency_limit=2).launch(
        share=args.share, server_port=args.port, css=CSS, js=FORCE_LIGHT_JS, head=FONTS_HEAD,
        theme=gr.themes.Default(font=["Plus Jakarta Sans", "system-ui", "sans-serif"]),
    )
