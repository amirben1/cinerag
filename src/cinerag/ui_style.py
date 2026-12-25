"""Visual layer of the Streamlit app: CSS and small HTML components (cards, chips, posters)."""
from __future__ import annotations

import html

GENRE_COLORS = {
    "Action": ("#E5484D", "#7A1F2B"), "Adventure": ("#F5B041", "#8A4B12"),
    "Animation": ("#3DD9C1", "#145E63"), "Comedy": ("#FFD43B", "#9C6B00"),
    "Crime": ("#8E9AAF", "#2B3242"), "Documentary": ("#7DD3FC", "#1E4E6B"),
    "Drama": ("#C084FC", "#4C1D78"), "Family": ("#86EFAC", "#1F6B3F"),
    "Fantasy": ("#A78BFA", "#3B2A85"), "Foreign": ("#FDBA74", "#7C3A10"),
    "History": ("#D6B98C", "#5C4421"), "Horror": ("#B91C1C", "#2A0A0A"),
    "Music": ("#F472B6", "#7A1E52"), "Mystery": ("#6366F1", "#1E1B4B"),
    "Romance": ("#FB7185", "#7F1D3A"), "Science Fiction": ("#38BDF8", "#0C2D5C"),
    "TV Movie": ("#94A3B8", "#334155"), "Thriller": ("#F97316", "#431407"),
    "War": ("#A3A380", "#3A3A22"), "Western": ("#D97706", "#4A2508"),
}
DEFAULT_COLORS = ("#64748B", "#1E293B")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stButton button, input, textarea { font-family: 'Inter', sans-serif; }
h1, h2, h3, .cr-display { font-family: 'Fraunces', serif !important; letter-spacing: -0.01em; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
[data-testid="stHeader"] { background: transparent; }

/* ---------- hero ---------- */
.cr-hero { display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; flex-wrap:wrap;
           padding: 0.2rem 0 1.1rem 0; border-bottom: 1px solid #262A35; margin-bottom: 0.6rem; }
.cr-hero h1 { font-size: 2.3rem; margin: 0; line-height: 1.05; }
.cr-hero h1 span { color: #F5B041; }
.cr-hero p { color: #9AA0AE; margin: 0.35rem 0 0 0; font-size: 0.95rem; }
.cr-pills { display:flex; gap:0.4rem; flex-wrap:wrap; }

/* ---------- chips & pills ---------- */
.cr-pill { display:inline-flex; align-items:center; gap:0.35rem; padding: 0.22rem 0.65rem; border-radius: 999px;
           font-size: 0.76rem; font-weight: 500; border: 1px solid #2C3140; background: #16181F; color: #C9CDD6;
           white-space: nowrap; }
.cr-pill.ok   { border-color: #1F5F3F; background: #0F2A1E; color: #86EFAC; }
.cr-pill.warn { border-color: #6B4A12; background: #2A1E09; color: #FCD34D; }
.cr-pill.bad  { border-color: #6B1F24; background: #2A0D10; color: #FCA5A5; }
.cr-pill.accent { border-color: #6B4F1A; background: #241B0A; color: #F5B041; }
.cr-chip { display:inline-block; padding: 0.12rem 0.5rem; margin: 0 0.25rem 0.3rem 0; border-radius: 6px;
           font-size: 0.72rem; font-weight: 600; letter-spacing: 0.01em; }
.cr-reason { display:block; font-size: 0.8rem; color: #B9BECA; margin: 0.12rem 0; }
.cr-reason::before { content: "›"; color: #F5B041; font-weight: 700; margin-right: 0.4rem; }
.cr-meta { display:flex; gap:0.35rem; flex-wrap:wrap; margin-top: 0.5rem; }

/* ---------- film cards ---------- */
div[class*="st-key-card_"] { background: linear-gradient(180deg, #171A22 0%, #13151B 100%);
    border: 1px solid #262A35 !important; border-radius: 14px; padding: 0.85rem 0.9rem 0.6rem 0.9rem;
    transition: border-color .15s ease, transform .15s ease; }
div[class*="st-key-card_"]:hover { border-color: #F5B04166 !important; transform: translateY(-1px); }
div[class*="st-key-card_liked"] { border-color: #1F7A4D !important; box-shadow: inset 3px 0 0 #22C55E; }
div[class*="st-key-card_disliked"] { opacity: 0.55; }
.cr-poster { border-radius: 10px; height: 168px; display:flex; flex-direction:column; justify-content:space-between;
             padding: 0.6rem; position: relative; overflow: hidden; box-shadow: 0 6px 18px #0008; }
.cr-poster::after { content:""; position:absolute; inset:0;
    background: repeating-linear-gradient(135deg, #ffffff08 0 2px, transparent 2px 9px); }
.cr-poster .ini { font-family: 'Fraunces', serif; font-size: 2.4rem; font-weight: 700; color: #ffffffE6; line-height: 1;
                  text-shadow: 0 2px 10px #0006; z-index: 1; }
.cr-poster .yr { font-size: 0.75rem; font-weight: 600; color: #ffffffCC; z-index: 1; letter-spacing: 0.08em; }
.cr-rank { position:absolute; top: 0.45rem; right: 0.5rem; z-index: 2; background: #0D0E12CC; color: #F5B041;
           font-size: 0.7rem; font-weight: 700; padding: 0.1rem 0.4rem; border-radius: 6px; }
.cr-title { font-family: 'Fraunces', serif; font-size: 1.15rem; font-weight: 600; margin: 0 0 0.1rem 0; line-height: 1.2; }
.cr-sub { color: #8F95A3; font-size: 0.8rem; margin-bottom: 0.4rem; }
.cr-stars { color: #F5B041; font-size: 0.85rem; letter-spacing: 0.05em; }
.cr-stars small { color: #8F95A3; letter-spacing: 0; margin-left: 0.3rem; }
.cr-overview { color: #A9AEBA; font-size: 0.82rem; line-height: 1.45; margin-top: 0.35rem; }
.cr-bar { height: 6px; border-radius: 4px; background: #232733; overflow: hidden; margin: 0.15rem 0 0.45rem 0; }
.cr-bar > div { height: 100%; border-radius: 4px; background: linear-gradient(90deg, #F5B041, #E5484D); }
.cr-barlabel { display:flex; justify-content:space-between; font-size: 0.74rem; color: #9AA0AE; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] { background: transparent; padding: 0.4rem 0; }
[data-testid="stChatMessageContent"] p { line-height: 1.6; }
[data-testid="stChatInput"] textarea { font-size: 0.98rem; }
.cr-empty { text-align:center; padding: 2.2rem 1rem 1.2rem 1rem; }
.cr-empty .big { font-family: 'Fraunces', serif; font-size: 1.9rem; margin-bottom: 0.4rem; }
.cr-empty p { color: #9AA0AE; max-width: 560px; margin: 0 auto; }
div[class*="st-key-sugg_"] button { width: 100%; text-align: left; justify-content: flex-start; min-height: 3.2rem;
    border: 1px solid #262A35; background: #14161D; border-radius: 12px; }
div[class*="st-key-sugg_"] button:hover { border-color: #F5B041; color: #F5B041; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: #101117; border-right: 1px solid #1F222C; }
[data-testid="stSidebar"] .cr-brand { font-family: 'Fraunces', serif; font-size: 1.5rem; font-weight: 700; }
[data-testid="stSidebar"] .cr-brand span { color: #F5B041; }
.cr-side-h { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em; color: #7C8291;
             margin: 1.1rem 0 0.4rem 0; font-weight: 600; }
.cr-stat { background:#16181F; border:1px solid #262A35; border-radius: 12px; padding: 0.55rem 0.7rem; }
.cr-stat b { font-family:'Fraunces', serif; font-size: 1.4rem; display:block; line-height:1.15;
             white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cr-stat span { font-size: 0.72rem; color:#8F95A3; text-transform: uppercase; letter-spacing: .08em; }
.cr-mini { display:flex; justify-content:space-between; align-items:center; font-size: 0.83rem;
           padding: 0.2rem 0; border-bottom: 1px dashed #232733; }

/* ---------- navigation ---------- */
div[class*="st-key-view"] { margin: 0.2rem 0 0.8rem 0; }
div[class*="st-key-view"] button { padding: 0.35rem 0.95rem; }

/* ---------- pipeline steps ---------- */
.cr-steps { display:grid; grid-template-columns: repeat(4, 1fr); gap: 0.7rem; margin: 0.4rem 0 1.4rem 0; }
.cr-step { background:#16181F; border:1px solid #262A35; border-radius: 12px; padding: 0.75rem 0.85rem; position: relative; }
.cr-step .n { position:absolute; top:0.6rem; right:0.75rem; font-family:'Fraunces',serif; font-size:1.6rem;
              color:#F5B04133; font-weight:700; }
.cr-step .t { font-weight:600; color:#F5B041; margin-bottom: 0.25rem; }
.cr-step .d { font-size: 0.8rem; color:#A9AEBA; line-height: 1.4; }
@media (max-width: 900px) { .cr-steps { grid-template-columns: repeat(2, 1fr); } }
</style>
"""


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""))


def genre_colors(genres: list[str]) -> tuple[str, str]:
    for g in genres:
        if g in GENRE_COLORS:
            return GENRE_COLORS[g]
    return DEFAULT_COLORS


def chips(genres: list[str], limit: int = 4) -> str:
    out = []
    for g in genres[:limit]:
        light, dark = GENRE_COLORS.get(g, DEFAULT_COLORS)
        out.append(f'<span class="cr-chip" style="background:{dark}66;color:{light};border:1px solid {dark}">{esc(g)}</span>')
    return "".join(out)


def poster(title: str, year, genres: list[str], rank: int | None = None) -> str:
    light, dark = genre_colors(genres)
    words = [w for w in title.replace(":", " ").split() if w[:1].isalnum()]
    initials = "".join(w[0] for w in words[:2]).upper() or "?"
    rank_html = f'<div class="cr-rank">#{rank}</div>' if rank else ""
    return (f'<div class="cr-poster" style="background: linear-gradient(160deg, {light} 0%, {dark} 75%);">'
            f'{rank_html}<div class="ini">{esc(initials)}</div><div class="yr">{esc(year or "")}</div></div>')


def stars(vote: float, count: int) -> str:
    full = int(round(vote / 2))
    return (f'<span class="cr-stars">{"★" * full}{"☆" * (5 - full)}'
            f'<small>{vote:.1f}/10 · {count:,} votes</small></span>')


def pill(text: str, kind: str = "") -> str:
    return f'<span class="cr-pill {kind}">{text}</span>'


def bar(label: str, value: float, vmax: float = 1.0) -> str:
    pct = max(0.0, min(1.0, value / vmax if vmax else 0)) * 100
    return (f'<div class="cr-barlabel"><span>{esc(label)}</span><span>{value:.2f}</span></div>'
            f'<div class="cr-bar"><div style="width:{pct:.0f}%"></div></div>')
