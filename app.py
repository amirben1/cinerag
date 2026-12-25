"""CineRAG - Streamlit interface.

Run:  streamlit run app.py
"""
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cinerag import config  # noqa: E402
from cinerag.profile import UserProfile, profile_from_movielens  # noqa: E402
from cinerag.query_parser import TMDB_GENRES  # noqa: E402
from cinerag.recommender import Recommender  # noqa: E402
from cinerag.ui_style import CSS, GENRE_COLORS, bar, chips, esc, pill, poster, stars  # noqa: E402

st.set_page_config(page_title="CineRAG · film recommendations", page_icon="🎬", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown(CSS, unsafe_allow_html=True)

SUGGESTIONS = [
    ("🚀", "A mind-bending sci-fi film like Interstellar"),
    ("🥐", "Une comédie romantique française des années 2000"),
    ("🕵️", "A dark crime thriller from the 90s, no horror"),
    ("🎌", "Un film d'animation japonais"),
    ("🦸", "Do you know X-Men?"),
    ("🍿", "Recommend me something for tonight"),
]


# ---------------------------------------------------------------- resources
def code_version() -> float:
    """Latest modification time of the package: the cached recommender is rebuilt when the code changes."""
    return max(p.stat().st_mtime for p in (Path(__file__).parent / "src" / "cinerag").glob("*.py"))


@st.cache_resource(show_spinner="Loading the catalogue, embeddings and FAISS index…")
def get_recommender(version: float) -> Recommender:
    import importlib
    import cinerag.llm, cinerag.query_parser, cinerag.recommender  # noqa: E401
    for mod in (cinerag.query_parser, cinerag.llm, cinerag.recommender):
        importlib.reload(mod)
    return cinerag.recommender.Recommender.load()


@st.cache_data(show_spinner=False)
def get_ratings() -> pd.DataFrame | None:
    path = config.MOVIELENS_DIR / "ratings.csv"
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner="Projecting the films in 2D…")
def get_map(_emb: np.ndarray, n: int) -> np.ndarray:
    from sklearn.decomposition import PCA
    # float64: plotly sends float32 arrays in a binary form that some browsers draw wrongly
    return PCA(n_components=2, random_state=0).fit_transform(_emb).astype("float64")


rec = get_recommender(code_version())
df = rec.df

ss = st.session_state
ss.setdefault("profile", UserProfile())
ss.setdefault("messages", [])      # {"role", "content", "recs", "meta"}
ss.setdefault("last_turn", None)   # for the inspector tab
profile: UserProfile = ss.profile


# ---------------------------------------------------------------- actions
def feedback(item_id: int, positive: bool) -> None:
    title = df.at[item_id, "title"]
    if positive and item_id in profile.liked:
        profile.liked.remove(item_id)
        st.toast(f"Removed from your likes: {title}", icon="↩️")
        return
    if not positive and item_id in profile.disliked:
        profile.disliked.remove(item_id)
        st.toast(f"Removed from your dislikes: {title}", icon="↩️")
        return
    (profile.like if positive else profile.dislike)(item_id)
    st.toast(f"{'Added to your likes' if positive else 'Got it, not for you'}: {title}",
             icon="👍" if positive else "👎")


def forget(item_id: int) -> None:
    for lst in (profile.liked, profile.disliked):
        if item_id in lst:
            lst.remove(item_id)


def ask(text: str) -> None:
    ss.pending = text


def reset() -> None:
    ss.prev_request = None
    ss.profile = UserProfile()
    ss.messages = []
    ss.last_turn = None


# ---------------------------------------------------------------- components
def film_card(r, key: str, rank: int | None = None) -> None:
    state = "liked" if r.item_id in profile.liked else "disliked" if r.item_id in profile.disliked else "neutral"
    row = df.iloc[r.item_id]
    runtime = f"{int(row.runtime)} min" if pd.notna(row.runtime) and row.runtime else None
    sub = " · ".join(x for x in [str(r.year or ""), runtime, " & ".join(r.countries[:2])] if x)
    with st.container(key=f"card_{state}_{key}"):
        c_img, c_body = st.columns([1, 3.2], gap="medium")
        c_img.markdown(poster(r.title, r.year, r.genres, rank), unsafe_allow_html=True)
        with c_body:
            overview = r.overview if len(r.overview) < 230 else r.overview[:227].rsplit(" ", 1)[0] + "…"
            reasons = "".join(f'<span class="cr-reason">{esc(x)}</span>' for x in r.reasons[:3])
            st.markdown(
                f'<div class="cr-title">{esc(r.title)}</div><div class="cr-sub">{esc(sub)}</div>'
                f'{chips(r.genres)}<div>{stars(r.vote_average, r.vote_count)}</div>'
                f'<div class="cr-overview">{esc(overview)}</div>'
                f'<div style="margin-top:.45rem">{reasons}</div>', unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            b1.button("Liked" if state == "liked" else "Like", key=f"l_{key}", icon=":material/thumb_up:",
                      type="primary" if state == "liked" else "secondary", on_click=feedback,
                      args=(r.item_id, True), width="stretch")
            b2.button("Pass", key=f"d_{key}", icon=":material/thumb_down:", type="tertiary",
                      on_click=feedback, args=(r.item_id, False), width="stretch")
            with b3.popover("Why", icon=":material/insights:", width="stretch"):
                c = r.components or {}
                if c:
                    st.markdown(
                        bar("Match with your request", c.get("query_sim", 0)) +
                        bar("Match with your profile", c.get("profile_sim", 0)) +
                        bar("Rating quality", c.get("quality", 0)) +
                        bar("Genre bonus", c.get("genre_bonus", 0), 0.15), unsafe_allow_html=True)
                    st.caption(f"Final score {r.score:.3f} = 0.45·request + 0.35·profile + 0.20·quality + bonus "
                               "(weights move to the profile for vague requests).")
                else:
                    st.caption("The film you asked about, shown directly from the catalogue.")
                if row.keywords:
                    st.markdown("**Keywords:** " + ", ".join(row.keywords[:10]))


def meta_pills(meta: dict) -> str:
    if not meta:
        return ""
    out = []
    if meta.get("filters") and meta["filters"] != "no explicit filter" and meta.get("has_recs", True):
        out.append(pill(f"🎯 {esc(meta['filters'])}", "accent"))
    g = meta.get("grounding") or {}
    if g.get("cited"):
        kind = "ok" if g.get("grounded") == g.get("cited") else "bad"
        out.append(pill(f"✓ {g['grounded']}/{g['cited']} citations from the catalogue", kind))
    out.append(pill("✨ Groq LLM" if meta.get("llm") else "⚙️ template answer", "" if meta.get("llm") else "warn"))
    out.append(pill(f"⏱ {meta.get('latency', 0)}s"))
    if meta.get("error"):
        out.append(pill(f"⚠️ {esc(meta['error'][:120])}", "bad"))
    return f'<div class="cr-meta">{"".join(out)}</div>'


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="cr-brand">Cine<span>RAG</span></div>', unsafe_allow_html=True)
    st.caption("Explainable film recommendations · RAG + LLM")

    s1, s2 = st.columns(2)
    s1.markdown(f'<div class="cr-stat"><b>{len(profile.liked)}</b><span>liked</span></div>', unsafe_allow_html=True)
    s2.markdown(f'<div class="cr-stat"><b>{len(profile.disliked)}</b><span>disliked</span></div>',
                unsafe_allow_html=True)

    st.markdown('<div class="cr-side-h">Add films you know</div>', unsafe_allow_html=True)
    query = st.text_input("Search a title", placeholder="Search a title, e.g. Inception",
                          label_visibility="collapsed")
    if query:
        hits = rec.search_titles(query, 6)
        if hits.empty:
            st.caption("No film with that title in the catalogue.")
        for _, row in hits.iterrows():
            c1, c2, c3 = st.columns([5, 1, 1], vertical_alignment="center")
            c1.markdown(f"<span style='font-size:.85rem'>{esc(row.title)} "
                        f"<span style='color:#7C8291'>{esc(row.year)}</span></span>", unsafe_allow_html=True)
            c2.button("", key=f"sl{row.item_id}", icon=":material/thumb_up:", type="tertiary",
                      on_click=feedback, args=(row.item_id, True), help="I liked it")
            c3.button("", key=f"sd{row.item_id}", icon=":material/thumb_down:", type="tertiary",
                      on_click=feedback, args=(row.item_id, False), help="I didn't like it")

    st.markdown('<div class="cr-side-h">Genres</div>', unsafe_allow_html=True)
    genres_options = [g for g in TMDB_GENRES if g not in ("Foreign", "TV Movie")]
    profile.liked_genres = st.multiselect("Genres I like", genres_options, default=profile.liked_genres,
                                          placeholder="Genres I like")
    profile.disliked_genres = st.multiselect("Genres to avoid", genres_options, default=profile.disliked_genres,
                                             placeholder="Genres to avoid")

    ratings = get_ratings()
    if ratings is not None:
        st.markdown('<div class="cr-side-h">Demo</div>', unsafe_allow_html=True)
        with st.expander("Load a real MovieLens history", icon=":material/person_search:"):
            uid = st.number_input("MovieLens user id", min_value=1, max_value=int(ratings.userId.max()), value=1)
            if st.button("Load this history", width="stretch"):
                ss.profile = profile_from_movielens(int(uid), ratings, df)
                st.rerun()

    st.markdown('<div class="cr-side-h">Settings</div>', unsafe_allow_html=True)
    with st.expander("Language model", icon=":material/tune:"):
        if rec.llm.available:
            if "groq_models" not in ss:
                ss.groq_models = rec.llm.list_models()
            models = ss.groq_models
            if models:
                if rec.llm.model not in models:
                    rec.llm.pick_model()
                rec.llm.model = st.selectbox("Groq model", models,
                                             index=models.index(rec.llm.model) if rec.llm.model in models else 0)
        else:
            st.caption("No GROQ_API_KEY in .env: answers use templates.")
        if st.button("Test connection", icon=":material/wifi_tethering:", width="stretch"):
            ok, info = rec.llm.check()
            (st.success if ok else st.error)(info)
    st.button("Reset profile and chat", icon=":material/restart_alt:", on_click=reset, width="stretch",
              type="tertiary")


# ---------------------------------------------------------------- header
llm_pill = pill(f"✨ {esc(rec.llm.model.split('/')[-1])}", "ok") if rec.llm.available else pill("⚙️ offline mode", "warn")
st.markdown(
    f'<div class="cr-hero"><div><h1>What are we <span>watching</span> tonight?</h1>'
    f'<p>Ask in French or English. Every suggestion comes from the catalogue and explains itself.</p></div>'
    f'<div class="cr-pills">{pill(f"🎞️ {len(df):,} films", "")}{llm_pill}'
    f'{pill(f"👤 {len(profile.liked)} likes", "accent")}</div></div>', unsafe_allow_html=True)

VIEWS = [":material/forum: Chat", ":material/person: My profile", ":material/scatter_plot: Film map",
         ":material/account_tree: How it works"]
view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="view", label_visibility="collapsed") or VIEWS[0]

# ---------------------------------------------------------------- chat
if view == VIEWS[0]:
    if not ss.messages:
        st.markdown('<div class="cr-empty"><div class="big">🎬 Your film concierge</div>'
                    '<p>Describe a mood, a genre, a decade or a film you loved. Like or dislike the suggestions '
                    'and the next ones adapt to you.</p></div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (icon, text) in enumerate(SUGGESTIONS):
            cols[i % 3].button(f"{icon}  {text}", key=f"sugg_{i}", on_click=ask, args=(text,))

    for m_idx, msg in enumerate(ss.messages):
        avatar = ":material/person:" if msg["role"] == "user" else ":material/movie:"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            recs = msg.get("recs") or []
            if recs:
                st.write("")
                grid = st.columns(2, gap="medium")
                for j, r in enumerate(recs):
                    with grid[j % 2]:
                        film_card(r, key=f"{m_idx}_{r.item_id}", rank=j + 1)
            if msg.get("meta"):
                st.markdown(meta_pills(msg["meta"]), unsafe_allow_html=True)

    prompt = st.chat_input("Describe what you feel like watching…")
    prompt = prompt or ss.pop("pending", None)
    if prompt:
        ss.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(prompt)
        with st.chat_message("assistant", avatar=":material/movie:"):
            with st.spinner("Searching the catalogue and writing the explanations…"):
                history = [{"role": m["role"], "content": m["content"]} for m in ss.messages[:-1]]
                resp = rec.chat(prompt, profile, history=history, prev=ss.get("prev_request"))
        meta = {"filters": resp.intent.describe(), "has_recs": bool(resp.recommendations),
                "grounding": resp.grounding, "llm": resp.used_llm,
                "latency": resp.latency_s, "error": resp.llm_error}
        ss.messages.append({"role": "assistant", "content": resp.answer, "recs": resp.recommendations, "meta": meta})
        if resp.recommendations and resp.intent.kind == "recommend":
            ss.prev_request = {"intent": resp.intent, "shown": [r.item_id for r in resp.recommendations]}
        ss.last_turn = {"message": prompt, "intent": asdict(resp.intent), "recs": resp.recommendations,
                        "context": rec.build_context(resp.recommendations), "meta": meta}
        st.rerun()

# ---------------------------------------------------------------- profile
if view == VIEWS[1]:
    if profile.is_empty:
        st.markdown('<div class="cr-empty"><div class="big">👤 No profile yet</div>'
                    '<p>Like films in the chat, search titles in the sidebar, or load a real MovieLens '
                    'history to see your taste profile here.</p></div>', unsafe_allow_html=True)
    else:
        top = profile.top_genres(df, 1)
        stats = [(len(profile.liked), "films liked"), (len(profile.disliked), "films disliked"),
                 (top[0] if top else "—", "favourite genre")]
        for col, (v, label) in zip(st.columns(3), stats):
            col.markdown(f'<div class="cr-stat"><b>{esc(v)}</b><span>{label}</span></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(f"<div class='cr-overview' style='font-size:.95rem'>{esc(profile.summary(df))}</div>",
                    unsafe_allow_html=True)

        rows = [(g, 1) for i in profile.liked for g in df.at[i, "genres"]] + \
               [(g, -1) for i in profile.disliked for g in df.at[i, "genres"]]
        if rows:
            gdf = pd.DataFrame(rows, columns=["genre", "vote"]).groupby("genre")["vote"].sum().sort_values()
            fig = go.Figure(go.Bar(x=gdf.values, y=gdf.index, orientation="h",
                                   marker_color=["#22C55E" if v > 0 else "#E5484D" for v in gdf.values]))
            fig.update_layout(title="Genres: likes minus dislikes", height=max(260, 28 * len(gdf)),
                              template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              margin=dict(l=10, r=10, t=40, b=10), font=dict(family="Inter"))
            st.plotly_chart(fig, width="stretch")

        for label, ids, icon in (("Liked", profile.liked, "👍"), ("Disliked", profile.disliked, "👎")):
            if ids:
                st.markdown(f"#### {icon} {label}")
                cols = st.columns(3)
                for n, i in enumerate(reversed(ids[-30:])):
                    with cols[n % 3]:
                        c1, c2 = st.columns([5, 1], vertical_alignment="center")
                        c1.markdown(f"<div class='cr-mini'><span>{esc(df.at[i, 'title'])}</span>"
                                    f"<span style='color:#7C8291'>{esc(df.at[i, 'year'])}</span></div>",
                                    unsafe_allow_html=True)
                        c2.button("", key=f"rm_{label}_{i}", icon=":material/close:", type="tertiary",
                                  on_click=forget, args=(i,), help="Remove")

# ---------------------------------------------------------------- map
if view == VIEWS[2]:
    st.markdown("#### The catalogue as a map")
    st.caption("Each dot is a film, placed by its embedding (PCA to 2D): films that are close in meaning are "
               "close on the map. Your likes, dislikes and the latest suggestions are highlighted.")
    xy = get_map(rec.emb, len(df))
    last_recs = next((m["recs"] for m in reversed(ss.messages) if m.get("recs")), [])
    status = np.array(["catalogue"] * len(df), dtype=object)
    status[[r.item_id for r in last_recs]] = "suggested"
    status[profile.liked] = "liked"
    status[profile.disliked] = "disliked"
    mdf = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "title": df["title"], "year": df["year"].astype(str),
                        "status": status, "genre": df["genres"].apply(lambda g: g[0] if g else "n/a")})
    color_by = st.segmented_control("Colour by", ["Genre", "My activity"], default="Genre")
    if color_by == "My activity":
        cmap = {"catalogue": "#3A3F4D", "suggested": "#F5B041", "liked": "#22C55E", "disliked": "#E5484D"}
        mdf["size"] = np.where(mdf["status"] == "catalogue", 4, 12)
        mdf = mdf.sort_values("status", key=lambda s: s != "catalogue")
        fig = px.scatter(mdf, x="x", y="y", color="status", color_discrete_map=cmap, size="size", size_max=12,
                         hover_name="title", hover_data={"year": True, "x": False, "y": False, "size": False})
    else:
        cmap = {g: c[0] for g, c in GENRE_COLORS.items()}
        fig = px.scatter(mdf, x="x", y="y", color="genre", color_discrete_map=cmap, opacity=0.75,
                         hover_name="title", hover_data={"year": True, "x": False, "y": False})
        fig.update_traces(marker=dict(size=5))
    fig.update_layout(height=620, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=10, b=0), legend_title_text="",
                      font=dict(family="Inter"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- how it works
if view == VIEWS[3]:
    st.markdown("#### The pipeline behind each answer")
    steps = [("1", "Understand", "Rules (FR/EN) + LLM extract genres, years, country, reference films"),
             ("2", "Embed", "Request text, pulled toward the reference films, becomes a vector"),
             ("3", "Retrieve", "FAISS returns the 200 closest films out of the catalogue"),
             ("4", "Filter", "Genre, years, country, already-seen films, genres you avoid"),
             ("5", "Score", "0.45·request + 0.35·profile + 0.20·rating quality + genre bonus"),
             ("6", "Generate", "The LLM explains the top 5 and may only cite those films [#id]"),
             ("7", "Verify", "Every citation is checked against the retrieved films"),
             ("8", "Learn", "Your 👍 / 👎 move the profile vector: likes − 0.3·dislikes")]
    st.markdown('<div class="cr-steps">' + "".join(
        f'<div class="cr-step"><div class="n">{n}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for n, t, d in steps) + "</div>", unsafe_allow_html=True)

    lt = ss.last_turn
    st.markdown("#### Inspect the last request")
    if not lt:
        st.caption("Send a message in the chat to see what the system understood, retrieved and sent to the LLM.")
    else:
        st.markdown(f"**Message:** {esc(lt['message'])}")
        it = lt["intent"]
        g = lt["meta"].get("grounding") or {}
        stats = [(it.get("kind", "recommend"), "request type"), (it.get("language", "en").upper(), "language"),
                 (len(lt["recs"]), "films retrieved"), (f"{g.get('grounded', 0)}/{g.get('cited', 0)}", "grounded citations")]
        for col, (v, label) in zip(st.columns(4), stats):
            col.markdown(f'<div class="cr-stat"><b>{esc(v)}</b><span>{label}</span></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("**Understood filters**")
        st.json({k: it[k] for k in ("genres", "exclude_genres", "year_min", "year_max", "countries",
                                    "reference_titles") if it.get(k)} or {"filters": "none"})
        if lt["recs"]:
            st.markdown("**Ranking**")
            st.dataframe(pd.DataFrame([{"film": f"{r.title} ({r.year})", "score": r.score,
                                        **{k: v for k, v in (r.components or {}).items()}} for r in lt["recs"]]),
                         hide_index=True, width="stretch")
            with st.expander("Context sent to the LLM (the retrieved passages)", icon=":material/description:"):
                st.code(lt["context"], language="text", wrap_lines=True)
