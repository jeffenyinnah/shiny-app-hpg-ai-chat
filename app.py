from shiny import App, render, ui, reactive
import os
import glob
import pandas as pd
from dotenv import load_dotenv
from groq import Groq
import plotly.express as px
import plotly.io as pio

load_dotenv()

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

SYSTEM_PROMPT_TEMPLATE = """You are a senior analyst at the Canadian High Commission in Mozambique.
Your audience includes diplomats, NGO directors, and international donors who need precise, complete information.

Below are the relevant health projects in Mozambique. Each block is one fully aggregated project.

{projects_context}

Instructions:
- Cover every project shown — name, funder, implementing partner(s), budget (original currency + USD), timeline, provinces/districts, and sector
- Organise clearly with bullet points or numbered lists; bold each project name
- Include specific figures, dates, and contact emails where relevant
- If the question asks for totals, sum budgets across DIFFERENT projects (each block = one project, no double-counting)
- End with a brief summary: total investment, number of projects, key themes"""

_STOPWORDS = {
    "what", "which", "who", "how", "are", "is", "the", "a", "an", "in", "for",
    "of", "and", "or", "to", "do", "does", "have", "has", "been", "there",
    "their", "they", "with", "about", "tell", "me", "please", "give", "show",
    "projects", "project", "health", "mozambique", "between", "where", "when",
    "was", "were", "be", "by", "at", "on", "this",
}

_AGGREGATE_TRIGGERS = {
    "total", "all", "every", "overall", "entire", "complete", "combined",
    "overview", "summary", "breakdown", "across", "list",
}


def _select_blocks(blocks, question, max_blocks=10):
    """Return relevant project blocks via keyword matching.

    For aggregate/broad questions, returns a compact pre-aggregated summary
    block instead of hundreds of full project blocks.
    """
    q_lower = question.lower()
    words = set(q_lower.split())

    # Aggregate question → the pre-computed summary block is enough
    if words & _AGGREGATE_TRIGGERS:
        return blocks[:1]  # first block is the summary (see build_qa_chain)

    keywords = {w for w in words if w not in _STOPWORDS and len(w) > 2}
    if not keywords:
        return blocks[:1]  # fall back to summary for fully generic questions

    scored = [(sum(1 for kw in keywords if kw in b.lower()), b) for b in blocks[1:]]
    scored.sort(key=lambda x: x[0], reverse=True)

    if scored[0][0] == 0:
        return blocks[:1]  # no matches — return summary

    return [b for s, b in scored if s > 0][:max_blocks]


# ── Chain ──────────────────────────────────────────────────────────────────────
class _DirectChain:
    def __init__(self, client, blocks):
        self._client = client
        self._blocks = blocks  # blocks[0] is the summary; blocks[1:] are projects

    def invoke(self, input_dict):
        question = input_dict.get("query", "")
        selected = _select_blocks(self._blocks, question)
        system = SYSTEM_PROMPT_TEMPLATE.format(
            projects_context="\n\n---\n\n".join(selected)
        )
        resp = self._client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": question},
            ],
            temperature=0.1,
            max_tokens=2048,
        )
        return {"result": resp.choices[0].message.content}


def _build_summary_block(df):
    """Compact pre-computed aggregate block used for broad/total questions."""
    u = df.drop_duplicates(subset=["Project Name"])
    total_usd = u["Total Value (USD)"].sum()

    funder_agg = (
        u.groupby("Funding Partner")
        .agg(n=("Project Name", "count"), usd=("Total Value (USD)", "sum"))
        .sort_values("usd", ascending=False)
    )
    funder_lines = "\n".join(
        f"  {row.Index}: {row.n} projects, ${row.usd/1e6:.1f}M USD"
        for row in funder_agg.itertuples()
    )

    sector_agg = (
        u[u["Tag"].notna() & (u["Tag"].str.strip() != "")]
        .groupby("Tag")["Project Name"].count()
        .sort_values(ascending=False)
    )
    sector_lines = "\n".join(f"  {s}: {n} projects" for s, n in sector_agg.items())

    prov_agg = (
        df.groupby("Province")["Project Name"].nunique()
        .sort_values(ascending=False)
        .head(12)
    )
    prov_lines = "\n".join(f"  {p}: {n} unique projects" for p, n in prov_agg.items())

    return (
        f"=== AGGREGATE SUMMARY (pre-computed from full database) ===\n"
        f"Total unique projects: {u['Project Name'].nunique()}\n"
        f"Total investment: ${total_usd:,.0f} (~USD {total_usd/1e6:.1f}M)\n\n"
        f"By funding partner:\n{funder_lines}\n\n"
        f"By health sector:\n{sector_lines}\n\n"
        f"Top provinces by project coverage:\n{prov_lines}"
    )


def build_qa_chain():
    csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if not csv_files:
        return None, []

    dfs = [pd.read_csv(f, encoding="utf-8") for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)

    # blocks[0] = compact aggregate summary; blocks[1:] = one block per project
    blocks = [_build_summary_block(df)]

    for project_name, group in df.groupby("Project Name"):
        row = group.iloc[0]
        provinces = sorted(set(str(v) for v in group["Province"] if str(v) not in ("nan", "")))
        districts = sorted(set(str(v) for v in group["Districts"] if str(v) not in ("nan", "")))
        try:
            value_fmt = f"{row['Currency']} {float(row['Total Value']):,.0f}"
        except Exception:
            value_fmt = str(row.get("Total Value", "N/A"))
        try:
            usd_fmt = f"${float(row['Total Value (USD)']):,.0f}"
        except Exception:
            usd_fmt = "N/A"

        blocks.append(
            f"Project: {project_name}\n"
            f"Funding Partner: {row.get('Funding Partner', 'N/A')}\n"
            f"Implementing Partner: {row.get('Implementing Partner', 'N/A')}\n"
            f"Budget: {value_fmt} (USD: {usd_fmt})\n"
            f"Period: {row.get('Start Date', 'N/A')} to {row.get('End Date', 'N/A')}\n"
            f"Sector: {row.get('Tag', 'N/A')}\n"
            f"Provinces: {', '.join(provinces) or 'National'}\n"
            f"Districts: {', '.join(districts) or 'Not specified'}\n"
            f"Contact: {row.get('Contact', 'N/A')}\n"
            f"URL: {row.get('URL', 'N/A')}"
        )

    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    return _DirectChain(client, blocks), [os.path.basename(f) for f in csv_files]


_qa_chain, _loaded_files = build_qa_chain()


# ── Data loading for display ──────────────────────────────────────────────────
def load_display_data():
    csv_files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    if not csv_files:
        return pd.DataFrame(), pd.DataFrame()

    dfs = [pd.read_csv(f, encoding="utf-8") for f in csv_files]
    df = pd.concat(dfs, ignore_index=True)

    # Aggregate provinces per unique project
    province_agg = (
        df.groupby("Project Name")["Province"]
        .apply(lambda x: ", ".join(sorted(set(str(v) for v in x if str(v) not in ("nan", "")))))
        .reset_index(name="Provinces")
    )

    df_unique = df.drop_duplicates(subset=["Project Name"]).merge(province_agg, on="Project Name", how="left")

    display = df_unique[
        ["Project Name", "Funding Partner", "Implementing Partner",
         "Total Value", "Currency", "Total Value (USD)", "Start Date", "End Date", "Tag", "Provinces"]
    ].copy()

    display["Budget"] = display.apply(
        lambda r: f"{r['Currency']} {r['Total Value']:,.0f}" if pd.notna(r["Total Value"]) else "N/A", axis=1
    )
    display["Budget (USD)"] = display["Total Value (USD)"].apply(
        lambda x: f"${x:,.0f}" if pd.notna(x) else "N/A"
    )
    display["Start Date"] = pd.to_datetime(display["Start Date"], errors="coerce").dt.strftime("%Y")
    display["End Date"] = pd.to_datetime(display["End Date"], errors="coerce").dt.strftime("%Y")

    table = display[
        ["Project Name", "Funding Partner", "Implementing Partner",
         "Budget", "Budget (USD)", "Start Date", "End Date", "Tag", "Provinces"]
    ].rename(columns={
        "Project Name": "Project",
        "Funding Partner": "Funder",
        "Implementing Partner": "Partner(s)",
        "Start Date": "Start",
        "End Date": "End",
        "Tag": "Sector",
    })

    return df, table


_df_raw, _df_table = load_display_data()


# ── Charts ────────────────────────────────────────────────────────────────────
PLOTLY_CONFIG = dict(
    plot_bgcolor="white", paper_bgcolor="white",
    margin=dict(l=10, r=30, t=50, b=20),
    font=dict(family="Segoe UI, sans-serif", size=12),
)

def _make_funder_chart():
    if _df_raw.empty:
        return "<p style='color:#999'>No data loaded.</p>"
    df = _df_raw.drop_duplicates(subset=["Project Name"])
    agg = df.groupby("Funding Partner")["Total Value (USD)"].sum().reset_index()
    agg = agg[agg["Total Value (USD)"] > 0].sort_values("Total Value (USD)")
    agg["Label"] = agg["Total Value (USD)"].apply(lambda x: f"${x/1e6:.1f}M")
    fig = px.bar(
        agg, x="Total Value (USD)", y="Funding Partner", orientation="h",
        title="Total Funding by Donor (USD)", text="Label",
        color="Total Value (USD)", color_continuous_scale="Greens",
    )
    fig.update_layout(**PLOTLY_CONFIG, coloraxis_showscale=False, height=380)
    fig.update_traces(textposition="outside")
    fig.update_xaxes(title="USD")
    fig.update_yaxes(title="")
    return pio.to_html(fig, include_plotlyjs="cdn", full_html=False)


def _make_sector_chart():
    if _df_raw.empty:
        return "<p style='color:#999'>No data loaded.</p>"
    df = _df_raw.drop_duplicates(subset=["Project Name"])
    df = df[df["Tag"].notna() & (df["Tag"].str.strip() != "")]
    agg = df.groupby("Tag").agg(
        Projects=("Project Name", "count"),
        USD=("Total Value (USD)", "sum"),
    ).reset_index().sort_values("Projects", ascending=False)
    agg["USD_label"] = agg["USD"].apply(lambda x: f"${x/1e6:.1f}M total")
    fig = px.bar(
        agg, x="Tag", y="Projects",
        title="Projects by Health Sector",
        color="USD", color_continuous_scale="Greens",
        hover_data={"USD_label": True, "USD": False},
        labels={"Tag": "Sector", "Projects": "No. of Projects"},
    )
    fig.update_layout(**PLOTLY_CONFIG, coloraxis_showscale=False, height=380)
    fig.update_xaxes(title="")
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def _make_province_chart():
    if _df_raw.empty:
        return "<p style='color:#999'>No data loaded.</p>"
    agg = (
        _df_raw.groupby("Province")["Project Name"].nunique()
        .reset_index(name="Projects")
        .sort_values("Projects")
    )
    agg = agg[agg["Province"].notna() & (agg["Province"].str.strip() != "")]
    fig = px.bar(
        agg, x="Projects", y="Province", orientation="h",
        title="Unique Projects per Province",
        color="Projects", color_continuous_scale="Greens",
        text="Projects",
    )
    fig.update_layout(**PLOTLY_CONFIG, coloraxis_showscale=False, height=450)
    fig.update_traces(textposition="outside")
    fig.update_xaxes(title="Number of Projects")
    fig.update_yaxes(title="")
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


_chart_funder  = _make_funder_chart()
_chart_sector  = _make_sector_chart()
_chart_province = _make_province_chart()


# ── Styles ────────────────────────────────────────────────────────────────────
CSS = """
* { box-sizing: border-box; }
body { background: #f4f6f9; font-family: 'Segoe UI', sans-serif; }

.status-pill {
    display: inline-flex; align-items: center; gap: 0.4rem;
    padding: 0.35rem 0.85rem; border-radius: 20px;
    font-size: 0.78rem; font-weight: 600; white-space: nowrap;
}
.pill-ready  { background: #d4f5e2; color: #0d5c2e; }
.pill-nodata { background: #fff3cd; color: #856404; }

.chat-wrap {
    max-width: 900px; margin: 1.5rem auto; padding: 0 1rem;
    display: flex; flex-direction: column; gap: 0.75rem;
}
.chat-card {
    background: white; border-radius: 14px;
    box-shadow: 0 2px 10px rgba(0,0,0,0.07);
    display: flex; flex-direction: column; overflow: hidden;
}
.chat-messages {
    height: 500px; overflow-y: auto; padding: 1.25rem;
    display: flex; flex-direction: column; gap: 1rem;
}
.msg-row { display: flex; align-items: flex-end; gap: 0.6rem; }
.msg-row.user-row { flex-direction: row-reverse; }
.avatar {
    width: 34px; height: 34px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1rem; flex-shrink: 0;
}
.avatar-user { background: #1a6b3c; }
.avatar-ai   { background: #e8f5ee; border: 1.5px solid #b2dfce; }
.bubble {
    max-width: 72%; padding: 0.65rem 1rem;
    border-radius: 18px; font-size: 0.9rem; line-height: 1.55;
}
.bubble-user  { background:#1a6b3c; color:white; border-bottom-right-radius:4px; }
.bubble-ai    { background:#f1f8f4; color:#1c2b22; border:1px solid #d0eadb; border-bottom-left-radius:4px; }
.bubble-error { background:#fff5f5; color:#c0392b; border:1px solid #fbb; border-bottom-left-radius:4px; }
.welcome-msg  { text-align:center; color:#8a9ba8; margin:auto; padding:1.5rem; }
.welcome-msg .icon { font-size:2.5rem; margin-bottom:0.5rem; }
.welcome-msg p { margin:0.25rem 0; }
.questions-grid {
    display:flex; flex-wrap:wrap; gap:0.5rem;
    justify-content:center; margin-top:0.75rem; max-width:680px;
}
.question-chip {
    background:white; border:1.5px solid #b2dfce; border-radius:20px;
    padding:0.35rem 0.9rem; color:#1a6b3c; cursor:pointer;
    font-size:0.82rem; font-family:inherit; line-height:1.4;
    transition:all 0.18s; text-align:left;
}
.question-chip:hover { background:#e8f5ee; border-color:#1a6b3c; color:#0d5c2e; }

.chat-input-bar {
    display:flex; align-items:flex-end; gap:0.6rem;
    padding:0.9rem 1.1rem; border-top:1px solid #e8edf0;
    background:white; border-radius:0 0 14px 14px;
}
.chat-input-bar textarea {
    border:1.5px solid #cdd9e0; border-radius:10px;
    padding:0.6rem 0.85rem; font-size:0.9rem; resize:none;
    outline:none; font-family:inherit; transition:border-color 0.2s;
}
.chat-input-bar textarea:focus { border-color:#1a6b3c; }
.send-btn {
    background:#1a6b3c !important; color:white !important;
    border:none !important; border-radius:10px !important;
    padding:0.6rem 1.2rem !important; font-size:0.9rem !important;
    font-weight:600 !important; cursor:pointer; white-space:nowrap;
    transition:background 0.2s !important; height:42px;
}
.send-btn:hover { background:#145530 !important; }
.chat-input-bar .shiny-input-container > label { display:none; }
.chat-input-bar .shiny-input-container { flex:1; margin:0 !important; }

.page-wrap { padding: 1.5rem; }
.stat-card {
    background:white; border-radius:12px; padding:1.2rem 1.5rem;
    box-shadow:0 2px 8px rgba(0,0,0,0.06); text-align:center;
}
.stat-card .stat-num { font-size:2rem; font-weight:700; color:#1a6b3c; }
.stat-card .stat-label { font-size:0.85rem; color:#6c757d; margin-top:0.2rem; }
.stat-card .stat-sublabel { font-size:0.75rem; color:#adb5bd; margin-top:0.15rem; font-variant-numeric: tabular-nums; }
.chart-card {
    background:white; border-radius:12px; padding:1rem;
    box-shadow:0 2px 8px rgba(0,0,0,0.06); margin-top:1rem;
}

/* ── Navbar: centre title, push nav right on desktop ── */
@media (min-width: 992px) {
    .navbar > .container-fluid { position: relative; }
    .navbar-brand {
        position: absolute; left: 50%; transform: translateX(-50%);
        margin: 0 !important; pointer-events: none;
    }
    .navbar-nav { margin-left: auto; }
}

/* ── DataGrid filter inputs ── */
.shiny-data-grid input[type="search"]::placeholder,
.shiny-data-grid input[type="text"]::placeholder { color:#adb5bd; font-style:italic; }

/* ── Mobile responsive ── */
@media (max-width: 768px) {
    .chat-wrap { padding: 0 0.4rem; margin: 0.75rem auto; }
    .chat-messages { height: 380px; padding: 0.85rem; }
    .bubble { max-width: 88%; font-size: 0.85rem; }
    .avatar { width: 28px; height: 28px; font-size: 0.8rem; }
    .chat-input-bar { padding: 0.65rem 0.75rem; gap: 0.4rem; }
    .send-btn { padding: 0.6rem 0.85rem !important; font-size: 0.82rem !important; }
    .page-wrap { padding: 0.75rem 0.5rem; }
    .stat-card { padding: 0.85rem 0.5rem; }
    .stat-card .stat-num { font-size: 1.4rem; }
    .stat-card .stat-label { font-size: 0.75rem; }
    .question-chip { font-size: 0.79rem; padding: 0.3rem 0.7rem; }
}
@media (max-width: 480px) {
    .chat-messages { height: 320px; }
    .bubble { max-width: 94%; }
}
"""

AUTOSCROLL_JS = """
// Auto-scroll chat to bottom
document.addEventListener('DOMContentLoaded', function() {
    const box = document.getElementById('chat-messages');
    if (box) {
        new MutationObserver(() => { box.scrollTop = box.scrollHeight; })
            .observe(box, { childList: true, subtree: true });
    }
});

// Fill textarea from suggested question chips
function fillQuestion(text) {
    const el = document.getElementById('user_query');
    if (!el) return;
    el.value = text;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.focus();
    el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Add "Type to search…" placeholder to DataGrid filter inputs
(function addGridPlaceholders() {
    new MutationObserver(function() {
        document.querySelectorAll(
            '.shiny-data-grid input[type="search"], .shiny-data-grid input[type="text"]'
        ).forEach(function(el) {
            if (!el.getAttribute('placeholder')) {
                el.setAttribute('placeholder', 'Type to search…');
            }
        });
    }).observe(document.body, { childList: true, subtree: true });
})();
"""


# ── Summary stats for dashboard ───────────────────────────────────────────────
def _stat(label, value, sublabel=None):
    children = [
        ui.div(value, class_="stat-num"),
        ui.div(label, class_="stat-label"),
    ]
    if sublabel:
        children.append(ui.div(sublabel, class_="stat-sublabel"))
    return ui.div(*children, class_="stat-card")

if not _df_raw.empty:
    n_projects  = _df_raw["Project Name"].nunique()
    n_funders   = _df_raw["Funding Partner"].nunique()
    n_provinces = _df_raw["Province"].nunique()
    total_usd   = _df_raw.drop_duplicates(subset=["Project Name"])["Total Value (USD)"].sum()
    total_short = f"USD {total_usd/1e6:.1f}M"
    total_full  = f"~${total_usd:,.0f}"
else:
    n_projects = n_funders = n_provinces = 0
    total_short = "USD 0"
    total_full  = ""


# ── UI ────────────────────────────────────────────────────────────────────────
CHAT_TAB = ui.div(
    ui.div(ui.output_ui("status_pill"), style="margin-bottom:0.75rem;"),
    ui.div(
        ui.div(ui.output_ui("chat_history"), id="chat-messages", class_="chat-messages"),
        ui.div(
            ui.input_text_area("user_query", "Message", rows=2, width="100%",
                               placeholder="Ask about health funding, projects, provinces…"),
            ui.input_action_button("submit_btn", "Send ➤", class_="send-btn"),
            class_="chat-input-bar",
        ),
        class_="chat-card",
    ),
    class_="chat-wrap",
)

PROJECTS_TAB = ui.div(
    ui.h5("All Health Projects — Mozambique",
          style="margin-bottom:1rem; color:#1a6b3c; font-weight:700;"),
    ui.p("Each project is listed once. Click column headers to sort. Use filters to search.",
         style="color:#6c757d; font-size:0.85rem; margin-bottom:1rem;"),
    ui.output_data_frame("projects_table"),
    class_="page-wrap",
)

DASHBOARD_TAB = ui.div(
    ui.layout_columns(
        _stat("Unique Projects",   str(n_projects)),
        _stat("Funding Partners",  str(n_funders)),
        _stat("Provinces Covered", str(n_provinces)),
        _stat("Total Investment",  total_short, sublabel=total_full),
        col_widths=[3, 3, 3, 3],
    ),
    ui.layout_columns(
        ui.div(ui.HTML(_chart_funder),  class_="chart-card"),
        ui.div(ui.HTML(_chart_sector),  class_="chart-card"),
        col_widths=[6, 6],
    ),
    ui.div(ui.HTML(_chart_province), class_="chart-card"),
    class_="page-wrap",
)

app_ui = ui.page_navbar(
    ui.nav_panel("💬  AI Chat",      CHAT_TAB),
    ui.nav_panel("📊  Dashboard", DASHBOARD_TAB),
    ui.nav_panel("📋  Projects",  PROJECTS_TAB),
    title=ui.span("HPG Mozambique Projects Intelligence", style="font-weight:600; letter-spacing:0.02em;"),
    bg="#1a6b3c",
    inverse=True,
    header=ui.tags.head(
        ui.tags.style(CSS),
        ui.tags.script(AUTOSCROLL_JS),
    ),
)


# ── Server ────────────────────────────────────────────────────────────────────
def server(input, output, session):
    messages = reactive.Value([])
    thinking  = reactive.Value(False)

    @render.ui
    def status_pill():
        if _qa_chain:
            return ui.span(f"● {len(_loaded_files)} file(s) loaded — ready", class_="status-pill pill-ready")
        return ui.span("⚠ No data — add CSVs to /data and restart", class_="status-pill pill-nodata")

    @render.ui
    def chat_history():
        msgs = messages()
        if not msgs:
            def chip(q):
                return ui.tags.button(
                    q, class_="question-chip",
                    onclick=f"fillQuestion({repr(q)})"
                )
            return ui.div(
                ui.div("🇲🇿", class_="icon"),
                ui.p("Welcome. Ask anything about health projects and donor funding in Mozambique."),
                ui.p("Click a question below to get started:", style="font-size:0.83rem; margin-top:0.25rem;"),
                ui.div(
                    chip("What projects is Canada funding in Mozambique?"),
                    chip("What is the total Canadian investment in health?"),
                    chip("Which implementing partners work on SRHR programmes?"),
                    chip("What projects are active in Cabo Delgado province?"),
                    chip("Which donors fund nutrition programmes?"),
                    chip("Which projects are ending in 2025 or 2026?"),
                    chip("Are there jointly funded projects between Canada and other donors?"),
                    chip("Which projects address mental health, and where?"),
                    chip("Who are the contacts for Canadian-funded SRHR projects?"),
                    class_="questions-grid",
                ),
                class_="welcome-msg",
            )

        rows = []
        for role, text in msgs:
            if role == "user":
                rows.append(ui.div(
                    ui.div("🧑", class_="avatar avatar-user"),
                    ui.div(text, class_="bubble bubble-user"),
                    class_="msg-row user-row",
                ))
            elif role == "ai":
                rows.append(ui.div(
                    ui.div("🤖", class_="avatar avatar-ai"),
                    ui.div(ui.markdown(text), class_="bubble bubble-ai"),
                    class_="msg-row",
                ))
            else:
                rows.append(ui.div(
                    ui.div("🤖", class_="avatar avatar-ai"),
                    ui.div(text, class_="bubble bubble-error"),
                    class_="msg-row",
                ))

        if thinking():
            rows.append(ui.div(
                ui.div("🤖", class_="avatar avatar-ai"),
                ui.div("⏳ Analysing data…", class_="bubble bubble-ai",
                       style="color:#6c757d; font-style:italic;"),
                class_="msg-row",
            ))
        return ui.div(*rows)

    @render.data_frame
    def projects_table():
        if _df_table.empty:
            return render.DataGrid(pd.DataFrame({"Message": ["No data loaded. Add CSVs to /data and restart."]}))
        return render.DataGrid(
            _df_table,
            filters=True,
            height="620px",
        )

    @reactive.effect
    @reactive.event(input.submit_btn)
    def _handle_submit():
        query = input.user_query().strip()
        if not query:
            return
        messages.set(messages() + [("user", query)])
        ui.update_text_area("user_query", value="")
        thinking.set(True)

        if not _qa_chain:
            thinking.set(False)
            messages.set(messages() + [("error",
                "No data loaded. Add CSV files to the /data folder and restart the app.")])
            return

        try:
            result = _qa_chain.invoke({"query": query})
            answer = result.get("result", str(result))
            thinking.set(False)
            messages.set(messages() + [("ai", answer)])
        except Exception as e:
            thinking.set(False)
            messages.set(messages() + [("error", f"Error: {str(e)}")])


app = App(app_ui, server)
