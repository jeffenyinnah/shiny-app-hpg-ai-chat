# HPG Mozambique Projects Intelligence

An AI-powered web app for querying health project funding data in Mozambique. Built for the Canadian High Commission, NGOs, and international donors.

**Live app:** https://amamihe.shinyapps.io/hpg_mozambique_projects_intelligence/

---

## What it does

- **AI Chat** — Ask natural language questions about health projects, funders, budgets, provinces, and implementing partners. Powered by Groq (`llama-3.1-8b-instant`).
- **Dashboard** — Summary statistics and interactive charts: funding by donor, projects by health sector, and province coverage.
- **Projects Table** — Searchable, sortable table of all 178 health projects with budget, timeline, and sector data.

---

## Tech stack

| Layer | Tool |
|---|---|
| Web framework | Python Shiny |
| LLM | Groq API (`llama-3.1-8b-instant`) |
| Charts | Plotly |
| Data | pandas |

---

## Project structure

```
hpg-chat/
├── app.py              # Main application
├── data/               # CSV data files (auto-loaded at startup)
├── requirements.txt    # Python dependencies
├── .env                # API keys (never commit this)
└── .gitignore
```

---

## Local setup

```bash
# 1. Clone and create a virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
echo GROQ_API_KEY=your_key_here > .env

# 4. Run
shiny run app.py
```

Get a free Groq API key at https://console.groq.com

---

## Adding data

Drop additional `.csv` files into the `data/` folder and restart the app. Files must include these columns:

`Project Name`, `Funding Partner`, `Implementing Partner`, `Total Value`, `Currency`, `Total Value (USD)`, `Start Date`, `End Date`, `Province`, `Districts`, `Tag`, `Contact`, `URL`

---

## Deployment

The app is deployed on shinyapps.io. To redeploy after changes:

```bash
rsconnect deploy shiny --name "shiny account name" --title "Title of your project" .
```

