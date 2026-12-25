# EcoTrack AI

[Open EcoTrack](https://ecotrack-ai-subhashree.streamlit.app/) · [Run locally](#run-locally) · [Model evaluation](#model-evaluation)

EcoTrack estimates a personal carbon footprint from 17 lifestyle inputs. Save a routine, compare it with earlier estimates, and test how changes in travel, waste or clothing purchases affect the prediction.

**How to read the numbers** — The model learned from synthetic profiles. Its predictions use dataset units. The physical unit and reporting period are unverified, so use the results to compare scenarios and avoid interpreting them as measured emissions.

## Try a comparison

1. Create an account, confirm your email and sign in.
2. Fill in Travel, Home & food, Waste and Lifestyle. Review the preview and select **Save estimate**.
3. Open **Dashboard** to compare your estimate with the dataset median and view recent or monthly trends.
4. Select **Try all changes** or adjust the **What-if simulator** sliders. The simulator leaves your saved history unchanged.
5. Set a percentage reduction under **Goals**. Keep the baseline fixed to track progress over time.
6. Download a one-page PDF from Dashboard or export your full history as a CSV from History.

For example, one saved routine produced the following comparison.

| Input | Original | Alternative |
|---|---:|---:|
| Monthly travel | 840 km | 672 km |
| Waste bags per week | 7 | 6 |
| New clothing items per month | 25 | 23 |
| Model estimate | 2,952.74 | 2,813.25 |

With the other inputs held constant, the combined estimate was **4.7% lower**. EcoTrack evaluates the combined inputs in one prediction. Adding individual percentage changes can give a different result.

## How it works

| Component | Role |
|---|---|
| Streamlit and Plotly | Input forms, dashboard, comparisons and goal tracking |
| pandas, NumPy, scikit-learn and Joblib | Data processing and inference with the fitted pipeline |
| Supabase Auth | Email confirmation, sign-in and password recovery by email code |
| Supabase PostgreSQL | Account-specific calculations and goals protected by row-level security |
| ReportLab and pandas | PDF summaries and CSV history exports |

The cloud entry point is `app.py`. The earlier `app_local.py` uses SQLite and separate local accounts. Local records are not imported automatically. In History, **Public** and **Private** describe the travel mode. Clearing history permanently deletes the signed-in account's cloud calculations and goal across devices.

## Model evaluation

[Individual Carbon Footprint Calculation dataset](https://www.kaggle.com/datasets/dumanmesut/individual-carbon-footprint-calculation) · 10,000 synthetic profiles · 20 columns

The training script excludes `body_type` and `sex` and predicts `carbon_emission` from the remaining 17 features. It selects the lowest mean absolute error (MAE) from three-fold cross-validation on 8,000 training rows.

| Regressor | Cross-validation MAE |
|---|---:|
| Linear regression | 278.73 |
| Random forest | 290.29 |
| **Gradient boosting** | **247.22** |

On the 2,000 held-out rows, the selected gradient boosting model achieved **MAE 243.06**, **RMSE 321.42** and **R² 0.9006**. These results describe performance on the synthetic dataset. Real-world accuracy remains unverified.

## Run locally

Use Python 3.13. From Windows PowerShell, run the following commands.

```powershell
git clone https://github.com/Subhashree0604/EcoTrack.git
cd EcoTrack
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Keep `models/carbon_model_v2.pkl` and `data/processed/cleaned_data.csv` in their existing paths. Only load model files from trusted sources. Training is optional. Running `src/train_model.py` replaces the fitted model.

### Configure Supabase

Use an existing configured EcoTrack project or create a separate Supabase project for development.

<details>
<summary>Database setup for a fresh, empty project only</summary>

Run the following SQL once in the Supabase SQL Editor. Existing EcoTrack deployments can skip this section.

```sql
begin;
create table public.calculations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  inputs jsonb not null,
  footprint double precision not null,
  created_at timestamptz not null default now()
);
create index calculations_owner_time on public.calculations(user_id, created_at, id);
create table public.goals (
  user_id uuid primary key references auth.users(id) on delete cascade,
  baseline double precision not null check (baseline > 0),
  target double precision not null check (target >= 0 and target < baseline)
);
alter table public.calculations enable row level security;
alter table public.goals enable row level security;
revoke all on public.calculations, public.goals from public, anon, authenticated;
grant select, insert, delete on public.calculations to authenticated;
grant select, insert, update, delete on public.goals to authenticated;
create policy own_calculations on public.calculations for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);
create policy own_goal on public.goals for all to authenticated
  using (auth.uid() = user_id) with check (auth.uid() = user_id);
create or replace function public.clear_ecotrack_history()
returns void language plpgsql security invoker
set search_path = ''
as $$
begin
  if auth.uid() is null then raise exception 'Sign in first'; end if;
  delete from public.goals where user_id = auth.uid();
  delete from public.calculations where user_id = auth.uid();
end;
$$;
revoke execute on function public.clear_ecotrack_history() from public, anon;
grant execute on function public.clear_ecotrack_history() to authenticated;
commit;
```

</details>

1. Enable email sign-in and email confirmation. Configure SMTP for delivery to public users.
2. Under Authentication → URL Configuration, set the Site URL to your deployment address. For a local-only test project use `http://localhost:8502`. Add the local and deployed URLs to the allowed redirects as needed.
3. Keep the signup confirmation link in the signup template. Include `{{ .Token }}` in the **Reset password** email body so the user can enter the code in EcoTrack.
4. Create `.streamlit/secrets.toml` locally with your own project values.

```toml
SUPABASE_URL = "https://YOUR_PROJECT_REF.supabase.co"
SUPABASE_KEY = "sb_publishable_REPLACE_ME"
```

Keep this file out of Git. Use the project's publishable key. Never use a service-role or secret key in this app.

### Start EcoTrack

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Open [localhost:8502](http://localhost:8502). For Streamlit Community Cloud, select the repository, branch `main` and entry point `app.py`. Add the same two configuration values in the app's Secrets settings.

### Verify a deployment

- Confirm a new account by email, sign in and test password recovery with a fresh code.
- Save an estimate and a goal. Sign out and back in to verify both persist.
- Check that a second account sees only its own records.
- Compare the newest PDF and CSV values with the dashboard.
- On a phone, check all four calculator tabs and scroll through the charts.

## Developer

**Subhashree K** · B.E. ECE
