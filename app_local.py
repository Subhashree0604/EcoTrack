"""Run from the project root with python -m streamlit run ecotrack_goals.py."""
import ast
from pathlib import Path
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/carbon_model_v2.pkl"
DATA = ROOT / "data/processed/cleaned_data.csv"
DIST = "vehicle_monthly_distance_km"
BAGS = "waste_bag_weekly_count"
GREEN = "#18b48c"


def pretty(value):
    if value.startswith("["):
        return ", ".join(str(x).title() for x in ast.literal_eval(value)) or "None"
    return value.replace("_", " ").capitalize()


def estimate(model, profile):
    frame = pd.DataFrame([profile]).loc[:, list(model.feature_names_in_)]
    return float(model.predict(frame)[0])


@st.cache_resource
def load(model_time, data_time):
    # Only load the locally trained model from this project.
    return joblib.load(MODEL), pd.read_csv(DATA)



from datetime import datetime

CLOTHES = "how_many_new_clothes_monthly"
PAGES = ["Calculator", "Dashboard", "What-if simulator", "History", "Goals"]
CSS = """
<style>
.block-container{padding-top:4rem;max-width:1190px;padding-bottom:2rem}
[data-testid="stSidebar"]{background:#101d21}
[data-testid="stSidebar"] button{border-radius:12px;min-height:45px;justify-content:flex-start;padding-left:18px}
[data-testid="stSidebar"] button[kind="secondary"]{background:transparent;border-color:transparent;color:#b7caca}
[data-testid="stSidebar"] button:hover{border-color:#3bbc9f}
button[kind="primary"]{background:#73e6bb!important;color:#0b2824!important;border:none!important;font-weight:650}
button[kind="primary"]:hover{filter:brightness(1.08)}
.brand{font-size:26px;font-weight:750;letter-spacing:-1px;margin:0 0 24px;color:#ecfff7}
.brand b{color:#73e6bb}
.hero{position:relative;overflow:hidden;border-radius:20px;background:linear-gradient(105deg,#103833,#115845);padding:24px 28px;border:1px solid #2c6959;color:#effff9}
.hero:before{content:"";position:absolute;inset:0;background:repeating-radial-gradient(ellipse 22% 108% at 88% 140%,transparent 0 12px,#98ffca40 13px 14px,transparent 15px 21px);mask-image:linear-gradient(90deg,transparent 45%,black)}
.hero strong{font-size:clamp(25px,3vw,37px);letter-spacing:-1px;line-height:1.25;display:block;position:relative}
.hero span{display:block;position:relative;font-size:15px;color:#caeae2;margin-top:6px;max-width:75%}
[data-testid="stMetric"]{padding:16px 18px;background:#142128;border:1px solid #283a40;border-radius:16px;color:#e3f3f4}
[data-testid="stMetricValue"]{font-size:clamp(22px,2.4vw,32px);font-weight:600;letter-spacing:-.7px;color:#89eac7}
[data-testid="stMetricLabel"] p{color:#c2d5d6}
[data-baseweb="tab-list"]{gap:8px;overflow:auto}
button[data-baseweb="tab"]{padding:8px 16px;border-radius:9px}
button[data-baseweb="tab"][aria-selected="true"]{background:#16463e;color:#8ef4cc}
[data-baseweb="tab-highlight"]{display:none}
[data-testid="stPlotlyChart"]{border:1px solid #32414a;border-radius:16px;overflow:hidden}
@media(max-width:650px){.hero{padding:18px}.hero span{max-width:100%}.hero:before{opacity:.24}}
</style>"""


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><strong>{title}</strong><span>{subtitle}</span></div>', unsafe_allow_html=True)


def chart(fig, height=270):
    fig.update_layout(template="plotly_dark",height=height, paper_bgcolor="#132027",
                      plot_bgcolor="#132027",font=dict(color="#c9dadd",size=12),
                      margin=dict(l=18,r=25,t=34,b=20),bargap=.12,showlegend=False)
    fig.update_yaxes(gridcolor="#283a40")
    st.plotly_chart(fig,theme=None,config={"displayModeBar":False,"scrollZoom":False})


def navigate(page):
    st.session_state.page = page


def difference(value, base):
    gap = round(value-base,2)
    if gap == 0:
        return "No change"
    amount = f"{abs(gap/base)*100:.1f}%" if base>0 and abs(gap/base)>=.0005 else f"{abs(gap):,.2f} units"
    return amount + (" lower" if gap<0 else " higher")


import sqlite3
import json
import re
from contextlib import closing
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError

# Local demo: keep user records outside the repository and OneDrive project.
DB = Path.home() / ".ecotrack" / "ecotrack.db"
HASHER = PasswordHasher()


def connect():
    connection = sqlite3.connect(DB, timeout=10)
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


def initialize():
    DB.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(connect()) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY, username TEXT UNIQUE NOT NULL,
          password_hash TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS calculations(
          id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
          inputs TEXT NOT NULL, estimate REAL NOT NULL, created TEXT NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS goals(
            user_id INTEGER PRIMARY KEY REFERENCES users(id),
            baseline REAL NOT NULL CHECK(baseline>0), pct INTEGER NOT NULL CHECK(pct BETWEEN 1 AND 90))""")
        db.execute("CREATE INDEX IF NOT EXISTS owner_runs ON calculations(user_id,id)")


def login_screen():
    hero("EcoTrack", "Sign in to revisit your footprint estimates on this computer.")
    left, right = st.columns([1.3,1], gap="large")
    with right:
        st.subheader("Your local account")
        st.write("Each account has its own saved calculations and CSV export.")
        st.caption("Use a unique demo password. Anyone with access to the database file can read the saved lifestyle inputs.")
    with left:
        mode = st.radio("Account", ["Sign in","Create account"], horizontal=True, label_visibility="collapsed")
        signup = mode == "Create account"
        with st.form("account_"+mode, clear_on_submit=True):
            name = st.text_input("Username",max_chars=32).strip().lower()
            secret = st.text_input("Password",type="password",max_chars=256)
            if signup:
                confirm = st.text_input("Confirm password",type="password",max_chars=256)
                st.caption("Use 3–32 letters, digits or underscores for your username and at least 12 characters for your password.")
            submitted = st.form_submit_button(mode,type="primary")
        if not submitted:
            return
        if signup:
            if not re.fullmatch(r"[a-z0-9_]{3,32}",name):
                st.error("Choose a username using 3–32 English letters, digits or underscores.")
                return
            if len(secret)<12 or not secret.strip() or secret!=confirm:
                st.error("Enter matching passwords of at least 12 characters.")
                return
            try:
                with closing(connect()) as db, db:
                    user_id=db.execute("INSERT INTO users(username,password_hash) VALUES(?,?)",
                                       (name,HASHER.hash(secret))).lastrowid
            except sqlite3.IntegrityError:
                st.error("This username is taken. Sign in or try another.")
                return
        else:
            with closing(connect()) as db:
                row=db.execute("SELECT id,password_hash FROM users WHERE username=?",(name,)).fetchone()
            try:
                valid = row and HASHER.verify(row[1],secret)
            except VerificationError:
                valid=False
            if not valid:
                st.error("Incorrect username or password.")
                return
            user_id=row[0]
        st.session_state.account=(user_id,name)
        st.rerun()


def user_history(uid):
    with closing(connect()) as db:
        rows=db.execute("SELECT inputs,estimate,created FROM calculations WHERE user_id=? ORDER BY id",(uid,))
        return [(json.loads(x),y,t) for x,y,t in rows]


def save_run(uid,fields,value):
    with closing(connect()) as db, db:
        db.execute("INSERT INTO calculations(user_id,inputs,estimate,created) VALUES(?,?,?,?)",
                   (uid,json.dumps(fields),value,datetime.now().astimezone().isoformat(timespec="seconds")))


def clear_runs(uid):
    with closing(connect()) as db, db:
        db.execute("DELETE FROM goals WHERE user_id=?",(uid,))
        db.execute("DELETE FROM calculations WHERE user_id=?",(uid,))


def logout():
    st.session_state.clear()


from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor


def read_goal(uid):
    with closing(connect()) as db:
        return db.execute("SELECT baseline,pct FROM goals WHERE user_id=?", (uid,)).fetchone()


def save_goal(uid, baseline, pct):
    with closing(connect()) as db, db:
        db.execute("INSERT OR REPLACE INTO goals(user_id,baseline,pct) VALUES(?,?,?)",
                   (uid, float(baseline), int(pct)))


def goal_values(goal, score):
    base, pct = goal
    end = base * (1-pct/100)
    return end, (base-score)/(base-end), max(0, score-end)


def report(user, record, median, goal, trials):
    profile, score, stamp = record
    buf = BytesIO()
    pdf = canvas.Canvas(buf, pagesize=(595,842))
    pdf.setTitle("EcoTrack | Footprint report")
    ink, teal, soft = "#123B38", "#087964", "#4B6866"

    def box(x,y,w,h,color,r=0):
        pdf.setFillColor(HexColor(color))
        pdf.roundRect(x,842-y-h,w,h,r,stroke=0,fill=1)

    def line(x,y,text,size=11,color=ink,bold=False):
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        pdf.setFillColor(HexColor(color))
        pdf.drawString(x,842-y,str(text))

    box(0,0,595,116,ink)
    line(34,30,"EcoTrack",14,"#83EACA",True)
    line(34,65,"Personal footprint report",25,"#FFFFFF",True)
    line(34,93,user,10,"#D2F4EB")
    line(306,93,"Calculated  "+stamp.replace("T"," "),10,"#D2F4EB")
    line(34,150,"How your estimate compares",16,ink,True)
    bars=[("Latest estimate",score,teal),("Dataset median",median,"#658997")]
    if goal:
        end, progress, remaining = goal_values(goal, score)
        bars.append(("Goal",end,"#C38934"))
    scale=max(1,max(abs(v) for _,v,_ in bars))
    for i,(label,val,color) in enumerate(bars):
        y=180+29*i
        line(34,y,label)
        box(160,y-10,294,11,"#E6EFED",4)
        if val>0:
            box(160,y-10,294*val/scale,11,color,min(4,140*val/scale))
        line(470,y,f"{val:,.2f}",11,ink,True)
    line(34,264,f"Compared with the synthetic dataset median: {difference(score,median)}.",11,soft)
    box(32,285,531,83,"#E7F6F0",10)
    if goal:
        line(47,310,f"Reduction goal   /   {goal[1]}% from {goal[0]:,.2f} units",13,teal,True)
        line(47,334,f"Target: {end:,.2f}    |    Latest vs. baseline: {difference(score,goal[0])}")
        line(47,353,f"Remaining reduction: {remaining:,.2f} units" if remaining>0 else "Your latest estimate meets the target.")
    else:
        line(47,314,"No reduction goal set",13,teal,True)
        line(47,340,"Open Goals in EcoTrack to set a target from this estimate.")
    line(34,406,"Lifestyle summary",16,ink,True)
    summary=[("Travel mode",pretty(profile["transport"])),("Monthly travel",f"{profile[DIST]:,} km"),
             ("Diet",pretty(profile["diet"])),("Heating",pretty(profile["heating_energy_source"])),
             ("Waste bags per week",profile[BAGS]),("New clothes per month",profile[CLOTHES])]
    for i,(label,value) in enumerate(summary):
        x,y=34+(i%2)*270,436+(i//2)*31
        line(x,y,label,10,soft)
        line(x+132,y,value,10,ink,True)
    line(34,547,"Changes to try",16,ink,True)
    line(34,569,"Each row changes one input. The effects cannot be added together.",10,soft)
    for i,(value,label,old,new) in enumerate(sorted(trials)):
        y=602+33*i
        line(34,y,label,10,ink,True)
        line(286,y,f"{old:,} to {new:,}",10)
        line(405,y,difference(value,score),11,teal if value<score else ink,True)
    if not trials:
        line(34,606,"Travel, waste and clothing inputs are near the dataset minimums.")
    box(32,709,531,1,"#C9DFDB")
    line(34,738,"Reading this report",11,ink,True)
    line(34,759,"The model uses synthetic lifestyle data. Results are in dataset units.",10,soft)
    line(34,776,"The physical unit and reporting period are unverified. Actual savings may differ.",10,soft)
    line(34,814,"EcoTrack   /   Personal report",9,teal,True)
    line(535,814,"1 / 1",9,soft)
    pdf.save()
    return buf.getvalue()


def goals_page(uid,score,goal):
    hero("Reduction goals","Track how your saved estimates change from a fixed starting point.")
    if goal:
        end, progress, left = goal_values(goal,score)
        a,b,c=st.columns(3)
        a.metric("Starting estimate",f"{goal[0]:,.2f}")
        b.metric("Latest estimate",f"{score:,.2f}")
        c.metric(f"Target ({goal[1]}% lower)",f"{end:,.2f}")
        st.progress(max(0.,min(1.,progress)))
        if left<=0:
            st.success("Your latest estimate meets your goal.")
        else:
            st.write(f"{max(0.,progress):.1%} of the planned reduction reached. {left:,.2f} dataset units remaining.")
        st.caption("Change from your starting estimate: "+difference(score,goal[0]))
    else:
        st.metric("Starting estimate",f"{score:,.2f}")
    if score<=0 and not goal:
        st.info("A positive starting estimate is required.")
        return
    restart=goal and score>0 and st.checkbox("Replace the starting point with my latest estimate")
    base=score if not goal or restart else goal[0]
    pct=st.slider("Target reduction (%)",1,90,goal[1] if goal else 20)
    st.caption(f"Proposed target: {base*(1-pct/100):,.2f} dataset units")
    if st.button("Save goal",type="primary"):
        save_goal(uid,base,pct)
        st.rerun()
    st.caption("New calculator results update progress. What-if scenarios stay separate.")


def main():
    st.set_page_config(page_title="EcoTrack | Footprint", page_icon="🌿", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if "account" not in st.session_state:
        initialize()
        login_screen()
        return
    uid, username = st.session_state.account
    for path in (MODEL, DATA):
        if not path.is_file():
            st.error(f"Missing {path}. Place ecotrack_goals.py beside app.py and check the file name.")
            st.stop()
    model, df = load(MODEL.stat().st_mtime_ns, DATA.stat().st_mtime_ns)
    target = df["carbon_emission"]

    state = st.session_state
    view = state.setdefault("page", PAGES[0])
    history = user_history(uid)
    draft = state.setdefault("draft",history[-1][0].copy() if history else {})
    with st.sidebar:
        st.markdown('<div class="brand">Eco<b>Track</b></div>',unsafe_allow_html=True)
        st.caption(f"Signed in as {username}")
        st.button("Sign out", on_click=logout, icon=":material/logout:")
        for page, icon in zip(PAGES, ["calculate","dashboard","tune","history","flag"]):
            st.button(page, icon=f":material/{icon}:", type="primary" if view==page else "secondary",
                      on_click=navigate,args=(page,),width="stretch")
        st.divider()
        if history:
            st.metric("Latest estimate",f"{history[-1][1]:,.2f}")
        st.caption(f"{len(df):,} synthetic profiles · {len(model.feature_names_in_)} inputs")
        st.caption("All estimates use dataset units. The physical unit and time period are unverified.")
    if view == PAGES[0]:
        hero("Estimate your footprint","Review the examples in all four tabs, then calculate your estimate.")
        fields = {}

        def pick(key, title, source=None):
            options = sorted((df if source is None else source)[key].dropna().unique().tolist())
            widget = "input_"+key
            if widget not in state or state[widget] not in options:
                state[widget] = draft[key] if draft.get(key) in options else options[0]
            fields[key] = st.selectbox(title,options,format_func=pretty,key=widget,disabled=len(options)==1)

        def number(key, title):
            s = df[key]
            widget = "input_"+key
            if widget not in state:
                state[widget] = draft.get(key,int(s.median()))
            fields[key] = st.number_input(title, int(s.min()), int(s.max()), key=widget)

        travel, home, waste, habits = st.tabs(["Travel", "Home & food", "Waste", "Lifestyle"])
        with travel:
            a, b = st.columns(2)
            with a:
                pick("transport", "Main travel mode")
                number(DIST, "Monthly travel distance (km)")
            with b:
                pick("vehicle_type", "Vehicle type", df.loc[df.transport == fields["transport"]])
                pick("frequency_of_traveling_by_air", "Air travel frequency")
        with home:
            a, b = st.columns(2)
            with a:
                pick("heating_energy_source", "Home heating source")
                pick("energy_efficiency", "Do you choose energy-efficient appliances?")
                pick("cooking_with", "Cooking appliances")
            with b:
                pick("diet", "Diet")
                number("monthly_grocery_bill", "Monthly groceries (USD)")
        with waste:
            pick("waste_bag_size", "Bag size")
            number(BAGS, "Bags per week")
            pick("recycling", "Materials recycled")
        with habits:
            a, b = st.columns(2)
            with a:
                pick("how_often_shower", "Shower frequency")
                pick("social_activity", "Social activities")
                number("how_many_new_clothes_monthly", "New clothing items per month")
            with b:
                number("how_long_tv_pc_daily_hour", "TV or computer (hours/day)")
                number("how_long_internet_daily_hour", "Internet (hours/day)")
        draft.update(fields)
        if st.button("Calculate footprint",type="primary"):
            save_run(uid,fields,estimate(model,fields))
            navigate(PAGES[1])
            st.rerun()
        if history and fields != history[-1][0]:
            st.caption("You have edits. Calculate again to update your dashboard.")
        return
    if not history:
        hero(view,"Calculate a footprint to see your results here.")
        st.button("Open calculator",on_click=navigate,args=(PAGES[0],),type="primary")
        return

    profile, score, timestamp = history[-1]
    goal=read_goal(uid)
    if view == PAGES[4]:
        goals_page(uid,score,goal)
        return
    if view == PAGES[3]:
        hero("Calculation history","Your calculations are saved locally. Download a CSV to keep a separate copy.")
        if len(history)>1:
            chart(go.Figure(go.Scatter(x=list(range(1,len(history)+1)),y=[r[1] for r in history],
                mode="lines+markers",line_color="#72e6bb",fill="tozeroy")).update_layout(
                xaxis_title="Calculation number",yaxis_title="Estimate",xaxis_dtick=1 if len(history)<12 else None),190)
        for i in range(len(history)-1,-1,-1):
            x,y,when = history[i]
            with st.expander(f"#{i+1}  ·  {when}  ·  {y:,.2f} units  ·  {pretty(x['transport'])}"):
                cols=st.columns(2)
                for j,(k,v) in enumerate(x.items()):
                    cols[j%2].write(f"**{pretty(k)}**  {pretty(v) if isinstance(v,str) else v}")
        records=pd.DataFrame([{"Run":i,"Time":t,"Estimate":round(y,2),**x}
                              for i,(x,y,t) in enumerate(history,1)])
        st.download_button("Download full CSV",records.to_csv(index=False),"footprints.csv","text/csv")
        if st.checkbox("Permanently delete all my saved calculations and my goal on this computer"):
            if st.button("Clear history"):
                clear_runs(uid)
                st.rerun()
        return

    if view == PAGES[2]:
        hero("Compare a new routine","Move a slider to see how your prediction changes. Your saved estimate stays the same.")
        left,right=st.columns([1,1.25],gap="large")
        with left:
            st.subheader("Scenario inputs")
            updated=profile.copy()
            for key,label in [(DIST,"Travel per month (km)"),(BAGS,"Waste bags per week"),(CLOTHES,"New clothing items per month")]:
                low,high=int(df[key].min()), int(df[key].max())
                if key==DIST:
                    high=min(high,max(low+1,2*int(profile[key]),1000))
                if high>low:
                    updated[key]=st.slider(label,low,high,int(profile[key]),key=f"sim{key}{len(history)}_{state.get('reset',0)}")
            if st.button("Reset to latest inputs"):
                state.reset=state.get("reset",0)+1
                st.rerun()
        with right:
            alt=estimate(model,updated)
            gap=round(alt-score,2)
            st.metric("Scenario estimate",f"{alt:,.2f}", f"{gap:+,.2f}" if gap else None,delta_color="inverse")
            st.write("**"+difference(alt,score)+"** compared with your latest estimate.")
            bar=go.Bar(y=["Latest","Scenario"],x=[score,alt],orientation="h",
                       text=[f"{score:,.2f}",f"{alt:,.2f}"],textposition="auto",
                       marker_color=["#83a1b5","#6cdbb1" if gap<0 else "#efbb72" if gap else "#83a1b5"])
            chart(go.Figure(bar).update_layout(bargap=.48,xaxis_title="Dataset units"),205)
        st.caption("Small changes can produce the same prediction. Real-world savings may differ.")
        return

    median=float(target.median())
    hero("Your footprint", f"Latest calculation · {timestamp} · Compared with {len(df):,} synthetic profiles")
    a,b,c=st.columns(3)
    a.metric("Your estimate",f"{score:,.2f}")
    b.metric("Dataset median",f"{median:,.2f}")
    c.metric("Compared with median",difference(score,median))
    left,right=st.columns([1.5,1],gap="large")
    with left:
        st.subheader("Where you stand")
        st.caption(f"{100*(target<score).mean():.1f}% of synthetic profiles have a lower footprint.")
        fig=go.Figure(go.Histogram(x=target,nbinsx=38,marker_color=GREEN))
        fig.add_vline(x=median,line_color="#c0d6df",line_dash="dot",line_width=2)
        fig.add_vline(x=score,line_color="#ffcb79",line_width=3)
        fig.update_layout(xaxis_title="Footprint in dataset units",yaxis_title="Profiles")
        chart(fig)
        st.caption("Gold line = your estimate  ·  Dotted line = dataset median")
    with right:
        st.subheader("Changes to explore")
        st.caption("Each comparison changes one input at a time.")
        trials=[]
        for key,change,label in [(DIST,round(profile[DIST]*.8),"Travel fewer km per month"),
                                 (BAGS,profile[BAGS]-1,"Use one fewer bag per week"),
                                 (CLOTHES,profile[CLOTHES]-2,"Buy fewer new clothes per month")]:
            new=max(int(df[key].min()),change)
            if new<profile[key]:
                value=estimate(model,{**profile,key:new})
                trials.append((value,label,profile[key],new))
        for value,label,old,new in sorted(trials):
            st.markdown(f"**{label}**")
            st.caption(f"{old:,} → {new:,}  ·  {difference(value,score)}")
        if not trials:
            st.caption("These inputs are already near the minimum in this dataset.")
        st.button("Try a scenario",on_click=navigate,args=(PAGES[2],),type="primary")
    with st.expander("Practical suggestions"):
        if profile["transport"]=="private":
            st.write("Try sharing a regular drive or combining errands into one trip.")
        if profile["energy_efficiency"]!="yes":
            st.write("Compare electricity use when replacing an appliance.")
        if profile[CLOTHES]>5:
            st.write("Check whether an item can be repaired before replacing it.")
        st.write("Track how many bags you discard this week to check your estimate.")
    a,b,c=st.columns(3)
    a.download_button("Download PDF report",report(username,history[-1],median,goal,trials),
                      "EcoTrack-report.pdf","application/pdf",type="primary")
    b.button("View goal" if goal else "Set a goal",on_click=navigate,args=(PAGES[4],))
    c.button("Edit inputs",on_click=navigate,args=(PAGES[0],))

if __name__=="__main__":
    try:
        main()
    except (sqlite3.Error, PermissionError) as error:
        st.error(f"Could not access local storage. Check permissions for {DB.parent}. {error}")
