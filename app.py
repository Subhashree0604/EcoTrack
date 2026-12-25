"""Run from the project root with python -m streamlit run app.py."""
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
@media(max-width:650px){
  .block-container{padding-bottom:7rem!important}
  [data-baseweb="tab-list"]{display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px!important;height:auto!important;width:100%!important}
  [data-baseweb="tab-list"] button[data-baseweb="tab"]{width:100%!important;min-width:0!important;min-height:44px;height:auto!important;white-space:normal!important;padding:6px 2px!important;justify-content:center;border:1px solid #365350}
  [data-baseweb="tab-list"] button p{font-size:14px;white-space:normal;line-height:1.3}
  [data-baseweb="tab-border"]{display:none}
  [data-testid="stPlotlyChart"]{touch-action:pan-y}
  [data-testid="stSidebar"] a{color:#97e5ce;overflow-wrap:anywhere}
}
</style>"""


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><strong>{title}</strong><span>{subtitle}</span></div>', unsafe_allow_html=True)


def chart(fig, height=270):
    fig.update_layout(template="plotly_dark",height=height, paper_bgcolor="#132027",
                      plot_bgcolor="#132027",font=dict(color="#c9dadd",size=12),
                      margin=dict(l=18,r=25,t=34,b=20),bargap=.12,showlegend=False)
    # Keep the full comparison visible when scrolling across a plot.
    fig.update_layout(dragmode=False)
    fig.update_xaxes(fixedrange=True, automargin=True)
    fig.update_yaxes(gridcolor="#283a40", fixedrange=True, automargin=True)
    st.plotly_chart(fig,theme=None,config={"displayModeBar":False,"scrollZoom":False})


def navigate(page):
    st.session_state.page = page


def difference(value, base):
    gap = round(value-base,2)
    if gap == 0:
        return "No change"
    amount = f"{abs(gap/base)*100:.1f}%" if base>0 and abs(gap/base)>=.0005 else f"{abs(gap):,.2f} units"
    return amount + (" lower" if gap<0 else " higher")


from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from datetime import timezone, timedelta
IST = timezone(timedelta(hours=5, minutes=30))
from supabase import create_client
from httpx import HTTPError
from postgrest.exceptions import APIError
from supabase_auth.errors import AuthError


def cloud():
    # Each browser session needs its own authentication state.
    if "_cloud" not in st.session_state:
        url = st.secrets["SUPABASE_URL"].strip().rstrip("/")
        key = st.secrets["SUPABASE_KEY"].strip()
        if not key.startswith("sb_publishable_"):
            st.error("Configure the Supabase publishable key for this app.")
            st.stop()
        st.session_state["_cloud"] = create_client(url, key)
    return st.session_state["_cloud"]


def logout():
    try:
        if "_cloud" in st.session_state:
            cloud().auth.sign_out({"scope": "local"})
    except Exception:
        st.session_state["_logout_warning"] = True
    finally:
        warning = st.session_state.get("_logout_warning", False)
        st.session_state.clear()
        if warning:
            st.session_state["_notice"] = "Local session cleared. Could not verify server sign-out."


# Account screens. Keep all styles scoped to this view.
def account_art():
    from base64 import b64encode
    from random import Random
    rng = Random(17)
    forest = []
    for x in range(-10, 541, 9):
        y = 304 + 42 * (1 - abs(x - 285) / 285)
        height = rng.randrange(20, 78) * (0.36 + abs(x - 285) / 290)
        forest.append(f'<use href="#pine" transform="translate({x} {y}) scale({height/90:.3f})"/>')
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 380">
    <defs>
    <linearGradient id="sky" x2="0" y2="1">
    <stop stop-color="#12483e"/><stop offset=".62" stop-color="#76bc97"/><stop offset="1" stop-color="#ffdb9f"/>
    </linearGradient>
    <path id="pine" fill="#082f2b" d="M0 -90L-12 -57L-6 -60L-19 -34L-9 -38L-24 -4L-2 -7V7H2V-7L22 -4L10 -38L18 -34L6 -60L12 -57Z"/>
    </defs>
    <path fill="url(#sky)" d="M0 0H520V380H0Z"/>
    <circle cx="347" cy="158" r="88" fill="#fff3ba" opacity=".12"/>
    <circle cx="347" cy="158" r="64" fill="#fff3ba" opacity=".16"/>
    <circle cx="347" cy="158" r="47" fill="#ffedb6"/>
    <path fill="#579781" d="M0 160L86 184L169 126L196 144L213 140L300 197L382 161L404 165L490 119L520 126V380H0Z"/>
    <path fill="#367968" d="M0 116L31 124L119 192L145 187L251 237L410 190L438 193L520 152V380H0Z"/>
    <path fill="#1c6053" d="M0 181Q105 201 209 263Q363 249 520 198V380H0Z"/>
    <path fill="#10483f" d="M0 226Q190 316 284 287T520 242V380H0Z"/>
    <path fill="#87c6a3" d="M290 275Q213 283 274 291T265 311Q110 320 251 346L350 380H455Q397 347 291 331T292 308Q358 296 281 288T290 275"/>
    <path fill="none" stroke="#174a40" stroke-width="2" stroke-linecap="round" d="M182 87q7 -2 12 4q5 -9 14 -8M221 67q5 -1 9 3q4 -6 10 -6M243 102q4 -1 8 2q2 -5 8 -5"/>
    <path fill="#082f2b" d="M0 294L285 336L520 300V380H0Z"/>
    """ + "".join(forest) + "</svg>"
    return b64encode(svg.encode()).decode("ascii")


def account_page(name):
    st.session_state["_account_page"] = name
    st.session_state.pop("_auth_note", None)


def login_screen():
    state = st.session_state
    mode = state.get("_account_page", "Sign in")
    reset = "Enter reset code"
    forgot = "Forgot password"
    resend = "Resend confirmation"
    register = "Create account"
    titles = {
        "Sign in": ("Welcome back", "Sign in to view your history and goals.", "Sign in"),
        register: ("Create your account", "Save your estimates and track your progress.", "Create account"),
        forgot: ("Reset your password", "Enter your account email to request a one-time code.", "Send reset code"),
        reset: ("Choose a new password", "Use the code from your most recent reset email.", "Update password"),
        resend: ("Confirm your email", "Request a new account confirmation link.", "Send confirmation link"),
    }
    title, hint, submit = titles[mode]
    st.markdown("""<style>
    .st-key-ecoAccess{max-width:1020px;margin:clamp(0px,5vh,60px) auto}
    .st-key-ecoAccess [data-testid="stForm"]{border:0;padding:0}
    .st-key-ecoCard{background:#132127;color:#eaf6f4;border:1px solid #28413f;border-radius:23px;padding:clamp(20px,3vw,40px)}
    .st-key-ecoCard label p{color:#e1eeeb!important}
    .st-key-ecoCard button{border-radius:10px;min-height:43px}
    .st-key-ecoCard button[kind="tertiary"]{color:#7ce5bc;min-height:30px}
    .st-key-ecoCard [data-baseweb="input"]{border-radius:10px}
    .st-key-ecoCard input{min-height:44px}
    .st-key-ecoTabs [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:5px;background:#0b171b;padding:5px;border-radius:13px}
    .st-key-ecoTabs [data-testid="stColumn"]{min-width:0!important;flex:1!important}
    .st-key-ecoTabs button{background:transparent!important;color:#b4ccc7!important;border:none!important;min-height:38px}
    .st-key-ecoTabs button[kind="primary"]{background:#1d493e!important;color:#95f1ce!important}
    .ecoIntro{position:relative;overflow:hidden;background:#12483e;border-radius:23px;color:#f4fff8;min-height:530px}
    .ecoIntro img{position:absolute;bottom:0;width:100%;left:0}
    .ecoCopy{position:relative;padding:36px 36px 0;background:linear-gradient(#12483e 82%,transparent);padding-bottom:40px}
    .ecoCopy .brand{margin-bottom:46px;font-size:24px}
    .ecoCopy strong{display:block;letter-spacing:-1.6px;font-size:clamp(32px,3.2vw,46px);line-height:1.1}
    .ecoCopy small,.ecoHint{display:block;color:#b7d0ca;font-size:15px;line-height:1.5;margin-top:10px}
    .ecoCopy small{color:#d0eee2;max-width:310px}
    .ecoTitle{font-weight:700;font-size:28px;letter-spacing:-.9px;line-height:1.2}
    .ecoHint{margin:5px 0 4px}
    @media(max-width:760px){
      .st-key-ecoAccess [data-testid="stHorizontalBlock"]:has(.ecoIntro){flex-wrap:wrap!important}
      .st-key-ecoAccess [data-testid="stColumn"]:has(.ecoIntro),.st-key-ecoAccess [data-testid="stColumn"]:has(.st-key-ecoCard){flex:1 1 100%!important;min-width:100%!important}
      .st-key-ecoAccess{margin:0 auto}
      .ecoIntro{min-height:86px}
      .ecoIntro img{width:50%;bottom:-20%}
      .ecoIntro img{left:auto;right:0;mask-image:linear-gradient(90deg,transparent,black 45%)}
      .ecoCopy{padding:22px;background:none}
      .ecoCopy .brand{margin:0}
      .ecoCopy strong,.ecoCopy small{display:none}
      .st-key-ecoCard{padding:19px}
    }
    </style>""", unsafe_allow_html=True)
    with st.container(key="ecoAccess"):
        scene, form = st.columns([1, 1.08], gap="medium")
        with scene:
            st.markdown(f'<div class="ecoIntro"><img alt="" src="data:image/svg+xml;base64,{account_art()}">'
                        '<div class="ecoCopy"><div class="brand">Eco<b>Track</b></div>'
                        '<strong>See how your<br>habits add up.</strong>'
                        '<small>Compare your footprint estimates and try small changes to your routine.</small></div></div>',
                        unsafe_allow_html=True)
        with form, st.container(key="ecoCard"):
            if mode in ("Sign in", register):
                with st.container(key="ecoTabs"):
                    for col, item in zip(st.columns(2), ("Sign in", register)):
                        col.button(item, key="tab_" + item, width="stretch",
                                   type="primary" if mode == item else "secondary",
                                   on_click=account_page, args=(item,))
            else:
                st.button("← Back to sign in", type="tertiary", on_click=account_page, args=("Sign in",))
            st.markdown(f'<div class="ecoTitle" role="heading" aria-level="1">{title}</div>'
                        f'<div class="ecoHint">{hint}</div>', unsafe_allow_html=True)
            for key in ("_notice", "_auth_note"):
                if key in state:
                    st.info(state.pop(key))
            password = confirm = code = ""
            with st.form("auth_" + mode, clear_on_submit=True, border=False):
                email = st.text_input("Email", value=state.get("_auth_email", ""),
                                      placeholder="you@example.com", autocomplete="email").strip()
                if mode == reset:
                    code = st.text_input("Email code", type="password", autocomplete="one-time-code").strip()
                if mode in ("Sign in", register, reset):
                    password = st.text_input("New password" if mode == reset else "Password",
                                             type="password", autocomplete="current-password" if mode == "Sign in" else "new-password")
                    if mode != "Sign in":
                        confirm = st.text_input("Repeat password", type="password", autocomplete="new-password")
                        st.markdown('<div class="ecoHint">Use at least 12 characters and a unique password.</div>', unsafe_allow_html=True)
                submitted = st.form_submit_button(submit, type="primary", width="stretch")
            if mode == "Sign in":
                st.button("Forgot password?", type="tertiary", on_click=account_page, args=(forgot,))
            if mode in ("Sign in", register):
                st.button("Resend confirmation email", type="tertiary", on_click=account_page, args=(resend,))
            if mode == forgot:
                st.button("I already have a code", type="tertiary", on_click=account_page, args=(reset,))
            if mode == reset:
                st.button("Request another code", type="tertiary", on_click=account_page, args=(forgot,))
            if mode == register:
                st.markdown('<div class="ecoHint">Supabase stores your inputs, results and goal. Previous local records stay on the original device.</div>', unsafe_allow_html=True)
            if submitted:
                handle_account(mode, email, password, confirm, code)


def handle_account(mode, email, password, confirm, code):
    state = st.session_state
    if email.count("@") != 1 or not all(email.split("@")) or any(c.isspace() for c in email):
        st.warning("Enter your full email address.")
        return
    state["_auth_email"] = email
    if mode in ("Create account", "Enter reset code"):
        if len(password) < 12 or password != confirm:
            st.warning("Enter the same password twice using at least 12 characters.")
            return
    if mode == "Sign in" and not password:
        st.warning("Enter your password.")
        return
    auth = cloud().auth
    try:
        if mode == "Forgot password":
            auth.reset_password_for_email(email)
            account_page("Enter reset code")
            state["_auth_note"] = "If eligible, check your inbox and spam folder for the code."
            st.rerun()
        if mode == "Enter reset code":
            if not code:
                st.warning("Enter the code from your email.")
                return
            try:
                result = auth.verify_otp({"type": "recovery", "email": email, "token": code})
                if not result.session:
                    st.warning("Request a new code.")
                    return
                auth.update_user({"password": password})
            finally:
                logout()
            account_page("Sign in")
            state["_notice"] = "Password changed. Sign in with your new password."
            st.rerun()
        if mode == "Resend confirmation":
            auth.resend({"type": "signup", "email": email})
            account_page("Sign in")
            state["_auth_note"] = "If confirmation is pending, check your inbox for the latest link."
            st.rerun()
        credentials = {"email": email, "password": password}
        if mode == "Create account":
            result = auth.sign_up(credentials)
            if not result.session:
                account_page("Sign in")
                state["_auth_note"] = "Check your inbox for a confirmation link. Already confirmed? Sign in below."
                st.rerun()
        else:
            result = auth.sign_in_with_password(credentials)
        if result.session and result.user:
            state["_owner"] = result.user.id
            for k in ("_account_page", "_auth_email", "_auth_note"):
                state.pop(k, None)
            st.rerun()
        st.warning("Sign in to continue.")
    except AuthError as error:
        reason = getattr(error, "code", None)
        if reason == "email_not_confirmed":
            st.warning("Confirm your email or select Resend confirmation email.")
        elif getattr(error, "status", None) in (429, "429") or reason in ("over_email_send_rate_limit", "over_request_rate_limit"):
            st.warning("Too many requests. Wait before trying again.")
        elif mode == "Enter reset code":
            account_page(mode)
            state["_auth_email"] = email
            message = {"same_password": "Choose a password different from your current one.",
                       "weak_password": "Choose a stronger password.",
                       "otp_expired": "This code has expired or was already used."}.get(reason, "Reset failed.")
            st.error(f"{message} Request a fresh code and retry. ({reason or 'unknown'})")
        elif mode == "Sign in":
            st.warning("Sign-in failed. Check your email and password or request a reset.")
        else:
            st.warning("Request failed. Check your details and try again later.")


def user_history(uid):
    history = []
    while True:
        start = len(history)
        rows = (cloud().table("calculations").select("id,inputs,footprint,created_at")
                .eq("user_id", uid).order("created_at").order("id")
                .range(start, start + 499).execute().data)
        for row in rows:
            stamp = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
            history.append((row["inputs"], float(row["footprint"]),
                            stamp.astimezone(IST).strftime("%Y-%m-%d %H:%M IST")))
        if len(rows) < 500:
            return history


def save_run(uid, fields, value):
    cloud().table("calculations").insert({
        "user_id": uid, "inputs": fields, "footprint": float(value)
    }).execute()


def clear_runs(uid):
    # The database derives ownership from the session, never a supplied ID.
    cloud().rpc("clear_ecotrack_history", {}).execute()
    for key in list(st.session_state):
        if key not in ("_owner", "_cloud", "page"):
            del st.session_state[key]


def read_goal(uid):
    rows = cloud().table("goals").select("baseline,target").eq("user_id", uid).limit(1).execute().data
    if not rows:
        return None
    base, target = float(rows[0]["baseline"]), float(rows[0]["target"])
    if base > 0 and 0 <= target < base:
        pct = round(100 * (1 - target / base))
        if 1 <= pct <= 90 and abs(base * (1 - pct/100) - target) <= max(1e-8, base*1e-9):
            return base, pct
    st.warning("The saved target is outside the supported whole-percent goals. Saving a new goal replaces it.")
    return None


def save_goal(uid, baseline, pct):
    cloud().table("goals").upsert({
        "user_id": uid, "baseline": float(baseline),
        "target": float(baseline) * (1 - int(pct) / 100)
    }, on_conflict="user_id").execute()


def goal_values(goal, score):
    base, pct = goal
    end = base * (1-pct/100)
    return end, (base-score)/(base-end), max(0, score-end)


def report(history, median, goal, trials, together, sample=False):
    """One-page A4 summary of saved results. No email or account ID in the file."""
    profile, score, stamp = history[-1]
    buf = BytesIO()
    pdf = canvas.Canvas(buf, pagesize=(595,842))
    pdf.setTitle("EcoTrack | Footprint summary")
    pdf.setAuthor("EcoTrack")
    ink,green,muted,pale = "#103C38","#087359","#4E6968","#EAF6F0"
    def box(x,y,w,h,color,r=0):
        pdf.setFillColor(HexColor(color))
        pdf.roundRect(x,842-y-h,w,h,r,fill=1,stroke=0)
    def label(x,y,text,size=11,color=ink,bold=False,right=False,width=520):
        font = "Helvetica-Bold" if bold else "Helvetica"
        text = str(text)
        size = min(size, width*size/max(1,pdf.stringWidth(text,font,size)))
        pdf.setFillColor(HexColor(color))
        pdf.setFont(font,size)
        (pdf.drawRightString if right else pdf.drawString)(x,842-y,text)
    def stroke(x,y,u,v,color,weight=1):
        pdf.setStrokeColor(HexColor(color))
        pdf.setLineWidth(weight)
        pdf.line(x,842-y,u,842-v)
    box(0,0,595,115,ink)
    pdf.saveState()
    clip=pdf.beginPath()
    clip.rect(365,727,230,115)
    pdf.clipPath(clip,stroke=0)
    pdf.setStrokeColor(HexColor("#276055"))
    for r in range(16,240,11):
        pdf.circle(539,697,r,stroke=1,fill=0)
    pdf.restoreState()
    label(34,30,"EcoTrack",16,"#8CE6C3",True)
    label(561,30,"ILLUSTRATIVE SAMPLE" if sample else "PERSONAL REPORT",9,"#DBFAEA",True,True)
    label(34,69,"Your footprint",28,"#FFFFFF",True)
    label(34,94,f"Last saved {stamp}    /    {len(history):,} saved calculation{'s' if len(history)>1 else ''}",10,"#C9EBE1")
    if goal:
        end, progress, remaining = goal_values(goal,score)
    stats = [("Latest estimate",score,"Dataset units"),
             ("Previous estimate",history[-2][1] if len(history)>1 else None,
              difference(score,history[-2][1]) if len(history)>1 else "First calculation"),
             ("Dataset median",median,difference(score,median))]
    for i,(name,value,note) in enumerate(stats):
        x=34+i*179
        box(x,133,169,82,pale if not i else "#F2F5F5",9)
        label(x+13,153,name,10,muted)
        label(x+13,181,f"{value:,.2f}" if value is not None else "-",21,green if not i else ink,True,width=143)
        label(x+13,202,note,10,muted,width=143)
    label(34,246,"Recent estimates",16,ink,True)
    label(561,246,"Dataset units  /  by calculation number",10,muted,right=True)
    recent=history[-12:]
    vals=[r[1] for r in recent]
    pad=max(1,abs(score)*.01,(max(vals)-min(vals))*.15)
    low,high=min(vals)-pad,max(vals)+pad
    for i in range(3):
        y=270+i*38
        label(91,y+3,f"{high-(high-low)*i/2:,.1f}",9,muted,right=True,width=56)
        stroke(100,y,549,y,"#DCE7E3")
    points=[]
    for i,val in enumerate(vals):
        x=100+449*i/(len(vals)-1) if len(vals)>1 else 325
        y=346-(val-low)*76/(high-low)
        if points:
            stroke(*points[-1],x,y,green,2)
        points.append((x,y))
        label(x-6,364,f"#{len(history)-len(vals)+i+1}",9,muted,width=30)
    for x,y in points:
        pdf.setFillColor(HexColor(green))
        pdf.circle(x,842-y,3.5,fill=1,stroke=0)
    box(34,385,527,99,pale,10)
    label(49,409,"Reduction goal",15,ink,True)
    if goal:
        fraction=min(1.,max(0.,progress))
        label(545,409,f"{fraction:.0%} of goal reached",11,green,True,True)
        label(49,430,f"Baseline {goal[0]:,.2f}    /    Target {end:,.2f}    /    Planned reduction {goal[1]}%",11)
        box(49,441,496,6,"#CBDFD6",3)
        if fraction:
            box(49,441,496*fraction,6,green,min(3,248*fraction))
        label(49,469,("Goal reached" if remaining<=0 else f"{remaining:,.2f} units remaining")+
              "    /    "+difference(score,goal[0])+" from baseline",10,muted)
    else:
        label(49,435,"You have no saved goal yet.")
        label(49,458,"Open Goals to set a target from your latest estimate.",11,muted)
    label(34,516,"Changes to explore",16,ink,True)
    label(561,516,"Compared with your latest estimate",10,muted,right=True)
    box(34,529,527,25,ink,5)
    for x,t in [(45,"Change"),(331,"Inputs"),(447,"Estimate"),(549,"Difference")]:
        label(x,546,t,10,"#FFFFFF",True,x>45)
    rows=[(name,f"{old:,} to {new:,}",val) for val,name,old,new in sorted(trials)]
    if together is not None:
        rows.append(("All changes together","Combined",together))
    for i,(name,inputs,val) in enumerate(rows):
        y=555+i*29
        combo=inputs=="Combined"
        box(34,y,527,28,pale if combo else "#F3F6F5" if i%2 else "#FFFFFF")
        label(45,y+18,name,10,ink,combo,width=190)
        label(331,y+18,inputs,10,ink,combo,True,89)
        label(447,y+18,f"{val:,.2f}",10,ink,combo,True,103)
        label(549,y+18,difference(val,score),10,green if val<score else ink,True,True,94)
    if not rows:
        label(45,578,"None of the tested individual changes lowered this estimate.")
        label(45,601,"Open the simulator to explore other combinations.",11,muted)
    label(34,692,"Each individual change is tested separately. Combined estimates use a new model prediction.",10,muted)
    stroke(34,710,561,710,"#CFDFDA")
    label(34,733,"Saved routine",12,ink,True)
    label(34,753,f"{pretty(profile['transport'])} travel    /    {profile[DIST]:,} km per month    /    {profile[BAGS]} bags per week    /    {profile[CLOTHES]} new clothing items per month",10,muted)
    label(34,772,f"Diet: {pretty(profile['diet'])}    /    Heating: {pretty(profile['heating_energy_source'])}",10,muted)
    box(0,790,595,52,ink)
    label(34,811,"The model uses synthetic data. Physical units and the reporting period are unverified.",10,"#E2F3EC")
    label(34,827,"Projected changes do not guarantee real-world emission reductions.",10,"#BDE6D4")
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


def dashboard_overview(history, goal, target):
    """Compare snapshots. A sum of repeated predictions would be misleading."""
    score = history[-1][1]
    median = float(target.median())
    months = {}
    for i, (_, value, stamp) in enumerate(history, 1):
        month = stamp[:7]
        months[month] = (i, value, stamp)
    hero("Your footprint", f"{history[-1][2]} · {len(history):,} saved calculation{'s' if len(history)!=1 else ''}")
    st.markdown("""<style>
    .ecoStats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:16px 0}
    .ecoStats article{padding:18px;background:#132128;border:1px solid #2a4145;border-radius:16px}
    .ecoStats article:first-child{background:linear-gradient(120deg,#13443e,#12322f)}
    .ecoStats span,.ecoStats small{display:block;color:#bed2d3;font-size:14px}
    .ecoStats strong{display:block;font-variant-numeric:tabular-nums;font-size:clamp(21px,2vw,29px);line-height:1.35;margin:7px 0;letter-spacing:-.6px;color:#88ecc8}
    .ecoStats small{font-size:13px;color:#a6bfc1}
    @media(max-width:900px){.ecoStats{grid-template-columns:repeat(2,minmax(0,1fr))}.ecoStats article{padding:12px}}
    @media(max-width:380px){.ecoStats{grid-template-columns:1fr}}
    </style>""", unsafe_allow_html=True)
    if goal:
        end, progress, left = goal_values(goal, score)
    previous = history[-2][1] if len(history)>1 else None
    cards = [
        ("Latest estimate", f"{score:,.2f}", "Dataset units"),
        ("Previous estimate", f"{previous:,.2f}" if previous is not None else "—",
         difference(score, previous) if previous is not None else "First calculation"),
        ("Dataset median", f"{median:,.2f}", difference(score, median)),
        ("Goal target", f"{end:,.2f}" if goal else "Not set",
         f"{goal[1]}% below baseline" if goal else "Choose a reduction goal")
    ]
    st.markdown('<div class="ecoStats">'+''.join(
        f'<article><span>{name}</span><strong>{val}</strong><small>{note}</small></article>'
        for name,val,note in cards)+'</div>',unsafe_allow_html=True)
    trend, plan = st.columns([1.55,1],gap="medium")
    with trend:
        st.subheader("Estimate trend")
        period = st.radio("Group results", ["Recent runs", "Monthly"], horizontal=True,
                          label_visibility="collapsed",key="eco_period")
        monthly = period == "Monthly"
        if monthly:
            labels = [datetime.strptime(m,"%Y-%m").strftime("%b %Y") for m in months]
            values = list(months.values())
            note = "Last saved estimate in each active month (IST). Months without a calculation are omitted."
        else:
            values = [(i,y,t) for i,(_,y,t) in enumerate(history,1)][-12:]
            labels = [f"#{i}" for i,_,_ in values]
            note = "Up to 12 recent calculations, in the order saved."
        fig = go.Figure(go.Scatter(x=labels, y=[v[1] for v in values],
                     customdata=[v[2] for v in values], mode="lines+markers",
                     line=dict(color="#72e6bb",width=3),marker=dict(size=8),
                     hovertemplate="%{customdata}<br>%{y:,.2f} units<extra></extra>"))
        if goal:
            fig.add_hline(y=end,line_dash="dot",line_color="#ffcb79")
            note += " Gold marks your target."
        fig.update_xaxes(type="category",showgrid=False,nticks=6)
        fig.update_yaxes(tickformat=",.1f",automargin=True)
        chart(fig,215)
        st.caption(note)
        if len(values)==1:
            st.caption("A second active month will show a comparison." if monthly else "Save another calculation to compare estimates.")
    with plan:
        st.subheader("Goal progress")
        with st.container(border=True):
            if goal:
                st.metric("Share of goal reached",f"{max(0,min(progress,1)):.0%}",help="Share of your planned reduction reached.")
                st.progress(max(0.,min(1.,progress)))
                st.write("Target reached" if left<=0 else f"**{left:,.2f}** units remaining")
                st.caption(f"Starting estimate {goal[0]:,.2f} · Target {end:,.2f}")
                if progress<0:
                    st.caption("Your latest estimate is above your starting point.")
            else:
                st.write("Choose a target based on your latest estimate.")
                st.caption("Only saved calculations update your progress. Scenarios stay separate.")
            st.button("Manage goal" if goal else "Choose a goal",on_click=navigate,args=(PAGES[4],),width="stretch")
    st.caption("These are model estimates in dataset units. The physical unit and reporting period are unverified.")
    st.divider()


def restore_draft(saved):
    for key in list(st.session_state):
        if key.startswith("input_"):
            del st.session_state[key]
    st.session_state.draft = saved.copy()


def try_changes(changes):
    st.session_state["reset"] = st.session_state.get("reset", 0) + 1
    st.session_state["_scenario"] = changes
    navigate(PAGES[2])


def main():
    st.set_page_config(page_title="EcoTrack | Footprint", page_icon="🌿", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if not all(k in st.secrets for k in ("SUPABASE_URL", "SUPABASE_KEY")):
        st.error("Configure SUPABASE_URL and SUPABASE_KEY in Streamlit secrets.")
        st.stop()
    if "_owner" not in st.session_state:
        login_screen()
        return
    verified = cloud().auth.get_user()
    if not verified or not verified.user or verified.user.id != st.session_state["_owner"]:
        logout()
        st.rerun()
    uid, username = verified.user.id, verified.user.email
    for path in (MODEL, DATA):
        if not path.is_file():
            st.error(f"Missing {path}. Check the project folder structure.")
            st.stop()
    model, df = load(MODEL.stat().st_mtime_ns, DATA.stat().st_mtime_ns)
    target = df["carbon_emission"]

    state = st.session_state
    view = state.setdefault("page", PAGES[0])
    history = user_history(uid)
    draft = state.setdefault("draft",history[-1][0].copy() if history else {})
    if view != PAGES[2]:
        state.pop("_scenario", None)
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
        hero("Estimate your footprint", "Review your latest inputs or try a different routine." if history else "Start with the example values and personalize all four sections.")
        st.caption("Your preview updates as you edit. Only Save estimate adds a calculation to your history.")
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

        travel, home, waste, habits = st.tabs(["01  Travel", "02  Home & food", "03  Waste", "04  Lifestyle"])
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
            a, b = st.columns(2)
            with a:
                pick("waste_bag_size", "Bag size")
                number(BAGS, "Bags per week")
            with b:
                pick("recycling", "Materials recycled")
                st.caption("Choose the closest combination of materials you usually recycle.")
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
        preview = estimate(model, fields)
        changed = [k for k in fields if history and history[-1][0].get(k) != fields[k]]
        st.divider()
        a,b,c = st.columns(3)
        a.metric("Preview · dataset units", f"{preview:,.2f}")
        b.metric("Compared with latest", difference(preview, history[-1][1]) if history else "First estimate")
        c.metric("Compared with median", difference(preview, float(target.median())))
        if changed:
            with st.expander(f"Review changes ({len(changed)})"):
                for k in changed:
                    old, new = history[-1][0].get(k), fields[k]
                    st.write(f"{pretty(k)}  ·  {old} → {new}")
        elif history:
            st.caption("These inputs match your latest calculation. Save again only if you want another dated record.")
        save, undo = st.columns(2)
        if save.button("Save estimate",type="primary",width="stretch"):
            save_run(uid,fields,preview)
            navigate(PAGES[1])
            st.rerun()
        if history:
            undo.button("Restore latest inputs", on_click=restore_draft, args=(history[-1][0],),
                        disabled=not changed, width="stretch")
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
        hero("Calculation history","Your calculations are saved in your cloud account. Download a CSV to keep a separate copy.")
        if len(history)>1:
            chart(go.Figure(go.Scatter(x=list(range(1,len(history)+1)),y=[r[1] for r in history],
                mode="lines+markers",line_color="#72e6bb",fill="tozeroy")).update_layout(
                xaxis_title="Calculation number",yaxis_title="Estimate",xaxis_dtick=1 if len(history)<12 else None),190)
        for i in range(len(history)-1,-1,-1):
            x,y,when = history[i]
            with st.expander(f"#{i+1}  ·  {when}  ·  {y:,.2f} units  ·  Transport: {pretty(x['transport'])}"):
                cols=st.columns(2)
                for j,(k,v) in enumerate(x.items()):
                    cols[j%2].write(f"**{pretty(k)}**  {pretty(v) if isinstance(v,str) else v}")
        records=pd.DataFrame([{"Run":i,"Time":t,"Estimate":round(y,2),**x}
                              for i,(x,y,t) in enumerate(history,1)])
        st.download_button("Download full CSV",records.to_csv(index=False),"footprints.csv","text/csv")
        if st.checkbox("Permanently delete all my saved calculations and my goal from my cloud account on all devices"):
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
            preset = state.get("_scenario", {})
            for key,label in [(DIST,"Travel per month (km)"),(BAGS,"Waste bags per week"),(CLOTHES,"New clothing items per month")]:
                low,high=int(df[key].min()), int(df[key].max())
                if key==DIST:
                    high=min(high,max(low+1,2*int(profile[key]),1000))
                if high>low:
                    updated[key]=st.slider(label,low,high,max(low,min(high,int(preset.get(key,profile[key])))),key=f"sim{key}{len(history)}_{state.get('reset',0)}")
            st.button("Reset to latest inputs", on_click=try_changes, args=({},))
        with right:
            alt=estimate(model,updated)
            gap=round(alt-score,2)
            st.metric("Scenario estimate",f"{alt:,.2f}", f"{gap:+,.2f}" if gap else None,delta_color="inverse")
            st.write("**"+difference(alt,score)+"** compared with your latest estimate.")
            if goal:
                end, _, left = goal_values(goal, alt)
                st.caption(f"Goal {end:,.2f} · " + ("Target met in this scenario" if left<=0 else f"{left:,.2f} units remaining in this scenario"))
            bar=go.Bar(y=["Latest","Scenario"],x=[score,alt],orientation="h",
                       text=[f"{score:,.2f}",f"{alt:,.2f}"],textposition="auto",
                       marker_color=["#83a1b5","#6cdbb1" if gap<0 else "#efbb72" if gap else "#83a1b5"])
            chart(go.Figure(bar).update_layout(bargap=.48,xaxis_title="Dataset units"),205)
        st.caption("Small changes can produce the same prediction. Real-world savings may differ.")
        return

    median=float(target.median())
    dashboard_overview(history,goal,target)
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
        keys={}
        actions = {
            DIST: ("Travel", "km/month", "Combine errands into one trip where practical."),
            BAGS: ("Waste", "bags/week", "Plan meals around food you already have to reduce waste."),
            CLOTHES: ("Clothing", "items/month", "Repair or borrow an item before buying a replacement."),
        }
        for key,change,label in [(DIST,round(profile[DIST]*.8),"Travel fewer km per month"),
                                 (BAGS,profile[BAGS]-1,"Use one fewer bag per week"),
                                 (CLOTHES,profile[CLOTHES]-2,"Buy fewer new clothes per month")]:
            new=max(int(df[key].min()),change)
            if new<profile[key]:
                value=estimate(model,{**profile,key:new})
                if round(score-value, 2) > 0:
                    trials.append((value,label,profile[key],new))
                    keys[label]=key
        combined={}
        together=None
        for value,label,old,new in sorted(trials):
            key=keys[label]
            name, units, tip = actions[key]
            combined[key]=new
            with st.container(border=True):
                st.markdown(f"**{name}**  ·  {difference(value,score)}")
                st.write(f"{old:,} → {new:,} {units}")
                st.caption(tip)
                st.button(f"Try {name.lower()} change", key="try_"+key, on_click=try_changes,
                          args=({key:new},), width="stretch")
        if len(combined)>1:
            together=estimate(model,{**profile, **combined})
            st.markdown("**All changes together**")
            st.write(f"{together:,.2f} units · {difference(together,score)}")
            st.caption("The model evaluates all changes together. Actual savings may vary.")
            st.button("Try all changes",on_click=try_changes,args=(combined,),type="primary",width="stretch")
        if not trials:
            st.caption("None of the three tested changes lowered this estimate. Try another combination.")
            st.button("Open simulator",on_click=try_changes,args=({},),type="primary")
    with st.expander("Practical suggestions"):
        if profile["transport"]=="private":
            st.write("Try sharing a regular drive or combining errands into one trip.")
        if profile["energy_efficiency"]!="yes":
            st.write("Compare electricity use when replacing an appliance.")
        if profile[CLOTHES]>5:
            st.write("Check whether an item can be repaired before replacing it.")
        st.write("Track how many bags you discard this week to check your estimate.")
    a,b,c=st.columns(3)
    a.download_button("Download PDF report",report(history,median,goal,trials,together),
                      "EcoTrack-report.pdf","application/pdf",type="primary",width="stretch")
    b.button("View goal" if goal else "Set a goal",width="stretch",on_click=navigate,args=(PAGES[4],))
    c.button("Edit inputs",width="stretch",on_click=navigate,args=(PAGES[0],))

if __name__=="__main__":
    try:
        main()
    except AuthError:
        logout()
        st.warning("Session expired. Sign in again.")
        st.button("Return to sign in")
    except (APIError, HTTPError) as error:
        code = getattr(error, "code", None) or type(error).__name__
        st.error(f"Cloud request failed ({code}). Check the connection and saved records before retrying.")
        st.button("Return to calculator", on_click=navigate, args=(PAGES[0],))
        st.button("Clear session", on_click=logout)
    except (FileNotFoundError, PermissionError):
        st.error("Check your Streamlit secrets and project file permissions.")
