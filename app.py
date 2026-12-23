import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="LinkedIn Jobs India | EDA Dashboard", page_icon="📊", layout="wide")

NAVY = "#17324D"
BLUE = "#1F6F8B"
ORANGE = "#E07A5F"
PINK = "#B56576"

st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}

    /* Main dashboard headings: clear contrast in Streamlit dark mode */
    .main h1, .main h2, .main h3,
    [data-testid="stHeader"] h1,
    [data-testid="stHeader"] h2,
    [data-testid="stHeader"] h3 {
        color: #F8FAFC !important;
    }

    /* Sidebar: keep its light background, but force readable dark text */
    section[data-testid="stSidebar"] {
        background: #F4F7FA !important;
        border-right: 1px solid #D8E1EA;
    }
    section[data-testid="stSidebar"] *,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div {
        color: #17324D !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF !important;
        border: 1px solid #C8D5E2 !important;
    }
    section[data-testid="stSidebar"] button {
        color: #17324D !important;
        border-color: #AAB9C8 !important;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent;
        border-radius: 8px;
        padding: 4px 6px;
    }
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #E4EDF5 !important;
    }

    /* Metric cards: dark, readable labels and values on a pale card */
    div[data-testid="stMetric"] {
        background: #F4F7FA !important;
        border: 1px solid #D8E1EA;
        padding: 14px;
        border-radius: 12px;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] label *,
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: #17324D !important;
    }

    /* Improve table readability without changing its contents */
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.35);
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data(file):
    raw = pd.read_csv(file)
    d = raw.copy()
    if "Unnamed: 0" in d.columns:
        d = d.drop(columns=["Unnamed: 0"])

    def clean_text(s, decode=False):
        def one(x):
            if pd.isna(x):
                return np.nan
            x = str(x)
            if decode:
                x = html.unescape(x)
            x = re.sub(r"\s+", " ", x).strip()
            return x if x else np.nan
        return s.map(one)

    aliases = {
        "bangalore":"Bengaluru", "bengaluru":"Bengaluru", "bengaluru urban":"Bengaluru",
        "bombay":"Mumbai", "mumbai":"Mumbai", "navi mumbai":"Mumbai Metropolitan",
        "thane":"Mumbai Metropolitan", "mumbai metropolitan region":"Mumbai Metropolitan",
        "gurgaon":"Gurugram", "gurugram":"Gurugram", "new delhi":"Delhi NCR",
        "delhi":"Delhi NCR", "delhi ncr":"Delhi NCR", "noida":"Delhi NCR",
        "greater noida":"Delhi NCR", "faridabad":"Delhi NCR", "ghaziabad":"Delhi NCR",
        "hyderabad":"Hyderabad", "secunderabad":"Hyderabad", "pune":"Pune",
        "chennai":"Chennai", "madras":"Chennai", "kolkata":"Kolkata", "calcutta":"Kolkata",
        "ahmedabad":"Ahmedabad", "gandhinagar":"Ahmedabad", "kochi":"Kochi",
        "cochin":"Kochi", "thiruvananthapuram":"Thiruvananthapuram",
        "trivandrum":"Thiruvananthapuram", "jaipur":"Jaipur", "indore":"Indore",
        "chandigarh":"Chandigarh", "coimbatore":"Coimbatore", "nagpur":"Nagpur",
        "surat":"Surat", "vadodara":"Vadodara", "bhubaneswar":"Bhubaneswar",
        "visakhapatnam":"Visakhapatnam", "vizag":"Visakhapatnam", "lucknow":"Lucknow",
        "mysuru":"Mysuru", "mysore":"Mysuru", "remote":"Remote"
    }
    def norm_city(x):
        if pd.isna(x) or not str(x).strip():
            return np.nan
        s = re.sub(r"\s+", " ", str(x)).strip()
        low = s.lower()
        if low in {"india", "indian"}:
            return "Country-level / Unspecified"
        if "remote" in low or "work from home" in low or re.search(r"\bwfh\b", low):
            return "Remote"
        first = s.split(",")[0].strip().lower()
        if first in aliases:
            return aliases[first]
        for a, b in aliases.items():
            if re.search(rf"\b{re.escape(a)}\b", low):
                return b
        return s.split(",")[0].strip().title()

    def role_family(title):
        if pd.isna(title) or not str(title).strip():
            return "Unclassified / Missing title"
        t = str(title).lower()
        rules = [
            ("Data Scientist", [r"\bdata scientist\b", r"\bapplied scientist\b", r"\bdecision scientist\b", r"\bquantitative researcher\b"]),
            ("AI / ML Engineer", [r"\bmachine learning\b", r"\bml engineer\b", r"\bai engineer\b", r"\bartificial intelligence\b", r"\bnlp\b", r"\bdeep learning\b", r"\bgenerative ai\b", r"\bgenai\b"]),
            ("Data Engineer", [r"\bdata engineer\b", r"\betl\b", r"\bbig data\b", r"\bspark engineer\b", r"\banalytics engineer\b", r"\bdata platform engineer\b"]),
            ("BI / Analytics", [r"\bbi analyst\b", r"\bbi developer\b", r"\bbusiness intelligence\b", r"\bpower bi\b", r"\btableau\b", r"\blooker\b", r"\breporting analyst\b"]),
            ("Data Analyst", [r"\bdata analyst\b", r"\bjunior analyst\b", r"\banalytics associate\b", r"\bmis executive\b", r"\bdata analysis\b"]),
            ("Business / Domain Analyst", [r"\bbusiness analyst\b", r"\bproduct analyst\b", r"\boperations analyst\b", r"\bmarketing analyst\b", r"\bfinancial analyst\b", r"\bfinance analyst\b", r"\bsystems analyst\b", r"\bprocess analyst\b"]),
            ("Data / Analytics Management", [r"\bhead of data\b", r"\bdata manager\b", r"\banalytics manager\b", r"\blead data\b", r"\bvp of data\b", r"\bdirector of analytics\b"]),
            ("Software / IT Engineering", [r"\bsoftware engineer\b", r"\bsoftware developer\b", r"\bbackend\b", r"\bback-end\b", r"\bfront end\b", r"\bfrontend\b", r"\bfull stack\b", r"\bsde\b", r"\bweb developer\b", r"\bdevops\b", r"\bsystem administrator\b", r"\bnetwork engineer\b", r"\bit support\b", r"\bqa engineer\b", r"\btest engineer\b", r"\bcloud engineer\b"]),
            ("Product / Project Management", [r"\bproduct manager\b", r"\bproject manager\b", r"\bprogram manager\b", r"\bscrum master\b", r"\bproject coordinator\b"]),
            ("Sales / Business Development", [r"\bsales\b", r"\bbusiness development\b", r"\baccount executive\b", r"\brelationship manager\b", r"\bpresales\b"]),
            ("Marketing / Communications", [r"\bmarketing\b", r"\bsocial media\b", r"\bcontent\b", r"\bcopywriter\b", r"\bcommunications\b", r"\bseo\b", r"\bbrand\b"]),
            ("Finance / Accounting", [r"\baccountant\b", r"\baccounting\b", r"\bauditor\b", r"\btax\b", r"\btreasury\b", r"\bfinancial controller\b"]),
            ("Human Resources", [r"\bhuman resources\b", r"\bhr\b", r"\brecruiter\b", r"\btalent acquisition\b", r"\bpeople partner\b"]),
            ("Design / Creative", [r"\bdesigner\b", r"\bdesign\b", r"\bui\b", r"\bux\b", r"\bcreative\b", r"\bartist\b"]),
            ("Operations / Administration", [r"\boperations\b", r"\badministrator\b", r"\badmin\b", r"\boffice manager\b", r"\bsupply chain\b", r"\blogistics\b"]),
            ("Customer Support / Service", [r"\bcustomer support\b", r"\bcustomer service\b", r"\bcall center\b", r"\bhelpdesk\b", r"\btechnical support\b"]),
        ]
        for name, patterns in rules:
            if any(re.search(p, t) for p in patterns):
                return name
        return "Other / Unclassified"

    for col in ["title", "companyName", "city", "state", "contractType", "experienceLevel", "workType", "sector", "postedTime", "recently_posted_jobs"]:
        if col in d.columns:
            d[col + "_clean"] = clean_text(d[col], decode=(col in ["title", "companyName"]))
    d["city_clean"] = d["city_clean"].map(norm_city)
    d["state_clean"] = d["state_clean"].replace({"India":"Country-level / Unspecified", "Indian":"Country-level / Unspecified"})
    flag = d["experienceLevel_clean"].str.casefold().isin(["full-time","part-time","contract","temporary","internship"]).fillna(False)
    d.loc[flag, "experienceLevel_clean"] = "Needs review (employment-type value)"
    d["role_family"] = d["title_clean"].map(role_family)
    d["publishedAt_dt"] = pd.to_datetime(d["publishedAt"], format="%Y-%m-%d", errors="coerce")
    d["year_month"] = d["publishedAt_dt"].dt.to_period("M").astype(str).where(d["publishedAt_dt"].notna())
    d["day_of_week"] = d["publishedAt_dt"].dt.day_name()
    return raw, d

st.title("📊 LinkedIn Jobs India — EDA Dashboard")
st.caption("An interactive exploration of Indian LinkedIn job postings. Descriptive analysis only — no machine learning, prediction, or imputation.")

uploaded = st.sidebar.file_uploader("Upload the original LinkedIn Jobs CSV", type=["csv"])
default_path = Path(__file__).with_name("LinkedIn_Jobs_Data_India.csv")
if uploaded is not None:
    raw, df = load_data(uploaded)
elif default_path.exists():
    raw, df = load_data(str(default_path))
else:
    st.info("Upload `LinkedIn_Jobs_Data_India.csv` using the sidebar to open the dashboard.")
    st.stop()

total = len(df)
page = st.sidebar.radio("Explore EDA sections", [
    "Overview", "1. Job Title Distribution", "2. Company-wise Job Postings",
    "3. City and State Distribution", "4. Experience Level Analysis",
    "5. Employment Type Analysis", "6. Industry and Sector Analysis",
    "7. Applications Count Analysis", "8. Job Posting Date Trends",
    "9. Missing Value Analysis"
])

def top_chart(series, title, x_label="Number of Job Postings", n=15):
    counts = series.fillna("Missing").value_counts().head(n).sort_values()
    fig = px.bar(counts, x=counts.values, y=counts.index, orientation="h",
                 labels={"x": x_label, "y": ""}, title=title, text=counts.values,
                 color_discrete_sequence=[BLUE])
    fig.update_traces(textposition="outside")
    fig.update_layout(height=max(420, 28*len(counts)), margin=dict(l=20,r=40,t=60,b=20))
    st.plotly_chart(fig, use_container_width=True)

if page == "Overview":
    st.subheader("Project Overview")
    a,b,c,d = st.columns(4)
    a.metric("Job postings", f"{total:,}")
    b.metric("Raw columns", f"{raw.shape[1]}")
    c.metric("Unique companies", f"{df['companyId'].nunique():,}")
    d.metric("Exact duplicate rows", f"{int(raw.duplicated().sum()):,}")
    st.markdown("### Dataset snapshot")
    st.write("The dashboard uses the uploaded original CSV. Derived cleaned fields are created separately in memory; the source file is not modified.")
    st.dataframe(raw.head(10), use_container_width=True)
    st.markdown("### Quick highlights")
    metrics = [
        ("Most common job title", df["title_clean"].value_counts().index[0], int(df["title_clean"].value_counts().iloc[0])),
        ("Top hiring company", df["companyName_clean"].value_counts().index[0], int(df["companyName_clean"].value_counts().iloc[0])),
        ("Top city (standardized)", df["city_clean"].value_counts().index[0], int(df["city_clean"].value_counts().iloc[0])),
        ("Most common experience level", df["experienceLevel_clean"].value_counts().index[0], int(df["experienceLevel_clean"].value_counts().iloc[0])),
    ]
    for label, value, count in metrics:
        st.write(f"**{label}:** {value} — {count} postings")
    st.info("Note: `workType` is treated as job function in this dataset, not as onsite/hybrid/remote. No salary column is present.")

elif page == "1. Job Title Distribution":
    st.subheader("Section 1 — Job Title Distribution")
    top_chart(df["title_clean"], "Top 15 Job Titles")
    top_chart(df["role_family"], "Role Family Distribution", n=20)

elif page == "2. Company-wise Job Postings":
    st.subheader("Section 2 — Company-wise Job Postings")
    top_chart(df["companyName_clean"], "Top 15 Hiring Companies")
    counts = df["companyName_clean"].fillna("Missing").value_counts()
    buckets = pd.cut(counts, bins=[0,1,2,5,10,100000], labels=["1 posting","2 postings","3–5 postings","6–10 postings","11+ postings"], include_lowest=True).value_counts().reindex(["1 posting","2 postings","3–5 postings","6–10 postings","11+ postings"], fill_value=0)
    st.plotly_chart(px.bar(x=buckets.index.astype(str), y=buckets.values, labels={"x":"Postings per company","y":"Number of companies"}, title="Company Posting Frequency Buckets", color_discrete_sequence=[ORANGE]), use_container_width=True)

elif page == "3. City and State Distribution":
    st.subheader("Section 3 — City and State Distribution")
    left,right = st.columns(2)
    with left: top_chart(df["city_clean"], "Top 15 Standardized Cities")
    with right: top_chart(df["state_clean"], "Top 15 States")
    cross = pd.crosstab(df["city_clean"], df["role_family"])
    keep = cross.sum(axis=1).nlargest(10).index
    st.plotly_chart(px.imshow(cross.loc[keep], aspect="auto", title="Top 10 Cities × Role Families", labels={"x":"Role family","y":"City","color":"Postings"}, color_continuous_scale="Blues"), use_container_width=True)

elif page == "4. Experience Level Analysis":
    st.subheader("Section 4 — Experience Level Analysis")
    top_chart(df["experienceLevel_clean"], "Experience Level Distribution", n=20)
    cross = pd.crosstab(df["role_family"], df["experienceLevel_clean"], normalize="index")*100
    keep = df["role_family"].value_counts().head(10).index
    fig = px.bar(cross.loc[keep].reset_index().melt(id_vars="role_family"), x="role_family", y="value", color="experienceLevel_clean", title="Experience Level Split by Top Role Families", labels={"role_family":"Role family","value":"Share (%)","experienceLevel_clean":"Experience level"})
    st.plotly_chart(fig, use_container_width=True)

elif page == "5. Employment Type Analysis":
    st.subheader("Section 5 — Employment Type Analysis")
    top_chart(df["contractType_clean"], "Employment Type Distribution", n=20)
    cross = pd.crosstab(df["contractType_clean"].fillna("Missing"), df["experienceLevel_clean"].fillna("Missing"))
    st.plotly_chart(px.imshow(cross, text_auto=True, aspect="auto", title="Employment Type × Experience Level", color_continuous_scale="Blues"), use_container_width=True)

elif page == "6. Industry and Sector Analysis":
    st.subheader("Section 6 — Industry and Sector Analysis")
    left,right = st.columns(2)
    with left: top_chart(df["sector_clean"], "Top 15 Industry Sectors")
    with right: top_chart(df["workType_clean"], "Top 15 Job Functions")
    cross = pd.crosstab(df["sector_clean"], df["experienceLevel_clean"])
    keep = cross.sum(axis=1).nlargest(10).index
    st.plotly_chart(px.imshow(cross.loc[keep], text_auto=True, aspect="auto", title="Top 10 Sectors × Experience Level", color_continuous_scale="Blues"), use_container_width=True)
    st.caption("In this CSV, `workType` represents job function (for example, Engineering and Information Technology), not onsite/hybrid/remote.")

elif page == "7. Applications Count Analysis":
    st.subheader("Section 7 — Applications Count Analysis")
    apps = pd.to_numeric(df["applicationsCount"], errors="coerce").dropna()
    a,b,c,d = st.columns(4)
    a.metric("Median applications", f"{apps.median():.0f}")
    b.metric("Mean applications", f"{apps.mean():.1f}")
    c.metric("Minimum reported", f"{apps.min():.0f}")
    d.metric("At reported maximum (200)", f"{int((apps==200).sum())}")
    left,right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(apps, nbins=20, title="Distribution of Reported Applications", labels={"value":"Applications","count":"Postings"}, color_discrete_sequence=[BLUE]), use_container_width=True)
    with right:
        bins=[24,25,50,100,150,199,200]
        labels=["25 (reported minimum)","26–50","51–100","101–150","151–199","200 (reported maximum)"]
        bucket=pd.cut(apps,bins=bins,labels=labels,include_lowest=True).value_counts().reindex(labels,fill_value=0)
        st.plotly_chart(px.bar(x=bucket.index.astype(str),y=bucket.values,title="Reported Applications Buckets",labels={"x":"Applications bucket","y":"Postings"},color_discrete_sequence=[ORANGE]), use_container_width=True)
    st.caption("A pile-up at 200 is consistent with a reporting cap. Values above 200 cannot be inferred from this dataset.")
    for col, title in [("experienceLevel_clean","Applications by Experience Level"),("role_family","Applications by Role Family"),("recently_posted_jobs_clean","Applications by Recently Posted Flag")]:
        if col in df.columns:
            fig=px.box(df,x=col,y="applicationsCount",title=title,points=False)
            st.plotly_chart(fig,use_container_width=True)

elif page == "8. Job Posting Date Trends":
    st.subheader("Section 8 — Job Posting Date Trends")
    dated=df[df["publishedAt_dt"].notna()].copy()
    st.write(f"Valid posting dates: **{len(dated)}** ({len(dated)/total:.1%}) · Missing dates: **{total-len(dated)}** ({(total-len(dated))/total:.1%})")
    if not dated.empty:
        monthly=dated.groupby("year_month").size().reset_index(name="Postings")
        st.plotly_chart(px.bar(monthly,x="year_month",y="Postings",title="Monthly Job Posting Volume",color_discrete_sequence=[BLUE]),use_container_width=True)
        dow=dated["day_of_week"].value_counts().reindex(["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"],fill_value=0).reset_index()
        dow.columns=["Day","Postings"]
        left,right=st.columns(2)
        with left: st.plotly_chart(px.bar(dow,x="Day",y="Postings",title="Postings by Day of Week",color_discrete_sequence=[ORANGE]),use_container_width=True)
        with right: top_chart(df["postedTime_clean"],"Top 12 Posted-Time Labels",n=12)
        st.write(f"Date range: **{dated['publishedAt_dt'].min().date()}** to **{dated['publishedAt_dt'].max().date()}**")
    st.caption("Missing dates are left missing. This section is descriptive and does not forecast future postings.")

elif page == "9. Missing Value Analysis":
    st.subheader("Section 9 — Missing Value Analysis")
    cols=[c for c in raw.columns if c!="Unnamed: 0"]
    miss=pd.DataFrame({"Missing count":raw[cols].isna().sum(),"Missing %":raw[cols].isna().mean()*100}).sort_values("Missing count",ascending=False)
    st.dataframe(miss.style.format({"Missing %":"{:.2f}%"}),use_container_width=True)
    nonzero=miss[miss["Missing count"]>0].sort_values("Missing count")
    if not nonzero.empty:
        st.plotly_chart(px.bar(nonzero,x="Missing count",y=nonzero.index,orientation="h",title="Missing Values by Column",text="Missing count",color_discrete_sequence=[PINK]),use_container_width=True)
        mask=raw[nonzero.index].isna().astype(int)
        co=mask.T.dot(mask)
        st.plotly_chart(px.imshow(co,text_auto=True,aspect="auto",title="Pairwise Missingness Co-occurrence",color_continuous_scale="Reds"),use_container_width=True)
        patterns=mask.astype(str).agg("".join,axis=1).value_counts().head(15).reset_index()
        patterns.columns=["Missingness pattern (1=missing)","Rows"]
        st.dataframe(patterns,use_container_width=True)
    st.metric("Rows with no missing values", f"{int(raw[cols].notna().all(axis=1).sum())} / {total}")

st.divider()
st.caption("LinkedIn Jobs Data India | Exploratory Data Analysis | Built with Streamlit · Data source: user-provided CSV")
