import os, io, joblib
import numpy as np
import pandas as pd
import streamlit as st
from Bio import SeqIO
from catboost import CatBoostClassifier
from rasar import calculate_descriptor
from descriptor_engine import calculate_22, validate_sequence, FEATURES

HERE = os.path.dirname(os.path.abspath(__file__))

# Existing QSAR-SVC model: preserved unchanged
SVC_BUNDLE = joblib.load(os.path.join(HERE, "qsar_svc_model.joblib"))
SVC_MODEL, SVC_SCALER = SVC_BUNDLE["model"], SVC_BUNDLE["scaler"]

# New RASAR-CatBoost pathway
RASAR_REFERENCE = pd.read_pickle(os.path.join(HERE, "rasar_reference.pkl"))
RASAR_SCALE = joblib.load(os.path.join(HERE, "rasar_scaler.joblib"))
RASAR_FEATURES = RASAR_SCALE["features"]
RASAR_MODEL = CatBoostClassifier()
RASAR_MODEL.load_model(os.path.join(HERE, "rasar_catboost.cbm"))

# Preserve the exact original CatBoost feature order and names.
RASAR_MODEL_COLUMNS = [
    "gm*SD Similarity",
    "gm*Avg.Sim",
    "RA function(LK)",
    "gm_class(LK)",
    "sm1(LK)()Banerjee-Roy similarity coefficient 1()",
    "gm(LK)()Banerjee-Roy Coefficient()",
    "sm2(LK)()Banerjee-Roy similarity coefficient 2()",
    "Neg.Avg.Sim",
    "Abs MaxPos-MaxNeg",
    "MaxNeg(LK)",
    "MaxPos(LK)",
    "CVsim(LK)",
]

def rasar_query_features(sequences):
    """Calculate the 22 base descriptors, then LK-RASAR against the fixed 721-row reference."""
    base = pd.DataFrame([calculate_22(s) for s in sequences], columns=FEATURES)
    base.index = [f"Query_{i+1}" for i in range(len(base))]
    _, desc = calculate_descriptor(
        df1=RASAR_REFERENCE,
        df2=base,
        method="Laplacian Kernel",
        ctc=10,
        gamma=1,
        log=True,
        data_fusion=False,
    )
    # gm_class is the sign class used in the original RASAR feature matrix.
    model_input = pd.DataFrame(index=desc.index)
    model_input["gm*SD Similarity"] = desc["gm*SD_Similarity"]
    model_input["gm*Avg.Sim"] = desc["gm*AvgSim"]
    model_input["RA function(LK)"] = desc["RA_function"]
    model_input["gm_class(LK)"] = (~np.signbit(desc["gm"])).astype(int)
    model_input["sm1(LK)()Banerjee-Roy similarity coefficient 1()"] = desc["sm1"]
    model_input["gm(LK)()Banerjee-Roy Coefficient()"] = desc["gm"]
    model_input["sm2(LK)()Banerjee-Roy similarity coefficient 2()"] = desc["sm2"]
    model_input["Neg.Avg.Sim"] = desc["NegAvgSim"]
    model_input["Abs MaxPos-MaxNeg"] = desc["AbsDiff"]
    model_input["MaxNeg(LK)"] = desc["MaxNeg"]
    model_input["MaxPos(LK)"] = desc["MaxPos"]
    model_input["CVsim(LK)"] = desc["CV_similarity"]
    return model_input[RASAR_MODEL_COLUMNS]

def predict_sequences(sequences, model_choice):
    base = pd.DataFrame([calculate_22(s) for s in sequences], columns=FEATURES)
    if model_choice == "QSAR-SVC":
        preds = SVC_MODEL.predict(SVC_SCALER.transform(base))
        return preds.astype(int), base, None
    # Reuse the already calculated 22 descriptors in the RASAR pathway.
    query = base.copy()
    query.index = [f"Query_{i+1}" for i in range(len(query))]
    _, desc = calculate_descriptor(
        df1=RASAR_REFERENCE,
        df2=query,
        method="Laplacian Kernel",
        ctc=10,
        gamma=1,
        log=True,
        data_fusion=False,
    )
    model_input = pd.DataFrame(index=desc.index)
    model_input["gm*SD Similarity"] = desc["gm*SD_Similarity"]
    model_input["gm*Avg.Sim"] = desc["gm*AvgSim"]
    model_input["RA function(LK)"] = desc["RA_function"]
    model_input["gm_class(LK)"] = (~np.signbit(desc["gm"])).astype(int)
    model_input["sm1(LK)()Banerjee-Roy similarity coefficient 1()"] = desc["sm1"]
    model_input["gm(LK)()Banerjee-Roy Coefficient()"] = desc["gm"]
    model_input["sm2(LK)()Banerjee-Roy similarity coefficient 2()"] = desc["sm2"]
    model_input["Neg.Avg.Sim"] = desc["NegAvgSim"]
    model_input["Abs MaxPos-MaxNeg"] = desc["AbsDiff"]
    model_input["MaxNeg(LK)"] = desc["MaxNeg"]
    model_input["MaxPos(LK)"] = desc["MaxPos"]
    model_input["CVsim(LK)"] = desc["CV_similarity"]
    model_input = model_input[RASAR_MODEL_COLUMNS]
    scaled = (model_input - RASAR_SCALE["mean"]) / RASAR_SCALE["std"]
    preds = RASAR_MODEL.predict(scaled).astype(int).ravel()
    return preds, base, model_input


st.set_page_config(
    page_title="CryoSphere | Biological Ice-Protection Prediction",
    page_icon="❄️",
    layout="wide",
    # Open with the sidebar tucked away; Streamlit's native control reopens it.
    initial_sidebar_state="collapsed",
)

# ------------------------- USER INTERFACE ONLY -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --ink:#24332F;
  --muted:#687872;
  --navy:#183B35;
  --navy-2:#244C44;
  --ice:#E8F0E9;
  --cyan:#7FAE9B;
  --teal:#2F6B5D;
  --line:#DCE5DE;
  --paper:#FFFFFF;
  --canvas:#F5F6F1;
}

html, body, [class*="css"] {
  font-family:'DM Sans',sans-serif;
  color:var(--ink);
}
.stApp {
  background:
    radial-gradient(circle at 88% 0%, rgba(127,174,155,.13), transparent 27rem),
    var(--canvas);
}
[data-testid="stHeader"] {
  background:rgba(245,246,241,.96);
}
.block-container {
  max-width:1360px;
  padding:1.65rem 2.35rem 3rem;
}
h1,h2,h3,h4 {
  font-family:'Manrope',sans-serif!important;
  color:var(--navy)!important;
  letter-spacing:-.025em;
}

p, li, label { color:var(--ink); }

/* Main-page components: explicit dark text and visible surfaces */
.hero {
  position:relative;
  overflow:hidden;
  margin:0 0 2.1rem 0;
  padding:2.15rem 2.35rem 2.25rem;
  min-height:205px;
  border-radius:24px;
  background:linear-gradient(112deg,#183B35 0%,#24564B 58%,#477D69 100%);
  box-shadow:0 16px 34px rgba(16,31,56,.13);
}
.hero::after {
  content:"❄";
  position:absolute;
  right:30px;
  bottom:-54px;
  font-size:150px;
  line-height:1;
  color:rgba(255,255,255,.09);
  pointer-events:none;
}
.hero-kicker {
  position:relative;
  z-index:1;
  color:#C6DDCE;
  font-size:40px;
  font-weight:800;
  letter-spacing:.2em;
  margin-bottom:17px;
}
.hero-title {
  position:relative;
  z-index:1;
  color:#FFFFFF !important;
  font-family:'Manrope',sans-serif;
  font-size:50px;
  font-weight:800;
  line-height:1.08;
  letter-spacing:-.045em;
}
.section-heading {
  color:#10243E !important;
  font-family:'Manrope',sans-serif;
  font-size:40px;
  font-weight:800;
  letter-spacing:-.03em;
  margin:1.2rem 0 .35rem;
}
.section-caption {
  color:#687872 !important;
  font-size:18px;
  margin:0 0 1.35rem;
}
.panel {
  background:#FFFFFF;
  color:#24332F !important;
  border:1px solid #DCE5DE;
  border-radius:16px;
  padding:18px 21px;
  margin:0 0 16px;
  box-shadow:0 7px 22px rgba(20,43,73,.045);
  line-height:1.65;
}
.panel-title {
  color:#183B35 !important;
  font-size:19px;
  font-weight:800;
  margin-bottom:5px;
}
.panel-sub {
  color:#687872 !important;
  font-size:18px;
}
.prediction-status {
  display:inline-block;
  padding:10px 16px;
  border-radius:10px;
  font-size:22px;
  font-weight:800;
  letter-spacing:.06em;
  margin:8px 0 14px;
}
.prediction-status.active {
  background:#E7F1E9;
  color:#28634E !important;
  border:1px solid #BBD5C2;
}
.prediction-status.inactive {
  background:#F8ECE7;
  color:#A84D3D !important;
  border:1px solid #E8C9BF;
}
.footer {
  color:#8191A5 !important;
  border-top:1px solid #DFE7F0;
  margin-top:34px;
  padding-top:14px;
  font-size:15px;
  font-weight:700;
  letter-spacing:.12em;
}

/* Sidebar: restrained dark scientific workspace */
[data-testid="stSidebar"] {
  background:linear-gradient(180deg,#183B35 0%,#142F2B 100%);
  border-right:1px solid rgba(255,255,255,.08);
}
[data-testid="stSidebar"] > div {
  padding:1.35rem 1.05rem 1.5rem;
}
/* Keep the sidebar fixed in place and hide the draggable scrollbar thumb.
   Sidebar content can still scroll naturally with the mouse wheel/trackpad. */
[data-testid="stSidebar"] {
  position:relative !important;
}
[data-testid="stSidebar"] > div,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  scrollbar-width:none !important;
  -ms-overflow-style:none !important;
}
[data-testid="stSidebar"] > div::-webkit-scrollbar,
[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar {
  width:0 !important;
  height:0 !important;
  display:none !important;
}
[data-testid="stSidebar"] * {
  color:#EAF3FC;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color:#B8C9DC;
}
[data-testid="stSidebar"] hr {
  border-color:rgba(255,255,255,.14);
}
.brand-mark {
  width:58px;height:58px;border-radius:18px;
  background:linear-gradient(145deg,#C6DCCB,#86AD98);
  display:flex;align-items:center;justify-content:center;
  color:#183B35;font-size:20px;margin-bottom:16px;
  box-shadow:0 10px 26px rgba(127,174,155,.18);
}
/* Full-width antifreeze protein artwork across the sidebar identity area */
[data-testid="stSidebar"] [data-testid="stImage"] {
  width:100% !important;
  margin:0 0 14px 0 !important;
}
[data-testid="stSidebar"] [data-testid="stImage"] img {
  display:block !important;
  width:100% !important;
  height:205px !important;
  object-fit:cover !important;
  object-position:center 48% !important;
  border-radius:16px !important;
  border:1px solid rgba(196,232,224,.35) !important;
  box-shadow:0 12px 28px rgba(0,0,0,.22);
}
.brand-name {
  font-family:Manrope,sans-serif;font-size:40px;
  font-weight:800;line-height:1.08;color:#FFFFFF;
  letter-spacing:-.04em;
}
.brand-sub {
  font-size:15px;letter-spacing:.16em;
  color:#8FA9C4;margin-top:10px;line-height:1.6;
}
.sidebar-label {
  color:#7F9AB6;font-size:15px;font-weight:800;
  letter-spacing:.17em;text-transform:uppercase;
  margin:28px 0 10px;
}
[data-testid="stSidebar"] [role="radiogroup"] { gap:6px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding:10px 12px;border-radius:10px;
  background:transparent;color:#C9D8E8;
  font-weight:600;transition:all .18s ease;
  border:1px solid transparent;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background:rgba(255,255,255,.07);
  border-color:rgba(255,255,255,.07);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background:rgba(127,174,155,.20);
  border-color:rgba(177,207,185,.38);
  color:#FFFFFF;font-weight:800;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
  color:#FFFFFF;
}


/* Consistent Streamlit controls */
.stButton > button[kind="primary"],
.stDownloadButton > button {
  background:#2F6B5D !important;
  color:#FFFFFF !important;
  border:1px solid #2F6B5D !important;
  border-radius:10px !important;
  font-weight:700 !important;
}
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button:hover {
  background:#244F45 !important;
  border-color:#244F45 !important;
  color:#FFFFFF !important;
}
.stTabs [data-baseweb="tab-list"] {
  gap:8px;
  border-bottom:1px solid #DCE5DE;
}
.stTabs [data-baseweb="tab"] {
  color:#52645D !important;
  background:transparent !important;
  border-radius:9px 9px 0 0;
  font-weight:800 !important;
  font-size:17px !important;
  padding:0.55rem 0.8rem !important;
}
.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] div {
  font-weight:800 !important;
  font-size:17px !important;
}
.stTabs [aria-selected="true"] {
  color:#183B35 !important;
  border-bottom:3px solid #477D69 !important;
}
.stTextArea textarea,
.stTextInput input,
[data-testid="stFileUploader"] section {
  background:#F7FBF8 !important;
  color:#24332F !important;
  border:1px solid #AFC8B9 !important;
  border-radius:12px !important;
}
/* High-contrast, clearly visible dataset upload button */
[data-testid="stFileUploader"] button {
  background:#176B52 !important;color:#FFFFFF !important;
  border:1px solid #176B52 !important;border-radius:9px !important;
  font-weight:800 !important;min-height:50px !important;
  padding:0.45rem 1.15rem !important;
  box-shadow:0 3px 9px rgba(23,107,82,.18) !important;
}
[data-testid="stFileUploader"] button:hover {
  background:#0F513E !important;color:#FFFFFF !important;
  border-color:#0F513E !important;
}
[data-testid="stFileUploader"] button p,
[data-testid="stFileUploader"] button span {color:#FFFFFF !important;}
[data-testid="stFileUploader"] small {color:#52645D !important;}
.stTextArea textarea:focus,
.stTextInput input:focus {
  border-color:#477D69 !important;
  box-shadow:0 0 0 1px #477D69 !important;
}
[data-testid="stMetric"] {
  background:#FFFFFF;
  border:1px solid #DCE5DE;
  border-radius:12px;
  padding:14px 16px;
}
[data-testid="stDataFrame"] {
  border:1px solid #DCE5DE;
  border-radius:12px;
  overflow:hidden;
}

/* High-visibility sidebar reopen control */
[data-testid="stSidebarCollapsedControl"] {
  position: fixed !important;
  left: 8px !important;
  top: 44vh !important;
  z-index: 1000000 !important;
  display: flex !important;
  visibility: visible !important;
  opacity: 1 !important;
  width: 54px !important;
  min-width: 54px !important;
  height: 58px !important;
  min-height: 58px !important;
  align-items: center !important;
  justify-content: center !important;
  background: #F2B705 !important;
  border: 2px solid #FFFFFF !important;
  border-radius: 0 14px 14px 0 !important;
  box-shadow: 0 0 0 2px #173D35, 0 5px 16px rgba(0,0,0,.28) !important;
  cursor: pointer !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapsedControl"] button[kind="header"] {
  display: flex !important;
  visibility: visible !important;
  opacity: 1 !important;
  width: 100% !important;
  min-width: 100% !important;
  height: 100% !important;
  align-items: center !important;
  justify-content: center !important;
  padding: 0 !important;
  background: transparent !important;
  color: #123B34 !important;
  border: 0 !important;
  box-shadow: none !important;
  cursor: pointer !important;
}
[data-testid="stSidebarCollapsedControl"] svg {
  width: 28px !important;
  height: 28px !important;
  color: #123B34 !important;
  stroke: #123B34 !important;
  fill: none !important;
  opacity: 1 !important;
  cursor: pointer !important;
}
[data-testid="stSidebarCollapsedControl"]:hover {
  background: #FFD34D !important;
  box-shadow: 0 0 0 3px #123B34, 0 7px 20px rgba(0,0,0,.34) !important;
}
[data-testid="stSidebarCollapsedControl"]:active {
  background: #D99F00 !important;
}
""", unsafe_allow_html=True)

# The visible labels are intentionally generic; model implementations remain unchanged.
with st.sidebar:
    st.image(os.path.join(HERE, "CryoSphere_AFP_Sidebar.png"), use_container_width=True)
    st.markdown("<div class='brand-name'>CryoSphere</div><div class='brand-sub'>PROTEIN &amp; PEPTIDE ANALYSIS</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-label'>NAVIGATION</div>", unsafe_allow_html=True)
    page = st.radio("Navigation", ["Home", "About the Platform", "User Manual"], label_visibility="collapsed")
    st.markdown("<div class='sidebar-label'>PREDICTION APPROACH</div>", unsafe_allow_html=True)
    visible_model = st.radio("Choose prediction approach", ["QSAR Prediction", "RASAR Prediction"], index=0, label_visibility="collapsed")
    model_choice = "QSAR-SVC" if visible_model == "QSAR Prediction" else "RASAR-CATB"
    st.markdown("<div style='margin-top:26px;border-top:1px solid #D4DEE8;padding-top:14px;color:#7B8D9C;font-size:15px'>For research use<br>Version 1.0</div>", unsafe_allow_html=True)

if page == "Home":
    st.image(os.path.join(HERE, "CryoSphere_AFP_Banner.png"), use_container_width=True)

    st.markdown("<div class='section-heading'>Sequence analysis</div><div class='section-caption'>Submit a protein or peptide sequence, or screen a dataset, to assess predicted ice-protective activity.</div>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["🧬  Individual Amino Acid Sequence", "📄  Batch Amino Acid Sequence"])

    def show_prediction(identifiers, sequences):
        with st.spinner("Analysing sequences. Please wait..."):
            preds, base, rasar_features = predict_sequences(sequences, model_choice)

        result = pd.DataFrame({
            "Compound ID": identifiers,
            "Sequence": sequences,
            "Length": [len(s) for s in sequences],
            "Prediction": ["Active" if p == 1 else "Inactive" for p in preds],
        })

        st.markdown("<div class='section-heading'>Your prediction</div>", unsafe_allow_html=True)

        # Individual prediction: keep only the two key result cards.
        # The separate status badge, result table and Excel download are intentionally hidden.
        if len(result) == 1:
            prediction_label = (
                "ANTIFREEZE ACTIVE" if int(preds[0]) == 1
                else "ANTIFREEZE INACTIVE"
            )
            c1, c2 = st.columns(2)
            c1.metric("Sequence length", len(sequences[0]), help="Number of amino-acid residues.")

            # Fill the complete prediction-status card with a clear result colour.
            status_bg = "#238653" if int(preds[0]) == 1 else "#C93636"
            st.markdown(
                f"""
                <div style="
                    background: {status_bg};
                    color: #FFFFFF;
                    min-height: 132px;
                    height: 100%;
                    padding: 20px 22px;
                    border-radius: 15px;
                    border: 1px solid {status_bg};
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    box-sizing: border-box;
                ">
                    <div style="font-size: 14px; font-weight: 600; opacity: 0.95; margin-bottom: 12px;">
                        Prediction status
                    </div>
                    <div style="font-size: 27px; line-height: 1.2; font-weight: 750; letter-spacing: 0.3px;">
                        {prediction_label}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:
            # Batch screening retains its detailed table and downloadable report.
            c1, c2, c3 = st.columns(3)
            c1.metric("Sequences analysed", len(result))
            c2.metric("Active predictions", int((result["Prediction"] == "Active").sum()))
            c3.metric("Inactive predictions", int((result["Prediction"] == "Inactive").sum()))

            st.dataframe(result, use_container_width=True, hide_index=True)

            buff = io.BytesIO()
            with pd.ExcelWriter(buff, engine="openpyxl") as writer:
                result.to_excel(writer, sheet_name="Predictions", index=False)
                base_out = base.copy()
                base_out.insert(0, "Compound ID", identifiers)
                base_out.to_excel(writer, sheet_name="22 Descriptors", index=False)
                if rasar_features is not None:
                    rasar_out = rasar_features.copy()
                    rasar_out.insert(0, "Compound ID", identifiers)
                    rasar_out.to_excel(writer, sheet_name="12 RASAR Features", index=False)

            st.download_button(
                "⬇ Download Prediction Report (Excel)",
                buff.getvalue(),
                "Antifreeze_Predictions.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

    with tab1:
        st.markdown("<div class='panel'><div class='panel-title'>Individual Amino Acid Sequence</div><div class='panel-sub'>Paste a protein or peptide sequence using the standard one-letter amino-acid alphabet both upper or lower case.</div></div>", unsafe_allow_html=True)
        seq = st.text_area("Amino-acid sequence", height=155, placeholder="Paste your protein or peptide sequence here...", help="Whitespace and line breaks are handled by the existing sequence validation function.")
        if st.button("▶  Run activity prediction", type="primary", key="single_predict", use_container_width=True):
            try:
                clean = validate_sequence(seq)
                show_prediction(["Single_sequence"], [clean])
            except Exception as e:
                st.error(str(e))

    with tab2:
        st.markdown("<div class='panel'><div class='panel-title'>Batch Amino Acid Sequence</div><div class='panel-sub'>Upload a FASTA file or Excel workbook. For Excel files, include a <b>Sequence</b> column and optionally a <b>Compound ID</b> column.</div></div>", unsafe_allow_html=True)
        up = st.file_uploader("Select a sequence file", type=["fasta", "fa", "faa", "txt", "xlsx"], help="Accepted formats: FASTA (.fasta, .fa, .faa, .txt) and Excel (.xlsx).")
        if up is not None:
            try:
                if up.name.lower().endswith(".xlsx"):
                    df = pd.read_excel(up)
                    if "Sequence" not in df.columns:
                        st.error("Excel must contain a column named 'Sequence'.")
                        ids, seqs = [], []
                    else:
                        ids = df["Compound ID"].astype(str).tolist() if "Compound ID" in df.columns else [f"Seq_{i+1}" for i in range(len(df))]
                        seqs = [validate_sequence(s) for s in df["Sequence"].astype(str).tolist()]
                else:
                    records = list(SeqIO.parse(io.StringIO(up.getvalue().decode("utf-8")), "fasta"))
                    ids = [r.id for r in records]
                    seqs = [validate_sequence(str(r.seq)) for r in records]
                if ids:
                    st.info(f"Ready to analyse {len(seqs)} sequence(s).")
                    if st.button("▶  Run Batch sequence prediction", type="primary", key="batch_predict", use_container_width=True):
                        show_prediction(ids, seqs)
            except Exception as e:
                st.error(f"Could not process input: {e}")

elif page == "About the Platform":
    st.markdown("<div class='hero'><div class='hero-kicker'>ABOUT CRYOSPHERE</div><div class='hero-title'>Antifreeze Protein &amp; Peptide Activity Prediction</div></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='panel'>
      <div class='panel-title'>A focused tool for sequence-based screening</div>
      CryoSphere is a sequence-based research tool for exploring the predicted antifreeze activity of proteins and peptides.
      <br><br>Submit one sequence for a quick assessment or analyse a collection using FASTA and Excel files. Review predictions in the application and export the results for further analysis.
    </div>
    <div class='panel'>
      <div class='panel-title'>Modeled Descriptor Information</div>
      <p><b>QSAR descriptors (22 sequence-derived descriptors)</b></p>
      <ul>
        <li><b>HESH10 and HESH2:</b> Components of the HESH (Hydrophobic, Electronic, Steric and Hydrogen-bonding) amino-acid descriptor system. They encode combined physicochemical information derived from multiple amino-acid properties and should not be interpreted as single isolated properties.</li>
        <li><b>KARS160113:</b> Weighted domination number of the amino-acid graph, calculated using atomic-number-based vertex weights.</li>
        <li><b>ST3:</b> Third component of the ST-scale descriptor family, representing amino-acid characteristics through a reduced set of structural and physicochemical variables.</li>
        <li><b>DPPS8:</b> Eighth component of the Divided Physico-chemical Property Scores (DPPS) system, derived from hydrophobic, electronic, steric and hydrogen-bonding properties.</li>
        <li><b>KARS160106:</b> Graph radius, defined by the minimum eccentricity in the amino-acid graph.</li>
        <li><b>SIMZ760101:</b> Transfer free energy of an amino acid, describing its energetics of transfer between physicochemical environments.</li>
        <li><b>Molecular_Weight_Da:</b> Molecular mass of the peptide or protein sequence, expressed in daltons.</li>
        <li><b>FASGAI3:</b> Third FASGAI factor, associated with amino-acid side-chain bulkiness.</li>
        <li><b>VHSE2:</b> Second VHSE component, representing hydrophobic properties of amino acids.</li>
        <li><b>CHAM830104:</b> Number of atoms in the amino-acid side chain according to the Charton–Charton index.</li>
        <li><b>KARS160104:</b> Weighted domination number of the amino-acid graph.</li>
        <li><b>TSAJ990101:</b> Amino-acid volume index that accounts for volumes including crystallographic waters using standard radii and volumes.</li>
        <li><b>LEVM760106:</b> Van der Waals parameter R0.</li>
        <li><b>Cruciani2:</b> Second Cruciani principal property, associated with amino-acid hydrophobicity.</li>
        <li><b>T3:</b> Third T-scale component, belonging to a topological descriptor system developed to encode amino-acid structural characteristics.</li>
        <li><b>BLOSUM3:</b> Third BLOSUM-derived index, representing amino acids in a reduced numerical property/substitution space derived from BLOSUM62.</li>
        <li><b>KARS160112:</b> Second-smallest eigenvalue of the graph Laplacian matrix (algebraic connectivity).</li>
        <li><b>OOBM770104:</b> Average non-bonded energy per residue.</li>
        <li><b>YUTK870103:</b> Activation Gibbs energy of protein unfolding at pH 7.0.</li>
        <li><b>RADA880106:</b> Accessible surface area of an amino-acid residue.</li>
        <li><b>SUEM840102:</b> Zimm–Bragg parameter sigma multiplied by 10<sup>4</sup>, related to alpha-helix nucleation.</li>
      </ul>
      <p><b>RASAR descriptors (12 model input features)</b></p>
      <ul>
        <li><b>gm*SD Similarity:</b> Product of the Banerjee–Roy concordance coefficient (gm) and the standard deviation of similarity values among selected reference neighbours; combines local class concordance with the dispersion of neighbour similarities.</li>
        <li><b>gm*Avg.Sim:</b> Product of gm and the average similarity of selected reference neighbours; combines local class concordance with overall mean similarity to the reference neighbourhood.</li>
        <li><b>RA function (LK):</b> Read-across function calculated using the Laplacian Kernel (LK), integrating similarity-weighted information from neighbouring reference sequences.</li>
        <li><b>gm_class (LK):</b> Class/sign indicator derived from the sign of the gm concordance coefficient under the Laplacian Kernel similarity framework.</li>
        <li><b>sm1 (LK):</b> First Banerjee–Roy similarity coefficient, summarising a class-related similarity relationship within the selected reference neighbourhood.</li>
        <li><b>gm (LK):</b> Banerjee–Roy concordance coefficient, reflecting the balance of positive and negative neighbours together with their relative maximum similarities.</li>
        <li><b>sm2 (LK):</b> Second Banerjee–Roy similarity coefficient, providing a complementary measure of similarity-based class relationships in the reference neighbourhood.</li>
        <li><b>Neg.Avg.Sim:</b> Average similarity between the query sequence and the selected non-antifreeze reference neighbours.</li>
        <li><b>Abs MaxPos-MaxNeg:</b> Absolute difference between the maximum similarity to an antifreeze-active reference and the maximum similarity to a non-antifreeze reference.</li>
        <li><b>MaxNeg (LK):</b> Maximum Laplacian Kernel similarity to a non-antifreeze reference sequence.</li>
        <li><b>MaxPos (LK):</b> Maximum Laplacian Kernel similarity to an antifreeze-active reference sequence.</li>
        <li><b>CVsim (LK):</b> Coefficient of variation of similarity values in the selected reference neighbourhood, describing their relative dispersion.</li>
      </ul>
      <p>For the RASAR model, reference sequences are assigned to the antifreeze-active (1) and non-antifreeze (0) classes. These descriptors quantify similarity and class relationships between a query sequence and its reference neighbourhood; they are not direct measurements of ice-binding activity.</p>
    </div>
    """, unsafe_allow_html=True)

else:
    st.markdown("<div class='hero'><div class='hero-kicker'>QUICK START GUIDE</div><div class='hero-title'>User Manual</div></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='panel'><div class='panel-title'>Individual sequence</div>
    1. Choose <b>QSAR Prediction</b> or <b>RASAR Prediction</b> from the sidebar.<br>
    2. Open <b>Individual Amino Acid Sequence</b>.<br>
    3. Paste your protein or peptide sequence using the standard one-letter amino-acid codes. Uppercase and lowercase letters are accepted.<br>
    4. Select <b>Run activity prediction</b> and review the result.
    </div>
    <div class='panel'><div class='panel-title'>Batch Amino Acid Sequence</div>
    1. Prepare a FASTA file or an Excel workbook with a <b>Sequence</b> column.<br>
    2. Add a <b>Compound ID</b> column if you want to retain your sequence identifiers.<br>
    3. Upload the file under <b>Batch Amino Acid Sequence</b> and run the analysis.<br>
    4. Download the Excel report containing predictions and calculated descriptors.
    </div>
    <div class='panel'><div class='panel-title'>Sequence format</div>
    Use the standard one-letter codes for the 20 natural amino acids. Both uppercase and lowercase letters are accepted. Sequences containing unsupported characters will be flagged during validation.
    </div>
    """, unsafe_allow_html=True)

st.markdown(
    "<div class='footer' style='text-align:center;'>"
    "CryoSphere · Antifreeze Protein &amp; Peptide Activity Prediction"
    "</div>",
    unsafe_allow_html=True,
)
