import os, io, json, csv, datetime
import numpy as np, pandas as pd, torch, torch.nn as nn, timm, streamlit as st
from PIL import Image
from torchvision import transforms
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

st.set_page_config(page_title="Oral-AI SL", page_icon="🦷", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(BASE, "corrections_log.csv")
CLASSES = ["Healthy", "Benign", "OPMD", "OCA"]
COLORS = {"Healthy": "#2E9E6B", "Benign": "#3E7CB1", "OPMD": "#D98C2B", "OCA": "#C0392B"}

stats = json.load(open(os.path.join(BASE, "meta_stats.json")))
FEATS, MU, SD = stats["feats"], stats["mu"], stats["sd"]
CAP = json.load(open(os.path.join(BASE, "captions.json"), encoding="utf-8"))

T = {
 "en": {
  "title": "Oral-AI SL", "sub": "Explainable, bilingual oral lesion screening assistant (research prototype)",
  "proto": "Research prototype. Accuracy on held-out patients was only about 50-60%. Not for diagnosis.",
  "tab1": "Analyse", "tab2": "Clinician review", "tab3": "Review log", "tab4": "About",
  "step1": "1. Upload photo", "upload": "Photo of the oral cavity (JPG/PNG)",
  "patient": "2. Patient details", "age": "Age", "gender": "Sex", "male": "Male", "female": "Female",
  "smoking": "Smoking", "betel": "Betel quid chewing", "alcohol": "Alcohol", "yes": "Yes", "no": "No",
  "analyze": "Analyse image", "need_img": "Please upload an image first.",
  "preview": "Photo preview", "no_img": "No photo uploaded yet.",
  "result": "Result", "pred": "Predicted category", "conf": "Probability",
  "lowconf": "Low confidence. Clinical examination is essential.",
  "photo": "Photo", "heat": "AI attention (LayerCAM)", "probs": "Probabilities", "cat": "Category",
  "clin": "Clinician review", "no_res": "Run an analysis first (Analyse tab).",
  "summary": "AI prediction", "decision": "Your decision",
  "agree": "Agree with AI", "disagree": "Disagree (correct it)",
  "correct": "Correct category", "note": "Note (optional)", "save": "Save review",
  "saved": "Review saved to the log.",
  "log": "Saved reviews", "no_log": "No reviews saved yet.", "dl": "Download log (CSV)",
  "n_total": "Total reviews", "n_agree": "Agreed with AI", "n_dis": "Corrected",
  "about_h": "About this prototype",
  "about": [
   "**Data:** University of Peradeniya oral cavity dataset (3,000 images, 714 patients), split at patient level.",
   "**Model:** EfficientNet-B4 image branch plus a linear projection of patient metadata (age, sex, smoking, betel quid, alcohol), fused before a small classifier. Classes: Healthy / Benign / OPMD / OCA.",
   "**Held-out test performance:** image-only accuracy 0.495 (macro-F1 0.425); with metadata about 0.58-0.60 (macro-F1 0.47-0.53, varies between runs). The test set has only 27 OCA images, so results for that class are unstable.",
   "**Explanation:** LayerCAM highlights are partly lesion-centred and sometimes fall on teeth or image edges. They are a plausibility check, not proof of the model's reasoning.",
   "**Limitations:** single-hospital data; no clinician usability study yet; not validated for clinical use."],
 },
 "si": {
  "title": "Oral-AI SL", "sub": "පැහැදිලි කළ හැකි, ද්විභාෂා මුඛ තුවාල පරීක්ෂණ සහායකය (පර්යේෂණ මූලාකෘතියකි)",
  "proto": "මෙය පර්යේෂණ මූලාකෘතියකි. පරීක්ෂණ නිරවද්‍යතාව ආසන්න වශයෙන් 50-60% පමණි. රෝග විනිශ්චයට භාවිත නොකරන්න.",
  "tab1": "විශ්ලේෂණය", "tab2": "වෛද්‍ය සමාලෝචනය", "tab3": "සමාලෝචන ලඝුව", "tab4": "විස්තර",
  "step1": "1. ඡායාරූපය උඩුගත කරන්න", "upload": "මුඛ කුහරයේ ඡායාරූපය (JPG/PNG)",
  "patient": "2. රෝගියාගේ විස්තර", "age": "වයස", "gender": "ස්ත්‍රී/පුරුෂ භාවය", "male": "පුරුෂ", "female": "ස්ත්‍රී",
  "smoking": "දුම් පානය", "betel": "බුලත් විට සැපීම", "alcohol": "මත්පැන් පානය", "yes": "ඔව්", "no": "නැත",
  "analyze": "ඡායාරූපය විශ්ලේෂණය කරන්න", "need_img": "කරුණාකර මුලින් ඡායාරූපයක් උඩුගත කරන්න.",
  "preview": "ඡායාරූප පෙරදසුන", "no_img": "තවම ඡායාරූපයක් උඩුගත කර නැත.",
  "result": "ප්‍රතිඵලය", "pred": "අනුමාන කළ වර්ගය", "conf": "සම්භාවිතාව",
  "lowconf": "විශ්වාස මට්ටම අඩුයි. වෛද්‍ය පරීක්ෂණය අත්‍යවශ්‍යයි.",
  "photo": "ඡායාරූපය", "heat": "AI අවධානය යොමු කළ ප්‍රදේශය (LayerCAM)", "probs": "සම්භාවිතා", "cat": "වර්ගය",
  "clin": "වෛද්‍යවරයාගේ සමාලෝචනය", "no_res": "මුලින් විශ්ලේෂණයක් කරන්න (විශ්ලේෂණය tab එක).",
  "summary": "AI අනුමානය", "decision": "ඔබේ තීරණය",
  "agree": "AI සමඟ එකඟයි", "disagree": "එකඟ නැත (නිවැරදි කරන්න)",
  "correct": "නිවැරදි වර්ගය", "note": "සටහන (අමතර)", "save": "සමාලෝචනය සුරකින්න",
  "saved": "සමාලෝචනය ලඝුවට සුරකින ලදී.",
  "log": "සුරකින ලද සමාලෝචන", "no_log": "තවම සමාලෝචන සුරකිලා නැත.", "dl": "ලඝුව බාගන්න (CSV)",
  "n_total": "මුළු සමාලෝචන", "n_agree": "AI සමඟ එකඟ වූ", "n_dis": "නිවැරදි කළ",
  "about_h": "මෙම මූලාකෘතිය ගැන",
  "about": [
   "**දත්ත:** පේරාදෙණිය විශ්වවිද්‍යාලයේ මුඛ කුහර දත්ත කට්ටලය (ඡායාරූප 3,000, රෝගීන් 714), රෝගී මට්ටමින් බෙදා ඇත.",
   "**ආකෘතිය:** EfficientNet-B4 ඡායාරූප ශාඛාව සහ රෝගියාගේ දත්ත (වයස, ස්ත්‍රී/පුරුෂ, දුම්, බුලත්, මත්පැන්) රේඛීය ස්ථරයකින් එක් කර ඇත. වර්ග: Healthy / Benign / OPMD / OCA.",
   "**පරීක්ෂණ ප්‍රතිඵල:** ඡායාරූප පමණක් - නිරවද්‍යතාව 0.495 (macro-F1 0.425); රෝගී දත්ත සමඟ ආසන්න වශයෙන් 0.58-0.60 (macro-F1 0.47-0.53, ධාවනය අනුව වෙනස් වේ). පරීක්ෂණ කට්ටලයේ OCA ඡායාරූප 27ක් පමණි, එබැවින් එම වර්ගයේ ප්‍රතිඵල ස්ථාවර නොවේ.",
   "**පැහැදිලි කිරීම:** LayerCAM ඉස්මතු කිරීම් අර්ධ වශයෙන් පමණක් තුවාලය මත පිහිටයි; සමහර විට දත් හෝ ඡායාරූප කෙළවර මත වැටේ. ඒවා සාක්ෂියක් නොව සාධාරණත්වය පරීක්ෂා කිරීමකි.",
   "**සීමාවන්:** එක් රෝහලකින් දත්ත; වෛද්‍යවරුන් සමඟ භාවිත පරීක්ෂණයක් තවම නැත; සායනික භාවිතයට සනාථ කර නැත."],
 },
}

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b4", pretrained=False, num_classes=4)
        self.backbone.reset_classifier(0)
        self.img_proj = nn.Sequential(nn.Linear(1792, 128), nn.ReLU(), nn.Dropout(0.3))
        self.meta_proj = nn.Sequential(nn.Linear(len(FEATS), 128), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 4))
    def forward(self, x, m):
        return self.head(torch.cat([self.img_proj(self.backbone(x)), self.meta_proj(m)], 1))

class ImgWrap(nn.Module):
    def __init__(self, model, meta):
        super().__init__(); self.model, self.meta = model, meta
    def forward(self, x): return self.model(x, self.meta.expand(x.shape[0], -1))

@st.cache_resource
def load_model():
    m = Fusion()
    m.load_state_dict(torch.load(os.path.join(BASE, "fusion_best.pth"), map_location="cpu"))
    m.eval()
    for p in m.parameters(): p.requires_grad_(True)   # LayerCAM needs gradients
    return m

tf = transforms.Compose([transforms.Resize((320, 320)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def analyse(model, img, meta):
    x = tf(img).unsqueeze(0)
    m = torch.tensor([[(meta[f] - MU[f]) / SD[f] for f in FEATS]], dtype=torch.float32)
    wrap = ImgWrap(model, m).eval()
    with torch.no_grad():
        probs = torch.softmax(wrap(x), 1)[0].numpy()
    pred = int(probs.argmax())
    cam = LayerCAM(model=wrap, target_layers=[model.backbone.blocks[4]])
    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(pred)])[0]
    rgb = np.array(img.resize((320, 320))).astype(np.float32) / 255
    return pred, probs, rgb, show_cam_on_image(rgb, heat, use_rgb=True)

def log_row(row):
    new = not os.path.exists(LOG)
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new: w.writeheader()
        w.writerow(row)

st.markdown("""<style>
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.hero {background: linear-gradient(90deg,#1F4E79,#2E9E9E); color:#fff; padding: 22px 28px;
       border-radius: 14px; margin-bottom: 14px;}
.hero h1 {color:#fff; margin:0; font-size: 2rem;}
.hero p {margin: 4px 0 0 0; opacity: .92;}
.badge {display:inline-block; padding: 6px 16px; border-radius: 20px; color:#fff;
        font-weight:700; font-size:1.15rem;}
.stButton>button {border-radius: 8px; padding: .5rem 1.4rem;}
[data-testid="stSidebar"] {background: #F4F8FB;}
.small {color:#5B6B79; font-size:.9rem;}
</style>""", unsafe_allow_html=True)

lang = st.sidebar.radio("Language / භාෂාව", ["si", "en"],
                        format_func=lambda k: "සිංහල" if k == "si" else "English")
t = T[lang]
st.sidebar.markdown("---")
st.sidebar.caption(CAP["ui"]["disclaimer"][lang])

st.markdown(f'<div class="hero"><h1>🦷 {t["title"]}</h1><p>{t["sub"]}</p></div>', unsafe_allow_html=True)
st.warning(t["proto"])

with st.spinner("Loading model..."):
    model = load_model()

tab1, tab2, tab3, tab4 = st.tabs([t["tab1"], t["tab2"], t["tab3"], t["tab4"]])

# ---------------- Tab 1: Analyse ----------------
with tab1:
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown(f"**{t['step1']}**")
            up = st.file_uploader(t["upload"], type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        with st.container(border=True):
            st.markdown(f"**{t['patient']}**")
            c1, c2 = st.columns(2)
            age = c1.number_input(t["age"], 1, 110, 45)
            sex = c2.selectbox(t["gender"], [t["male"], t["female"]])
            yn = [t["no"], t["yes"]]
            c3, c4, c5 = st.columns(3)
            smk = c3.selectbox(t["smoking"], yn)
            bet = c4.selectbox(t["betel"], yn)
            alc = c5.selectbox(t["alcohol"], yn)
        run = st.button(t["analyze"], type="primary", use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown(f"**{t['preview']}**")
            if up is not None:
                st.image(up.getvalue(), use_container_width=True)
            else:
                st.caption(t["no_img"])

    meta = {"Age": float(age), "Gender": 1.0 if sex == t["male"] else 0.0,
            "Smoking": float(smk == t["yes"]), "Chewing_Betel_Quid": float(bet == t["yes"]),
            "Alcohol": float(alc == t["yes"])}

    if run:
        if up is None:
            st.error(t["need_img"])
        else:
            with st.spinner("..."):
                img = Image.open(io.BytesIO(up.getvalue())).convert("RGB")
                pred, probs, rgb, overlay = analyse(model, img, meta)
            st.session_state["res"] = dict(pred=pred, probs=probs, rgb=rgb, overlay=overlay,
                                           fname=up.name, meta=meta)

    res = st.session_state.get("res")
    if res:
        cls = CLASSES[res["pred"]]; conf = float(res["probs"][res["pred"]])
        st.markdown("### " + t["result"])
        with st.container(border=True):
            h1, h2 = st.columns([1, 2])
            with h1:
                st.markdown(f'<div class="small">{t["pred"]}</div>'
                            f'<span class="badge" style="background:{COLORS[cls]}">{cls}</span>',
                            unsafe_allow_html=True)
                st.metric(t["conf"], f"{conf:.0%}")
            with h2:
                st.info(CAP["captions"][cls][lang])
                if conf < 0.5:
                    st.warning(t["lowconf"])
        i1, i2 = st.columns(2, gap="large")
        with i1:
            with st.container(border=True):
                st.image(res["rgb"], caption=t["photo"], use_container_width=True)
        with i2:
            with st.container(border=True):
                st.image(res["overlay"], caption=t["heat"], use_container_width=True)
                st.caption(CAP["ui"]["heatmap_note"][lang])
        with st.container(border=True):
            st.markdown(f"**{t['probs']}**")
            for c, p in zip(CLASSES, res["probs"]):
                st.progress(float(p), text=f"{c}: {float(p):.1%}")

# ---------------- Tab 2: Clinician review ----------------
with tab2:
    res = st.session_state.get("res")
    if not res:
        st.info(t["no_res"])
    else:
        cls = CLASSES[res["pred"]]; conf = float(res["probs"][res["pred"]])
        with st.container(border=True):
            st.markdown(f"**{t['summary']}**")
            st.markdown(f'<span class="badge" style="background:{COLORS[cls]}">{cls}</span>'
                        f'&nbsp;&nbsp;<span class="small">{t["conf"]}: {conf:.0%} &nbsp;|&nbsp; {res["fname"]}</span>',
                        unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f"**{t['clin']}**")
            dec = st.radio(t["decision"], [t["agree"], t["disagree"]], horizontal=True, key="dec")
            corrected = cls
            if dec == t["disagree"]:
                corrected = st.selectbox(t["correct"], CLASSES, key="corr")
            note = st.text_input(t["note"], key="note")
            if st.button(t["save"], type="primary"):
                log_row({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                         "image": res["fname"], "ai_prediction": cls, "ai_probability": round(conf, 3),
                         "clinician_agrees": dec == t["agree"], "clinician_label": corrected,
                         "note": note, **res["meta"]})
                st.success(t["saved"])
        st.caption(CAP["ui"]["disclaimer"][lang])

# ---------------- Tab 3: Review log ----------------
with tab3:
    st.markdown("### " + t["log"])
    if not os.path.exists(LOG):
        st.info(t["no_log"])
    else:
        df = pd.read_csv(LOG)
        k1, k2, k3 = st.columns(3)
        k1.metric(t["n_total"], len(df))
        k2.metric(t["n_agree"], int(df["clinician_agrees"].astype(str).str.lower().eq("true").sum()))
        k3.metric(t["n_dis"], int(df["clinician_agrees"].astype(str).str.lower().eq("false").sum()))
        st.dataframe(df, use_container_width=True)
        st.download_button(t["dl"], df.to_csv(index=False).encode("utf-8"),
                           file_name="corrections_log.csv", mime="text/csv")

# ---------------- Tab 4: About ----------------
with tab4:
    st.markdown("### " + t["about_h"])
    with st.container(border=True):
        for line in t["about"]:
            st.markdown("- " + line)