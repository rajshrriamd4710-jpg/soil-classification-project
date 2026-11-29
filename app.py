import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pandas as pd
import plotly.express as px
from PIL import Image


# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="Soil AI | Classification",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================
# CUSTOM CSS
# =========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #f4f9f4, #eaf4ec);
}

/* Header */

.hero {
    background: linear-gradient(120deg, #123d25, #267747, #48a66b);
    padding: 38px 30px;
    border-radius: 20px;
    color: white;
    text-align: center;
    box-shadow: 0 8px 25px rgba(24, 85, 48, 0.18);
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    font-size: 15px;
    color: #e3f5e7;
}

/* Section heading */

.section-heading {
    color: #194d2b;
    font-size: 23px;
    font-weight: 700;
    margin: 15px 0;
}

/* Cards */

.custom-card {
    background: white;
    padding: 24px;
    border-radius: 16px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.06);
    border: 1px solid #e1eee3;
    margin-bottom: 15px;
}

.result-card {
    background: linear-gradient(135deg, #e0f5e5, #f4fff5);
    border: 1px solid #b6dfbf;
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 5px 20px rgba(35, 120, 60, 0.10);
}

.result-label {
    color: #467052;
    font-size: 15px;
    font-weight: 500;
}

.result-name {
    color: #17602e;
    font-size: 30px;
    font-weight: 800;
    margin: 12px 0;
}

.confidence {
    color: #278344;
    font-size: 23px;
    font-weight: 700;
}

/* Upload box */

[data-testid="stFileUploader"] {
    background: white;
    padding: 18px;
    border-radius: 15px;
    border: 2px dashed #69a978;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(120deg, #176b36, #36a65d);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton > button:hover {
    background: linear-gradient(120deg, #10552a, #26864a);
    color: white;
    transform: translateY(-2px);
}

/* Sidebar */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123d25, #1d6338);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.sidebar-info {
    background: rgba(255,255,255,0.12);
    padding: 15px;
    border-radius: 12px;
    margin: 8px 0;
}

/* Footer */

.footer {
    text-align: center;
    color: #64816b;
    padding: 20px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =========================================
# LOAD MODEL
# =========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "soil_cnn_model.keras",
        compile=False
    )


@st.cache_data
def load_classes():
    with open("class_names.json", "r") as f:
        return json.load(f)


try:
    model = load_model()
    class_names = load_classes()
except Exception as e:
    st.error(f"Unable to load model or class names: {e}")
    st.stop()


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="hero">
<h1>🌱 Soil AI Classification System</h1>
<p>Intelligent Soil Recognition Using Deep Learning</p>
<p>CNN Based Soil Image Classification | MobileNetV2</p>
</div>
""", unsafe_allow_html=True)


# =========================================
# SIDEBAR
# =========================================

st.sidebar.markdown("""
<h2 style='text-align:center;'>🌿 Soil AI</h2>
<p style='text-align:center; font-size:13px;'>Smart Agriculture Through Artificial Intelligence</p>
<hr>
""", unsafe_allow_html=True)

st.sidebar.subheader("📂 Soil Categories")

for name in class_names:
    st.sidebar.markdown(
        f"<div class='sidebar-info'>🌱 {name.replace('_', ' ').title()}</div>",
        unsafe_allow_html=True
    )

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div class='sidebar-info'>
<b>🤖 Model Information</b>
<p>Architecture: MobileNetV2</p>
<p>Framework: TensorFlow</p>
<p>Input Size: 224 × 224</p>
<p>Task: Image Classification</p>
</div>
""", unsafe_allow_html=True)


# =========================================
# DASHBOARD METRICS
# =========================================

st.markdown(
    '<div class="section-heading">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    st.metric(
        "Soil Categories",
        len(class_names),
        help="Total number of trained soil categories"
    )

with c2:
    st.metric(
        "Input Image Size",
        "224 × 224"
    )

with c3:
    st.metric(
        "AI Architecture",
        "MobileNetV2"
    )


st.divider()


# =========================================
# IMAGE UPLOAD
# =========================================

st.markdown(
    '<div class="section-heading">📷 Upload Soil Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload a soil image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"]
)


# =========================================
# IMAGE PREPROCESSING
# =========================================

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =========================================
# PREDICTION
# =========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.write("")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown(
            '<div class="section-heading">🖼️ Input Image</div>',
            unsafe_allow_html=True
        )

        st.image(
            image,
            use_container_width=True
        )

        st.caption("Uploaded soil sample")

    with col2:
        st.markdown(
            '<div class="section-heading">🔬 AI Prediction</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
<div class="custom-card">
Upload your soil sample and click the button below.
The trained CNN model will analyze the image and
identify the most likely soil category.
</div>
""", unsafe_allow_html=True)

        predict_button = st.button(
            "🔍 Predict Soil Type",
            use_container_width=True
        )

    if predict_button:

        with st.spinner("🧠 AI is analyzing your soil image..."):

            processed_image = preprocess_image(image)

            predictions = model.predict(
                processed_image,
                verbose=0
            )[0]

            if len(predictions) != len(class_names):
                st.error(
                    "Model output does not match the number of soil classes. "
                    "Please check class_names.json."
                )
                st.stop()

            predicted_index = int(np.argmax(predictions))
            predicted_class = class_names[predicted_index]
            confidence = float(predictions[predicted_index] * 100)

        st.success("Soil image analyzed successfully!")

        st.write("")

        # RESULT CARD

        st.markdown(f"""
<div class="result-card">
<div class="result-label">🌱 PREDICTED SOIL CATEGORY</div>
<div class="result-name">{predicted_class.replace('_', ' ').title()}</div>
<div class="confidence">{confidence:.2f}% Confidence</div>
</div>
""", unsafe_allow_html=True)

        st.write("")

        st.progress(
            min(max(confidence / 100, 0.0), 1.0)
        )

        st.divider()

        # =====================================
        # PROBABILITY TABLE
        # =====================================

        st.markdown(
            '<div class="section-heading">📊 Class-wise Prediction Analysis</div>',
            unsafe_allow_html=True
        )

        probability_df = pd.DataFrame({
            "Soil Type": [
                name.replace("_", " ").title()
                for name in class_names
            ],
            "Probability (%)": predictions * 100
        })

        probability_df = probability_df.sort_values(
            by="Probability (%)",
            ascending=False
        )

        # =====================================
        # BAR CHART
        # =====================================

        fig = px.bar(
            probability_df,
            x="Probability (%)",
            y="Soil Type",
            orientation="h",
            color="Probability (%)",
            color_continuous_scale=[
                "#d9f2df",
                "#238b45"
            ],
            text_auto=".2f",
            title="Soil Category Prediction Probability"
        )

        fig.update_layout(
            height=450,
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(
                family="Poppins",
                color="#245c32"
            ),
            yaxis=dict(
                categoryorder="total ascending"
            ),
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # =====================================
        # PROBABILITY DATA
        # =====================================

        st.markdown(
            '<div class="section-heading">📋 Prediction Details</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            probability_df.style.format({
                "Probability (%)": "{:.2f}%"
            }),
            use_container_width=True,
            hide_index=True
        )

        # DOWNLOAD RESULTS

        csv = probability_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction Report",
            data=csv,
            file_name="soil_prediction_report.csv",
            mime="text/csv"
        )

        st.caption(
            "Note: Model confidence represents the predicted probability "
            "and is not a laboratory measurement of soil properties."
        )

else:

    st.markdown("""
<div class="custom-card" style="text-align:center;">
<h2 style="color:#287341;">🌱 Welcome to Soil AI</h2>
<p style="color:#64816b;">Upload an image of your soil sample to get started.</p>
<h1>📸</h1>
<p style="color:#64816b;">Supported formats: JPG, JPEG and PNG</p>
</div>
""", unsafe_allow_html=True)


# =========================================
# FOOTER
# =========================================

st.markdown("---")

st.markdown("""
<div class="footer">
<h4 style="color:#287341;">🌱 Soil AI Classification System</h4>
Developed using Python | TensorFlow | CNN | Streamlit
<br><br>
<b>Deep Learning Based Soil Classification Project</b>
</div>
""", unsafe_allow_html=True)
