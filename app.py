
from datetime import datetime
from collections import Counter
import csv
import io

import streamlit as st
import torch
from PIL import Image

from model_loader import (
    DEVICE,
    DEFAULT_MODEL,
    CLASS_NAMES,
    MODEL_INFO,
    load_classifier,
    get_model_names,
    get_model_info
)




# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Waste AI",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #090f0d;
    color: #e8f1ec;
}
[data-testid="stSidebar"] {
    background: #101b16;
    border-right: 1px solid #243b30;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}
h1, h2, h3 {
    color: #e8f5ed !important;
}
p, label {
    color: #b6c9bd;
}
div[data-testid="stMetric"] {
    background: #14231b;
    border: 1px solid #294b38;
    padding: 18px;
    border-radius: 12px;
}
div[data-testid="stMetricValue"] {
    color: #4ade80;
}
.stButton > button {
    background: #16a34a;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}
.stButton > button:hover {
    background: #15803d;
    color: white;
    border: 1px solid #4ade80;
}
.hero {
    background: linear-gradient(120deg, #10291d, #14251d);
    border: 1px solid #28553a;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 24px;
}
.hero-title {
    font-size: 36px;
    font-weight: 800;
    color: #4ade80;
}
.hero-subtitle {
    color: #b6c9bd;
    font-size: 15px;
}
.result-card {
    background: #14231b;
    border: 1px solid #2d6141;
    padding: 20px;
    border-radius: 14px;
}
.small-muted {
    color: #8fa99a;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)




# ==========================================
# DISPOSAL RECOMMENDATIONS
# ==========================================

DISPOSAL_GUIDE = {
    "battery": (
        "Battery waste",
        "Keep batteries separate from ordinary waste. "
        "Take them to an authorised battery collection point."
    ),
    "biological": (
        "Organic waste",
        "Separate food and garden waste. Compost suitable "
        "organic materials where facilities are available."
    ),
    "brown-glass": (
        "Brown glass",
        "Keep glass separate and use an authorised glass "
        "collection or recycling facility."
    ),
    "green-glass": (
        "Green glass",
        "Separate glass from general waste. Use a local "
        "glass collection point."
    ),
    "white-glass": (
        "Clear glass",
        "Keep glass separate. Handle broken glass carefully "
        "and follow local recycling rules."
    ),
    "cardboard": (
        "Cardboard",
        "Keep cardboard clean and dry. Flatten boxes before "
        "placing them in the paper recycling stream."
    ),
    "paper": (
        "Paper",
        "Keep paper dry and clean. Separate it for paper recycling."
    ),
    "clothes": (
        "Textile waste",
        "Donate or reuse wearable clothes. Otherwise check "
        "local textile collection and recycling facilities."
    ),
    "metal": (
        "Metal waste",
        "Separate metal items and place accepted materials "
        "in the dry recycling stream."
    ),
    "plastic": (
        "Plastic waste",
        "Empty and rinse plastic containers when practical. "
        "Check whether your local collection accepts the plastic."
    ),
    "shoes": (
        "Footwear waste",
        "Donate usable shoes. Check textile or footwear "
        "collection options for damaged items."
    ),
    "trash": (
        "Residual waste",
        "Check whether the item can be reused or recycled "
        "before placing it in residual waste."
    )
}


def disposal_advice(label):
    key = label.lower().replace("_", "-")
    return DISPOSAL_GUIDE.get(
        key,
        ("General waste", "Follow your local municipal waste rules.")
    )


def display_name(label):
    return label.replace("_", " ").replace("-", " ").title()


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ==========================================
# MODEL CONFIGURATION
# ==========================================

class_names = CLASS_NAMES
image_size = 224

if "selected_model" not in st.session_state:
    st.session_state.selected_model = DEFAULT_MODEL


# ==========================================
# TOP NAVIGATION
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">♻️ Smart Waste AI</div>
    <div class="hero-subtitle">INTELLIGENT WASTE CLASSIFICATION</div>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<style>
/* Clean button-based top navigation: no radio controls */
div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
    width: 100%;
    min-height: 46px;
    border-radius: 11px;
    border: 1px solid #294b38;
    background: #14251d;
    color: #e5f5eb;
    font-weight: 600;
    white-space: nowrap;
    transition: all 0.2s ease;
}
div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button:hover {
    border-color: #55d889;
    background: #1d3b2b;
    color: #ffffff;
}
div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"] {
    background: #245c3b;
    border: 1px solid #55d889;
    color: #ffffff;
    box-shadow: 0 0 10px rgba(85, 216, 137, 0.18);
}
</style>
""", unsafe_allow_html=True)

page_options = {
    "🏠 Home": "Home",
    "🔍 Classify Waste": "Classify Waste",
    "📊 Analytics": "Analytics",
    "🕒 Prediction History": "Prediction History",
    "♻️ Recycling Guide": "Recycling Guide",
    "🧠 About Model": "About Model"
}

if "active_page" not in st.session_state:
    st.session_state.active_page = "🏠 Home"

nav_columns = st.columns(len(page_options), gap="small")
for column, (label, page_name) in zip(nav_columns, page_options.items()):
    with column:
        if st.button(
            label,
            key=f"nav_{page_name.lower().replace(' ', '_')}",
            type="primary" if st.session_state.active_page == label else "secondary",
            use_container_width=True
        ):
            st.session_state.active_page = label
            st.rerun()

page = page_options[st.session_state.active_page]

st.divider()


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-title">♻️ Smart Waste AI</div>
        <div class="hero-subtitle">
            Intelligent waste classification using deep learning.
            Identify waste, understand its category and discover
            responsible disposal methods.
        </div>
    </div>
    """, unsafe_allow_html=True)

    total = len(st.session_state.history)
    unique = len(set(x["category"] for x in st.session_state.history))

    c1, c2, c3 = st.columns(3)

    c1.metric("Waste Categories", len(class_names))
    c2.metric("Images Classified", total)
    c3.metric("Categories Detected", unique)

    st.markdown("## Explore Smart Waste AI")

    a, b = st.columns(2)

    with a:
        st.markdown("### 🔍 Waste Classification")
        st.write("Upload or capture a waste image and get AI predictions.")

        if st.button("Open Classification", use_container_width=True):
            st.session_state.navigation_target = "Classify Waste"
            st.rerun()

    with b:
        st.markdown("### 📊 Analytics Dashboard")
        st.write("Review your classification activity and category statistics.")

        if st.button("Open Analytics", use_container_width=True):
            st.session_state.navigation_target = "Analytics"
            st.rerun()

    st.markdown("## Supported Waste Categories")

    cols = st.columns(4)

    for i, name in enumerate(class_names):
        with cols[i % 4]:
            st.markdown(f"**♻️ {display_name(name)}**")


# ==========================================
# CLASSIFICATION PAGE
# ==========================================

elif page == "Classify Waste":

    st.title("🔍 Waste Classification")
    st.write("Upload an image or use your camera to identify waste.")

    selected_model = st.selectbox(
        "Select Classification Model",
        options=get_model_names(),
        key="selected_model"
    )

    selected_info = get_model_info(selected_model)

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Validation Accuracy",
        f'{selected_info["accuracy"]:.2f}%'
    )

    m2.metric(
        "Model Parameters",
        f'{selected_info["parameters"]:,}'
    )

    m3.metric(
        "Model Size",
        f'{selected_info["size"]:.2f} MiB'
    )

    st.caption(selected_info["description"])

    st.divider()


    upload_col, camera_col = st.columns(2)

    with upload_col:
        uploaded = st.file_uploader(
            "Upload waste image",
            type=["jpg", "jpeg", "png"]
        )

    with camera_col:
        camera_image = st.camera_input("Capture using camera")

    source = uploaded if uploaded is not None else camera_image

    if source is not None:

        try:
            image = Image.open(source).convert("RGB")
            import hashlib

            prediction_key = (
                selected_model,
                hashlib.sha256(source.getvalue()).hexdigest()
            )

            if st.session_state.get("prediction_key") != prediction_key:
                st.session_state.last_result = None
                st.session_state.prediction_key = prediction_key

            left, right = st.columns([1, 1])

            with left:
                st.image(
                    image,
                    caption="Selected waste image",
                    use_container_width=True
                )

            with right:
                st.markdown("### Ready to classify")
                st.write("Your image is ready for AI analysis.")

                if st.button("♻️ Classify Waste", use_container_width=True):

                    with st.spinner("Analysing image..."):


                        model, class_names, preprocess, image_size = (
                            load_classifier(selected_model)
                        )

                        input_tensor = preprocess(
                            image
                        ).unsqueeze(0).to(DEVICE)


                        with torch.inference_mode():
                            logits = model(input_tensor)
                            probabilities = torch.softmax(logits, dim=1)[0]

                        top_probs, top_indices = torch.topk(
                            probabilities,
                            min(3, len(class_names))
                        )

                        predictions = []

                        for prob, idx in zip(
                            top_probs.tolist(),
                            top_indices.tolist()
                        ):
                            predictions.append({
                                "category": class_names[idx],
                                "confidence": round(prob * 100, 2)
                            })

                        best = predictions[0]
                        advice_title, advice_text = disposal_advice(
                            best["category"]
                        )

                        result = {
                            "model": selected_model,
                            "category": best["category"],
                            "confidence": best["confidence"],
                            "predictions": predictions,
                            "advice_title": advice_title,
                            "advice": advice_text,
                            "time": datetime.now().strftime(
                                "%d %b %Y, %I:%M:%S %p"
                            )
                        }

                        st.session_state.last_result = result
                        st.session_state.history.append(result)

            result = st.session_state.last_result

            if result is not None:

                st.divider()
                st.markdown("## 🎯 Classification Results")

                used_model = result.get("model", DEFAULT_MODEL)

                st.info(f"Classification Model: {used_model}")

                st.caption(
                    f"Model Validation Accuracy: "
                    f"{MODEL_INFO[used_model]['accuracy']:.2f}%"
                )


                r1, r2 = st.columns(2)

                with r1:
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="small-muted">PREDICTED CATEGORY</div>
                            <h2>{display_name(result["category"])}</h2>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with r2:
                    st.metric(
                        "Prediction confidence",
                        f'{result["confidence"]:.2f}%'
                    )

                st.markdown("### Top 3 Predictions")

                for prediction in result["predictions"]:
                    st.write(
                        f'**{display_name(prediction["category"])}**'
                    )
                    st.progress(
                        prediction["confidence"] / 100,
                        text=f'{prediction["confidence"]:.2f}%'
                    )

                st.markdown("### ♻️ Disposal Recommendation")
                st.success(result["advice_title"])
                st.write(result["advice"])

                st.caption(
                    "Predictions are model estimates, not guaranteed "
                    "identifications. Follow local waste regulations."
                )

        except Exception as error:
            st.error(f"Unable to process this image: {error}")


# ==========================================
# ANALYTICS PAGE
# ==========================================

elif page == "Analytics":

    st.title("📊 Analytics Dashboard")
    st.write("Overview of your waste classification activity.")

    history = st.session_state.history

    total = len(history)

    if total == 0:
        st.info("No predictions yet. Classify some images to see analytics.")

    else:
        counts = Counter(x["category"] for x in history)
        avg_confidence = sum(
            x["confidence"] for x in history
        ) / total

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Predictions", total)
        c2.metric("Categories Detected", len(counts))
        c3.metric("Average Confidence", f"{avg_confidence:.2f}%")

        st.markdown("## Category Distribution")

        chart_data = {
            display_name(k): v for k, v in counts.items()
        }

        st.bar_chart(chart_data)

        st.markdown("## Prediction Details")

        for category, count in counts.most_common():
            st.write(f"**{display_name(category)}:** {count} predictions")


# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "Prediction History":

    st.title("🕒 Prediction History")
    st.write("Previously classified images in this session.")

    history = st.session_state.history

    if not history:
        st.info("Your prediction history is currently empty.")

    else:
        for index, item in enumerate(reversed(history), start=1):

            with st.expander(
                f'{display_name(item["category"])} — '
                f'{item["confidence"]:.2f}%'
            ):
                st.write(f'**Time:** {item["time"]}')
                st.write(
                    f'**Model:** {item.get("model", DEFAULT_MODEL)}'
                )
                st.write(f'**Category:** {display_name(item["category"])}')
                st.write(f'**Confidence:** {item["confidence"]:.2f}%')
                st.write(f'**Advice:** {item["advice"]}')

        output = io.StringIO()
        writer = csv.writer(output)

        writer.writerow([
            "Time",
            "Model",
            "Category",
            "Confidence",
            "Disposal Recommendation"
        ])

        for item in history:
            writer.writerow([
                item["time"],
                item.get("model", DEFAULT_MODEL),
                item["category"],
                item["confidence"],
                item["advice"]
            ])

        st.download_button(
            "⬇️ Download History CSV",
            output.getvalue(),
            file_name="waste_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()


# ==========================================
# RECYCLING GUIDE
# ==========================================

elif page == "Recycling Guide":

    st.title("♻️ Recycling & Disposal Guide")
    st.write("Explore disposal recommendations for all model categories.")

    for category in class_names:

        title, advice = disposal_advice(category)

        with st.expander(f"♻️ {display_name(category)}"):

            st.markdown(f"**{title}**")
            st.write(advice)


# ==========================================
# ABOUT MODEL
# ==========================================

elif page == "About Model":

    st.title("🧠 About the AI Models")

    st.write(
        "Smart Waste AI is an educational deep learning "
        "project that classifies waste into 12 categories "
        "using five neural network architectures."
    )

    st.markdown("## Supported AI Models")

    about_model = st.selectbox(
        "Explore Model Architecture",
        options=get_model_names(),
        key="about_model"
    )

    info = get_model_info(about_model)

    st.markdown(f"### {about_model}")
    st.write(info["description"])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f'{info["accuracy"]:.2f}%')
    c2.metric("Precision", f'{info["precision"]:.2f}%')
    c3.metric("Recall", f'{info["recall"]:.2f}%')
    c4.metric("F1-Score", f'{info["f1_score"]:.2f}%')

    c5, c6, c7 = st.columns(3)

    c5.metric("Parameters", f'{info["parameters"]:,}')
    c6.metric("Model Size", f'{info["size"]:.2f} MiB')
    c7.metric(
        "GPU Inference Benchmark",
        f'{info["inference_time"]:.3f} ms'
    )

    st.caption(
        "Metrics are based on validation results. "
        "Precision, recall and F1-score use macro averaging. "
        "Inference time was measured on NVIDIA GTX 1650 "
        "at batch size 2."
    )

    st.divider()

    st.markdown("## Model Architecture")

    architectures = {
        "MobileNetV2 + ANN": """
        - Pretrained MobileNetV2 feature extractor
        - Inverted residual blocks
        - Depthwise separable convolutions
        - Fully connected layer: 1280 to 512 neurons
        - ReLU activation
        - Dropout regularization: 0.30
        - Output layer: 512 to 12 classes
        """,

        "CNN": """
        - Custom convolutional neural network
        - Four convolutional stages
        - Feature channels: 32, 64, 128 and 256
        - Batch normalization
        - ReLU activation
        - Max pooling and adaptive average pooling
        - Dropout regularization
        - Fully connected output layer
        """,

        "ResNet18": """
        - Pretrained residual neural network
        - 18-layer architecture
        - Residual connections
        - Batch normalization
        - Global average pooling
        - Modified fully connected classification layer
        - 12 output classes
        """,

        "EfficientNet-B0": """
        - Pretrained EfficientNet architecture
        - Mobile inverted bottleneck convolution blocks
        - Squeeze-and-excitation mechanism
        - Efficient feature extraction
        - Global average pooling
        - Modified classification layer
        - 12 output classes
        """,

        "ConvNeXt-Tiny": """
        - Modern convolutional neural network
        - Pretrained feature extractor
        - Large-kernel depthwise convolutions
        - Layer normalization
        - GELU activation
        - Modified classification layer
        - 12 output classes
        """
    }

    st.markdown(architectures[about_model])

    st.divider()

    st.markdown("## Model Performance Comparison")

    comparison_data = []

    for name, details in MODEL_INFO.items():

        comparison_data.append({
            "Model": name,
            "Accuracy (%)": details["accuracy"],
            "Precision (%)": details["precision"],
            "Recall (%)": details["recall"],
            "F1-Score (%)": details["f1_score"]
        })

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.success(
        "Recommended Default Model: MobileNetV2 + ANN"
    )

    st.write(
        "MobileNetV2 + ANN provides the highest measured "
        "validation accuracy with a relatively small "
        "checkpoint size."
    )

    st.divider()

    st.markdown("## Dataset and Training Details")

    d1, d2, d3 = st.columns(3)

    d1.metric("Total Images", "15,515")
    d2.metric("Training Images", "12,412")
    d3.metric("Validation Images", "3,103")

    st.markdown("""
    | Parameter | Value |
    |---|---|
    | Dataset | Garbage Classification |
    | Waste categories | 12 |
    | Input image size | 224 x 224 |
    | Training split | 80% |
    | Validation split | 20% |
    | Training epochs | 5 per model |
    | Training hardware | NVIDIA GTX 1650 |
    | GPU memory | 4 GB |
    | Framework | PyTorch |
    | Evaluation batch size | 2 |
    """)

    st.markdown("## Supported Waste Categories")

    cols = st.columns(4)

    for i, category in enumerate(CLASS_NAMES):

        with cols[i % 4]:
            st.markdown(f"**♻️ {display_name(category)}**")

    st.divider()

    st.markdown("## Technology Stack")

    st.markdown("""
    - Python
    - PyTorch
    - Torchvision
    - Streamlit
    - Pillow
    - NumPy
    - Pandas
    - Scikit-learn
    - Matplotlib
    - Seaborn
    - Git and GitHub
    """)

    st.markdown("## Project Objective")

    st.write(
        "To demonstrate how artificial intelligence and "
        "deep learning can support automated waste "
        "identification, responsible waste segregation "
        "and sustainable waste management."
    )

    st.markdown("## Evaluation Limitations")

    st.markdown("""
    - Results represent validation performance, not
      independent test-set performance.
    - Dataset classes are imbalanced.
    - Unrelated images may receive incorrect waste labels.
    - Prediction confidence does not guarantee correctness.
    - Inference speed depends on hardware and batch size.
    """)

    st.markdown("## Project Repository")

    st.markdown(
        "[View GitHub Repository]"
        "(https://github.com/SasiGowthu/"
        "Smart-Waste-Classification)"
    )

    st.info(
        f"Supported Models: {len(MODEL_INFO)} | "
        f"Current Device: {DEVICE} | "
        f"Input Image Size: 224 x 224"
    )
