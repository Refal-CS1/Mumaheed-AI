import streamlit as st
from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageDraw
import numpy as np


st.set_page_config(
    page_title="Mumaheed AI",
    page_icon="🛣️",
    layout="wide"
)


st.markdown("""
<style>
.stApp {
    background-color: #F4F7F6;
}
h1, h2, h3 {
    color: #163A35;
}
</style>
""", unsafe_allow_html=True)


st.title("🛣️ Mumaheed AI")
st.subheader("Intelligent Road Monitoring System")
st.write("AI-powered road damage detection and reporting.")

st.divider()


API_KEY = "d5LTLAWn17ZM7m1EyPq8"

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=API_KEY
)


st.header("Road Damage Detection")

uploaded_file = st.file_uploader(
    "Upload a road photograph",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Road Image",
        use_container_width=True
    )

    if st.button("Analyze with Mumaheed AI"):
        with st.spinner("AI is analyzing the road..."):

            result = client.infer(
                np.array(image),
                model_id="crack-and-pothole-bftyl/1"
            )

            predictions = result.get("predictions", [])

            annotated = image.copy()
            draw = ImageDraw.Draw(annotated)

            for p in predictions:
                x = p["x"]
                y = p["y"]
                w = p["width"]
                h = p["height"]

                left = x - w / 2
                top = y - h / 2
                right = x + w / 2
                bottom = y + h / 2

                label = p["class"]
                confidence = p["confidence"]

                draw.rectangle(
                    [left, top, right, bottom],
                    outline="red",
                    width=5
                )

                draw.text(
                    (left, max(0, top - 20)),
                    f"{label}: {confidence:.1%}",
                    fill="red"
                )

        st.success("Analysis completed!")

        st.header("AI Detection Results")

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image,
                caption="Original Image",
                use_container_width=True
            )

        with col2:
            st.image(
                annotated,
                caption="AI Annotated Image",
                use_container_width=True
            )

        st.metric("Total Detected Issues", len(predictions))

        if predictions:
            st.subheader("Detected Damage")

            for i, p in enumerate(predictions, 1):
                st.write(
                    f"{i}. {p['class'].title()} — "
                    f"{p['confidence']:.1%} confidence"
                )
        else:
            st.info("No road damage was detected by the model.")
