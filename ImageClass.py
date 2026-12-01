
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

st.set_page_config(
    page_title="Image Classification with PyTorch",
    page_icon="🖼️",
    layout="centered"
)

st.title("Image Classification Web App")
st.write("Using PyTorch ResNet-18 pretrained on ImageNet")

DEVICE = torch.device("cpu")

@st.cache_resource
def load_model():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()

    preprocess = weights.transforms()
    labels = weights.meta["categories"]

    return model, preprocess, labels

model, preprocess, labels = load_model()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

        input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs[0], dim=0)

        top5_prob, top5_catid = torch.topk(probabilities, 5)

        prediction_labels = [
            labels[idx] for idx in top5_catid.tolist()
        ]

        prediction_probabilities = top5_prob.tolist()

        st.subheader("Top-5 Predictions")

        for i in range(5):
            st.write(
                f"**{i + 1}. {prediction_labels[i]}** - "
                f"Probability: {prediction_probabilities[i]:.4f}"
            )

        df = pd.DataFrame({
            "Rank": range(1, 6),
            "Label": prediction_labels,
            "Probability": prediction_probabilities
        })

        st.subheader("Predictions Table")
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("Prediction Probabilities")
        chart_df = df.set_index("Label")[["Probability"]]
        st.bar_chart(chart_df)

    except (OSError, ValueError) as error:
        st.error(f"Unable to process the image: {error}")

else:
    st.info("Please upload an image to start classification.")
