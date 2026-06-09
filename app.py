import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

st.set_page_config(
    page_title="SceneSense AI",
    page_icon="🌍",
    layout="wide"
)

classes = [
    "Buildings",
    "Forest",
    "Glacier",
    "Mountain",
    "Sea",
    "Street"
]

@st.cache_resource
def load_model():

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(512, 6)

    model.load_state_dict(
        torch.load(
            "intel_resnet18.pth",
            map_location=torch.device("cpu")
        )
    )

    model.eval()

    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

with st.sidebar:

    st.title("🌍 SceneSense AI")

    st.markdown("---")

    st.subheader("📌 Project")

    st.write(
        """
        Multi-Class Scene Classification
        using Transfer Learning and
        ResNet18.
        """
    )

    st.success("✅ Model Loaded")

    st.info(
        """
Dataset: Intel Image Classification

Framework: PyTorch

Transfer Learning: ResNet18
        """
    )

    st.markdown("---")

    st.subheader("🏷️ Scene Categories")

    st.write(
        """
• Buildings

• Forest

• Glacier

• Mountain

• Sea

• Street
        """
    )

    st.markdown("---")

    st.subheader("👨‍💻 Developer")

    st.write(
        """
Vansh Garg

B.Tech CSE

Machine Learning Enthusiast
        """
    )

st.markdown("""
<div style="
background: linear-gradient(135deg,#0077B6,#00B4D8);
padding:40px;
border-radius:20px;
text-align:center;
color:white;
margin-bottom:30px;
">
<h1>🌎 SceneSense AI</h1>
<h3>AI-Powered Natural Scene Classification</h3>
<p>
Buildings • Forest • Glacier • Mountain • Sea • Street
</p>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.success("🧠 Model : ResNet18")

with col2:
    st.info("🎯 Accuracy : 93%")

with col3:
    st.warning("🏷️ Classes : 6")

st.markdown("## 📤 Upload a Scene Image")

st.write(
    """
Upload any natural scene image and the model
will classify it into one of six categories.
"""
)

uploaded_file = st.file_uploader(
    "",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1,1])

    with col1:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with col2:

        img = transform(image).unsqueeze(0)

        with torch.no_grad():

            outputs = model(img)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

            confidence, prediction = torch.max(
                probabilities,
                dim=0
            )

        st.success(
            f"🌟 Predicted Scene : {classes[prediction.item()]}"
        )

        st.metric(
            "Confidence Score",
            f"{confidence.item()*100:.2f}%"
        )

        st.markdown("### 🏆 Top 3 Predictions")

        top_probs, top_idx = torch.topk(
            probabilities,
            3
        )

        medals = ["🥇", "🥈", "🥉"]

        for medal, prob, idx in zip(
            medals,
            top_probs,
            top_idx
        ):

            st.write(
                f"{medal} {classes[idx.item()]}"
            )

            st.progress(
                float(prob.item())
            )

            st.write(
                f"{prob.item()*100:.2f}%"
            )

st.markdown("---")

st.subheader("📖 About SceneSense AI")

st.write(
    """
SceneSense AI is a Deep Learning application
built using Transfer Learning on ResNet18.

The model classifies images into:

• Buildings

• Forest

• Glacier

• Mountain

• Sea

• Street

The model achieved 93% test accuracy on
the Intel Image Classification Dataset.
"""
)

st.markdown("---")

st.subheader("✨ Features")

c1, c2, c3 = st.columns(3)

with c1:
    st.success("Transfer Learning")

with c2:
    st.success("Top-3 Predictions")

with c3:
    st.success("93% Accuracy")

st.markdown("---")

st.caption(
    "Built using PyTorch • ResNet18 • Streamlit | © 2026 Vansh Garg"
)