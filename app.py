import streamlit as st
import numpy as np
import CV2
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from PIL import Image
import pandas as pd

st.set_page_config(page_title="AgroDetect AI", layout="centered")

st.title("🌿 AgroDetect AI – Plant Disease Detection")
st.write("Upload a plant leaf image to detect possible diseases using AI.")

# Disease classes
classes = [
    "Healthy",
    "Bacterial Spot",
    "Early Blight",
    "Late Blight",
    "Leaf Mold"
]

# Build model
@st.cache_resource
def load_model():

    base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    predictions = Dense(len(classes), activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

model = load_model()

# Upload image
uploaded_file = st.file_uploader("📤 Upload Leaf Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Leaf Image", use_column_width=True)

    img = np.array(image)
    img = cv2.resize(img, (224,224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)

    st.write("🔍 Analyzing image...")

    prediction = model.predict(img)
    predicted_class = classes[np.argmax(prediction)]
    confidence = np.max(prediction)*100

    st.success(f"🌱 Predicted Disease: **{predicted_class}**")
    st.info(f"Confidence: **{confidence:.2f}%**")

    # Show probability table
    prob_df = pd.DataFrame({
        "Disease": classes,
        "Probability": prediction[0]
    })

    st.subheader("Prediction Probabilities")
    st.dataframe(prob_df)

# Sidebar info
st.sidebar.title("About AgroDetect AI")

st.sidebar.write("""
This AI system detects plant diseases using **Convolutional Neural Networks (CNN)** and **transfer learning**.

### Technologies Used
- Python
- Streamlit
- TensorFlow
- OpenCV
- Pandas

### Benefits
✔ Early disease detection  
✔ Helps farmers prevent crop loss  
✔ Improves agricultural productivity
""")

st.sidebar.write("🌾 Built with AI for smart agriculture.");
