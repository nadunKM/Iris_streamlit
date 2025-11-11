import streamlit as st
import joblib
import numpy as np
from sklearn.datasets import load_iris

# Load the trained model
model = joblib.load("rf_model.sav")

# Load iris dataset for feature names and class names
iris = load_iris()
feature_names = iris.feature_names
class_names = iris.target_names

# Set page config
st.set_page_config(page_title="Iris Flower Classifier", layout="centered")

# Title and description
st.title("🌸 Iris Flower Classifier")
st.write("This app uses a trained Random Forest model to classify iris flowers based on their features.")

# Create input sliders
st.subheader("Enter Flower Measurements")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.slider(
        "Sepal Length (cm)",
        min_value=4.0,
        max_value=8.0,
        value=5.5,
        step=0.1,
        key="sepal_length"
    )
    
    sepal_width = st.slider(
        "Sepal Width (cm)",
        min_value=2.0,
        max_value=4.5,
        value=3.0,
        step=0.1,
        key="sepal_width"
    )

with col2:
    petal_length = st.slider(
        "Petal Length (cm)",
        min_value=1.0,
        max_value=7.0,
        value=3.5,
        step=0.1,
        key="petal_length"
    )
    
    petal_width = st.slider(
        "Petal Width (cm)",
        min_value=0.1,
        max_value=2.5,
        value=1.0,
        step=0.1,
        key="petal_width"
    )

# Make prediction when button is clicked
if st.button("🔍 Classify Flower", use_container_width=True):
    # Prepare input data
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Make prediction
    prediction = model.predict(input_data)[0]
    prediction_proba = model.predict_proba(input_data)[0]
    
    # Display results
    st.subheader("Prediction Result")
    
    # Main prediction with image
    predicted_class = class_names[prediction]
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.success(f"**Predicted Class: {predicted_class}**", icon="✅")
    
    with col2:
        # Display the flower image
        image_path = f"images/{predicted_class.lower()}.jpg"
        try:
            st.image(image_path, caption=f"{predicted_class} Flower", use_column_width=True)
        except Exception as e:
            st.warning(f"Image not found: {image_path}")
    
    # Show confidence scores
    st.subheader("Confidence Scores")
    
    cols = st.columns(3)
    for i, class_name in enumerate(class_names):
        with cols[i]:
            confidence = prediction_proba[i] * 100
            st.metric(class_name, f"{confidence:.1f}%")
    
    # Display the measurements entered
    st.subheader("Flower Measurements")
    measurements = {
        "Sepal Length": f"{sepal_length} cm",
        "Sepal Width": f"{sepal_width} cm",
        "Petal Length": f"{petal_length} cm",
        "Petal Width": f"{petal_width} cm"
    }
    
    for measurement, value in measurements.items():
        st.write(f"**{measurement}:** {value}")

# Add information sidebar
st.sidebar.header("ℹ️ About")
st.sidebar.write("""
This Iris Classifier uses a **Random Forest** model trained on the classic Iris dataset.

**Iris Classes:**
- **Setosa**: Small flowers with narrow petals
- **Versicolor**: Medium-sized flowers
- **Virginica**: Large flowers with wide petals

**Features:**
- Sepal Length: Length of the outer flower parts
- Sepal Width: Width of the outer flower parts
- Petal Length: Length of the inner flower parts
- Petal Width: Width of the inner flower parts
""")

st.sidebar.markdown("---")
st.sidebar.write("**Model Accuracy:** ~96.7%")
