
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier


# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Machine Learning model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Calculate model accuracy
accuracy = model.score(X_test, y_test)

# Predict test data
y_pred = model.predict(X_test)

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)


# Website settings
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)
st.subheader("Confusion Matrix")
st.write(cm)

# Title
st.title("🌸 Iris Flower Classification")

st.write(
    "Welcome to my Machine Learning Project!"
)

st.write(
    "This website predicts Iris flower species using Machine Learning."
)
st.subheader("Enter Flower Details")

sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0)
st.write("Enter flower measurements to predict the flower species.")
if st.button("Predict Flower"):
    input_data = [[sepal_length, sepal_width,
                   petal_length, petal_width]]

    prediction = model.predict(input_data)

if st.button("Predict Flower"):
    input_data = [[sepal_length, sepal_width,
                   petal_length, petal_width]]

    prediction = model.predict(input_data)

    flower_name = iris.target_names[prediction[0]]
    st.success(f"Predicted Flower: {flower_name.title()}")
    
# Show model accuracy
st.subheader("📊 Machine Learning Model Accuracy")

st.metric(
    label="Model Accuracy",
    value=f"{accuracy * 100:.2f}%"
)


# Menu
menu = st.sidebar.selectbox(
    "Select Page",
    ["Home", "Predict Flower", "Flower Information"]
)

if menu == "Home":

    st.header("About Our Project")

    st.write(
        "Iris Flower Classification is a Machine Learning project."
    )

    st.write(
        "It predicts flower species using four measurements."
    )

    st.success("Our project is working successfully!")

elif menu == "Predict Flower":

    st.header("Predict Your Flower")

    sl = st.number_input("Sepal Length (cm)", value=5.1)
    sw = st.number_input("Sepal Width (cm)", value=3.5)
    pl = st.number_input("Petal Length (cm)", value=1.4)
    pw = st.number_input("Petal Width (cm)", value=0.2)

    if st.button("Predict Flower"):

        prediction = model.predict([[sl, sw, pl, pw]])

        flower_name = iris.target_names[prediction[0]]

        st.success(
            "Predicted Flower: " + flower_name.title()
        )

elif menu == "Flower Information":

    st.header("Three Types of Iris Flowers")

    st.subheader("1. Iris Setosa 🌸")
    st.write("Setosa is one of the three Iris flower species.")

    st.subheader("2. Iris Versicolor 🌺")
    st.write("Versicolor is another species of Iris flower.")

    st.subheader("3. Iris Virginica 🌷")
    st.write("Virginica is the third species in our dataset.")

    st.info("Our Machine Learning model identifies these three species.")
