import pickle
import os
import pandas as pd

# Get the current directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model folder path
MODEL_DIR = os.path.join(BASE_DIR, "model")


# Load the trained Logistic Regression model
with open(os.path.join(MODEL_DIR, "heart_disease_model.pkl"), "rb") as file:
    heart_model = pickle.load(file)


# Load feature columns
with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "rb") as file:
    feature_columns = pickle.load(file)


# Load target encoder
with open(os.path.join(MODEL_DIR, "target_encoder.pkl"), "rb") as file:
    target_encoder = pickle.load(file)


# Function to predict heart disease risk
def predict_heart_disease(input_data):

    # Arrange input according to training feature columns
    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    # Generate prediction
    prediction = heart_model.predict(input_df)

    # Convert encoded prediction into original label
    result = target_encoder.inverse_transform(
        prediction.astype(int)
    )[0]

    return result


# Function to calculate prediction probability
def predict_probability(input_data):

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    probabilities = heart_model.predict_proba(input_df)[0]

    # Map probabilities to original target labels
    encoded_classes = heart_model.classes_.astype(int)

    probability_result = {}

    for encoded_class, probability in zip(
        encoded_classes, probabilities
    ):
        original_label = target_encoder.inverse_transform(
            [encoded_class]
        )[0]

        probability_result[str(original_label)] = round(
            float(probability) * 100, 2
        )

    return probability_resultp