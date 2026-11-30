from load_dataset import get_data

import pandas as pd

def encode_inputs(inputs):

    from sklearn.preprocessing import OneHotEncoder

    # One hot encode every column that is not numerical
    cols_to_encode = [
        "Red blood cells in urine",
        "Pus cells in urine",
        "Pus cell clumps in urine",
        "Bacteria in urine",
        "Hypertension (yes/no)",
        "Diabetes mellitus (yes/no)",
        "Coronary artery disease (yes/no)",
        "Appetite (good/poor)",
        "Pedal edema (yes/no)",
        "Anemia (yes/no)",
        "Family history of chronic kidney disease",
        "Smoking status",
        "Physical activity level",
        "Urinary sediment microscopy results",
    ]

    encoder = OneHotEncoder(sparse_output=False)

    encoded_cols = pd.DataFrame(encoder.fit_transform(inputs[cols_to_encode]), columns=encoder.get_feature_names_out(cols_to_encode))

    encoded_inputs = pd.concat([inputs.drop(cols_to_encode, axis=1),
                                encoded_cols], axis=1)

    return encoded_inputs

def get_inputs_and_outputs():
    data = get_data()

    print(f"There are {len(data)} samples in the training dataset.")

    inputs = data.drop(["Target"], axis=1)
    outputs = data["Target"]

    print("Proportions of outputs:")
    print(outputs.value_counts(normalize=True))

    inputs = encode_inputs(inputs)

    return inputs, outputs
