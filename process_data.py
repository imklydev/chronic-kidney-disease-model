from load_dataset import get_data

import pandas as pd

def encode_inputs(inputs):

    from sklearn.preprocessing import OneHotEncoder

    # One hot encode every column that is not numerical + certain ordinal cols
    cols_to_encode = inputs.select_dtypes(include="object").columns.tolist() + ["ever_smoked", "current_smoker", "diabetes_diagnosed", "insulin_use"]

    encoder = OneHotEncoder(sparse_output=False)

    encoded_cols = pd.DataFrame(encoder.fit_transform(inputs[cols_to_encode]), columns=encoder.get_feature_names_out(cols_to_encode), index=inputs.index)

    encoded_inputs = pd.concat([inputs.drop(cols_to_encode, axis=1),
                                encoded_cols], axis=1)

    return encoded_inputs

def get_inputs_and_outputs():
    data = get_data()

    data = data[(data["age"] >= 18) & data["egfr"].notna()]

    print(f"There are {len(data)} samples in the training dataset.")

    # Using the ckd-nhanes-2021-2023-staged-kidney-disease dataset,
    # columns like egfr, serum_creatinine, etc. are used in a formula
    # to quickly calculate kidney function (and from it, the CKD stage).
    # An ML model trained with those values too would simply be a slower
    # and slightly worse approximation of that formula.

    # To make this project have a little bit of actual value, the only columns the model will
    # be trained on will be ones that don't need a blood test or anything that can
    # take too much time, so a prediction can come in a couple of minutes of questions.

    # Quick to collect features only
    input_features = [
        "age", "gender", "bmi",
        "bp_systolic", "bp_diastolic",
        "diabetes_diagnosed", "insulin_use", "diabetes_pills",
        "ever_smoked", "current_smoker",
    ]

    inputs = data[input_features]


    outputs = data["ckd_present"]

    print("Proportions of outputs:")
    print(outputs.value_counts(normalize=True))

    inputs = encode_inputs(inputs)

    return inputs, outputs
