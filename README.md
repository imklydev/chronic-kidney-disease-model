# Chronic Kidney Disease (CKD) Model
A machine learning project made to predict a person's current CKD status, using only information that can be collected in a couple of minutes, with no blood test or lab work needed.

> **This is a learning project, not a medical tool.** It's not that great.

## What is CKD?
Chronic kidney disease is a long-term condition where the kidneys gradually lose their ability to filter waste from the blood. Doctors normally diagnose it with blood and urine tests, which is exactly why a model that can predict it using only simple questions about the patient is interesting.

## How it works
The dataset includes values like eGFR and serum creatinine, which are used in the formula that defines the CKD stage. A model trained on those would just be a slower, slightly worse copy of that formula, so I left them out.

Instead, the model only sees features that can be collected in a couple of minutes of questions:

- Age, gender and BMI
- Systolic and diastolic blood pressure
- Diabetes diagnosis, insulin use and diabetes pills
- Whether the person has ever smoked, and whether they currently smoke

The data is filtered and cleaned so that only adults (18+) with a known eGFR are kept.
Categorical columns are one-hot encoded, the data is split 70/30 into training and validation sets, and a classifier ([**HistGradientBoostingClassifier**](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html)) is trained to predict whether CKD is present.

## Current results

The model gets around **72-74%** accuracy on the validation set.

A dummy model that always predicts the most common class would score about **53.2%**. This model is roughly 20 percentage points better than that, so it actually learned something from the data!

*For context, these are the proportions of the dataset:*

| CKD present | Proportion |
|-------------|------------|
| No (0)      | 53.2%      |
| Yes (1)     | 46.8%      |

## Other metrics:

| Class         | Precision | Recall | F1-score | Samples |
|---------------|-----------|--------|----------|---------|
| No CKD (0)    | 0.79      | 0.72   | 0.75     | 933     |
| CKD (1)       | 0.69      | 0.76   | 0.73     | 765     |

The model catches about **76%** of real CKD cases, but at the same time, 31% of its CKD predictions are false positives.

## Trying it yourself

Dependencies:
  -  [pandas](https://pandas.pydata.org/)
  -  [scikit-learn](https://scikit-learn.org/)
  -  [kagglehub](https://github.com/Kaggle/kagglehub)

Quick install:
```bash
pip install pandas scikit-learn kagglehub
```

To run the project:
```bash
python main.py
```

<i>The dataset is downloaded automatically through kagglehub the first time you run the project.</i>

## Future plans

- Add a CLI where you answer the questions and get a prediction
- Experiment with different ML models

## Training dataset
This project uses the [CKD NHANES 2021-2023 staged kidney disease dataset](https://www.kaggle.com/datasets/alitaqishah/ckd-nhanes-2021-2023-staged-kidney-disease) from Kaggle, which is based on data from the CDC's National Health and Nutrition Examination Survey (NHANES).

## License
This project is licensed under the [MIT License](License).