import kagglehub

def download_dataset():

    path_to_dataset = kagglehub.dataset_download("alitaqishah/ckd-nhanes-2021-2023-staged-kidney-disease")

    print(f"Dataset downloaded in {path_to_dataset}")

    return path_to_dataset