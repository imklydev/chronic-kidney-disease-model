import kagglehub

def download_dataset():

    path_to_dataset = kagglehub.dataset_download("amanik000/kidney-disease-dataset")

    print(f"Dataset downloaded in {path_to_dataset}")

    return path_to_dataset