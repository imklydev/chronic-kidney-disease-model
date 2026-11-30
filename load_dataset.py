from download_dataset import download_dataset

import pandas as pd

def get_data():
    path_to_downloaded_dataset = download_dataset()

    dataset = pd.read_csv(path_to_downloaded_dataset + "/kidney_disease_dataset.csv")

    return dataset
