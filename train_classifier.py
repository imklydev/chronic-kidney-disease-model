
def train_classifier(inputs, outputs):

    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier()

    print("Training classifier on dataset...")
    clf.fit(inputs, outputs)
    print("Finished!")

    return clf
