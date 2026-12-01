
def train_classifier(inputs, outputs):

    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier(learning_rate=0.03, max_leaf_nodes=15, l2_regularization=10, max_features=0.5, min_samples_leaf=100)

    print("Training classifier on dataset...")
    clf.fit(inputs, outputs)
    print("Finished!")

    return clf
