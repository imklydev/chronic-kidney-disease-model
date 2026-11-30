
def train_classifier(inputs, outputs):

    from sklearn.ensemble import HistGradientBoostingClassifier

    clf = HistGradientBoostingClassifier()

    clf.fit(inputs, outputs)

    return clf
