from process_data import get_inputs_and_outputs

inputs, outputs = get_inputs_and_outputs()

from sklearn.model_selection import train_test_split

training_inputs, validation_inputs, training_outputs, validation_outputs = train_test_split(inputs, outputs, test_size=0.3)

from train_classifier import train_classifier

clf = train_classifier(training_inputs, training_outputs)

from sklearn.metrics import accuracy_score, classification_report

print("Accuracy score on validation inputs:")

score = accuracy_score(clf.predict(validation_inputs), validation_outputs)

print(round(score * 100, ndigits=2), "%", sep="")
print()


print("Classification report:")
print(classification_report(validation_outputs, clf.predict(validation_inputs)))