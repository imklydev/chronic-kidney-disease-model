from process_data import get_inputs_and_outputs

inputs, outputs = get_inputs_and_outputs()

from sklearn.model_selection import train_test_split

training_inputs, validation_inputs, training_outputs, validation_outputs = train_test_split(inputs, outputs, test_size=0.3)

from train_classifier import train_classifier

clf = train_classifier(training_inputs, training_outputs)

from sklearn.metrics import f1_score

print("F1 score on validation inputs:")

score = f1_score(clf.predict(validation_inputs), validation_outputs, average='macro')

print(score)