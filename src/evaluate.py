from training import build_model, load_model
import matplotlib.pyplot as plt 
import numpy as np 
from data import generate_datasets, load_mnist
from training import load_model 
import itertools 
from sklearn.metrics import confusion_matrix


# Plots the confusion matrix, code written by Claude Code
def plot_confusion_matrix(cm, class_names):
    fig, ax = plt.subplots(figsize=(9, 9))
    shown = ax.matshow(cm, cmap=plt.cm.Greens)
    fig.colorbar(shown, shrink=0.8)
    ax.set(title='Confusion matrix (test set)', xlabel='Predicted label', ylabel='True label',
           xticks=np.arange(len(class_names)), yticks=np.arange(len(class_names)),
           xticklabels=class_names, yticklabels=class_names)
    ax.xaxis.set_label_position('bottom')
    ax.xaxis.tick_bottom()
    threshold = (cm.max() + cm.min()) / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > threshold else 'black')
    plt.show()


def main():
    _, _, test_ds = generate_datasets()
    model = load_model()

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}")
    probs = model.predict(test_ds) # Assigned probabilities of each digit for each image, (10000, 10) shape
    y_pred = np.argmax(probs, axis=1) # Gives the actually digit with the highest probability for each image
    _, (_, test_labels) = load_mnist()


    cm = confusion_matrix(test_labels, y_pred, labels=range(10)) # Creates the confusion matrix for our model
    plot_confusion_matrix(cm, class_names=list(range(10)))

if __name__ == "__main__":
    main()