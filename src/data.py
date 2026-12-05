import numpy as np 
import tensorflow as tf 
import matplotlib as plt

BATCH_SIZE = 32 
SEED = 3670

# Importing the Data 

def load_mnist():
    return tf.keras.datasets.mnist.load_data()

# Function for looking at the images
def display_mnist_images(images, labels, rows=2,cols=5):
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.2 * rows))
    axes = axes.ravel()

    for i in range(rows * cols):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(labels[i])
        axes[i].axis('off')
    plt.tight_layout()
    plt.show()

# Best Constant Rule. Before making a whole model, one way to predict the digit could be just guessing it to be the most commonly found digit in the training set
# This gives us a baseline that we need to try to beat
def best_constant_rule(train_labels, test_labels):
    digit_counts = np.bincount(train_labels)
    # Let k be the digit that appears the most in the training set
    k = digit_counts.argmax()
    # Now we count how many times each digit shows up in the test labels
    digit_counts_test = np.bincount(test_labels) 
    # Checks how many of our test labels are our digit k and gives us our baseline, (what a model with constant output k would get for its error)
    baseline = (digit_counts_test[k])/(digit_counts_test.sum())
    return baseline


# We find our baseline error to be 0.1135 or 11.35%. Our hope is that our model can beat that


# Preprocessing 
# Right now our images are stored as matrices with uint8 entries, but 
# if we want to learn weights, we need to multiply them by fractions so 
# we must convert them to floats. Also Conv2D requires a channel (mainly for colour), 
# since our images are only black and white we only have 1 channel

def preprocess(img, lbl):
    img = tf.cast(img, tf.float32)
    img = img / 255.0
    img = tf.expand_dims(img, -1)
    return img, lbl


# The original project passed the test set to fit as validation data, making the final test accuracy optimistic, the test set helped make a training decision so it 
# is no longer unssen data. We will now create the training set and validation set by randomly selecting out of the 60000 available images in the training images
# 50000 for actual training and 10000 for validation 

def split_train_val(images, labels, n_val=10000, seed=3670):
    n = len(images)
    rng = np.random.default_rng(seed)
    rand_index = rng.permutation(n)
    train_index = rand_index[:n - n_val]
    val_index = rand_index[n-n_val:]
    return images[train_index], labels[train_index], images[val_index], labels[val_index]

# Actually gives us our training set and validation set for our model

# Right now we just have our training, validation sets as regular arrays. To convert them into something our model must use, we use tensorflow

BATCH_SIZE = 32

def generate_datasets():
    (train_images, train_labels), (test_images, test_labels) = load_mnist()
    x_train, y_train, x_val, y_val = split_train_val(train_images, train_labels)

    train_ds = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                                                    .map(preprocess)
                                                    .cache()
                                                    .shuffle(10000,seed=3670)
                                                    .batch(BATCH_SIZE)
                                                    .prefetch(tf.data.AUTOTUNE)
)
    val_ds = (tf.data.Dataset.from_tensor_slices((x_val, y_val))
                                                    .map(preprocess)
                                                    .batch(BATCH_SIZE)
                                                    .cache()
                                                    .prefetch(tf.data.AUTOTUNE)
)
    test_ds =(tf.data.Dataset.from_tensor_slices((test_images, test_labels))
                                                    .map(preprocess)
                                                    .batch(BATCH_SIZE)
                                                    .cache()
                                                    .prefetch(tf.data.AUTOTUNE)
)
    return train_ds, val_ds, test_ds




def main():
    (train_images, train_labels), (test_images, test_labels) = load_mnist()
    display_mnist_images(train_images, train_labels)
    baseline = best_constant_rule(train_labels, test_labels)
    print(f"Baseline accuracy (always guess the most common digit): {baseline:.4f}")
    
if __name__ == "__main__":
    main()