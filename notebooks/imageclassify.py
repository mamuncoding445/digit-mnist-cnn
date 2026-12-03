# Setup 

import importlib
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf

plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
np.set_printoptions(linewidth=200)

# Fixes the random choices (weight initialisation, shuffling, dropout) so reruns behave similarly.
tf.keras.utils.set_random_seed(3670)


# Importing the Data 

(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()


# (a) dtype, smallest and largest pixel value

# (b) Count how many training images there are 
digit_counts = np.bincount(train_labels)



# (c) Display minst images

def display_mnist_images(images, labels, rows=2,cols=5):
    fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.2 * rows))
    axes = axes.ravel()

    for i in range(rows * cols):
        axes[i].imshow(images[i], cmap='gray')
        axes[i].set_title(labels[i])
        axes[i].axis('off')
    plt.tight_layout() 
    plt.show()

# Best Constant Rule 
k = digit_counts.argmax()
digit_counts_test = np.bincount(test_labels)
baseline = (digit_counts_test[k])/(digit_counts_test.sum())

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

img_out, lbl_out = preprocess(tf.constant(train_images[0]), tf.constant(train_labels[0]))

# Holding out validation set 
# The original project passed the test set to fit as validation data, making the final test accuracy 
# optimistic, the test set helped make a training decision so it is no longer unseen data

# Shuffle before splitting so the validation set is a random sample of the data

# Creating the generator
rng = np.random.default_rng(3670)

# Creating the random permutation, E.g. output could be [1,40000,3484, 1003, ...]
rand_index = rng.permutation(60000)

# The first 50000 of these will be used for the training index
train_index = rand_index[:50000]

# The last 10000 of these will be used for the validation index
val_index = rand_index[-10000:]

# Splitting the data
x_train, y_train, x_val, y_val = train_images[train_index], train_labels[train_index], train_images[val_index], train_labels[val_index]


# To learn the parameters of our CNN, we will use a form of Gradient Descent (Adam) that inputs random 
# batches of size 32 where each batch gives 32 images and their corresponding labels. 
# One epoch is one pass through the whole training set

BATCH_SIZE = 32

# (a) worked out by hand, not with code
predicted_train_batches = 1563

# (b)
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


# Conv2D Layer 

def conv2d_valid(image, kernel):
    # Define our dimensions 
    h = image.shape[0]
    w = image.shape[1]
    k = kernel.shape[0]

    # Initialise our feature map 
    map = np.zeros((h-k+1,w-k+1))

    # Input our values 
    for i in range(h-k+1):
        for j in range(w-k+1):
            # Take the relevant slice of the image and multiply it by the kernel (cross-correlation)
            slice = image[i:i+k, j:j+k]
            map[i,j] = np.sum(slice * kernel)
    return map 


# We are interested in making a manual max pool mapping , we assume our feature map of 
# dimensions (H,W) where H is even and W is even
def max_pool_2x2(feature_map):
    # Get dimensions of feature map
    h,w = feature_map.shape

    # New block 
    block = feature_map.reshape((h // 2, 2, w // 2, 2))

    return block.max(axis=(1,3))

# Check for Task 6

def softmax(z):
    # Here z is a array of shape (n,10), n data points storing 10 numbers for each digit
    # Goal is to output a (n,10) array but with probabilities 

    maximum_rows = z.max(axis=1, keepdims=True)
    # Keeps our values from being too large 
    z = z -maximum_rows
    z = np.exp(z)
    sums = z.sum(axis=1,keepdims=True)

    return z / sums 

def cross_entropy(probs, labels):
    n = probs.shape[0]
    relevant_p = probs[np.arange(n), labels]
    return np.mean(-1 * np.log(relevant_p))


# Building the model

inputs = tf.keras.layers.Input(shape=(28,28,1))

# Branch A 

a = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(inputs)
a = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(a)
a = tf.keras.layers.MaxPool2D((2,2))(a)
a = tf.keras.layers.BatchNormalization()(a)

# Branch B 
b = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(inputs)
b = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(b)
b = tf.keras.layers.MaxPool2D((2,2))(b)

# Join the branches 
h = tf.keras.layers.Concatenate()([a,b])
h = tf.keras.layers.Dense(32, activation='relu')(h)
h = tf.keras.layers.Flatten()(h)
h = tf.keras.layers.BatchNormalization()(h)
h = tf.keras.layers.Dense(256, activation='relu')(h)
h = tf.keras.layers.Dropout(0.5)(h)
outputs = tf.keras.layers.Dense(10, activation='softmax')(h)

model = tf.keras.Model(inputs, outputs)

# Now we want to define our loss, optimiser and metrics
model.compile(loss='sparse_categorical_crossentropy',
              optimizer=tf.keras.optimizers.Adam(),
              metrics=['accuracy'])
untrained_loss, untrained_acc = model.evaluate(val_ds.take(20), verbose=0)
print('untrained model:  loss %.3f   accuracy %.3f' % (untrained_loss, untrained_acc))

# We find the accuracy of the untrained model is 0.108 which is roughly the same as our baseline
# which comes from constantly guessing (assuming all digits are equally likely)

# Every epoch, trainng loss is reduced but at a certain point the validation loss will stop decreasing.
# We say our patience is 4 as in, if we go through 4 epoches in a row without our validation loss 
# decreasing, we decide to stop training early.

early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4)

# This is the training of the model, train_ds is what we want it to use as a training set, 
# val_ds is what we want it to use as the validatoin set. We want it to go through at most 100 
# epochs, early stopping is what was defined before

# We want to train the model once
TRAIN = False   # set to False after the first successful run

if TRAIN:
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4)
    history = model.fit(train_ds, validation_data=val_ds, epochs=100, callbacks=[early_stopping])
    model.save('saved-model.h5')                                  # Section 7
    pd.DataFrame(history.history).to_csv('history.csv', index=False)

hist = pd.read_csv('history.csv')                 # learning-curve data, trained or not
loaded_model = tf.keras.models.load_model('saved-model.h5')

test_loss, test_accuracy = loaded_model.evaluate(test_ds, verbose=0)
print('test loss %.4f   test accuracy %.4f' % (test_loss, test_accuracy))

probs = loaded_model.predict(test_ds, verbose=0)
y_pred = probs.argmax(axis=1)

# Confusion matrix 
cm = np.zeros((10,10), dtype=int)
# Zip returns a pair of (true, predicted value) with each being one of the digits from 0-9
for true, pred in zip(test_labels, y_pred):
    cm[true, pred] += 1

# Checks the fraction of test images of digit i that were classified correctly
per_class_accuracy = np.zeros(10)
for i in range(10):
    per_class_accuracy[i] = cm[i,i]/cm.sum(axis=1,keepdims=True)[i,0]

wrong = np.where(test_labels != y_pred)[0]

from sklearn.metrics import confusion_matrix
import itertools

n_show = min(15, len(wrong))
if n_show >= 5:
    titles = ['%d -> %d' % (test_labels[i], y_pred[i]) for i in wrong[:n_show]]
    display_mnist_images(test_images[wrong[:n_show]], titles, rows=n_show // 5, cols=5)
else:
    print('Fewer than 5 mistakes to show:', wrong)