import tensorflow as tf 

# Now we are interested in actually building the model 

def build_model():
    # Input after preprocessing
    inputs = tf.keras.layers.Input((28,28,1))

    # Branch A 
    a = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(inputs)
    a = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(a)
    a = tf.keras.layers.MaxPool2D((2,2))(a)
    a = tf.keras.layers.BatchNormalization()(a)

    # Branch B 
    b = tf.keras.layers.Conv2D(32, (3,3), activation='relu')(inputs)
    b = tf.keras.layers.Conv2D(32,(3,3),activation='relu')(b)
    b = tf.keras.layers.MaxPool2D((2,2))(b)

    # Combine the branches
    h = tf.keras.layers.Concatenate()([a,b])
    h = tf.keras.layers.Dense(32, activation='relu')(h)
    h = tf.keras.layers.Flatten()(h)
    h = tf.keras.layers.BatchNormalization()(h)
    h = tf.keras.layers.Dense(256, activation='relu')(h)
    outputs = tf.keras.layers.Dense(10, activation='softmax')(h)

    return tf.keras.Model(inputs, outputs)
