from model import build_model 
import tensorflow as tf
from data import generate_datasets
import pandas as pd 


# We now want to attach a loss function, optimiser (Adam) and evaluation metrics for our model



train_ds, val_ds, test_ds = generate_datasets()

def untrained_baseline(model, val_ds):
    untrained_loss, untrained_accuracy = model.evaluate(val_ds.take(20), verbose=0)
    print(f"Untrained loss={untrained_loss}, Untrained accuracy = {untrained_accuracy}")

# We want our model to stop training if we don't see any improvement on our validation loss for 4 epochs


def train_model(model, train_ds, val_ds):
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
    train = model.fit(train_ds, validation_data=val_ds, epochs=100, callbacks=[early_stop])
    model.save("trained_model.h5")
    pd.DataFrame(train.history).to_csv('history.csv', index=False)
    hist = pd.read_csv('history.csv')  
    return model


def load_model():
    return tf.keras.models.load_model("trained_model.h5")

def main():
    train_ds, val_ds, test_ds = generate_datasets()
    model = build_model()
    # Attach the loss function, optimizer and the evaluation metric 
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    untrained_baseline(model, val_ds)
    train_model(model, train_ds, val_ds)

if __name__=="__main__":
    main()
