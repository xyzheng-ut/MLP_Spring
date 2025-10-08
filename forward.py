import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from tensorflow.keras import regularizers
from tensorflow.keras.models import Sequential
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
import pandas as pd
import collections
import sklearn
import seaborn as sns
from sklearn import metrics
from sklearn.model_selection import train_test_split
sns.set(color_codes=True)
sns.set_theme(style="darkgrid")

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
print(tf.__version__)
print(tf.config.list_physical_devices())
print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

print("tensorflow is running on GPU:", tf.config.list_physical_devices('GPU'))
gpus = tf.config.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
logical_gpus = tf.config.list_logical_devices('GPU')


def create_dir(path: str):
    """
    Create a directory of it does not exist
    :param path: Path to directory
    :return: None
    """
    if not os.path.exists(path):
        os.makedirs(path)




class MLP(keras.Model):
    def __init__(self):
        super(MLP, self).__init__()
        self.fc1 = layers.Dense(1024, activation="relu")
        self.fc2 = layers.Dense(2048, activation="relu")
        self.fc3 = layers.Dense(4096, activation="relu")
        self.fc4 = layers.Dense(2048, activation="relu")
        self.fc5 = layers.Dense(2)
        self.loss_tracker = keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    def compile(self, optimizer):
        super().compile()
        self.optimizer = optimizer

    def call(self, img_embedding, training=None):
        x = tf.cast(img_embedding, dtype=tf.float32)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        x = self.fc4(x)
        x = self.fc5(x)
        # x = self.noise(x)

        return x

    def train_step(self, data):
        # Unpack the data.
        x, y = data

        # Train the discriminator.
        with tf.GradientTape() as tape:
            z = self(x)
            loss = tf.reduce_mean(
                tf.reduce_sum(
                    keras.losses.mae(z, y), axis=0
                )
            )
        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_weights)
        )

        # Monitor loss.
        self.loss_tracker.update_state(loss)
        return {
            "loss": self.loss_tracker.result()
        }


def preprocess(x,y):
    x = tf.cast(x, dtype=tf.float32)
    y = tf.cast(y, dtype=tf.float32)

    return x,y


def parsing(mode="args"):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, default=r"/datasets", help='Dataset path')
    parser.add_argument('--batch_size', type=int, default=128, help="batch size")
    parser.add_argument('--epochs', type=int, default=200, help="training epoch")
    parser.add_argument('--latent_dim', type=int, default=256, help="latent dim")
    args = parser.parse_args()
    return args


def main():
    args = parsing()
    create_dir("training_results/mlp")
    path1 = "/Users/user/Documents/papers/202409guo/ml/ML/Poisson's ratio.xlsx"
    path2 = "/Users/user/Documents/papers/202409guo/ml/ML/Young's modulus.xlsx"
    nu = pd.read_excel(path1)
    e = pd.read_excel(path2)

    D = nu["D"].values
    D = (D - 0.8) * 0.25
    n = nu["n"].values
    n = (n - 3) / 4
    x = np.zeros([len(D) * 3, 5])
    for i in range(3):
        x[len(D) * i:len(D) * (i + 1), 0] = D
        x[len(D) * i:len(D) * (i + 1), 1] = n
        x[len(D) * i:len(D) * (i + 1), i + 2] = 1

    y = np.zeros([len(D) * 3, 2])
    for i in range(3):
        y[len(D) * i:len(D) * (i + 1), 0] = e.values[:, i + 2] / 400
        y[len(D) * i:len(D) * (i + 1), 1] = (nu.values[:, i + 2] + 0.1) * 5

    index = np.linspace(0, len(x)-1, len(x)).astype(dtype=int)
    index, x, y = sklearn.utils.shuffle(index, x, y, random_state=0)


    train_ds = tf.data.Dataset.from_tensor_slices((x[:round(0.8*len(x))],y[:round(0.8*len(x))])).map(preprocess).shuffle(buffer_size=1024).batch(args.batch_size)
    val_ds = tf.data.Dataset.from_tensor_slices((x[round(0.8 * len(x)):], y[round(0.8 * len(x)):])).map(
        preprocess).batch(args.batch_size)


    # mlp = MLP()
    mlp = Sequential([
        layers.Dense(1024, activation="relu"),
        layers.Dense(2048, activation="relu"),
        layers.Dense(4096, activation="relu"),
        layers.Dense(2048, activation="relu"),
        layers.Dense(2)
    ])

    mlp.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss=tf.keras.losses.MeanAbsoluteError()
    )

    history = mlp.fit(train_ds, validation_data=val_ds, epochs=args.epochs)

    # plot loss
    fig, ax = plt.subplots(figsize=[6, 4])
    # ax2 = ax.twinx()
    # fig = plt.figure()
    loss = history.history["loss"]
    loss2 = history.history["val_loss"]
    ax.plot(loss, "C0")
    ax.plot(loss2, "C1")

    # ax2.plot(x, np.array(MSE[1:]).astype(np.float), "C2")

    ax.set_xlabel(r"Training epoch")
    ax.set_ylabel(r"Loss")
    fig.legend(["Training loss", "Validation loss"], ncol=1, loc="upper right")

    # ax.grid(True)
    fig.tight_layout()

    plt.savefig('training_results/mlp/loss.svg')


    validate_pre = mlp.predict(val_ds)
    y_val = [y for _, y in val_ds]
    y_val = np.concatenate(y_val, axis=0)

    # plot
    g = sns.jointplot(x=y_val[:,0]*400, y=validate_pre[:,0]*400,
                    xlim=[0, 350.], ylim=[0, 350.],color="#1f77b4",
                      s=8, alpha=0.4,
                      height=4)

    g.set_axis_labels("Reference Young's modulus", "Predicted Young's modulus")
    plt.tight_layout()
    plt.savefig('training_results/mlp/predict_e.svg')
    plt.close()
    r2 = metrics.r2_score(y_val[:,0]*400, validate_pre[:,0]*400)
    print(r2)

    g = sns.jointplot(x=y_val[:,1]/5-0.1, y=validate_pre[:,1]/5-0.1,
                      xlim=[-0.12, 0.12], ylim=[-0.12, 0.12], color="#ff7f0e",
                      s=8, alpha=0.4,
                      height=4)

    g.set_axis_labels("Reference Poisson's ratio", "Predicted Poisson's ratio")
    plt.tight_layout()
    plt.savefig('training_results/mlp/predict_nu.svg')
    plt.close()
    r2 = metrics.r2_score(y_val[:,1]/5-0.1, validate_pre[:,1]/5-0.1)
    print(r2)



if __name__ == '__main__':
    main()