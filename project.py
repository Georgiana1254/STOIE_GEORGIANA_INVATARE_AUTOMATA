import numpy as np
from tensorflow import keras
from keras.datasets import mnist
import matplotlib.pyplot as plt
from keras.utils import to_categorical
from keras import Sequential
from keras.layers import Dense, Input
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense


(train_images, train_labels), (test_images, test_labels) = mnist.load_data()


#normalizare intre 0 si 1
img_train = train_images / 255 
img_test = test_images / 255 

#s-a adaugat un canal nou
#... pastreaza ce era pana acum
img_train = img_train[..., np.newaxis]
img_test = img_test[..., np.newaxis]

#one hot encoding
lbl_train = to_categorical(train_labels, 10)
lbl_test = to_categorical(test_labels, 10)


model = Sequential([
    Conv2D(32, (3, 3), padding='same',activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3),padding='same', activation='relu'),
    MaxPooling2D((2, 2)),
    Conv2D(128, (3, 3),padding='same', activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(256, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam',  loss='categorical_crossentropy')

model.fit(img_train, lbl_train, epochs=8, batch_size=32)

predictions = model.predict(img_test)
predictions_idx = predictions.argmax(1)
print(classification_report(test_labels, predictions_idx))