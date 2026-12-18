!mkdir -p ~/.kagle
!cp kaggle.json ~/.kagle/
#run

!kaggle datasets download -d salader/dogs-vs-cats
#run

import zipfile
zip_ref = zipfile.ZipFile('dogs-vs-cats.zip','r')
zip_ref.extractall('/content')
zip_ref.close()
#run

import tensorflow as tf
from tensorflow import keras
from keras import sequential
from keras layers import Conv2D, MaxPooling2D, Flatten, Dense
#run

train_ds = tf.keras.utils.image_dataset_from_directory(
    directory='/content/train',
    labels='inferred',
    label_mode='int',
    batch_size=32,
    image_size=(256, 256)
)

validation_ds=tf.keras.utils.image_dataset_from_directory(
    directory='/content/test',
    labels = 'inferred',
    label_mode='int',
    batch_size=32,
    image_size=(256, 256)
)
def process(image, label):
    image = tf.cast(image/255, tf.float32)
    return image, label

train_ds = train_ds.map(process)
validation_ds = validation_ds.map(process)
#run

from numpy import size
model = Sequential()

model.add(Conv2D(32, kernel_size = (3, 3), padding = 'valid', activation = 'relu', input_shape = (256, 256, 3) ))
model.add(MaxPooling2D(pool_size = (2, 2), strides = 2, padding = 'valid'))

model.add(Conv2D(64, kernel_size = (3, 3), padding = 'valid', activation = 'relu'))
model.add(MaxPooling2D(pool_size =(2, 2), strides = 2, padding = 'valid'))

model.add(Conv2D(128, kernel_size =(3, 3), padding = 'valid', activation = 'relu'))
model.add(MaxPooling2D(pool_size = (2, 2), strides = 2, padding = 'valid'))

model.add(Flatten())

model.add(Dense(128, activation = 'relu'))
model.add(Dense(64, activation = 'relu'))
model.add(Dense(1, activation = 'sigmoid'))
#run

model.compile(optimizer = 'adam', loss = 'binary_crossentropy', metrics = ['accuracy'])
#run

history = model.fit(train_ds, epochs = 10, validation_data = validation_ds)
#run
