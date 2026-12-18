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

