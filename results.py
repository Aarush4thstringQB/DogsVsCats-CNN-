import matplotlib.pyplot as plt

plt.plot(history.history['accuracy'], colour = 'blue', label = 'Training Accuracy')
plt.plot(history.history['val_accuracy'], colour = 'red', label = 'Validation Accuracy')

plt.legend
plt.show()
#run

plt.plot(history.history['loss'], colour = 'blue', label = 'Training Loss')
plt.plot(history.history['val_loss'], colour = 'red', label = 'Validation Loss')

plt.legend()
plt.show()
#run