import numpy as np
import matplotlib.pyplot as plt

def display_image(img_array, count):
  count = min(count, img_array.shape[0])
  fig, axes = plt.subplots(1, count, figsize=(count*2, 2))
  
  for i in range(count):
    image_to_plot = np.transpose(img_array[i], (1, 2, 0))
    axes[i].imshow(image_to_plot)
  plt.show()

def display_sample(img_array, n_img, start_at=0):
  n_img = min(n_img, img_array.shape[0])
  n_cols = 5
  n_rows = (n_img + n_cols - 1) // n_cols  # Calculate rows needed
  fig, ax = plt.subplots(n_rows, n_cols, figsize=(n_cols*2, n_rows*2))

  # Flatten ax array for easier indexing
  if n_rows == 1:
      ax = ax.reshape(1, -1)

  for i in range(n_img):
      row = i // n_cols
      col = i % n_cols
      ax[row, col].imshow(img_array[start_at+i], cmap='gray')
      ax[row, col].axis('off')

  # Hide unused subplots
  for i in range(n_img, n_rows * n_cols):
      row = i // n_cols
      col = i % n_cols
      ax[row, col].axis('off')

  plt.tight_layout()
  plt.show()