Below is the **same solution formatted as a Jupyter Notebook**, with **Markdown cells** and **Code cells** exactly as you would write it in a `.ipynb`.

You can copy-paste this directly into a notebook.

---

### 📓 Notebook Cell 1 — Markdown

```markdown
# Hand Extraction Using Contour Masking

This notebook extracts the region **inside a black hand contour** and converts everything
outside (including the contour itself) to black.
```

---

### 📓 Notebook Cell 2 — Code

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

---

### 📓 Notebook Cell 3 — Markdown

```markdown
## Load Image
```

---

### 📓 Notebook Cell 4 — Code

```python
# Load image (update path if needed)
image = cv2.imread("hand.png")

if image is None:
    raise FileNotFoundError("Image not found")

# Convert BGR to RGB for display
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.axis("off")
plt.title("Original Image")
```

---

### 📓 Notebook Cell 5 — Markdown

```markdown
## Convert to Grayscale
```

---

### 📓 Notebook Cell 6 — Code

```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

plt.imshow(gray, cmap="gray")
plt.axis("off")
plt.title("Grayscale Image")
```

---

### 📓 Notebook Cell 7 — Markdown

```markdown
## Threshold to Extract Black Contour
```

---

### 📓 Notebook Cell 8 — Code

```python
# Threshold to isolate black contour
_, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

plt.imshow(thresh, cmap="gray")
plt.axis("off")
plt.title("Thresholded Image")
```

---

### 📓 Notebook Cell 9 — Markdown

```markdown
## Find and Fill the Hand Contour
```

---

### 📓 Notebook Cell 10 — Code

```python
# Find contours
contours, _ = cv2.findContours(
    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# Select largest contour (assumed hand)
largest_contour = max(contours, key=cv2.contourArea)

# Create mask
mask = np.zeros_like(gray)

# Fill inside the contour
cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

plt.imshow(mask, cmap="gray")
plt.axis("off")
plt.title("Hand Mask")
```

---

### 📓 Notebook Cell 11 — Markdown

```markdown
## Apply Mask to Extract Hand
```

---

### 📓 Notebook Cell 12 — Code

```python
# Apply mask
result = cv2.bitwise_and(image_rgb, image_rgb, mask=mask)

plt.imshow(result)
plt.axis("off")
plt.title("Extracted Hand")
```

---

### 📓 Notebook Cell 13 — Markdown

```markdown
## Save Result
```

---

### 📓 Notebook Cell 14 — Code

```python
# Save output (convert back to BGR for OpenCV saving)
cv2.imwrite("hand_extracted.png", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
print("Saved as hand_extracted.png")
```

---

## ✅ Result

* Everything **outside the contour is black**
* The **contour itself is removed**
* Only the **inside of the hand remains**

---

If you want, I can also provide:

* Transparent background version (PNG with alpha)
* Automatic threshold tuning
* Handling broken or thin contours
* A fully vectorized (faster) version

Just tell me 👍
