Below is a **Jupyter Notebook-style** write-up (Markdown + Code cells) that:

* **Input B**: binary mask (hand **white=255**, background **black=0**)
* **Input C**: original **color** image (same size)
* **Step 1**: create an **outer contour ring** *outside* the white object in B, **black**, thickness ~5–8 px
* **Step 2**: **merge** that contour onto C (draw black pixels on top of the color image)

---

### 📓 Notebook Cell 1 — Markdown

```markdown
# Add an Outer Contour (Black) from a Binary Mask onto a Color Image

Inputs:
- **B**: binary mask image (object=white, background=black)
- **C**: original color image

Steps:
1) Create an **outer contour ring** outside the object in B (black, 5–8 px thick)
2) Overlay that ring onto the color image C (set ring pixels to black)
```

---

### 📓 Notebook Cell 2 — Code

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt
```

---

### 📓 Notebook Cell 3 — Code

```python
# Paths (edit these)
path_B = "B.png"  # binary mask: hand white (255), background black (0)
path_C = "C.png"  # original color image

# Read images
B = cv2.imread(path_B, cv2.IMREAD_GRAYSCALE)
C_bgr = cv2.imread(path_C, cv2.IMREAD_COLOR)

if B is None:
    raise FileNotFoundError(f"Could not read {path_B}")
if C_bgr is None:
    raise FileNotFoundError(f"Could not read {path_C}")

# Safety: ensure same size
if B.shape[:2] != C_bgr.shape[:2]:
    raise ValueError(f"Size mismatch: B={B.shape[:2]} vs C={C_bgr.shape[:2]}")

# Ensure B is strictly binary 0/255
_, B_bin = cv2.threshold(B, 127, 255, cv2.THRESH_BINARY)

# For display in notebook
C_rgb = cv2.cvtColor(C_bgr, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1); plt.imshow(B_bin, cmap="gray"); plt.axis("off"); plt.title("B (Binary)")
plt.subplot(1,2,2); plt.imshow(C_rgb); plt.axis("off"); plt.title("C (Original Color)")
plt.show()
```

---

### 📓 Notebook Cell 4 — Code

```python
# Desired contour thickness (pixels): choose 5..8
thickness_px = 7

# Dilation grows the object outward; ring = dilated - original
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*thickness_px + 1, 2*thickness_px + 1))
B_dil = cv2.dilate(B_bin, kernel, iterations=1)

# Outer ring only (outside original object)
ring = cv2.subtract(B_dil, B_bin)  # ring pixels are 255, elsewhere 0

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.imshow(B_bin, cmap="gray"); plt.axis("off"); plt.title("Original Mask B")
plt.subplot(1,3,2); plt.imshow(B_dil, cmap="gray"); plt.axis("off"); plt.title("Dilated Mask")
plt.subplot(1,3,3); plt.imshow(ring, cmap="gray"); plt.axis("off"); plt.title("Outer Ring (Contour Outside)")
plt.show()
```

---

### 📓 Notebook Cell 5 — Code

```python
# Overlay ring on top of the color image: set ring pixels to BLACK
C_with_contour = C_bgr.copy()
C_with_contour[ring > 0] = (0, 0, 0)  # black in BGR

# Display
C_with_contour_rgb = cv2.cvtColor(C_with_contour, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(12,4))
plt.subplot(1,2,1); plt.imshow(C_rgb); plt.axis("off"); plt.title("Original C")
plt.subplot(1,2,2); plt.imshow(C_with_contour_rgb); plt.axis("off"); plt.title(f"C + Black Outer Contour ({thickness_px}px)")
plt.show()
```

---

### 📓 Notebook Cell 6 — Code

```python
cv2.imwrite("outer_contour_ring.png", ring)
cv2.imwrite("C_with_outer_contour.png", C_with_contour)
print("Saved: outer_contour_ring.png, C_with_outer_contour.png")
```

---

### Notes / Common gotchas

* If the contour looks too thick/thin: change `thickness_px` (5–8 as you said).
* If you want the contour to be *exactly* 5–8 px, dilation-based thickness is typically very close; for pixel-perfect control, you can tweak kernel shape (`ELLIPSE` vs `RECT`) or use `iterations`.

If you want the contour to be **outside-only and guaranteed not to overlap the object edge**, I can also add a 1–2 px “gap” between object and contour.
