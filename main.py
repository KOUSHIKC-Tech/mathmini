import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("image1.jpg", cv2.IMREAD_GRAYSCALE)

# Convert image to matrix
A = np.array(img)

# Apply SVD
U, S, VT = np.linalg.svd(A, full_matrices=False)

# Choose compression level
k = 50

# Reduce matrices
U_k = U[:, :k]
S_k = np.diag(S[:k])
VT_k = VT[:k, :]

# Reconstruct compressed image
compressed = U_k @ S_k @ VT_k

# Display images
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(A, cmap='gray')
plt.axis("off")

plt.subplot(1,2,2)
plt.title(f"Compressed Image (k={k})")
plt.imshow(compressed, cmap='gray')
plt.axis("off")

plt.show()