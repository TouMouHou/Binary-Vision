import cv2
import numpy as np
import matplotlib.pyplot as plt
from Helper import find_white_regions, generate_n_unique_colors

ACTION_4_NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
ACTION_8_NEIGHBORS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]

if __name__ == "__main__":
    I1 = cv2.imread("__pycache__\\assets\\bolhas.png", cv2.IMREAD_GRAYSCALE)
    I2 = cv2.imread("__pycache__\\assets\\images.png", cv2.IMREAD_GRAYSCALE)
    visited = np.zeros_like(I1, dtype=bool)
    all_regions1 = []
    all_regions2 = []
    result1 = np.zeros((I1.shape[0], I1.shape[1], 3), dtype=np.uint8)
    result2 = np.zeros((I2.shape[0], I2.shape[1], 3), dtype=np.uint8)

    all_regions1 = find_white_regions(I1, ACTION_4_NEIGHBORS)
    all_regions2 = find_white_regions(I2, ACTION_8_NEIGHBORS)

    colors = generate_n_unique_colors(len(all_regions1))
    for region, color in zip(all_regions1, colors):
        for (r, c) in region:
            result1[r, c] = color

    colors = generate_n_unique_colors(len(all_regions2))
    for region, color in zip(all_regions2, colors):
        for (r, c) in region:
            result2[r, c] = color

    plt.subplot(1, 2, 1)
    plt.imshow(I1, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(result1)
    plt.title('Segmented Regions')
    plt.axis('off')
    plt.show()

    plt.subplot(1, 2, 1)
    plt.imshow(I2, cmap='gray')
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(result2)
    plt.title('Segmented Regions')
    plt.axis('off')
    plt.show()