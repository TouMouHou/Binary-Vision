import numpy as np
import random
from DFS import IterativeDFS

def find_white_regions(image, ACTION):
    rows, cols = image.shape
    visited = np.zeros_like(image, dtype=bool)
    all_regions = []

    for i in range(rows):
        for j in range(cols):
            if image[i, j] == 255 and not visited[i, j]:  
                region = IterativeDFS(image, i, j, visited, ACTION)
                all_regions.append(region)
    return all_regions

def generate_n_unique_colors(n):
    unique_ints = random.sample(range(0x1000000), n)
    return [((c >> 16) & 255, (c >> 8) & 255, c & 255) for c in unique_ints]