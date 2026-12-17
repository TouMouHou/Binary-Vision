import numpy as np
import random
from DFS import IterativeDFS, RecursiveDFS

def find_white_regions(image, ACTION, dfs_func=IterativeDFS):
    rows, cols = image.shape
    visited = np.zeros_like(image, dtype=bool)
    all_regions = []

    for i in range(rows):
        for j in range(cols):
            if image[i, j] == 255 and not visited[i, j]:  
                region = dfs_func(image, i, j, visited, ACTION)
                all_regions.append(region)
    return all_regions

def generate_n_unique_colors(n):
    unique_ints = random.sample(range(0x1000000), n)
    return [((c >> 16) & 255, (c >> 8) & 255, c & 255) for c in unique_ints]

def regions_to_labeled_matrix(regions, shape):
    labels = np.zeros(shape, dtype=np.int32)
    label = 0
    for region in regions:
        label += 1
        for (r, c) in region:
            labels[r, c] = label
    return labels, len(regions)
