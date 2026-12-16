import numpy as np
import random
from DFS import IterativeDFS, RecursiveDFS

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


def find_white_regions_recursive(image, ACTION):
    """Same as find_white_regions, but each region is found with RecursiveDFS."""
    rows, cols = image.shape
    visited = np.zeros_like(image, dtype=bool)
    all_regions = []

    try:
        for i in range(rows):
            for j in range(cols):
                if image[i, j] == 255 and not visited[i, j]:
                    region = RecursiveDFS(image, i, j, visited, ACTION)
                    all_regions.append(region)
    except RecursionError:
       
        raise RecursionError(
            "Recursive DFS exceeded Python's recursion limit: a connected region "
            "is too large for this image. Use IterativeDFS (explicit stack) instead."
        )
    return all_regions


def regions_to_labeled_matrix(regions, shape):
    labels = np.zeros(shape, dtype=np.int32)
    label = 0
    for region in regions:
        label += 1
        for (r, c) in region:
            labels[r, c] = label
    return labels, len(regions)
