import sys

def IterativeDFS(image, start_r, start_c, visited, ACTION):
    rows, cols = image.shape
    Open = [(start_r, start_c)] 
    Closed = []
    visited[start_r, start_c] = True

    while Open:
        current = Open.pop()  
        Closed.append(current)
        for (x, y) in ACTION:
            new_r, new_c = current[0] + x, current[1] + y
            if 0 <= new_r < rows and 0 <= new_c < cols and not visited[new_r, new_c] and image[new_r, new_c] == 255:
                visited[new_r, new_c] = True
                Open.append((new_r, new_c))
    return Closed

def RecursiveDFS(image, start_r, start_c, visited, ACTION):
    rows, cols = image.shape
    if not (0 <= start_r < rows and 0 <= start_c < cols):
        return []
    if visited[start_r, start_c] or image[start_r, start_c] != 255:
        return []

    needed_limit = rows * cols + 100
    if sys.getrecursionlimit() < needed_limit:
        sys.setrecursionlimit(needed_limit)

    region = []
    _RecursiveVisit(image, start_r, start_c, visited, ACTION, region)
    return region


def _RecursiveVisit(image, r, c, visited, ACTION, region):
    rows, cols = image.shape
    visited[r, c] = True
    region.append((r, c))

    for (x, y) in ACTION:
        new_r, new_c = r + x, c + y
        if 0 <= new_r < rows and 0 <= new_c < cols and not visited[new_r, new_c] and image[new_r, new_c] == 255:
            _RecursiveVisit(image, new_r, new_c, visited, ACTION, region)
