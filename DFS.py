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

# recursive DFS implementation