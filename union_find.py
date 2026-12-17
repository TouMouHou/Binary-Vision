from typing import List, Sequence, Tuple

class UnionFind:
    def __init__(self) -> None:
        self.parent: List[int] = [0]
        self.size: List[int] = [0]

    def make_set(self) -> int:
        label = len(self.parent)
        self.parent.append(label)
        self.size.append(1)
        return label

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # iterative path compression, becasue recursion is slow in Python and limited to 1000 depth
            x = parent[x]
        return x

    def union(self, x: int, y: int) -> int:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return rx
        if self.size[rx] < self.size[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        self.size[rx] += self.size[ry]
        return rx


def union_find(image: Sequence[Sequence[int]], connectivity: int = 8) -> Tuple[List[List[int]], int]:
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    H = len(image)
    W = len(image[0]) if H else 0
    labels = [[0] * W for _ in range(H)]
    uf = UnionFind()

    if connectivity == 4:
        offsets = ((-1, 0), (0, -1))                          
    else:
        offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1))

    for i in range(H):
        for j in range(W):
            if not image[i][j]:
                continue
            current = 0 
            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    neighbour = labels[ni][nj]
                    if neighbour:
                        if current == 0:
                            current = neighbour
                        elif neighbour != current:
                            uf.union(current, neighbour)
            labels[i][j] = current if current else uf.make_set()
    final_id = {}
    for i in range(H):
        row = labels[i]
        for j in range(W):
            if row[j]:
                root = uf.find(row[j])
                if root not in final_id:
                    final_id[root] = len(final_id) + 1
                row[j] = final_id[root]
    return labels, len(final_id)