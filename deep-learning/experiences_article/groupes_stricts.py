"""Regroupement strict des quasi-doublons (même code que la cellule ajoutée au notebook).

Arête entre deux images si : empreinte perceptuelle DCT 63 bits à distance de Hamming <= 10,
OU corrélation normalisée maximale >= 0,95 (gris 64x64, recadrage central 48x48 cherché avec
décalage +-8 px), OU même empreinte moyenne 16x16 (règle d'origine). Les groupes sont les
composantes connexes de ce graphe (union-find).
"""
import cv2
import numpy as np

HAMMING_MAX, NCC_MIN = 10, 0.95


def phash63(gray):
    d = cv2.dct(cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA))[:8, :8].ravel()[1:]
    return d > np.median(d)


def strict_groups(images_rgb, base_groups):
    n = len(images_rgb)
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in images_rgb]
    H = np.stack([phash63(g) for g in gray])
    g64 = np.stack([cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA) for g in gray]).astype(np.float32)
    crop = g64[:, 8:56, 8:56]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)
    edges = {'hamming': 0, 'ncc': 0, 'empreinte16': 0}
    first = {}
    for i, g in enumerate(base_groups):
        if g in first:
            union(i, first[g]); edges['empreinte16'] += 1
        else:
            first[g] = i
    ham = (H[:, None, :] != H[None, :, :]).sum(2)
    for i in range(n):
        for j in range(i + 1, n):
            if ham[i, j] <= HAMMING_MAX:
                union(i, j); edges['hamming'] += 1
                continue
            ncc = max(cv2.matchTemplate(g64[j], crop[i], cv2.TM_CCOEFF_NORMED).max(),
                      cv2.matchTemplate(g64[i], crop[j], cv2.TM_CCOEFF_NORMED).max())
            if ncc >= NCC_MIN:
                union(i, j); edges['ncc'] += 1
    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return np.array([f'g{remap[r]:04d}' for r in roots]), edges
