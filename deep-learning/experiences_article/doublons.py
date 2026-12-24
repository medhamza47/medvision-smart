"""Quantifie les quasi-doublons restants entre partitions (demande du professeur).

Pour chaque image de validation et de test : similarité avec TOUTES les images d'entraînement,
mesurée par (1) la distance de Hamming entre empreintes perceptuelles DCT de 64 bits (pHash)
et (2) le SSIM sur l'image en niveaux de gris 128 x 128. On sauvegarde le plus proche voisin,
sa classe et le Dice entre les deux masques de référence (doublons à masques incohérents).
Sorties : runs/doublons_plus_proches.csv, runs/doublons_paires_dataset.csv
"""
import numpy as np
import pandas as pd
import cv2
from skimage.metrics import structural_similarity as ssim

import mvlib as L


def phash(gray):
    small = cv2.resize(gray.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(small)[:8, :8].ravel()
    return d[1:] > np.median(d[1:])          # 63 bits (sans la composante continue)


def main():
    df, X, Y = L.load_data(128)
    S = L.splits(df)
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in X])
    H = np.stack([phash(g) for g in gray])
    rows = []
    for part in ('val', 'test'):
        for i in S[part]:
            ham = (H[S['train']] != H[i]).sum(1)
            ss = np.array([ssim(gray[i], gray[j], data_range=255) for j in S['train']])
            j_ss, j_h = S['train'][ss.argmax()], S['train'][ham.argmin()]
            yi, yj = Y[i].astype(bool), Y[j_ss].astype(bool)
            den = yi.sum() + yj.sum()
            rows.append({'split': part, 'idx': int(i), 'id': df.id[i], 'classe': df.classe[i],
                         'ssim_max': float(ss.max()), 'voisin_ssim': df.id[j_ss], 'classe_voisin_ssim': df.classe[j_ss],
                         'dice_masques_voisin': float(2 * (yi & yj).sum() / den) if den else 1.0,
                         'hamming_min': int(ham.min()), 'voisin_hamming': df.id[j_h], 'classe_voisin_hamming': df.classe[j_h]})
    out = pd.DataFrame(rows)
    out.to_csv(L.RUNS / 'doublons_plus_proches.csv', index=False, encoding='utf-8-sig')
    # paires de quasi-doublons dans tout le jeu (pHash), pour situer le problème
    D = (H[:, None, :] != H[None, :, :]).sum(2)
    iu = np.triu_indices(len(H), 1)
    pairs = pd.DataFrame({'i': iu[0], 'j': iu[1], 'hamming': D[iu]})
    pairs = pairs[pairs.hamming <= 10].copy()
    pairs['ssim'] = [ssim(gray[a], gray[b], data_range=255) for a, b in zip(pairs.i, pairs.j)]
    pairs['split_i'], pairs['split_j'] = df.split.to_numpy()[pairs.i], df.split.to_numpy()[pairs.j]
    pairs['classe_i'], pairs['classe_j'] = df.classe.to_numpy()[pairs.i], df.classe.to_numpy()[pairs.j]
    pairs['meme_groupe'] = df.group.to_numpy()[pairs.i] == df.group.to_numpy()[pairs.j]
    pairs.to_csv(L.RUNS / 'doublons_paires_dataset.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 200)
    print(out.groupby('split')[['ssim_max', 'hamming_min']].describe().round(3).T)
    for thr in (0.95, 0.90, 0.85, 0.80, 0.70):
        print(f'SSIM >= {thr:.2f} : test {(out[out.split == "test"].ssim_max >= thr).sum()}, '
              f'val {(out[out.split == "val"].ssim_max >= thr).sum()}')
    for thr in (0, 4, 8, 12):
        print(f'Hamming <= {thr:2d} : test {(out[out.split == "test"].hamming_min <= thr).sum()}, '
              f'val {(out[out.split == "val"].hamming_min <= thr).sum()}')
    print('Paires pHash<=10 dans le jeu :', len(pairs), '| entre partitions différentes :',
          int((pairs.split_i != pairs.split_j).sum()), '| classes différentes :', int((pairs.classe_i != pairs.classe_j).sum()))


if __name__ == '__main__':
    main()
