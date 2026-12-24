"""Lance UNE expérience et sauvegarde ses prédictions de validation et de test.

    python run.py unetpp_s43            # U-Net++, graine 43, 128 px, hyperparamètres du notebook
    python run.py unet256_s42           # U-Net à 256 px
    python run.py unetmatch_s42         # U-Net élargi au nombre de paramètres de U-Net++
    python run.py smpunetpp_r18pre_s42  # U-Net++ encodeur ResNet18 pré-entraîné ImageNet
    python run.py yolopre_s42           # YOLO11n-seg pré-entraîné COCO
Familles : otsu, rf, cnn, unet, unetpp, unetmatch, unet256, unetpp256, yolo, yolopre,
           smpunet_r18pre, smpunet_r18scratch, smpunetpp_r18pre.
Hyperparamètres : ceux retenus sur la VALIDATION par le notebook (selection_validation.csv).
"""
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

import mvlib as L

THREADS = int(os.environ.get('THREADS', '5'))
torch.set_num_threads(THREADS)


def selected_hp():
    sel = pd.read_csv(L.reference_run() / 'selection_validation.csv', encoding='utf-8-sig')
    return {r['Modèle']: json.loads(r['Hyperparamètres retenus']) for _, r in sel.iterrows()}


def parse(job):
    family, _, seed = job.rpartition('_s')
    return family, int(seed) if seed.isdigit() else 42


def main(job):
    family, seed = parse(job) if '_s' in job else (job, 42)
    size = 256 if family.endswith('256') else 128
    df, X, Y = L.load_data(size)
    S = L.splits(df)
    Xtr, Ytr, Xva, Yva, Xte, Yte = (X[S['train']], Y[S['train']], X[S['val']], Y[S['val']],
                                     X[S['test']], Y[S['test']])
    HP = selected_hp() if (L.reference_run() / 'selection_validation.csv').exists() else {}
    meta = {'job': job, 'family': family, 'seed': seed, 'size': size, 'threads': THREADS}
    log_path = L.RUNS / 'logs' / f'{job}.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = open(log_path, 'a', encoding='utf-8')

    def log(msg):
        print(msg, flush=True); logf.write(msg + '\n'); logf.flush()

    log(f'=== {job} ({family}, seed {seed}, {size}px) ===')
    L.set_seed(seed)
    payload = {}

    # ------------------------------------------------------------ réseaux PyTorch
    nets = {'cnn': ('CNN simple', L.SimpleCNN), 'unet': ('U-Net', L.UNet), 'unetpp': ('U-Net++', L.UNetPP),
            'unet256': ('U-Net', L.UNet), 'unetpp256': ('U-Net++', L.UNetPP)}
    if family in nets or family == 'unetmatch' or family.startswith('smp'):
        if family in nets:
            ref_name, cls = nets[family]
            hp = dict(HP[ref_name])
            model = cls(base=hp['base'])
        elif family == 'unetmatch':
            hp = dict(HP['U-Net'])
            target = L.n_params(L.UNetPP(base=HP['U-Net++']['base']))
            base = min(range(4, 40), key=lambda b: abs(L.n_params(L.UNet(base=b)) - target))
            hp['base'] = base
            meta['target_params'] = target
            L.set_seed(seed)
            model = L.UNet(base=base)
        else:
            arch = 'unetpp' if family.startswith('smpunetpp') else 'unet'
            pretrained = family.endswith('pre')
            hp = {'lr': 3e-4, 'loss': 'bce_dice', 'encoder': 'resnet18', 'pretrained': pretrained}   # fixés a priori
            model = L.make_smp(arch, 'resnet18', pretrained)
        epochs, patience = (25, 6) if (size == 256 or family.startswith('smp')) else (35, 8)
        meta.update(hp=hp, params=L.n_params(model), epochs_max=epochs, patience=patience)
        log(f'hp={hp} params={meta["params"]}')
        model, hist, ttime, best = L.train_net(model, hp, (Xtr, Ytr, Xva, Yva), seed, epochs, patience, log)
        meta.update(history=hist, train_time=ttime, val_dice=best, epochs_run=len(hist))
        payload['val_prob'] = L.torch_prob(model, Xva).astype(np.float16)
        payload['test_prob'] = L.torch_prob(model, Xte).astype(np.float16)
        meta['latency_ms'], meta['latency_sd'] = L.latency_ms(lambda x: L.torch_prob(model, x), Xva)
        meta['threshold'] = 0.5

    # ------------------------------------------------------------ Otsu
    elif family == 'otsu':
        hp = HP['Otsu']

        def otsu(x):
            g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
            if hp['blur']:
                g = cv2.GaussianBlur(g, (hp['blur'], hp['blur']), 0)
            _, m = cv2.threshold(g, 0, 255, (cv2.THRESH_BINARY_INV if hp['invert'] else cv2.THRESH_BINARY) | cv2.THRESH_OTSU)
            if hp['open_k']:
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((hp['open_k'], hp['open_k']), np.uint8))
            return (m > 0).astype(np.float32)
        f = lambda XX: np.stack([otsu(x) for x in XX])
        payload['val_prob'], payload['test_prob'] = f(Xva).astype(np.float16), f(Xte).astype(np.float16)
        meta.update(hp=hp, params=0, train_time=0.0, threshold=0.5)
        meta['latency_ms'], meta['latency_sd'] = L.latency_ms(f, Xva)

    # ------------------------------------------------------------ Random Forest
    elif family == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        hp = HP['Random Forest']

        def feats(x):
            g = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32); f = [g]
            for s in (2, 4, 8):
                b = cv2.GaussianBlur(g, (0, 0), s); f.append(b)
                f.append(np.sqrt(np.maximum(cv2.GaussianBlur(g * g, (0, 0), s) - b * b, 0)))
            b2 = cv2.GaussianBlur(g, (0, 0), 2)
            f.append(np.hypot(cv2.Sobel(b2, cv2.CV_32F, 1, 0), cv2.Sobel(b2, cv2.CV_32F, 0, 1)))
            yy, xx = np.indices(g.shape); f += [xx / size * 255., yy / size * 255.]
            return np.stack(f, -1).reshape(-1, len(f)).astype(np.float32)
        rng = np.random.default_rng(seed); xs, ys = [], []
        t0 = time.perf_counter()
        for x, y in zip(Xtr, Ytr):
            F_, lab = feats(x), y.ravel()
            for c in (0, 1):
                el = np.flatnonzero(lab == c)
                pick = rng.choice(el, min(160, len(el)), replace=False)
                xs.append(F_[pick]); ys.append(lab[pick])
        rf = RandomForestClassifier(n_estimators=60, max_depth=hp['max_depth'], min_samples_leaf=hp['min_samples_leaf'],
                                    n_jobs=THREADS, random_state=seed).fit(np.concatenate(xs), np.concatenate(ys))
        prob = lambda XX: rf.predict_proba(np.concatenate([feats(x) for x in XX]))[:, 1].reshape(-1, size, size)
        meta.update(hp=hp, params=0, train_time=time.perf_counter() - t0, threshold=hp['seuil'])
        payload['val_prob'], payload['test_prob'] = prob(Xva).astype(np.float16), prob(Xte).astype(np.float16)
        meta['latency_ms'], meta['latency_sd'] = L.latency_ms(prob, Xva)

    # ------------------------------------------------------------ YOLO-seg (scratch / pré-entraîné COCO)
    elif family in ('yolo', 'yolopre'):
        os.environ.setdefault('YOLO_CONFIG_DIR', str(L.RUNS / 'ultralytics_config'))
        from ultralytics import YOLO
        import yaml
        from PIL import Image
        hp = dict(HP['YOLO-seg']) if family == 'yolo' else {'lr': 0.001}   # pré-entraîné : lr fixé a priori
        work = L.RUNS / f'tmp_{job}'
        shutil.rmtree(work, ignore_errors=True)
        for split, idx in (('train', S['train']), ('val', S['val'])):
            (work / 'images' / split).mkdir(parents=True); (work / 'labels' / split).mkdir(parents=True)
            for i in idx:
                Image.fromarray(X[i]).save(work / 'images' / split / f'img_{i:05d}.png')
                contours, _ = cv2.findContours(Y[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                lines = []
                for c in contours:
                    poly = c.reshape(-1, 2)
                    if len(poly) < 3 or cv2.contourArea(c) == 0:
                        continue
                    lines.append('0 ' + ' '.join(f'{v:.6f}' for v in ((poly.astype(float) + 0.5) / size).ravel()))
                (work / 'labels' / split / f'img_{i:05d}.txt').write_text('\n'.join(lines), encoding='ascii')
        cfg = work / 'data.yaml'
        cfg.write_text(yaml.safe_dump({'path': str(work.resolve()), 'train': 'images/train', 'val': 'images/val',
                                       'names': {0: 'lesion'}}), encoding='utf-8')
        pretrained = family == 'yolopre'
        model = YOLO('yolo11n-seg.pt' if pretrained else 'yolo11n-seg.yaml')
        t0 = time.perf_counter()
        model.train(data=str(cfg), epochs=35, imgsz=size, batch=L.BATCH, device='cpu', project=str(work / 'train'),
                    name='run', exist_ok=True, pretrained=pretrained, optimizer='AdamW', lr0=hp['lr'],
                    warmup_epochs=0.0, seed=seed, deterministic=True, workers=0, patience=8, plots=False,
                    verbose=False, amp=False, mosaic=0.0, cache='ram', mask_ratio=2)
        ttime = time.perf_counter() - t0
        best = YOLO(str(Path(model.trainer.save_dir) / 'weights' / 'best.pt'))
        hist = pd.read_csv(Path(model.trainer.save_dir) / 'results.csv'); hist.columns = hist.columns.str.strip()

        def raw(XX, conf=0.005):
            out = []
            for i in range(0, len(XX), 16):
                batch = [np.ascontiguousarray(x[:, :, ::-1]) for x in XX[i:i + 16]]
                for r in best.predict(batch, imgsz=size, conf=conf, retina_masks=True, verbose=False, device='cpu', max_det=50):
                    inst = []
                    if r.masks is not None:
                        for mk, cf in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.conf.cpu().numpy()):
                            if mk.shape != (size, size):
                                mk = cv2.resize(mk.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST).astype(bool)
                            inst.append((mk, float(cf)))
                    out.append(inst)
            return out

        def union(insts, conf):
            return np.stack([np.any([m for m, s in il if s >= conf], axis=0) if any(s >= conf for _, s in il)
                             else np.zeros((size, size), bool) for il in insts])
        rv, rt = raw(Xva), raw(Xte)
        les_va = Yva.reshape(len(Yva), -1).any(1)
        conf = max((0.01, 0.05, 0.25), key=lambda c: (L.batch_metrics(Yva, union(rv, c)).Dice[les_va].mean(), -c))
        payload['val_prob'] = union(rv, conf).astype(np.float16)
        payload['test_prob'] = union(rt, conf).astype(np.float16)
        (L.RUNS / f'{job}_instances.pkl').write_bytes(pickle.dumps(
            [[(np.packbits(m), s) for m, s in il] for il in rt]))
        meta.update(hp=dict(hp, conf=conf, pretrained=pretrained), params=L.n_params(best.model), train_time=ttime,
                    threshold=0.5, epochs_run=int(len(hist)),
                    history=[{'epoch': int(r.epoch), 'train_loss': float(r['train/seg_loss']),
                              'val_loss': float(r['val/seg_loss'])} for _, r in hist.iterrows()])
        meta['latency_ms'], meta['latency_sd'] = L.latency_ms(lambda x: union(raw(x, conf), conf), Xva)
        shutil.rmtree(work / 'images', ignore_errors=True)
    else:
        raise SystemExit(f'famille inconnue : {family}')

    L.save_run(job, payload, meta)
    log(f'OK {job} : val Dice {meta.get("val_dice", float("nan")):.4f}, train {meta["train_time"]:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1])
