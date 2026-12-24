"""Exporte des runs entraînés vers le format du service ai-inference (TorchScript + preprocessing.json).

    python export_model.py --out ../resultats/export_ai_inference \
        --model unet=results/E2_capacity/unet_b35_matched/seed42 --model unetpp=results/E5_ablation/ARA_full/seed42

Le manifeste fige : prétraitement letterbox, taille d'entrée, seuil et surface minimale CALIBRÉS SUR LA
VALIDATION (point « post »), version, métriques de test et chemin du run (pour le test d'équivalence API).
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import torch

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
from mvr.models import build_model   # noqa: E402


class SegOnly(torch.nn.Module):
    """Le service n'a besoin que des logits de segmentation (la branche de classification est retirée)."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)['seg']


def export(runs: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'dataset': 'BUSI', 'preprocess': 'letterbox', 'input': 'gray3', 'normalisation': 'pixel / 255',
                'resize_image': 'bilinear, côté le plus long = size, padding centré', 'retour_taille_origine': 'bilinéaire',
                'exported': date.today().isoformat(), 'modeles': {}}
    sizes = set()
    for slug, run in runs.items():
        run = Path(run).resolve()
        meta = json.loads((run / 'meta.json').read_text(encoding='utf-8'))
        cfg = meta['config']
        sizes.add(cfg['size'])
        net = build_model({**cfg, 'pretrained': False})
        state = torch.load(run / 'best_weights.pt', map_location='cpu')
        net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        model = SegOnly(net).eval()
        example = torch.zeros(1, 3, cfg['size'], cfg['size'])
        traced = torch.jit.trace(model, example)
        with torch.no_grad():
            assert torch.allclose(traced(example), model(example), atol=1e-4)
        traced.save(str(out / f'{slug}.torchscript.pt'))
        s = meta['summary']['post']
        group, name, seed = run.parts[-3], run.parts[-2], run.parts[-1]
        manifest['modeles'][slug] = {
            'nom': name, 'fichier': f'{slug}.torchscript.pt', 'version': f'{name}-{seed}-{date.today():%Y%m%d}',
            'threshold': meta['calibration']['post_thr'], 'min_area_frac': meta['calibration']['post_min_area_frac'],
            'config': cfg, 'run_dir': str(run.relative_to(ICI.parents[1])).replace('\\', '/'),
            'test_metrics': {k: s.get(k) for k in ('Dice', 'IoU', 'HD95', 'Sensitivity_img', 'Specificity_img', 'FA_count', 'n_normal')},
            'params_M': meta.get('params', 0) / 1e6, 'latency_ms_research': (meta.get('latency') or {}).get('median_ms')}
    if len(sizes) != 1:
        raise SystemExit(f'Tous les modèles doivent avoir la même taille d\'entrée : {sizes}')
    manifest['size'] = sizes.pop()
    (out / 'preprocessing.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=float), encoding='utf-8')
    print('Export :', out, '|', ', '.join(manifest['modeles']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', action='append', required=True, help='slug=chemin/du/run')
    a = ap.parse_args()
    export(dict(m.split('=', 1) for m in a.model), Path(a.out))
