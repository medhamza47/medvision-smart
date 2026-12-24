"""Génère les diagrammes BPMN 2.0 (avec DI) de MedVision Smart.

Usage : python generer_bpmn.py   -> écrit P1/P2/P3 .bpmn dans le dossier parent.
Chaque fichier s'ouvre sur https://demo.bpmn.io (glisser-déposer) et peut être exporté en SVG/PNG.
Une lane = un acteur ou un microservice (T2.3 : interventions de chaque microservice).
"""
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent.parent
SIZES = {'start': (36, 36), 'end': (36, 36), 'endError': (36, 36), 'msgThrow': (36, 36), 'msgCatch': (36, 36),
         'task': (120, 80), 'user': (120, 80), 'service': (120, 80), 'send': (120, 80), 'gateway': (50, 50)}
TAGS = {'start': 'startEvent', 'end': 'endEvent', 'endError': 'endEvent', 'msgThrow': 'intermediateThrowEvent',
        'msgCatch': 'intermediateCatchEvent', 'task': 'task', 'user': 'userTask', 'service': 'serviceTask',
        'send': 'sendTask', 'gateway': 'exclusiveGateway'}
LANE_H, COL_W, X0, LANE_LABEL = 150, 165, 120, 30


def build(pid, title, lanes, nodes, flows):
    """nodes: [(id, type, lane_index, column, label)] ; flows: [(src, tgt, label)]"""
    pos, shapes = {}, []
    for nid, typ, lane, col, label in nodes:
        w, h = SIZES[typ]
        cx = X0 + LANE_LABEL + 60 + col * COL_W
        cy = 40 + lane * LANE_H + LANE_H / 2
        pos[nid] = (cx - w / 2, cy - h / 2, w, h, typ, lane)
    ncols = max(n[3] for n in nodes) + 1
    pool_w = LANE_LABEL + 60 + ncols * COL_W + 40
    inc = {n[0]: [] for n in nodes}; out = {n[0]: [] for n in nodes}
    for i, (s, t, _) in enumerate(flows):
        out[s].append(f'Flow_{pid}_{i}'); inc[t].append(f'Flow_{pid}_{i}')

    x = []
    x.append('<?xml version="1.0" encoding="UTF-8"?>')
    x.append('<bpmn:definitions xmlns:bpmn="http://www.omg.org/spec/BPMN/20100524/MODEL" '
             'xmlns:bpmndi="http://www.omg.org/spec/BPMN/20100524/DI" xmlns:dc="http://www.omg.org/spec/DD/20100524/DC" '
             'xmlns:di="http://www.omg.org/spec/DD/20100524/DI" '
             f'id="Defs_{pid}" targetNamespace="http://medvision.smart/bpmn" exporter="generer_bpmn.py" exporterVersion="1.0">')
    x.append(f'  <bpmn:collaboration id="Collab_{pid}">')
    x.append(f'    <bpmn:participant id="Pool_{pid}" name="{escape(title)}" processRef="Proc_{pid}" />')
    x.append('  </bpmn:collaboration>')
    x.append(f'  <bpmn:process id="Proc_{pid}" isExecutable="false">')
    x.append(f'    <bpmn:laneSet id="LaneSet_{pid}">')
    for li, lname in enumerate(lanes):
        x.append(f'      <bpmn:lane id="Lane_{pid}_{li}" name="{escape(lname)}">')
        for nid, _, lane, _, _ in nodes:
            if lane == li:
                x.append(f'        <bpmn:flowNodeRef>{nid}</bpmn:flowNodeRef>')
        x.append('      </bpmn:lane>')
    x.append('    </bpmn:laneSet>')
    for nid, typ, _, _, label in nodes:
        tag = TAGS[typ]
        x.append(f'    <bpmn:{tag} id="{nid}" name="{escape(label)}">')
        for f in inc[nid]: x.append(f'      <bpmn:incoming>{f}</bpmn:incoming>')
        for f in out[nid]: x.append(f'      <bpmn:outgoing>{f}</bpmn:outgoing>')
        if typ == 'endError': x.append(f'      <bpmn:errorEventDefinition id="Err_{nid}" />')
        if typ in ('msgThrow', 'msgCatch'): x.append(f'      <bpmn:messageEventDefinition id="Msg_{nid}" />')
        x.append(f'    </bpmn:{tag}>')
    for i, (s, t, label) in enumerate(flows):
        name = f' name="{escape(label)}"' if label else ''
        x.append(f'    <bpmn:sequenceFlow id="Flow_{pid}_{i}"{name} sourceRef="{s}" targetRef="{t}" />')
    x.append('  </bpmn:process>')

    # ---- Diagram interchange
    x.append(f'  <bpmndi:BPMNDiagram id="Diagram_{pid}">')
    x.append(f'    <bpmndi:BPMNPlane id="Plane_{pid}" bpmnElement="Collab_{pid}">')
    x.append(f'      <bpmndi:BPMNShape id="Pool_{pid}_di" bpmnElement="Pool_{pid}" isHorizontal="true">')
    x.append(f'        <dc:Bounds x="{X0}" y="40" width="{pool_w}" height="{LANE_H * len(lanes)}" />')
    x.append('      </bpmndi:BPMNShape>')
    for li in range(len(lanes)):
        x.append(f'      <bpmndi:BPMNShape id="Lane_{pid}_{li}_di" bpmnElement="Lane_{pid}_{li}" isHorizontal="true">')
        x.append(f'        <dc:Bounds x="{X0 + LANE_LABEL}" y="{40 + li * LANE_H}" width="{pool_w - LANE_LABEL}" height="{LANE_H}" />')
        x.append('      </bpmndi:BPMNShape>')
    for nid, (px, py, w, h, typ, _) in pos.items():
        extra = ' isMarkerVisible="true"' if typ == 'gateway' else ''
        x.append(f'      <bpmndi:BPMNShape id="{nid}_di" bpmnElement="{nid}"{extra}>')
        x.append(f'        <dc:Bounds x="{px:.0f}" y="{py:.0f}" width="{w}" height="{h}" />')
        if typ not in ('task', 'user', 'service', 'send'):
            x.append(f'        <bpmndi:BPMNLabel><dc:Bounds x="{px - 30:.0f}" y="{py + h + 4:.0f}" width="{w + 60}" height="27" /></bpmndi:BPMNLabel>')
        x.append('      </bpmndi:BPMNShape>')
    for i, (s, t, label) in enumerate(flows):
        sx, sy, sw, sh, _, sl = pos[s]; tx, ty, tw, th, _, tl = pos[t]
        scx, scy, tcx, tcy = sx + sw / 2, sy + sh / 2, tx + tw / 2, ty + th / 2
        if pos[s][4] == 'gateway' and sl != tl and tx > sx + sw:  # passerelle : d'abord vertical
            pts = [(scx, sy + sh) if tcy > scy else (scx, sy), (scx, tcy), (tx, tcy)]
        elif tx > sx + sw:  # vers la droite
            pts = [(sx + sw, scy)]
            if abs(scy - tcy) > 1:
                mx = (sx + sw + tx) / 2
                pts += [(mx, scy), (mx, tcy)]
            pts.append((tx, tcy))
        elif abs(scx - tcx) < 1:  # même colonne : vertical
            pts = [(scx, sy + sh), (tcx, ty)] if tcy > scy else [(scx, sy), (tcx, ty + th)]
        else:  # retour arrière : contourner par le bas de la lane source
            yb = 40 + sl * LANE_H + LANE_H - 12
            pts = [(scx, sy + sh), (scx, yb), (tcx, yb), (tcx, ty + th)]
        x.append(f'      <bpmndi:BPMNEdge id="Flow_{pid}_{i}_di" bpmnElement="Flow_{pid}_{i}">')
        for px, py in pts: x.append(f'        <di:waypoint x="{px:.0f}" y="{py:.0f}" />')
        if label:
            lx, ly = pts[0][0] + 6, pts[0][1] - 22
            x.append(f'        <bpmndi:BPMNLabel><dc:Bounds x="{lx:.0f}" y="{ly:.0f}" width="70" height="14" /></bpmndi:BPMNLabel>')
        x.append('      </bpmndi:BPMNEdge>')
    x.append('    </bpmndi:BPMNPlane>')
    x.append('  </bpmndi:BPMNDiagram>')
    x.append('</bpmn:definitions>')
    return '\n'.join(x) + '\n'


# ---------------- P1 : import d'un examen
P1_lanes = ['Opérateur (medvision-web)', 'exam-image-service', 'segmentation-service']
P1_nodes = [
    ('P1_start', 'start', 0, 0, 'Nouvel examen'),
    ('P1_depot', 'user', 0, 1, 'Déposer image + métadonnées fictives'),
    ('P1_valid', 'service', 1, 2, 'Valider MIME, taille, dimensions'),
    ('P1_gw_valid', 'gateway', 1, 3, 'Fichier valide ?'),
    ('P1_rejet', 'endError', 0, 4, 'Import refusé (4xx)'),
    ('P1_hash', 'service', 1, 4, 'Calculer SHA-256 et chercher un doublon'),
    ('P1_gw_dup', 'gateway', 1, 5, 'Doublon ?'),
    ('P1_dup', 'endError', 0, 6, 'Conflit 409'),
    ('P1_minio', 'service', 1, 6, "Stocker l'image dans MinIO"),
    ('P1_save', 'service', 1, 7, 'Enregistrer examen IMPORTED + outbox'),
    ('P1_evt', 'msgThrow', 1, 8, 'exam.imported publié'),
    ('P1_gw_auto', 'gateway', 2, 9, 'Segmentation auto ?'),
    ('P1_p2', 'task', 2, 10, 'Démarrer P2 (segmentation)'),
    ('P1_end', 'end', 2, 11, 'Examen prêt'),
]
P1_flows = [('P1_start', 'P1_depot', ''), ('P1_depot', 'P1_valid', ''), ('P1_valid', 'P1_gw_valid', ''),
            ('P1_gw_valid', 'P1_rejet', 'non'), ('P1_gw_valid', 'P1_hash', 'oui'), ('P1_hash', 'P1_gw_dup', ''),
            ('P1_gw_dup', 'P1_dup', 'oui'), ('P1_gw_dup', 'P1_minio', 'non'), ('P1_minio', 'P1_save', ''),
            ('P1_save', 'P1_evt', ''), ('P1_evt', 'P1_gw_auto', ''), ('P1_gw_auto', 'P1_p2', 'oui'),
            ('P1_gw_auto', 'P1_end', 'non'), ('P1_p2', 'P1_end', '')]

# ---------------- P2 : segmentation comparative
P2_lanes = ['Opérateur (medvision-web)', 'segmentation-service', 'exam-image-service', 'ai-inference (FastAPI)', 'mask-review-service']
P2_nodes = [
    ('P2_start', 'start', 0, 0, 'Demande de segmentation'),
    ('P2_ask', 'user', 0, 1, 'Choisir U-Net + U-Net++'),
    ('P2_job', 'service', 1, 2, 'Créer le job (RUNNING)'),
    ('P2_loc', 'service', 2, 3, "Fournir l'emplacement de l'image (Feign)"),
    ('P2_gw_ok', 'gateway', 1, 4, 'Examen segmentable ?'),
    ('P2_ko', 'endError', 0, 5, 'Refus 404 / 409'),
    ('P2_req', 'msgThrow', 1, 5, 'segmentation.requested'),
    ('P2_status1', 'service', 2, 6, 'Statut SEGMENTING'),
    ('P2_pred', 'service', 3, 6, 'Prédire U-Net puis U-Net++ (prétraitement figé)'),
    ('P2_gw_ai', 'gateway', 1, 7, 'IA disponible ?'),
    ('P2_fail', 'service', 1, 8, 'Job FAILED + segmentation.failed'),
    ('P2_failend', 'endError', 2, 9, 'Statut restauré, relance possible'),
    ('P2_store', 'service', 1, 9, 'Stocker masques + métriques (Dice, IoU, Dice inter-modèles)'),
    ('P2_done', 'msgThrow', 1, 10, 'segmentation.completed'),
    ('P2_show', 'user', 0, 11, 'Afficher les deux masques'),
    ('P2_task', 'service', 4, 11, 'Créer la tâche de revue (priorité)'),
    ('P2_status2', 'service', 2, 11, 'Statut SEGMENTED → IN_REVIEW'),
    ('P2_end', 'end', 4, 12, 'En attente de revue (P3)'),
]
P2_flows = [('P2_start', 'P2_ask', ''), ('P2_ask', 'P2_job', ''), ('P2_job', 'P2_loc', ''), ('P2_loc', 'P2_gw_ok', ''),
            ('P2_gw_ok', 'P2_ko', 'non'), ('P2_gw_ok', 'P2_req', 'oui'), ('P2_req', 'P2_status1', ''),
            ('P2_status1', 'P2_pred', ''), ('P2_pred', 'P2_gw_ai', ''), ('P2_gw_ai', 'P2_fail', 'non'),
            ('P2_fail', 'P2_failend', ''), ('P2_gw_ai', 'P2_store', 'oui'), ('P2_store', 'P2_done', ''),
            ('P2_done', 'P2_show', ''), ('P2_done', 'P2_task', ''), ('P2_done', 'P2_status2', ''),
            ('P2_task', 'P2_end', '')]

# ---------------- P3 : revue experte
P3_lanes = ['Radiologue (medvision-web)', 'mask-review-service', 'segmentation-service', 'exam-image-service']
P3_nodes = [
    ('P3_start', 'start', 1, 0, 'Tâche TODO'),
    ('P3_queue', 'user', 0, 1, 'Consulter la file de revue'),
    ('P3_claim', 'service', 1, 2, 'Prendre en charge (verrou optimiste)'),
    ('P3_load', 'service', 2, 3, 'Fournir résultats et URL des masques'),
    ('P3_compare', 'user', 0, 4, 'Comparer les deux masques'),
    ('P3_gw', 'gateway', 0, 5, 'Décision ?'),
    ('P3_edit', 'user', 0, 6, 'Corriger le masque au pinceau'),
    ('P3_save', 'service', 1, 7, 'Enregistrer décision + audit'),
    ('P3_evt', 'msgThrow', 1, 8, 'review.completed'),
    ('P3_exam', 'service', 3, 9, 'Statut VALIDATED / REJECTED'),
    ('P3_stats', 'service', 2, 9, "Mettre à jour l'accord par modèle"),
    ('P3_end', 'end', 1, 10, 'Revue terminée'),
]
P3_flows = [('P3_start', 'P3_queue', ''), ('P3_queue', 'P3_claim', ''), ('P3_claim', 'P3_load', ''),
            ('P3_load', 'P3_compare', ''), ('P3_compare', 'P3_gw', ''), ('P3_gw', 'P3_edit', 'corriger'),
            ('P3_gw', 'P3_save', 'valider / rejeter'), ('P3_edit', 'P3_save', ''), ('P3_save', 'P3_evt', ''),
            ('P3_evt', 'P3_exam', ''), ('P3_evt', 'P3_stats', ''), ('P3_stats', 'P3_end', '')]

for pid, fname, title, lanes, nodes, flows in [
        ('P1', 'P1_import_examen.bpmn', "P1 — Import d'un examen", P1_lanes, P1_nodes, P1_flows),
        ('P2', 'P2_segmentation_comparative.bpmn', 'P2 — Segmentation comparative U-Net / U-Net++', P2_lanes, P2_nodes, P2_flows),
        ('P3', 'P3_revue_experte.bpmn', 'P3 — Revue experte du masque', P3_lanes, P3_nodes, P3_flows)]:
    (OUT / fname).write_text(build(pid, title, lanes, nodes, flows), encoding='utf-8')
    print('écrit', OUT / fname)
