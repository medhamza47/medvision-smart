import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { api, multipart, TaskDetail } from '../api';
import { useSession } from '../App';
import { MaskCanvas, MaskCanvasHandle, MaskLayer } from '../components/MaskCanvas';
import { Badge, ErrorBox, fmt } from '../components/ui';

const COLORS: Record<string, [number, number, number]> = { UNET: [0, 184, 148], UNETPP: [244, 114, 48] };
const NAME: Record<string, string> = { UNET: 'U-Net', UNETPP: 'U-Net++' };

/** UC10 / UC11 : comparer les deux masques, valider, corriger au pinceau ou rejeter. */
export function ReviewPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const { user } = useSession();
  const [d, setD] = useState<TaskDetail | null>(null);
  const [chosen, setChosen] = useState('UNETPP');
  const [editing, setEditing] = useState(false);
  const [tool, setTool] = useState<'brush' | 'eraser'>('brush');
  const [brush, setBrush] = useState(10);
  const [opacity, setOpacity] = useState(0.45);
  const [comment, setComment] = useState('');
  const [history, setHistory] = useState<{ action: string; actor: string; at: string }[]>([]);
  const [error, setError] = useState<unknown>(null);
  const editor = useRef<MaskCanvasHandle>(null);

  const load = useCallback(async () => {
    try {
      setD(await api<TaskDetail>(`/api/reviews/${id}`));
      setHistory(await api(`/api/reviews/${id}/history`));
    } catch (e) { setError(e); }
  }, [id]);
  useEffect(() => { load(); }, [load]);

  const mine = d?.task.status === 'IN_PROGRESS' && d.task.assignedTo === user?.profile.preferred_username;
  const editable = useMemo<MaskLayer | undefined>(() => {
    const m = d?.masks.find(x => x.model === chosen);
    return editing && m ? { url: m.maskUrl, color: COLORS[chosen], label: chosen } : undefined;
  }, [d, chosen, editing]);
  const single = (model: string): MaskLayer[] => {
    const m = d?.masks.find(x => x.model === model);
    return m ? [{ url: m.maskUrl, color: COLORS[model], label: model }] : [];
  };

  async function decide(decision: 'VALIDATED' | 'CORRECTED' | 'REJECTED') {
    if (!d) return;
    setError(null);
    try {
      const correctedMask = decision === 'CORRECTED' ? (await editor.current?.exportMask()) ?? undefined : undefined;
      await api(`/api/reviews/${id}/decision`, {
        method: 'POST',
        body: multipart({ decision: { decision, chosenModel: decision === 'REJECTED' ? null : chosen, comment: comment || null, version: d.task.version }, correctedMask }),
      });
      navigate('/reviews');
    } catch (e) { setError(e); load(); }
  }

  if (!d) return <><ErrorBox error={error} /><p className="muted">Chargement…</p></>;
  return (
    <section>
      <h2>Revue <Badge value={d.task.priority} /> <Badge value={d.task.status} /></h2>
      <ErrorBox error={error} />
      <p className="muted">Dice entre U-Net et U-Net++ : <strong>{fmt(d.task.interModelDice)}</strong></p>
      {!editing ? (
        <div className="grid2">
          {d.masks.map(m => (
            <div key={m.model} className={`card ${chosen === m.model ? 'selected' : ''}`} onClick={() => setChosen(m.model)}>
              <h3><span className="swatch" style={{ background: `rgb(${COLORS[m.model].join(',')})` }} />{NAME[m.model]}</h3>
              <MaskCanvas imageUrl={d.imageUrl} width={d.width} height={d.height} layers={single(m.model)} opacity={opacity} />
              <p className="muted">Surface {(100 * m.result.lesionRatio).toFixed(2)} % · confiance {fmt(m.result.meanConfidence, 2)}
                {m.result.diceVsReference !== undefined && m.result.diceVsReference !== null && <> · Dice réf. {fmt(m.result.diceVsReference)}</>}</p>
            </div>
          ))}
        </div>
      ) : (
        <div className="card">
          <h3>Correction du masque {NAME[chosen]}</h3>
          <div className="toolbar">
            <button className={tool === 'brush' ? '' : 'ghost'} onClick={() => setTool('brush')}>Pinceau</button>
            <button className={tool === 'eraser' ? '' : 'ghost'} onClick={() => setTool('eraser')}>Gomme</button>
            <label>Taille <input type="range" min={3} max={40} value={brush} onChange={e => setBrush(+e.target.value)} /></label>
          </div>
          <MaskCanvas ref={editor} imageUrl={d.imageUrl} width={d.width} height={d.height} layers={[]} editable={editable} opacity={opacity} tool={tool} brush={brush} />
        </div>
      )}
      <label>Opacité <input type="range" min={0.1} max={0.9} step={0.05} value={opacity} onChange={e => setOpacity(+e.target.value)} /></label>
      {mine ? (
        <div className="card form">
          <label>Commentaire (obligatoire pour un rejet)<textarea value={comment} onChange={e => setComment(e.target.value)} maxLength={1000} /></label>
          <div className="toolbar">
            {!editing && <button onClick={() => decide('VALIDATED')}>Valider le masque {NAME[chosen]}</button>}
            {!editing && <button className="ghost" onClick={() => setEditing(true)}>Corriger {NAME[chosen]}</button>}
            {editing && <button onClick={() => decide('CORRECTED')}>Enregistrer la correction</button>}
            {editing && <button className="ghost" onClick={() => setEditing(false)}>Annuler</button>}
            <button className="danger" onClick={() => decide('REJECTED')}>Rejeter</button>
            <button className="ghost" onClick={async () => { await api(`/api/reviews/${id}/release`, { method: 'POST' }); navigate('/reviews'); }}>Libérer la tâche</button>
          </div>
        </div>
      ) : d.decision ? (
        <div className="card"><h3>Décision : <Badge value={d.decision.decision} /></h3>
          <p>{d.decision.chosenModel && <>Modèle retenu : {NAME[d.decision.chosenModel]} · </>}par {d.decision.reviewer} le {new Date(d.decision.decidedAt).toLocaleString('fr-FR')}</p>
          {d.decision.comment && <p>« {d.decision.comment} »</p>}</div>
      ) : <p className="muted">Prenez la tâche en charge depuis la file pour statuer.</p>}
      <div className="card"><h3>Journal d'audit</h3>
        <ul className="timeline">{history.map((h, i) => <li key={i}>{h.action} — {h.actor} <span className="muted">{new Date(h.at).toLocaleString('fr-FR')}</span></li>)}</ul>
      </div>
    </section>
  );
}
