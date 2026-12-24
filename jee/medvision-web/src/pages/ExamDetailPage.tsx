import { useCallback, useEffect, useMemo, useState } from 'react';
import { useParams } from 'react-router-dom';
import { api, ExamResponse, Page, Prediction, StatusChange } from '../api';
import { hasRole, useSession } from '../App';
import { MaskCanvas, MaskLayer } from '../components/MaskCanvas';
import { Badge, ErrorBox, fmt } from '../components/ui';

const COLORS: Record<string, [number, number, number]> = { UNET: [0, 184, 148], UNETPP: [244, 114, 48], REF: [37, 125, 224] };

export function ExamDetailPage() {
  const { id } = useParams();
  const { roles } = useSession();
  const [exam, setExam] = useState<ExamResponse | null>(null);
  const [imageUrl, setImageUrl] = useState('');
  const [refUrl, setRefUrl] = useState<string | null>(null);
  const [pred, setPred] = useState<Prediction | null>(null);
  const [maskUrls, setMaskUrls] = useState<Record<string, string>>({});
  const [history, setHistory] = useState<StatusChange[]>([]);
  const [show, setShow] = useState<Record<string, boolean>>({ UNET: true, UNETPP: true, REF: false });
  const [opacity, setOpacity] = useState(0.45);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);

  const load = useCallback(async () => {
    try {
      const e = await api<ExamResponse>(`/api/exams/${id}`);
      setExam(e);
      setImageUrl((await api<{ url: string }>(`/api/exams/${id}/image-url`)).url);
      if (e.hasReferenceMask) setRefUrl((await api<{ url: string }>(`/api/exams/${id}/reference-mask-url`)).url);
      setHistory(await api<StatusChange[]>(`/api/exams/${id}/history`));
      const jobs = await api<Page<Prediction>>(`/api/predictions?examId=${id}&size=1`);
      const last = jobs.content[0] ?? null;
      setPred(last);
      if (last) {
        const urls: Record<string, string> = {};
        for (const r of last.results) urls[r.model] = (await api<{ url: string }>(`/api/predictions/${last.id}/masks/${r.model}/url`)).url;
        setMaskUrls(urls);
      }
    } catch (err) { setError(err); }
  }, [id]);
  useEffect(() => { load(); }, [load]);

  async function segment() {
    setBusy(true); setError(null);
    try {
      await api<Prediction>('/api/predictions', { method: 'POST', body: JSON.stringify({ examId: id, models: ['UNET', 'UNETPP'] }) });
      await load();
    } catch (err) { setError(err); await load(); } finally { setBusy(false); }
  }

  const layers = useMemo<MaskLayer[]>(() => {
    const l: MaskLayer[] = [];
    if (show.REF && refUrl) l.push({ url: refUrl, color: COLORS.REF, label: 'Référence' });
    for (const m of ['UNET', 'UNETPP']) if (show[m] && maskUrls[m]) l.push({ url: maskUrls[m], color: COLORS[m], label: m });
    return l;
  }, [show, maskUrls, refUrl]);

  if (!exam) return <><ErrorBox error={error} /><p className="muted">Chargement…</p></>;
  return (
    <section>
      <h2>{exam.code} <Badge value={exam.status} /></h2>
      <ErrorBox error={error} />
      <div className="grid2">
        <div className="card">
          {imageUrl && <MaskCanvas imageUrl={imageUrl} width={exam.image.width} height={exam.image.height} layers={layers} opacity={opacity} />}
          <div className="toolbar">
            {(['UNET', 'UNETPP'] as const).map(m => maskUrls[m] && (
              <label key={m} className="check"><input type="checkbox" checked={show[m]} onChange={e => setShow({ ...show, [m]: e.target.checked })} />
                <span className="swatch" style={{ background: `rgb(${COLORS[m].join(',')})` }} />{m === 'UNET' ? 'U-Net' : 'U-Net++'}</label>
            ))}
            {refUrl && <label className="check"><input type="checkbox" checked={show.REF} onChange={e => setShow({ ...show, REF: e.target.checked })} />
              <span className="swatch" style={{ background: `rgb(${COLORS.REF.join(',')})` }} />Référence</label>}
            <label>Opacité <input type="range" min={0.1} max={0.9} step={0.05} value={opacity} onChange={e => setOpacity(+e.target.value)} /></label>
          </div>
        </div>
        <div>
          <div className="card">
            <h3>Examen</h3>
            <dl>
              <dt>Patient (pseudonyme)</dt><dd>{exam.pseudoPatientCode}</dd>
              <dt>Catégorie de référence</dt><dd>{exam.referenceCategory ?? '—'}</dd>
              <dt>Image</dt><dd>{exam.image.width} × {exam.image.height} px</dd>
              <dt>Masque de référence</dt><dd>{exam.hasReferenceMask ? 'oui (import BUSI)' : 'non'}</dd>
            </dl>
            {hasRole(roles, 'OPERATEUR', 'RADIOLOGUE', 'DATA_SCIENTIST', 'ADMIN') && (
              <button disabled={busy || exam.status === 'SEGMENTING'} onClick={segment}>{busy ? 'Segmentation…' : 'Segmenter (U-Net + U-Net++)'}</button>
            )}
          </div>
          {pred && (
            <div className="card">
              <h3>Dernière segmentation <Badge value={pred.status} /></h3>
              {pred.errorMessage && <p className="error">{pred.errorCode} : {pred.errorMessage}</p>}
              <table>
                <thead><tr><th>Modèle</th><th>Dice réf.</th><th>IoU réf.</th><th>Surface</th><th>Confiance</th><th>Latence</th></tr></thead>
                <tbody>{pred.results.map(r => (
                  <tr key={r.model}><td title={r.modelVersion}>{r.model === 'UNET' ? 'U-Net' : 'U-Net++'}</td><td>{fmt(r.diceVsReference)}</td>
                    <td>{fmt(r.iouVsReference)}</td><td>{(100 * r.lesionRatio).toFixed(2)} %</td><td>{fmt(r.meanConfidence, 2)}</td><td>{r.latencyMs.toFixed(0)} ms</td></tr>
                ))}</tbody>
              </table>
              <p className="muted">Dice entre les deux modèles : <strong>{fmt(pred.interModelDice)}</strong>{pred.interModelDice !== undefined && pred.interModelDice !== null && pred.interModelDice < 0.7 ? ' — désaccord : revue prioritaire' : ''}</p>
            </div>
          )}
          <div className="card">
            <h3>Historique</h3>
            <ul className="timeline">{history.map((h, i) => <li key={i}><Badge value={h.toStatus} /> {h.reason} <span className="muted">{new Date(h.changedAt).toLocaleString('fr-FR')}</span></li>)}</ul>
          </div>
        </div>
      </div>
    </section>
  );
}
