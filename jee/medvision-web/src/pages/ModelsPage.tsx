import { useEffect, useState } from 'react';
import { api } from '../api';
import { hasRole, useSession } from '../App';
import { ErrorBox, fmt } from '../components/ui';

interface Manifest { preprocess?: string; size: number; modeles: Record<string, { nom: string; version: string; threshold?: number; test_metrics?: Record<string, number>; params_M?: number }> }
interface Feedback { model: string; version: string; validated: number; corrected: number; rejected: number; acceptanceRate: number }
interface ReviewStats { total: number; todo: number; validated: number; corrected: number; rejected: number; chosenByModel: Record<string, number>; meanMinutesClaimToDecision?: number }

/** Catalogue des modèles (métriques de test du protocole) et accord humain / modèle (BF9, BF10). */
export function ModelsPage() {
  const { roles } = useSession();
  const [m, setM] = useState<Manifest | null>(null);
  const [fb, setFb] = useState<Feedback[]>([]);
  const [rs, setRs] = useState<ReviewStats | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    api<Manifest>('/api/models').then(setM).catch(setError);
    if (hasRole(roles, 'RADIOLOGUE', 'DATA_SCIENTIST', 'ADMIN')) {
      api<Feedback[]>('/api/models/stats').then(setFb).catch(setError);
      api<ReviewStats>('/api/reviews/stats').then(setRs).catch(setError);
    }
  }, [roles]);
  const max = Math.max(1, ...fb.map(f => f.validated + f.corrected + f.rejected));
  return (
    <section>
      <h2>Modèles</h2>
      <ErrorBox error={error} />
      {m && (
        <table>
          <thead><tr><th>Modèle</th><th>Version</th><th>Entrée</th><th>Seuil (val.)</th><th>Dice test</th><th>HD95 test</th><th>Fausses alarmes test</th><th>Paramètres</th></tr></thead>
          <tbody>{Object.entries(m.modeles).map(([k, v]) => (
            <tr key={k}><td>{k === 'unet' ? 'U-Net' : k === 'unetpp' ? 'U-Net++' : k}</td><td>{v.version}</td><td>{m.size} px ({m.preprocess ?? 'resize'})</td>
              <td>{fmt(v.threshold, 2)}</td><td>{fmt(v.test_metrics?.Dice)}</td><td>{fmt(v.test_metrics?.HD95, 1)}</td>
              <td>{v.test_metrics ? `${v.test_metrics.FA_count}/${v.test_metrics.n_normal}` : '—'}</td><td>{fmt(v.params_M, 2)} M</td></tr>
          ))}</tbody>
        </table>
      )}
      {rs && (
        <div className="card">
          <h3>Revue experte</h3>
          <p>{rs.total} tâches · {rs.todo} à faire · {rs.validated} validées · {rs.corrected} corrigées · {rs.rejected} rejetées
            {rs.meanMinutesClaimToDecision !== undefined && rs.meanMinutesClaimToDecision !== null && <> · {rs.meanMinutesClaimToDecision.toFixed(1)} min en moyenne par décision</>}</p>
          <h3>Accord humain / modèle (décisions par modèle retenu)</h3>
          <svg width="100%" height={fb.length * 34 + 10} role="img" aria-label="Décisions par modèle">
            {fb.map((f, i) => {
              const parts = [['validé', f.validated, '#008a17'], ['corrigé', f.corrected, '#f2a600'], ['rejeté', f.rejected, '#ec4647']] as const;
              let x = 120;
              return (
                <g key={f.model + f.version} transform={`translate(0, ${i * 34 + 5})`}>
                  <text x={0} y={17} fontSize={12}>{f.model === 'UNET' ? 'U-Net' : 'U-Net++'}</text>
                  {parts.map(([label, n, color]) => {
                    const w = (n / max) * 400; const r = <rect key={label} x={x} y={4} width={Math.max(0, w - 2)} height={20} rx={3} fill={color}><title>{`${label} : ${n}`}</title></rect>;
                    x += w; return r;
                  })}
                  <text x={x + 8} y={18} fontSize={12}>{(100 * f.acceptanceRate).toFixed(0)} % validés sans correction</text>
                </g>
              );
            })}
          </svg>
          <p className="muted">Vert : validé · jaune : corrigé · rouge : rejeté.</p>
        </div>
      )}
    </section>
  );
}
