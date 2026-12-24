import { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { api, Page, TaskSummary } from '../api';
import { hasRole, useSession } from '../App';
import { Badge, ErrorBox, fmt } from '../components/ui';

export function ReviewQueuePage() {
  const { roles } = useSession();
  const navigate = useNavigate();
  const [status, setStatus] = useState('TODO');
  const [page, setPage] = useState<Page<TaskSummary> | null>(null);
  const [error, setError] = useState<unknown>(null);
  const load = useCallback(() => {
    api<Page<TaskSummary>>(`/api/reviews?size=50${status ? `&status=${status}` : ''}`).then(setPage).catch(setError);
  }, [status]);
  useEffect(load, [load]);

  async function claim(id: string) {
    try { await api(`/api/reviews/${id}/claim`, { method: 'POST' }); navigate(`/reviews/${id}`); } catch (e) { setError(e); load(); }
  }

  return (
    <section>
      <h2>File de revue</h2>
      <p className="muted">Les tâches où U-Net et U-Net++ sont en désaccord (Dice entre masques &lt; 0,70) sont prioritaires.</p>
      <ErrorBox error={error} />
      <div className="toolbar">
        {['TODO', 'IN_PROGRESS', 'DONE', ''].map(s => <button key={s} className={s === status ? '' : 'ghost'} onClick={() => setStatus(s)}>{s ? <Badge value={s} /> : 'Toutes'}</button>)}
      </div>
      <table>
        <thead><tr><th>Priorité</th><th>Statut</th><th>Dice U-Net / U-Net++</th><th>Prise par</th><th>Créée le</th><th /></tr></thead>
        <tbody>{page?.content.map(t => (
          <tr key={t.id}>
            <td><Badge value={t.priority} /></td><td><Badge value={t.status} /></td><td>{fmt(t.interModelDice)}</td><td>{t.assignedTo ?? '—'}</td>
            <td>{new Date(t.createdAt).toLocaleString('fr-FR')}</td>
            <td>{t.status === 'TODO' && hasRole(roles, 'RADIOLOGUE') ? <button onClick={() => claim(t.id)}>Prendre en charge</button> : <Link to={`/reviews/${t.id}`}>Ouvrir</Link>}</td>
          </tr>
        ))}</tbody>
      </table>
    </section>
  );
}
