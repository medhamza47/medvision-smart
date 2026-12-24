import { FormEvent, useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { api, ExamSummary, multipart, Page } from '../api';
import { hasRole, useSession } from '../App';
import { Badge, ErrorBox } from '../components/ui';

export function ExamsPage() {
  const { roles } = useSession();
  const [page, setPage] = useState<Page<ExamSummary> | null>(null);
  const [status, setStatus] = useState('');
  const [n, setN] = useState(0);
  const [error, setError] = useState<unknown>(null);
  const [info, setInfo] = useState('');

  const load = useCallback(() => {
    api<Page<ExamSummary>>(`/api/exams?page=${n}&size=15${status ? `&status=${status}` : ''}`).then(setPage).catch(setError);
  }, [n, status]);
  useEffect(load, [load]);

  async function upload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault(); setError(null);
    const f = new FormData(e.currentTarget);
    const file = f.get('file') as File;
    const metadata = {
      pseudoPatientCode: f.get('pseudo'), acquisitionDate: f.get('date') || null,
      referenceCategory: f.get('category') || null, autoSegment: f.get('auto') === 'on',
    };
    try {
      const exam = await api<ExamSummary>('/api/exams', { method: 'POST', body: multipart({ file, metadata }) });
      setInfo(`Examen ${exam.code} importé.`); e.currentTarget.reset(); load();
    } catch (err) { setError(err); }
  }

  async function importBusi(e: FormEvent<HTMLFormElement>) {
    e.preventDefault(); setError(null);
    const archive = new FormData(e.currentTarget).get('archive') as File;
    try {
      const r = await api<{ imported: number; skipped: number }>('/api/data/import', { method: 'POST', body: multipart({ archive }) });
      setInfo(`${r.imported} examens importés, ${r.skipped} ignorés.`); load();
    } catch (err) { setError(err); }
  }

  return (
    <section>
      <h2>Examens</h2>
      <ErrorBox error={error} />
      {info && <div className="info">{info}</div>}
      {hasRole(roles, 'OPERATEUR', 'RADIOLOGUE', 'ADMIN') && (
        <form className="card form" onSubmit={upload}>
          <h3>Nouvel examen</h3>
          <p className="muted">Métadonnées <strong>fictives</strong> uniquement : aucun nom ni identifiant réel.</p>
          <label>Image (PNG/JPEG, ≤ 10 Mo)<input name="file" type="file" accept="image/png,image/jpeg" required /></label>
          <label>Code pseudonyme<input name="pseudo" placeholder="P-0001" pattern="^P-\d{4,6}$" required /></label>
          <label>Date d'acquisition<input name="date" type="date" /></label>
          <label>Catégorie de référence (facultatif)
            <select name="category"><option value="">—</option><option>BENIGN</option><option>MALIGNANT</option><option>NORMAL</option></select>
          </label>
          <label className="check"><input name="auto" type="checkbox" /> Segmenter automatiquement</label>
          <button>Importer</button>
        </form>
      )}
      {hasRole(roles, 'DATA_SCIENTIST', 'ADMIN') && (
        <form className="card form" onSubmit={importBusi}>
          <h3>Importer un lot BUSI (ZIP)</h3>
          <label>Archive<input name="archive" type="file" accept=".zip" required /></label>
          <button>Importer le lot</button>
        </form>
      )}
      <div className="toolbar">
        <select value={status} onChange={e => { setStatus(e.target.value); setN(0); }}>
          <option value="">Tous les statuts</option>
          {['IMPORTED', 'SEGMENTING', 'IN_REVIEW', 'VALIDATED', 'REJECTED'].map(s => <option key={s}>{s}</option>)}
        </select>
        <button className="ghost" onClick={load}>Actualiser</button>
      </div>
      <table>
        <thead><tr><th>Code</th><th>Patient (pseudo)</th><th>Catégorie</th><th>Statut</th><th>Source</th><th>Créé le</th></tr></thead>
        <tbody>
          {page?.content.map(e => (
            <tr key={e.id}>
              <td><Link to={`/exams/${e.id}`}>{e.code}</Link></td><td>{e.pseudoPatientCode}</td><td>{e.referenceCategory ?? '—'}</td>
              <td><Badge value={e.status} /></td><td>{e.source}</td><td>{new Date(e.createdAt).toLocaleString('fr-FR')}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {page && page.totalPages > 1 && (
        <div className="toolbar">
          <button className="ghost" disabled={n === 0} onClick={() => setN(n - 1)}>Précédent</button>
          <span>Page {n + 1} / {page.totalPages}</span>
          <button className="ghost" disabled={n + 1 >= page.totalPages} onClick={() => setN(n + 1)}>Suivant</button>
        </div>
      )}
    </section>
  );
}
