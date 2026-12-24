import { ApiError } from '../api';

export function ErrorBox({ error }: { error: unknown }) {
  if (!error) return null;
  const msg = error instanceof ApiError
    ? `${error.problem.status} — ${error.message}${error.problem.errors ? ' : ' + error.problem.errors.map(e => `${e.field} ${e.message}`).join(', ') : ''}`
    : String(error);
  return <div className="error" role="alert">{msg}</div>;
}

const LABELS: Record<string, string> = {
  IMPORTED: 'Importé', SEGMENTING: 'Segmentation…', SEGMENTED: 'Segmenté', IN_REVIEW: 'En revue', VALIDATED: 'Validé',
  REJECTED: 'Rejeté', TODO: 'À faire', IN_PROGRESS: 'En cours', DONE: 'Terminé', HIGH: 'Prioritaire', NORMAL: 'Normale',
  COMPLETED: 'Terminé', PARTIAL: 'Partiel', FAILED: 'Échec',
};

export function Badge({ value }: { value: string }) {
  return <span className={`badge b-${value.toLowerCase()}`}>{LABELS[value] ?? value}</span>;
}

export const fmt = (v: number | undefined | null, d = 3) => (v === undefined || v === null ? '—' : v.toFixed(d));
