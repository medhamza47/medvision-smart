// Test de charge k6 de la plateforme MedVision (exigence BNF3 du Sprint 1).
//
//   Lancement (plateforme démarrée) :
//     python jee/e2e/load/prepare_load.py          # 40 examens BUSI de test (au moins 2 x VUS examens)
//     cd jee/medvision-platform && docker compose --profile load run --rm k6
//   Variables : VUS (défaut 10), DURATION (défaut 2m), GATEWAY_URL, KEYCLOAK_URL, MV_USER, MV_PASSWORD.
//
// Deux scénarios simultanés :
//   predict : VUS utilisateurs lancent POST /api/predictions (U-Net + U-Net++), chacun sur son propre examen
//             -> objectif sous charge : p95 < 2 s. Plus strict que BNF3, qui fixe < 2 s pour UNE image
//                (vérifié par e2e_platform.py, utilisateur seul).
//   consult : VUS utilisateurs consultent la liste et le détail des examens
//             -> seuil BNF3 : consultation < 300 ms (p95)
// Résumé : stdout + /reports/k6_<horodatage>.json (jee/e2e/reports/ sur l'hôte).
import http from 'k6/http';
import { check, fail, sleep } from 'k6';
import exec from 'k6/execution';
import { Counter } from 'k6/metrics';

const GW = __ENV.GATEWAY_URL || 'http://api-gateway:8080';
const KC = __ENV.KEYCLOAK_URL || 'http://keycloak:8080';
const USER = __ENV.MV_USER || 'operateur1';
const PASSWORD = __ENV.MV_PASSWORD || 'Demo!2026';
const VUS = parseInt(__ENV.VUS || '10', 10);
const DURATION = __ENV.DURATION || '2m';

export const options = {
  scenarios: {
    predict: { executor: 'constant-vus', exec: 'predict', vus: VUS, duration: DURATION, gracefulStop: '60s' },
    consult: { executor: 'constant-vus', exec: 'consult', vus: VUS, duration: DURATION },
  },
  thresholds: {
    // étiquette kind : exclut les requêtes de jeton Keycloak des mesures
    'http_req_duration{kind:predict}': ['p(95)<2000'],
    'http_req_duration{kind:consult}': ['p(95)<300'],
    'checks{scenario:predict}': ['rate>0.99'],
    'checks{scenario:consult}': ['rate>0.99'],
  },
  summaryTrendStats: ['avg', 'med', 'p(90)', 'p(95)', 'max'],
};

// Une seule connexion par mot de passe (setup) : le realm active la protection anti-force brute, et 20 connexions
// simultanées du même compte le verrouillent (« user_temporarily_disabled »). Les VU partagent ce jeton et le
// renouvellent par refresh_token, sans redonner le mot de passe.
function tokenRequest(form) {
  const r = http.post(`${KC}/realms/medvision/protocol/openid-connect/token`, Object.assign({ client_id: 'medvision-cli' }, form),
    { tags: { name: 'token' } });
  if (r.status !== 200) fail(`jeton Keycloak refusé (${r.status}) : ${r.body}`);
  return { value: r.json('access_token'), refresh: r.json('refresh_token'),
           expires: Date.now() + (r.json('expires_in') - 30) * 1000 };
}

let token = null;                               // copie propre à chaque utilisateur virtuel
function auth(data) {
  if (!token) token = data.token;
  if (Date.now() > token.expires) token = tokenRequest({ grant_type: 'refresh_token', refresh_token: token.refresh });
  return { headers: { Authorization: `Bearer ${token.value}`, 'Content-Type': 'application/json' } };
}

export function setup() {
  const first = tokenRequest({ grant_type: 'password', username: USER, password: PASSWORD });
  const r = http.get(`${GW}/api/exams?size=50`, auth({ token: first }));
  if (r.status !== 200) fail(`GET /api/exams -> ${r.status}`);
  const ids = (r.json('content') || []).map((e) => e.id);
  // Un examen ne peut avoir qu'une segmentation en cours (règle métier : 409 « job-running ») : chaque utilisateur
  // virtuel segmente son propre examen, il faut donc au moins un examen par utilisateur virtuel (2 x VUS).
  if (ids.length < 2 * VUS) fail(`${ids.length} examens pour ${2 * VUS} utilisateurs virtuels : importer davantage d'images ou baisser VUS`);
  return { ids, token: first };
}

const pick = (ids) => ids[Math.floor(Math.random() * ids.length)];
const conflicts = new Counter('prediction_conflicts_409');

export function predict(data) {
  const examId = data.ids[(exec.vu.idInTest - 1) % data.ids.length];   // examen propre à ce VU : pas de 409 attendu
  const body = JSON.stringify({ examId, models: ['UNET', 'UNETPP'] });
  const r = http.post(`${GW}/api/predictions`, body, Object.assign(auth(data), { timeout: '60s', tags: { name: 'POST /api/predictions', kind: 'predict' } }));
  if (r.status === 409) conflicts.add(1);
  check(r, { 'prédiction 201': (x) => x.status === 201 });
  sleep(1);
}

export function consult(data) {
  const a = auth(data);
  const list = http.get(`${GW}/api/exams?size=20`, Object.assign({}, a, { tags: { name: 'GET /api/exams', kind: 'consult' } }));
  const one = http.get(`${GW}/api/exams/${pick(data.ids)}`, Object.assign({}, a, { tags: { name: 'GET /api/exams/{id}', kind: 'consult' } }));
  check(list, { 'liste 200': (x) => x.status === 200 });
  check(one, { 'détail 200': (x) => x.status === 200 });
  sleep(0.5);
}

function line(data, metric, label) {
  const m = data.metrics[metric];
  if (!m) return `${label} : aucune mesure`;
  const v = m.values;
  return `${label} : médiane ${v.med.toFixed(0)} ms, p95 ${v['p(95)'].toFixed(0)} ms, max ${v.max.toFixed(0)} ms`;
}

export function handleSummary(data) {
  const ok = Object.entries(data.metrics).filter(([, m]) => m.thresholds)
    .map(([k, m]) => `  ${Object.values(m.thresholds).every((t) => t.ok) ? 'OK   ' : 'ÉCHEC'} ${k} ${Object.keys(m.thresholds).join(', ')}`);
  const text = [
    `MedVision — test de charge k6 (${VUS} utilisateurs par scénario, ${DURATION})`,
    line(data, 'http_req_duration{kind:predict}', 'POST /api/predictions (2 modèles)'),
    line(data, 'http_req_duration{kind:consult}', 'Consultation des examens'),
    `Requêtes : ${data.metrics.http_reqs.values.count}, échecs HTTP : ${(100 * data.metrics.http_req_failed.values.rate).toFixed(2)} %, `
      + `409 « segmentation déjà en cours » : ${data.metrics.prediction_conflicts_409 ? data.metrics.prediction_conflicts_409.values.count : 0}`,
    'Seuils (consultation : BNF3 ; prédiction : objectif sous charge) :', ...ok, '',
  ].join('\n');
  const stamp = new Date().toISOString().replace(/[-:]/g, '').slice(0, 15);
  return { stdout: text, [`/reports/k6_${stamp}.json`]: JSON.stringify(data, null, 1) };
}
