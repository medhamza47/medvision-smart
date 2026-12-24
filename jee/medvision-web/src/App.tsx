import { createContext, useContext, useEffect, useState } from 'react';
import { BrowserRouter, NavLink, Navigate, Route, Routes, useNavigate } from 'react-router-dom';
import type { User } from 'oidc-client-ts';
import { Role, rolesOf, userManager } from './auth';
import { ExamsPage } from './pages/ExamsPage';
import { ExamDetailPage } from './pages/ExamDetailPage';
import { ReviewQueuePage } from './pages/ReviewQueuePage';
import { ReviewPage } from './pages/ReviewPage';
import { ModelsPage } from './pages/ModelsPage';

const Session = createContext<{ user: User | null; roles: Role[] }>({ user: null, roles: [] });
export const useSession = () => useContext(Session);
export const hasRole = (roles: Role[], ...wanted: Role[]) => wanted.some(r => roles.includes(r));

function Callback() {
  const navigate = useNavigate();
  useEffect(() => {
    userManager.signinRedirectCallback().then(() => navigate('/', { replace: true })).catch(() => navigate('/', { replace: true }));
  }, [navigate]);
  return <p className="muted">Connexion…</p>;
}

export function App() {
  const [user, setUser] = useState<User | null>(null);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    userManager.getUser().then(u => { setUser(u); setReady(true); });
    const onLoad = (u: User) => setUser(u);
    userManager.events.addUserLoaded(onLoad);
    return () => userManager.events.removeUserLoaded(onLoad);
  }, []);
  const roles = rolesOf(user);
  if (!ready) return null;
  const isCallback = window.location.pathname === '/callback';
  return (
    <Session.Provider value={{ user, roles }}>
      <BrowserRouter>
        {isCallback ? <Routes><Route path="/callback" element={<Callback />} /></Routes> : !user ? (
          <main className="login">
            <h1>MedVision Smart</h1>
            <p>Segmentation des lésions en échographie mammaire, comparaison U-Net / U-Net++ et revue experte.</p>
            <p className="warning">Outil pédagogique : il délimite une lésion, il ne pose aucun diagnostic.</p>
            <button onClick={() => userManager.signinRedirect()}>Se connecter</button>
          </main>
        ) : (
          <>
            <header className="top">
              <strong>MedVision Smart</strong>
              <nav>
                <NavLink to="/exams">Examens</NavLink>
                {hasRole(roles, 'RADIOLOGUE', 'DATA_SCIENTIST', 'ADMIN') && <NavLink to="/reviews">Revue</NavLink>}
                <NavLink to="/models">Modèles</NavLink>
              </nav>
              <span className="who">{user.profile.preferred_username} · {roles.filter(r => r === r.toUpperCase() && r.length > 3 && !r.startsWith('DEFAULT')).join(', ')}</span>
              <button className="ghost" onClick={() => userManager.signoutRedirect()}>Déconnexion</button>
            </header>
            <main>
              <Routes>
                <Route path="/" element={<Navigate to="/exams" />} />
                <Route path="/exams" element={<ExamsPage />} />
                <Route path="/exams/:id" element={<ExamDetailPage />} />
                <Route path="/reviews" element={<ReviewQueuePage />} />
                <Route path="/reviews/:id" element={<ReviewPage />} />
                <Route path="/models" element={<ModelsPage />} />
                <Route path="*" element={<Navigate to="/exams" />} />
              </Routes>
            </main>
          </>
        )}
      </BrowserRouter>
    </Session.Provider>
  );
}
