/** Paramètres d'exécution (modifiables au build via les variables VITE_*). */
export const CONFIG = {
  apiUrl: import.meta.env.VITE_API_URL ?? '',   // même origine : nginx (ou Vite en dev) relaie /api vers la passerelle
  authority: import.meta.env.VITE_OIDC_AUTHORITY ?? 'http://localhost:8180/realms/medvision',
  clientId: import.meta.env.VITE_OIDC_CLIENT ?? 'medvision-web',
};
