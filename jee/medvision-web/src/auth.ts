import { User, UserManager, WebStorageStateStore } from 'oidc-client-ts';
import { CONFIG } from './config';

/** OpenID Connect avec Keycloak : flux Authorization Code + PKCE (client public medvision-web). */
export const userManager = new UserManager({
  authority: CONFIG.authority,
  client_id: CONFIG.clientId,
  redirect_uri: `${window.location.origin}/callback`,
  post_logout_redirect_uri: window.location.origin,
  response_type: 'code',
  scope: 'openid profile',
  automaticSilentRenew: true,
  userStore: new WebStorageStateStore({ store: window.sessionStorage }),
});

export type Role = 'OPERATEUR' | 'RADIOLOGUE' | 'DATA_SCIENTIST' | 'ADMIN';

export function rolesOf(user: User | null): Role[] {
  if (!user) return [];
  try {
    const payload = JSON.parse(atob(user.access_token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/')));
    return (payload.realm_access?.roles ?? []) as Role[];
  } catch {
    return [];
  }
}
