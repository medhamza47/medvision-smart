package com.medvision.common.security;

import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.security.oauth2.server.resource.authentication.JwtAuthenticationToken;

import java.util.Optional;

/** Récupère le jeton de l'utilisateur courant pour le relayer dans les appels Feign. */
public final class BearerRelay {
    private BearerRelay() {
    }

    public static Optional<String> currentToken() {
        if (SecurityContextHolder.getContext().getAuthentication() instanceof JwtAuthenticationToken t) {
            return Optional.of(t.getToken().getTokenValue());
        }
        return Optional.empty();
    }

    public static String currentUser() {
        var auth = SecurityContextHolder.getContext().getAuthentication();
        return auth == null ? "system" : auth.getName();
    }
}
