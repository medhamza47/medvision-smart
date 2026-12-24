package com.medvision.common.web;

import org.springframework.http.HttpStatus;

/** Erreur métier traduite en ProblemDetail (RFC 7807) par {@link GlobalExceptionHandler}. */
public class ApiException extends RuntimeException {
    private final HttpStatus status;
    private final String type;

    public ApiException(HttpStatus status, String type, String message) {
        super(message);
        this.status = status;
        this.type = type;
    }

    public HttpStatus status() { return status; }
    public String type() { return type; }

    public static ApiException notFound(String what) {
        return new ApiException(HttpStatus.NOT_FOUND, "not-found", what + " introuvable");
    }

    public static ApiException conflict(String type, String message) {
        return new ApiException(HttpStatus.CONFLICT, type, message);
    }

    public static ApiException unprocessable(String type, String message) {
        return new ApiException(HttpStatus.UNPROCESSABLE_ENTITY, type, message);
    }

    public static ApiException badRequest(String type, String message) {
        return new ApiException(HttpStatus.BAD_REQUEST, type, message);
    }

    public static ApiException unavailable(String type, String message) {
        return new ApiException(HttpStatus.SERVICE_UNAVAILABLE, type, message);
    }
}
