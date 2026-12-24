package com.medvision.common.web;

import io.micrometer.tracing.Tracer;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.validation.ConstraintViolationException;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.dao.OptimisticLockingFailureException;
import org.springframework.http.HttpStatus;
import org.springframework.http.ProblemDetail;
import org.springframework.http.converter.HttpMessageNotReadableException;
import org.springframework.security.access.AccessDeniedException;
import org.springframework.validation.FieldError;
import org.springframework.web.HttpMediaTypeNotSupportedException;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.support.MissingServletRequestPartException;
import org.springframework.web.method.annotation.MethodArgumentTypeMismatchException;

import java.net.URI;
import java.util.List;
import java.util.Map;

/** Toutes les erreurs au format Problem Details (RFC 7807), avec le traceId (Sprint 2, §7). */
@RestControllerAdvice
public class GlobalExceptionHandler {
    private final Tracer tracer;

    public GlobalExceptionHandler(ObjectProvider<Tracer> tracer) {
        this.tracer = tracer.getIfAvailable(() -> Tracer.NOOP);
    }

    private ProblemDetail problem(HttpStatus status, String type, String title, String detail, HttpServletRequest req) {
        ProblemDetail pd = ProblemDetail.forStatusAndDetail(status, detail);
        pd.setType(URI.create("https://medvision.smart/errors/" + type));
        pd.setTitle(title);
        pd.setInstance(URI.create(req.getRequestURI()));
        var span = tracer.currentSpan();
        if (span != null) {
            pd.setProperty("traceId", span.context().traceId());
        }
        return pd;
    }

    @ExceptionHandler(ApiException.class)
    ProblemDetail api(ApiException e, HttpServletRequest req) {
        return problem(e.status(), e.type(), e.status().getReasonPhrase(), e.getMessage(), req);
    }

    @ExceptionHandler(MethodArgumentNotValidException.class)
    ProblemDetail validation(MethodArgumentNotValidException e, HttpServletRequest req) {
        ProblemDetail pd = problem(HttpStatus.BAD_REQUEST, "validation", "Requête invalide", "Champs invalides", req);
        List<Map<String, String>> errors = e.getBindingResult().getFieldErrors().stream()
                .map((FieldError f) -> Map.of("field", f.getField(), "message", String.valueOf(f.getDefaultMessage())))
                .toList();
        pd.setProperty("errors", errors);
        return pd;
    }

    @ExceptionHandler({ConstraintViolationException.class, HttpMessageNotReadableException.class,
            MissingServletRequestPartException.class, MethodArgumentTypeMismatchException.class})
    ProblemDetail badRequest(Exception e, HttpServletRequest req) {
        return problem(HttpStatus.BAD_REQUEST, "bad-request", "Requête invalide", e.getMessage(), req);
    }

    @ExceptionHandler(HttpMediaTypeNotSupportedException.class)
    ProblemDetail mediaType(Exception e, HttpServletRequest req) {
        return problem(HttpStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported-media-type", "Type non supporté", e.getMessage(), req);
    }

    @ExceptionHandler(MaxUploadSizeExceededException.class)
    ProblemDetail tooLarge(Exception e, HttpServletRequest req) {
        return problem(HttpStatus.PAYLOAD_TOO_LARGE, "payload-too-large", "Fichier trop volumineux", "Taille maximale : 10 Mo", req);
    }

    @ExceptionHandler(OptimisticLockingFailureException.class)
    ProblemDetail optimistic(Exception e, HttpServletRequest req) {
        return problem(HttpStatus.CONFLICT, "concurrent-modification", "Conflit", "La ressource a été modifiée par un autre utilisateur", req);
    }

    @ExceptionHandler(AccessDeniedException.class)
    ProblemDetail denied(Exception e, HttpServletRequest req) {
        return problem(HttpStatus.FORBIDDEN, "forbidden", "Accès refusé", "Rôle insuffisant", req);
    }
}
