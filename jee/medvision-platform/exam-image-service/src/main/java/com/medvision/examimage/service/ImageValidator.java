package com.medvision.examimage.service;

import com.medvision.common.web.ApiException;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Component;

import javax.imageio.ImageIO;
import java.io.ByteArrayInputStream;
import java.awt.image.BufferedImage;
import java.security.MessageDigest;
import java.util.HexFormat;

/** Contrôles d'une image avant tout stockage : MIME RÉEL (signature), taille, dimensions, empreinte SHA-256. */
@Component
public class ImageValidator {
    private final long maxBytes;
    private final int minSide;

    public ImageValidator(@Value("${medvision.image.max-bytes:10485760}") long maxBytes,
                          @Value("${medvision.image.min-side:64}") int minSide) {
        this.maxBytes = maxBytes;
        this.minSide = minSide;
    }

    public record Checked(String contentType, String extension, int width, int height, String sha256) {
    }

    public Checked check(byte[] data) {
        if (data == null || data.length == 0) {
            throw ApiException.badRequest("empty-file", "Fichier vide");
        }
        if (data.length > maxBytes) {
            throw new ApiException(HttpStatus.PAYLOAD_TOO_LARGE, "payload-too-large", "Image > 10 Mo");
        }
        String type, ext;
        if (data.length > 8 && (data[0] & 0xff) == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
            type = "image/png"; ext = "png";
        } else if (data.length > 3 && (data[0] & 0xff) == 0xFF && (data[1] & 0xff) == 0xD8 && (data[2] & 0xff) == 0xFF) {
            type = "image/jpeg"; ext = "jpg";
        } else {
            throw new ApiException(HttpStatus.UNSUPPORTED_MEDIA_TYPE, "unsupported-media-type",
                    "Seules les images PNG et JPEG sont acceptées (signature du fichier)");
        }
        BufferedImage img = read(data);
        if (img.getWidth() < minSide || img.getHeight() < minSide) {
            throw ApiException.unprocessable("image-too-small", "Dimensions minimales : " + minSide + " px");
        }
        return new Checked(type, ext, img.getWidth(), img.getHeight(), sha256(data));
    }

    public static BufferedImage read(byte[] data) {
        try {
            BufferedImage img = ImageIO.read(new ByteArrayInputStream(data));
            if (img == null) {
                throw new IllegalArgumentException();
            }
            return img;
        } catch (Exception e) {
            throw new ApiException(HttpStatus.UNSUPPORTED_MEDIA_TYPE, "unreadable-image", "Image illisible ou corrompue");
        }
    }

    public static String sha256(byte[] data) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(data));
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }
}
