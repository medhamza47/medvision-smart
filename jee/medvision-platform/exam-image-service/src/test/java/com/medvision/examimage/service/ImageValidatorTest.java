package com.medvision.examimage.service;

import com.medvision.common.web.ApiException;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class ImageValidatorTest {
    private final ImageValidator validator = new ImageValidator(10 * 1024 * 1024, 64);

    private static byte[] image(String fmt, int w, int h) throws Exception {
        var out = new ByteArrayOutputStream();
        ImageIO.write(new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY), fmt, out);
        return out.toByteArray();
    }

    @Test
    void acceptsPngAndJpegBySignature() throws Exception {
        var png = validator.check(image("png", 120, 100));
        assertThat(png.contentType()).isEqualTo("image/png");
        assertThat(png.width()).isEqualTo(120);
        assertThat(png.sha256()).hasSize(64);
        assertThat(validator.check(image("jpg", 80, 80)).contentType()).isEqualTo("image/jpeg");
    }

    @Test
    void rejectsFakeExtensionByRealMime() {
        assertThatThrownBy(() -> validator.check("%PDF-1.4 ceci n'est pas une image".getBytes()))
                .isInstanceOf(ApiException.class)
                .extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.UNSUPPORTED_MEDIA_TYPE);
    }

    @Test
    void rejectsTooSmallAndTooLarge() throws Exception {
        assertThatThrownBy(() -> validator.check(image("png", 32, 32)))
                .extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.UNPROCESSABLE_ENTITY);
        var small = new ImageValidator(100, 64);
        assertThatThrownBy(() -> small.check(image("png", 200, 200)))
                .extracting(e -> ((ApiException) e).status()).isEqualTo(HttpStatus.PAYLOAD_TOO_LARGE);
    }
}
