package com.medvision.common.storage;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.util.ArrayDeque;

/** Opérations simples sur masques binaires (fusion, surface, composantes connexes 8-voisins, PNG). */
public final class MaskUtils {
    private MaskUtils() {
    }

    public static boolean[] binarize(BufferedImage img, int w, int h) {
        boolean[] m = new boolean[w * h];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int sx = img.getWidth() == w ? x : x * img.getWidth() / w;
                int sy = img.getHeight() == h ? y : y * img.getHeight() / h;
                int rgb = img.getRGB(sx, sy);
                int g = ((rgb >> 16 & 0xff) + (rgb >> 8 & 0xff) + (rgb & 0xff)) / 3;
                m[y * w + x] = g > 127;
            }
        }
        return m;
    }

    public static int area(boolean[] m) {
        int a = 0;
        for (boolean b : m) {
            if (b) a++;
        }
        return a;
    }

    public static int components(boolean[] m, int w, int h) {
        boolean[] seen = new boolean[m.length];
        int n = 0;
        ArrayDeque<Integer> q = new ArrayDeque<>();
        for (int i = 0; i < m.length; i++) {
            if (!m[i] || seen[i]) continue;
            n++;
            seen[i] = true;
            q.add(i);
            while (!q.isEmpty()) {
                int p = q.poll(), px = p % w, py = p / w;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        int nx = px + dx, ny = py + dy;
                        if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                        int k = ny * w + nx;
                        if (m[k] && !seen[k]) {
                            seen[k] = true;
                            q.add(k);
                        }
                    }
                }
            }
        }
        return n;
    }

    public static byte[] toPng(boolean[] m, int w, int h) {
        BufferedImage out = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);
        for (int i = 0; i < m.length; i++) {
            out.getRaster().setSample(i % w, i / w, 0, m[i] ? 255 : 0);
        }
        try (var bos = new ByteArrayOutputStream()) {
            ImageIO.write(out, "png", bos);
            return bos.toByteArray();
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    /** Décode un PNG de masque (taille d'origine) en tableau booléen. */
    public static boolean[] decode(byte[] png, int w, int h) {
        try {
            return binarize(javax.imageio.ImageIO.read(new java.io.ByteArrayInputStream(png)), w, h);
        } catch (java.io.IOException e) {
            throw new IllegalArgumentException("Masque PNG illisible", e);
        }
    }

    public static double dice(boolean[] a, boolean[] b) {
        long inter = 0, sa = 0, sb = 0;
        for (int i = 0; i < a.length; i++) {
            if (a[i]) sa++;
            if (b[i]) sb++;
            if (a[i] && b[i]) inter++;
        }
        return sa + sb == 0 ? 1.0 : 2.0 * inter / (sa + sb);
    }

    public static double iou(boolean[] a, boolean[] b) {
        long inter = 0, union = 0;
        for (int i = 0; i < a.length; i++) {
            if (a[i] && b[i]) inter++;
            if (a[i] || b[i]) union++;
        }
        return union == 0 ? 1.0 : (double) inter / union;
    }
}
