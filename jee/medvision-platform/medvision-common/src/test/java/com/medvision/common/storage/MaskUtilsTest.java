package com.medvision.common.storage;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

class MaskUtilsTest {
    private static boolean[] square(int w, int h, int x0, int y0, int s) {
        boolean[] m = new boolean[w * h];
        for (int y = y0; y < y0 + s; y++) for (int x = x0; x < x0 + s; x++) m[y * w + x] = true;
        return m;
    }

    @Test
    void diceAndIouOnKnownMasks() {
        boolean[] a = square(20, 20, 0, 0, 10), b = square(20, 20, 5, 0, 10);
        assertThat(MaskUtils.dice(a, a)).isEqualTo(1.0);
        assertThat(MaskUtils.dice(a, b)).isCloseTo(2.0 * 50 / 200, within(1e-9));
        assertThat(MaskUtils.iou(a, b)).isCloseTo(50.0 / 150, within(1e-9));
        assertThat(MaskUtils.dice(new boolean[4], new boolean[4])).isEqualTo(1.0);   // deux masques vides
    }

    @Test
    void componentsUseEightConnectivity() {
        boolean[] m = new boolean[25];
        m[0] = true; m[6] = true;           // diagonale : 1 composante en 8-connexité
        m[24] = true;                       // isolé
        assertThat(MaskUtils.components(m, 5, 5)).isEqualTo(2);
        assertThat(MaskUtils.area(m)).isEqualTo(3);
    }

    @Test
    void pngRoundTrip() {
        boolean[] m = square(16, 12, 3, 2, 5);
        boolean[] back = MaskUtils.decode(MaskUtils.toPng(m, 16, 12), 16, 12);
        assertThat(back).isEqualTo(m);
    }
}
