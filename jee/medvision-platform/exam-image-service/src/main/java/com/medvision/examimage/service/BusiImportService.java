package com.medvision.examimage.service;

import com.medvision.common.storage.MaskUtils;

import com.medvision.common.web.ApiException;
import com.medvision.examimage.dto.Dtos.ImportError;
import com.medvision.examimage.dto.Dtos.ImportReport;
import com.medvision.examimage.entity.ExamSource;
import com.medvision.examimage.entity.ReferenceCategory;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.io.ByteArrayInputStream;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * UC3 : import d'une archive au format BUSI (dossiers benign/malignant/normal, masques *_mask*.png).
 * Mêmes règles que le notebook : fusion des masques multiples, cohérence lésion <=> classe non normale.
 * Une transaction par image : un fichier défectueux n'annule pas les autres.
 */
@Service
public class BusiImportService {
    private static final Map<String, ReferenceCategory> FOLDERS = Map.of(
            "benign", ReferenceCategory.BENIGN, "malignant", ReferenceCategory.MALIGNANT, "normal", ReferenceCategory.NORMAL);
    private final ExamService exams;
    private final TransactionTemplate tx;

    public BusiImportService(ExamService exams, PlatformTransactionManager tm) {
        this.exams = exams;
        this.tx = new TransactionTemplate(tm);
    }

    record Item(ReferenceCategory category, String name, byte[] image, List<byte[]> masks) {
    }

    public ImportReport importZip(byte[] zip, boolean autoSegment, String user) {
        Map<String, Item> items = new TreeMap<>();
        Map<String, List<byte[]>> masks = new TreeMap<>();
        try (ZipInputStream in = new ZipInputStream(new ByteArrayInputStream(zip))) {
            ZipEntry e;
            while ((e = in.getNextEntry()) != null) {
                if (e.isDirectory() || e.getName().contains("__MACOSX")) continue;
                String[] parts = e.getName().replace('\\', '/').split("/");
                if (parts.length < 2) continue;
                ReferenceCategory cat = FOLDERS.get(parts[parts.length - 2].toLowerCase(Locale.ROOT));
                String file = parts[parts.length - 1];
                String lower = file.toLowerCase(Locale.ROOT);
                if (cat == null || !(lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".jpeg"))) continue;
                String stem = file.substring(0, file.lastIndexOf('.'));
                byte[] data = in.readAllBytes();
                if (stem.contains("_mask")) {
                    masks.computeIfAbsent(cat + "/" + stem.substring(0, stem.indexOf("_mask")), k -> new ArrayList<>()).add(data);
                } else {
                    items.put(cat + "/" + stem, new Item(cat, file, data, new ArrayList<>()));
                }
            }
        } catch (Exception ex) {
            throw ApiException.badRequest("invalid-archive", "Archive ZIP illisible");
        }
        masks.forEach((k, v) -> { if (items.containsKey(k)) items.get(k).masks().addAll(v); });
        List<UUID> ids = new ArrayList<>();
        List<ImportError> errors = new ArrayList<>();
        int pseudo = 1;
        for (Item it : items.values()) {
            try {
                BufferedImage img = ImageValidator.read(it.image());
                int w = img.getWidth(), h = img.getHeight();
                boolean[] merged = new boolean[w * h];
                for (byte[] m : it.masks()) {
                    boolean[] b = MaskUtils.binarize(ImageValidator.read(m), w, h);
                    for (int i = 0; i < b.length; i++) merged[i] |= b[i];
                }
                int area = MaskUtils.area(merged);
                if ((area > 0) != (it.category() != ReferenceCategory.NORMAL)) {
                    errors.add(new ImportError(it.name(), area == 0 ? "masque vide pour une lésion" : "masque positif dans la classe normale"));
                    continue;
                }
                var ref = new ExamService.ReferenceMaskData(MaskUtils.toPng(merged, w, h), (double) area / merged.length,
                        MaskUtils.components(merged, w, h));
                String code = "P-%06d".formatted(pseudo++);
                UUID id = tx.execute(s -> exams.createInternal(it.image(), code, it.category(), null, ExamSource.BUSI_IMPORT,
                        autoSegment, user, ref).getId());
                ids.add(id);
            } catch (ApiException ex) {
                errors.add(new ImportError(it.name(), ex.getMessage()));
            }
        }
        return new ImportReport(ids.size(), errors.size(), ids, errors);
    }
}
