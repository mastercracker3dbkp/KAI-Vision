package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import java.io.IOException;
import java.time.Instant;
import java.util.ConcurrentModificationException;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.UUID;

/**
 * Transactional, human-in-the-loop annotation workspace. Nothing in this class
 * invokes YOLOX, Marqo, the training engine or the KAI/CSF control plane.
 * Calls are staged locally until the operator explicitly saves a NEW revision.
 */
public final class KAIVisualLearningAnnotationSession {
    private final KAIVisualLearningRepository repo;
    private final String imageId;
    private final String reviewer;
    private long baseRevision;
    private Sample source;
    private final LinkedHashMap<String, Box> boxes = new LinkedHashMap<>();
    private final LinkedHashMap<String, RegionProposal> proposals = new LinkedHashMap<>();
    private final LinkedHashMap<String, RegionDecision> stagedDecisions = new LinkedHashMap<>();
    private List<Category> categories = List.of();
    private Review review;
    private Split split;
    private boolean dirty;

    public KAIVisualLearningAnnotationSession(KAIVisualLearningRepository repo, String imageId,
                                              String reviewer) throws IOException {
        if (repo == null || imageId == null || reviewer == null || reviewer.isBlank() || reviewer.length() > 128)
            throw new IllegalArgumentException("Repository, image ID and reviewer required");
        this.repo = repo;
        this.imageId = imageId;
        this.reviewer = reviewer;
        reload();
    }

    public void reload() throws IOException {
        Snapshot snap = repo.current();
        Sample image = snap.samples().stream().filter(s -> s.id().equals(imageId)).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("Unknown image: " + imageId));
        repo.verifyAsset(image);
        source = image;
        baseRevision = snap.revision();
        categories = List.copyOf(snap.categories());
        boxes.clear();
        for (Box b : image.boxes()) boxes.put(b.id(), b);
        proposals.clear();
        for (RegionProposal p : snap.proposals()) if (p.imageId().equals(imageId)) proposals.put(p.id(), p);
        stagedDecisions.clear();
        review = image.review();
        split = image.split();
        dirty = false;
    }

    public long baseRevision() { return baseRevision; }
    public Sample image() { return source; }
    public List<Category> categories() { return categories; }
    public List<Box> boxes() { return List.copyOf(boxes.values()); }
    public List<RegionProposal> proposals() { return List.copyOf(proposals.values()); }
    public List<RegionDecision> decisions() { return List.copyOf(stagedDecisions.values()); }
    public Review review() { return review; }
    public Split split() { return split; }
    public boolean dirty() { return dirty; }

    private void assertClass(String categoryId) {
        if (categories.stream().noneMatch(c -> c.id().equals(categoryId)))
            throw new IllegalArgumentException("Select a registered category");
    }
    private void assertBox(Box box) {
        if (box.x() + box.width() > source.width() + 1e-7 ||
                box.y() + box.height() > source.height() + 1e-7)
            throw new IllegalArgumentException("Region outside photograph");
    }
    public String addBox(String categoryId, double x, double y, double width, double height) {
        assertClass(categoryId);
        Box b = new Box("manual-" + UUID.randomUUID(), categoryId, x, y, width, height);
        assertBox(b);
        boxes.put(b.id(), b);
        changed();
        return b.id();
    }
    public void editBox(String boxId, String categoryId, double x, double y, double width, double height) {
        if (!boxes.containsKey(boxId)) throw new IllegalArgumentException("Unknown box");
        assertClass(categoryId);
        Box b = new Box(boxId, categoryId, x, y, width, height);
        assertBox(b);
        boxes.put(boxId, b);
        for (RegionDecision d : List.copyOf(stagedDecisions.values())) {
            if (d.action().equals("ACCEPTED") && d.boxId().equals(boxId)) {
                stagedDecisions.put(d.id(), new RegionDecision(d.id(), d.originalProposal(), d.action(),
                        categoryId, boxId, d.reviewer(), d.reviewedAt()));
            }
        }
        changed();
    }
    public void deleteBox(String boxId) {
        if (boxes.remove(boxId) == null) throw new IllegalArgumentException("Unknown box");
        for (RegionDecision d : List.copyOf(stagedDecisions.values())) {
            if (d.action().equals("ACCEPTED") && d.boxId().equals(boxId)) {
                stagedDecisions.remove(d.id());
                proposals.put(d.originalProposal().id(), d.originalProposal());
            }
        }
        changed();
    }
    public String accept(String proposalId, String categoryId) {
        assertClass(categoryId); // Marqo SKU is never silently treated as a training class.
        RegionProposal p = proposals.get(proposalId);
        if (p == null) throw new IllegalArgumentException("Select an unresolved proposal");
        String boxId = "accepted-" + UUID.randomUUID();
        Box newBox = new Box(boxId, categoryId, p.x(), p.y(), p.width(), p.height());
        assertBox(newBox);
        boxes.put(boxId, newBox);
        stageDecision(p, "ACCEPTED", categoryId, boxId);
        return boxId;
    }
    public void reject(String proposalId) {
        RegionProposal p = proposals.get(proposalId);
        if (p == null) throw new IllegalArgumentException("Select an unresolved proposal");
        stageDecision(p, "REJECTED", "", "");
    }
    private void stageDecision(RegionProposal p, String action, String categoryId, String boxId) {
        RegionDecision d = new RegionDecision("review-" + UUID.randomUUID(), p, action,
                categoryId, boxId, reviewer, Instant.now());
        stagedDecisions.put(d.id(), d);
        proposals.remove(p.id());
        changed();
    }
    private void changed() {
        dirty = true;
        if (review == Review.APPROVED) review = Review.DRAFT;
    }
    public void setSplit(Split next) {
        if (next == null) throw new IllegalArgumentException("Dataset partition required");
        if ((next == Split.TEST || next == Split.VALIDATION) && !proposals.isEmpty())
            throw new IllegalStateException("Resolve training proposals before moving image to holdout");
        split = next;
        dirty = true;
    }
    public void setReview(Review next) {
        if (next == null) throw new IllegalArgumentException("Review state required");
        if (next == Review.APPROVED) {
            if (!proposals.isEmpty()) throw new IllegalStateException("Resolve all proposals before approval");
            if (boxes.isEmpty()) throw new IllegalStateException("Cannot approve an empty annotation set");
        }
        review = next;
        dirty = true;
    }
    /** Validate revision before writing; repository Editor checks again under its exclusive file lock. */
    public Snapshot save() throws IOException {
        if (!dirty) return repo.current();
        if (repo.current().revision() != baseRevision)
            throw new ConcurrentModificationException("Dataset changed externally. Reload and review the changes.");
        KAIVisualLearningRepository.Editor editor = repo.edit();
        // Preserve all other images, categories, scene provenance and links.
        for (Box b : source.boxes()) if (!boxes.containsKey(b.id())) editor.removeBox(imageId, b.id());
        for (Box b : boxes.values()) {
            Box old = source.boxes().stream().filter(v -> v.id().equals(b.id())).findFirst().orElse(null);
            if (!b.equals(old)) editor.putBox(imageId, b);
        }
        for (RegionDecision d : stagedDecisions.values()) editor.putRegionDecision(d);
        editor.setSplit(imageId, split);
        editor.setReview(imageId, review);
        Snapshot committed = editor.commit();
        reload();
        return committed;
    }
}
