package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.marqo.KAIMarqoSkuCatalog;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.ConcurrentModificationException;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Iteration 7/18: stage bounded general-object / YOLOX / Marqo suggestions
 * as REVIEWABLE proposals in the existing versioned learning repository.
 *
 * Even a high-scoring MATCH_CANDIDATE is NOT an approved label, not a known
 * model/brand and NOT an instruction to train or change detector weights.
 * Unknown objects retain the reserved class id -1; no fake YOLOX class is used.
 * Only the dedicated KAI_GENERAL_REGION_V1 detector ID may persist -1.
 */
public final class KAIVisualLearningGeneralAnnotationPreparer {
    public static final String DETECTOR_ID = "KAI_GENERAL_REGION_V1";
    public record Policy(int maxRegions, int minSidePixels, double minKnownConfidence,
                         double minUnknownEvidence) {
        public Policy {
            if (maxRegions < 1 || maxRegions > 128 || minSidePixels < 2 || minSidePixels > 1024 ||
                    !unit(minKnownConfidence) || !unit(minUnknownEvidence))
                throw new IllegalArgumentException("GENERAL_ANNOTATION_INVALID_POLICY");
        }
        public static Policy defaults() { return new Policy(64, 12, 0.25, 0.25); }
    }
    public record Report(long revision, String imageId, int regionInputs, int staged,
                         int skipped, int alreadyReviewed, boolean newRevision,
                         String catalogSha256, long catalogVersion,
                         List<KAIVisualLearningRepository.RegionProposal> pending) {
        public Report { pending = List.copyOf(pending); }
        public boolean annotationsApproved() { return false; }
        public boolean trainedWeights() { return false; }
    }

    private final KAIVisualLearningRepository repository;
    private final Policy policy;
    public KAIVisualLearningGeneralAnnotationPreparer(KAIVisualLearningRepository repository) {
        this(repository, Policy.defaults());
    }
    public KAIVisualLearningGeneralAnnotationPreparer(KAIVisualLearningRepository repository,
                                                       Policy policy) {
        this.repository = Objects.requireNonNull(repository, "repository");
        this.policy = Objects.requireNonNull(policy, "policy");
    }

    /**
     * The region selection and retrieval batch must come from the SAME frame.
     * This API re-verifies immutable image bytes and geometry but cannot prove
     * the caller used that frame to generate the advisory data; a human must
     * explicitly review before annotations enter the training corpus.
     *
     * The exact on-disk .kaimsku SHA-256 and the Marqo model checkpoint SHA-256
     * are pinned to each proposal. No source catalog is written.
     */
    public Report prepare(String imageId,
             KAIVisualLearningGeneralRegionSelector.Report selection,
             KAIVisualLearningGeneralMarqoCandidates.Batch batch,
             Path catalogFile) throws IOException {
        Objects.requireNonNull(selection,"selection");
        Objects.requireNonNull(batch,"batch");
        Objects.requireNonNull(catalogFile,"catalogFile");
        Path catalog = catalogFile.toAbsolutePath().normalize();
        if (!Files.isRegularFile(catalog, LinkOption.NOFOLLOW_LINKS))
            throw new IOException("GENERAL_ANNOTATION_CATALOG_MISSING");
        String catalogSha = KAIMarqoSkuCatalog.fingerprintOfWeights(catalog);
        if (batch.checkpointSha256() == null ||
                !batch.checkpointSha256().matches("[0-9a-f]{64}") || batch.catalogVersion() < 0 ||
                batch.finalIdentityDecision() || batch.annotationsCreated() || batch.weightsUpdated())
            throw new IllegalArgumentException("GENERAL_ANNOTATION_UNTRUSTED_BATCH");
        // Verify the persisted catalog still belongs to the *exact* embedding
        // checkpoint/version of the retrieval batch. A snapshot SHA alone does
        // not prove that the caller used the right Marqo index.
        KAIMarqoSkuCatalog pinned = KAIMarqoSkuCatalog.open(catalog, batch.checkpointSha256());
        if (pinned.version() != batch.catalogVersion())
            throw new IOException("GENERAL_ANNOTATION_STALE_CATALOG_VERSION");
        var before = repository.current();
        var sample = before.samples().stream().filter(s->s.id().equals(imageId)).findFirst()
                .orElseThrow(()->new IllegalArgumentException("GENERAL_ANNOTATION_IMAGE_MISSING"));
        if (sample.review() == KAIVisualLearningRepository.Review.APPROVED ||
                sample.split() == KAIVisualLearningRepository.Split.VALIDATION ||
                sample.split() == KAIVisualLearningRepository.Split.TEST)
            throw new IllegalStateException("GENERAL_ANNOTATION_HOLDOUT_OR_APPROVED");
        repository.verifyAsset(sample);
        List<KAIVisualLearningGeneralRegionFusion.Region> regions = selection.regions();
        var suggestions = batch.suggestions();
        if (regions.size() != suggestions.size() || regions.size() > policy.maxRegions() ||
                regions.size() > 0 && selection.knownPreserved() > regions.size())
            throw new IllegalArgumentException("GENERAL_ANNOTATION_SELECTION_BATCH_MISMATCH");
        var reviewed = new HashSet<String>();
        for (var d:before.decisions()) reviewed.add(d.originalProposal().id());
        List<KAIVisualLearningRepository.RegionProposal> desired=new ArrayList<>();
        int skipped=0, alreadyReviewed=0;
        for (int i=0;i<regions.size();i++) {
            var r=regions.get(i);
            var s=suggestions.get(i);
            if (!r.equals(s.region()) || s.catalogVersion()!=batch.catalogVersion() ||
                    !validRegion(r,sample.width(),sample.height()))
                throw new IllegalArgumentException("GENERAL_ANNOTATION_REGION_OR_VERSION_MISMATCH");
            if (r.width()<policy.minSidePixels() || r.height()<policy.minSidePixels() ||
                    r.evidence() < (r.origin()==KAIVisualLearningGeneralRegionFusion.Origin.YOLOX_KNOWN
                            ? policy.minKnownConfidence() : policy.minUnknownEvidence()) ||
                    s.state()==KAIVisualLearningGeneralMarqoCandidates.State.SKIPPED_TOO_SMALL) {
                skipped++;continue;
            }
            String status=switch(s.state()) {
                case MATCH_CANDIDATE -> "MATCH_CANDIDATE";
                case AMBIGUOUS -> "AMBIGUOUS";
                case UNKNOWN -> "UNKNOWN";
                case ERROR -> "ERROR";
                case SKIPPED_TOO_SMALL -> "NOT_APPLICABLE";
            };
            String sku="", ref="";
            double cosine=0;
            if (status.equals("MATCH_CANDIDATE")) {
                if (s.candidates().isEmpty()) throw new IllegalArgumentException("GENERAL_ANNOTATION_EMPTY_MATCH");
                var candidate=s.candidates().get(0);
                sku=candidate.sku();ref=candidate.sampleId();cosine=candidate.cosine();
                if (sku == null || sku.isEmpty() || ref == null || ref.isEmpty() ||
                        !Double.isFinite(cosine) || cosine < -1 || cosine > 1 ||
                        pinned.referencesForSku(sku).stream().noneMatch(entry -> entry.sampleId().equals(candidate.sampleId())))
                    throw new IllegalArgumentException("GENERAL_ANNOTATION_INVALID_MATCH");
            }
            String key=imageId+"|"+sample.sha256()+"|"+DETECTOR_ID+"|"+r.classId()+"|"+r.evidence()+"|"+
                    r.x()+"|"+r.y()+"|"+r.width()+"|"+r.height()+"|"+status+"|"+sku+"|"+ref+
                    "|"+cosine+"|"+catalogSha+"|"+batch.catalogVersion()+"|"+batch.checkpointSha256();
            String id="gen7-"+digest(key).substring(0,40);
            if (reviewed.contains(id)) {alreadyReviewed++;continue;}
            // For unknown region the detectorClassId MUST stay -1 (no fabricated class).
            desired.add(new KAIVisualLearningRepository.RegionProposal(id,imageId,sample.sha256(),
                    DETECTOR_ID,r.classId(),r.evidence(),r.x(),r.y(),r.width(),r.height(),
                    status,sku,ref,cosine,batch.checkpointSha256(),catalogSha,
                    batch.catalogVersion(),s.encodingRoute()));
        }
        desired.sort(Comparator.comparing(KAIVisualLearningRepository.RegionProposal::id));
        List<KAIVisualLearningRepository.RegionProposal> prior=before.proposals().stream()
                .filter(p->p.imageId().equals(imageId) && p.detectorId().equals(DETECTOR_ID))
                .sorted(Comparator.comparing(KAIVisualLearningRepository.RegionProposal::id)).toList();
        ensureCatalogUnchanged(catalog,catalogSha);
        if (KAIMarqoSkuCatalog.open(catalog,batch.checkpointSha256()).version()!=batch.catalogVersion())
            throw new IOException("GENERAL_ANNOTATION_STALE_CATALOG_VERSION");
        repository.verifyAsset(sample);
        if (prior.equals(desired))
            return new Report(before.revision(),imageId,regions.size(),desired.size(),skipped,
                    alreadyReviewed,false,catalogSha,batch.catalogVersion(),desired);
        var editor=repository.edit();
        if (editor.baseRevision()!=before.revision())
            throw new ConcurrentModificationException("GENERAL_ANNOTATION_DATASET_CHANGED");
        editor.replaceRegionProposalsForDetector(imageId,DETECTOR_ID,desired);
        ensureCatalogUnchanged(catalog,catalogSha);
        repository.verifyAsset(sample);
        var after=editor.commit();
        return new Report(after.revision(),imageId,regions.size(),desired.size(),skipped,
                alreadyReviewed,true,catalogSha,batch.catalogVersion(),desired);
    }
    private static void ensureCatalogUnchanged(Path file,String expected) throws IOException {
        if (!Files.isRegularFile(file,LinkOption.NOFOLLOW_LINKS) ||
                !KAIMarqoSkuCatalog.fingerprintOfWeights(file).equals(expected))
            throw new IOException("GENERAL_ANNOTATION_CATALOG_CHANGED");
    }
    private static boolean validRegion(KAIVisualLearningGeneralRegionFusion.Region r,int width,int height) {
        return r.x()>=0 && r.y()>=0 && (long)r.x()+r.width()<=width &&
                (long)r.y()+r.height()<=height;
    }
    private static boolean unit(double x) {return Double.isFinite(x)&&x>=0&&x<=1;}
    private static String digest(String input) {
        try {
            byte[] bytes=MessageDigest.getInstance("SHA-256").digest(input.getBytes(StandardCharsets.UTF_8));
            StringBuilder b=new StringBuilder(bytes.length*2);
            for(byte n:bytes)b.append(Character.forDigit((n >>> 4)&15,16)).append(Character.forDigit(n&15,16));
            return b.toString();
        } catch(NoSuchAlgorithmException ex){throw new AssertionError(ex);}
    }
}
