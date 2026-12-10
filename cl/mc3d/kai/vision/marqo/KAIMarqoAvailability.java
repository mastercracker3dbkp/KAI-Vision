package cl.mc3d.kai.vision.marqo;

/**
 * Marqo Ecommerce B capability boundary, iteration 1.
 *
 * <p>Deliberately disconnected from all existing image/OCR/re-ID paths.
 * Merely setting the opt-in property cannot advertise a working model until
 * the real weight loader, encoder and parity tests are certified.  Cameras
 * have no execution or decision authority; future inference is server side.</p>
 */
public final class KAIMarqoAvailability {
    public static final String OPT_IN_PROPERTY = "kai.vision.marqo.enabled";
    public static final String CAPABILITY_ID = "VISION_PRODUCT_EMBEDDING_MARQO_ECOMMERCE_B";

    private KAIMarqoAvailability() { }

    /** Configuration intent only; must not be mistaken for operational readiness. */
    public static boolean requested() {
        return Boolean.parseBoolean(System.getProperty(OPT_IN_PROPERTY, "false"));
    }

    /** Iteration 1 has no registered executor, so readiness always fails closed. */
    public static boolean available() { return false; }

    public static String status() {
        return requested() ? "NOT_IMPLEMENTED" : "DISABLED";
    }

    public static void requireAvailable() {
        throw new IllegalStateException("MARQO_NOT_READY: no server-side weight loader/encoder "
                + "has been certified; existing Vision pipelines remain unchanged");
    }
}
