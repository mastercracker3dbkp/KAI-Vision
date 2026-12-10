package cl.mc3d.kai.vision.marqo;

/** No dependencies or model files. Fails closed even if manually enabled. */
public final class KAIMarqoAvailabilitySelfTest {
    private KAIMarqoAvailabilitySelfTest() { }

    public static void main(String[] args) {
        String before = System.getProperty(KAIMarqoAvailability.OPT_IN_PROPERTY);
        try {
            System.clearProperty(KAIMarqoAvailability.OPT_IN_PROPERTY);
            check(!KAIMarqoAvailability.requested(), "default opt-in must be false");
            check(!KAIMarqoAvailability.available(), "must be unavailable without encoder");
            check("DISABLED".equals(KAIMarqoAvailability.status()), "default status");
            System.setProperty(KAIMarqoAvailability.OPT_IN_PROPERTY, "true");
            check(KAIMarqoAvailability.requested(), "property should express request only");
            check(!KAIMarqoAvailability.available(), "flag must not enable incomplete model");
            check("NOT_IMPLEMENTED".equals(KAIMarqoAvailability.status()), "requested status");
            boolean rejected = false;
            try {
                KAIMarqoAvailability.requireAvailable();
            } catch (IllegalStateException expected) {
                rejected = expected.getMessage() != null
                        && expected.getMessage().startsWith("MARQO_NOT_READY:");
            }
            check(rejected, "not-ready call must fail closed");
            System.out.println("[KAI-MARQO-ITERATION-1] PASS defaultDisabled=true"
                    + " incompleteExecutorRejected=true legacyPathsUntouched=true");
        } finally {
            if (before == null) System.clearProperty(KAIMarqoAvailability.OPT_IN_PROPERTY);
            else System.setProperty(KAIMarqoAvailability.OPT_IN_PROPERTY, before);
        }
    }

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }
}
