package cl.mc3d.kai.ocr;

/**
 * Semantic OCR profiles. Backends must remain general-purpose; a profile only
 * supplies hints to consumers and must not hard-code one application domain.
 */
public enum KAIOcrProfile {
    GENERAL,
    DOCUMENT,
    SCREEN,
    NUMERIC,
    LICENSE_PLATE
}
