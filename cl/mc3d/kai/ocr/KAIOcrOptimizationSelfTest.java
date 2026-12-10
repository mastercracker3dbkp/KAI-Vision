package cl.mc3d.kai.ocr;

/** V6.32.0 focused tests for adaptive Paddle detector sizing. */
public final class KAIOcrOptimizationSelfTest {
    private KAIOcrOptimizationSelfTest() { }
    public static void main(String[] args) {
        int[] landscape = KAIPaddleOcrBackend.detectorInputSize(1920,1080,960,960,32,true,false);
        require(landscape[0] == 960 && landscape[1] == 544, "landscape=" + landscape[0] + "x" + landscape[1]);
        int[] portrait = KAIPaddleOcrBackend.detectorInputSize(1080,1920,960,960,32,true,false);
        require(portrait[0] == 544 && portrait[1] == 960, "portrait=" + portrait[0] + "x" + portrait[1]);
        int[] small = KAIPaddleOcrBackend.detectorInputSize(640,480,960,960,32,true,false);
        require(small[0] == 640 && small[1] == 480, "small=" + small[0] + "x" + small[1]);
        int[] legacy = KAIPaddleOcrBackend.detectorInputSize(1920,1080,960,960,32,false,false);
        require(legacy[0] == 960 && legacy[1] == 960, "legacy=" + legacy[0] + "x" + legacy[1]);
        System.out.println("[KAI-OCR-OPT-SELFTEST] PASS landscape=960x544 portrait=544x960 small=640x480 legacy=960x960 build=" + KAIPaddleOcrBackend.BUILD);
    }
    private static void require(boolean ok, String message) { if (!ok) throw new AssertionError(message); }
}
