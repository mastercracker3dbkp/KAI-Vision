# KAI-Vision v6.32.22 — Contorno de una pieza en Java puro

**Base:** la entrega anterior. Su `src/README.md` no tenía número de versión. El export de entrenamiento multiclasse sigue en V6.32.21. **KAI y KAI-Engine:** sin cambios.

- Clases nuevas. Ningún Java existente se modificó.
  - `cl.mc3d.kai.vision.KAIVisionContour` obtiene el borde de la pieza oscura y lo pasa a milímetros. El centro de la foto es el haz más el desplazamiento de la cámara. El eje Y de la imagen baja hacia −Y de la máquina.
  - `cl.mc3d.kai.vision.KAIVisionContourSelfTest` comprueba un rectángulo, un codo que no se vuelve caja, la escala y una foto blanca.
- YOLO, YOLOX, Marqo, Haar, OCR y el resto de las clases quedan iguales.
- Prueba, sin modelos: `java cl.mc3d.kai.vision.KAIVisionContourSelfTest`.

---

# KAI-Vision — Local Task Builder / ejecución sin proxy

Los wrappers de YOLO/YOLOX y SFace omiten el servidor TCP/IPC en `KAIStandaloneTestScope`, y fallan si otro proceso es propietario del modelo. Se agrega `KAISharedVehicleDetector.localReady()` para reabrir handles después de su expulsión. Fuera del ámbito local se conserva la delegación existente.

---

