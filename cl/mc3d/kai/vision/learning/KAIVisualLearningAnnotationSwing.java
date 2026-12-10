package cl.mc3d.kai.vision.learning;

import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.*;
import cl.mc3d.kai.vision.learning.KAIVisualLearningRepository.Box;
import javax.imageio.ImageIO;
import javax.swing.*;
import javax.swing.event.ListSelectionEvent;
import javax.swing.table.DefaultTableModel;
import java.awt.*;
import java.awt.event.*;
import java.awt.geom.Rectangle2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

/**
 * Standalone, embeddable Swing operator workspace for supervised object boxes.
 * The panel has no CSF, KAI Grid, detector runtime, Marqo runtime or JavaFX dependencies.
 * Can be embedded in KAILlamaTestMain in a subsequent integration, or launched now.
 */
public final class KAIVisualLearningAnnotationSwing extends JPanel {
    private final KAIVisualLearningRepository repository;
    private final String reviewer;
    private final DefaultListModel<Sample> photoModel = new DefaultListModel<>();
    private final JList<Sample> photoList = new JList<>(photoModel);
    private final DefaultTableModel regionModel = new DefaultTableModel(
            new Object[]{"Tipo", "ID", "Categoría / SKU", "Confianza", "Estado"}, 0) {
        @Override public boolean isCellEditable(int row, int column) { return false; }
    };
    private final JTable regionTable = new JTable(regionModel);
    private final JComboBox<CategoryChoice> category = new JComboBox<>();
    private final JComboBox<Split> splitChoice = new JComboBox<>(Split.values());
    private final JLabel message = new JLabel("Abra un repositorio de aprendizaje visual");
    private final JSpinner zoom = new JSpinner(new SpinnerNumberModel(100, 25, 400, 25));
    private final PictureCanvas canvas = new PictureCanvas();
    private final JScrollPane pictureScroll = new JScrollPane(canvas);
    private final List<RowRef> rows = new ArrayList<>();
    private KAIVisualLearningAnnotationSession session;
    private BufferedImage photograph;
    private String selectionId;
    private boolean selectLock;
    private boolean drawing;

    private record CategoryChoice(String id, String name) {
        @Override public String toString() { return name + " [" + id + "]"; }
    }
    private record RowRef(boolean proposal, String id) {}

    public KAIVisualLearningAnnotationSwing(KAIVisualLearningRepository repository, String reviewer)
            throws IOException {
        super(new BorderLayout(6, 6));
        if (repository == null || reviewer == null || reviewer.isBlank())
            throw new IllegalArgumentException("Repository and reviewer required");
        this.repository = repository;
        this.reviewer = reviewer;
        build();
        refreshPhotos(null);
    }

    private void build() {
        setBorder(BorderFactory.createEmptyBorder(8, 8, 8, 8));
        JToolBar toolbar = new JToolBar();
        toolbar.setFloatable(false);
        addButton(toolbar, "Importar foto", () -> importPhoto());
        addButton(toolbar, "Nueva categoría", () -> createCategory());
        toolbar.addSeparator();
        addButton(toolbar, "Agregar caja", () -> {
            needImage();
            drawing = true;
            canvas.setCursor(Cursor.getPredefinedCursor(Cursor.CROSSHAIR_CURSOR));
            info("Arrastre sobre la fotografía para dibujar una caja con la categoría seleccionada");
        });
        addButton(toolbar, "Aceptar propuesta", this::acceptProposal);
        addButton(toolbar, "Rechazar propuesta", this::rejectProposal);
        addButton(toolbar, "Editar caja / clase", this::editBoxPrecisely);
        addButton(toolbar, "Eliminar caja", this::deleteBox);
        addButton(toolbar, "Ver auditoría", this::showReviewHistory);
        toolbar.addSeparator();
        // Keep controls reachable even when window width is narrow.
        addButton(toolbar, "Guardar borrador", () -> persist(Review.DRAFT));
        addButton(toolbar, "En revisión", () -> persist(Review.IN_REVIEW));
        addButton(toolbar, "Aprobar imagen", () -> persist(Review.APPROVED));
        addButton(toolbar, "Rechazar imagen", () -> persist(Review.REJECTED));
        addButton(toolbar, "Recargar", this::reload);

        JPanel north = new JPanel(new BorderLayout(4, 4));
        JScrollPane toolbarScroll = new JScrollPane(toolbar,
                ScrollPaneConstants.VERTICAL_SCROLLBAR_NEVER,
                ScrollPaneConstants.HORIZONTAL_SCROLLBAR_AS_NEEDED);
        toolbarScroll.setBorder(null);
        toolbarScroll.setPreferredSize(new Dimension(1000, 43));
        north.add(toolbarScroll, BorderLayout.NORTH);
        JPanel options = new JPanel(new FlowLayout(FlowLayout.LEFT, 8, 2));
        options.add(new JLabel("Categoría supervisada:"));
        category.setPreferredSize(new Dimension(190, 25));
        options.add(category);
        options.add(new JLabel("Conjunto:"));
        options.add(splitChoice);
        JButton setSplit = new JButton("Asignar partición");
        setSplit.addActionListener(e -> runSafe(() -> {
            needImage();
            session.setSplit((Split) splitChoice.getSelectedItem());
            refreshRegions();
        }));
        options.add(setSplit);
        options.add(new JLabel("Zoom:"));
        options.add(zoom);
        zoom.addChangeListener(e -> canvas.resizePicture());
        options.add(new JLabel("Las propuestas NO son anotaciones aprobadas"));
        north.add(options, BorderLayout.SOUTH);
        add(north, BorderLayout.NORTH);

        photoList.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);
        photoList.setCellRenderer((list, value, idx, selected, focus) -> {
            JLabel c = new JLabel(value.id() + "  [" + value.review() + "]");
            c.setOpaque(true);
            c.setBackground(selected ? list.getSelectionBackground() : list.getBackground());
            c.setForeground(selected ? list.getSelectionForeground() : list.getForeground());
            c.setBorder(BorderFactory.createEmptyBorder(5,5,5,5));
            return c;
        });
        photoList.addListSelectionListener(e -> {
            if (!e.getValueIsAdjusting() && !selectLock) selectPhoto();
        });
        regionTable.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);
        regionTable.setAutoCreateRowSorter(false);
        regionTable.getSelectionModel().addListSelectionListener(this::selectFromTable);
        JScrollPane tableScroll = new JScrollPane(regionTable);
        tableScroll.setPreferredSize(new Dimension(700, 150));
        JSplitPane vertical = new JSplitPane(JSplitPane.VERTICAL_SPLIT, pictureScroll, tableScroll);
        vertical.setResizeWeight(0.76);
        JSplitPane horizontal = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT,
                new JScrollPane(photoList), vertical);
        horizontal.setResizeWeight(0.18);
        horizontal.setDividerLocation(240);
        add(horizontal, BorderLayout.CENTER);
        add(message, BorderLayout.SOUTH);
        canvas.setBackground(new Color(45,45,45));
        message.setBorder(BorderFactory.createEmptyBorder(5,5,5,5));
        setPreferredSize(new Dimension(1200,780));
    }

    private void addButton(JToolBar bar, String text, Runnable action) {
        JButton b = new JButton(text);
        b.setFocusable(false);
        b.addActionListener(e -> runSafe(action));
        bar.add(b);
    }
    private void runSafe(Runnable action) {
        try { action.run(); } catch (RuntimeException ex) { error(ex); }
    }
    private void error(Exception ex) {
        JOptionPane.showMessageDialog(this, ex.getMessage(), "KAI-Vision: operación rechazada",
                JOptionPane.ERROR_MESSAGE);
    }
    private void info(String text) { message.setText(text); }
    private void needImage() {
        if (session == null) throw new IllegalStateException("Seleccione una fotografía del repositorio");
    }
    private String selectedCategory() {
        CategoryChoice choice = (CategoryChoice) category.getSelectedItem();
        if (choice == null) throw new IllegalStateException("Registre y seleccione una categoría antes de editar");
        return choice.id();
    }
    private boolean okayToDiscard() {
        return session == null || !session.dirty() || JOptionPane.showConfirmDialog(this,
                "Hay cambios sin guardar. ¿Descartarlos?", "Cambios pendientes",
                JOptionPane.YES_NO_OPTION, JOptionPane.WARNING_MESSAGE) == JOptionPane.YES_OPTION;
    }
    public boolean hasUnsavedChanges() { return session != null && session.dirty(); }

    private void refreshPhotos(String selectId) throws IOException {
        Snapshot snap = repository.current();
        selectLock = true;
        try {
            photoModel.clear();
            for (Sample sample : snap.samples()) photoModel.addElement(sample);
            if (selectId != null) {
                for (int i = 0; i < photoModel.size(); i++) {
                    if (photoModel.get(i).id().equals(selectId)) {
                        photoList.setSelectedIndex(i);
                        break;
                    }
                }
            }
        } finally { selectLock = false; }
        if (selectId != null && photoList.getSelectedValue() != null) openPhoto(photoList.getSelectedValue());
        else if (photoModel.isEmpty()) {
            session = null;
            photograph = null;
            canvas.resizePicture();
            info("Repositorio vacío: importe una foto y registre al menos una categoría");
        }
    }
    /** Public integration point for KAI's existing Swing testing console. EDT only. */
    public void selectImage(String sampleId) throws IOException {
        if (!SwingUtilities.isEventDispatchThread())
            throw new IllegalStateException("Swing annotation editor must run on the EDT");
        if (hasUnsavedChanges())
            throw new IllegalStateException("Save/discard changes before switching images");
        refreshPhotos(sampleId);
    }
    private void selectPhoto() {
        Sample selected = photoList.getSelectedValue();
        if (selected == null) return;
        if (!okayToDiscard()) {
            selectLock = true;
            try {
                if (session != null) for (int i = 0; i < photoModel.size(); i++)
                    if (photoModel.get(i).id().equals(session.image().id())) photoList.setSelectedIndex(i);
            } finally { selectLock = false; }
            return;
        }
        try { openPhoto(selected); } catch (Exception ex) { error(ex); }
    }
    private void openPhoto(Sample chosen) throws IOException {
        KAIVisualLearningAnnotationSession staged = new KAIVisualLearningAnnotationSession(repository,
                chosen.id(), reviewer);
        BufferedImage loaded = ImageIO.read(repository.assetPath(staged.image()).toFile());
        if (loaded == null || loaded.getWidth() != chosen.width() || loaded.getHeight() != chosen.height())
            throw new IOException("Los píxeles no coinciden con el manifiesto");
        session = staged;
        photograph = loaded;
        selectionId = null;
        drawing = false;
        canvas.setCursor(Cursor.getDefaultCursor());
        category.removeAllItems();
        for (Category c : session.categories()) category.addItem(new CategoryChoice(c.id(), c.name()));
        splitChoice.setSelectedItem(session.split());
        zoom.setValue(100);
        canvas.resizePicture();
        pictureScroll.getViewport().setViewPosition(new Point(0,0));
        refreshRegions();
    }

    private void refreshRegions() {
        regionModel.setRowCount(0);
        rows.clear();
        if (session == null) return;
        for (Box b : session.boxes()) {
            rows.add(new RowRef(false,b.id()));
            regionModel.addRow(new Object[]{"Caja", b.id(), b.categoryId(), "—", "Anotación humana"});
        }
        for (RegionProposal p : session.proposals()) {
            rows.add(new RowRef(true,p.id()));
            regionModel.addRow(new Object[]{"YOLOX",p.id(),
                    "clase " + p.detectorClassId() + (p.sku().isEmpty()?"":" / SKU " + p.sku()),
                    String.format(java.util.Locale.ROOT,"%.3f",p.detectorConfidence()),p.matchStatus()});
        }
        if (selectionId != null) {
            for (int i = 0; i < rows.size(); i++) if (rows.get(i).id().equals(selectionId)) {
                regionTable.getSelectionModel().setSelectionInterval(i,i);
                break;
            }
        }
        canvas.repaint();
        info(session.image().id() + " | revisión " + session.baseRevision()
                + " | " + session.review() + " | cajas=" + session.boxes().size()
                + " | propuestas pendientes=" + session.proposals().size()
                + " | decisiones nuevas=" + session.decisions().size()
                + (session.dirty()?" | SIN GUARDAR":""));
    }
    private void selectFromTable(ListSelectionEvent e) {
        if (e.getValueIsAdjusting()) return;
        int idx = regionTable.getSelectedRow();
        if (idx >= 0 && idx < rows.size()) selectionId = rows.get(idx).id();
        canvas.repaint();
    }
    private void selectOnCanvas(String id) {
        selectionId = id;
        regionTable.clearSelection();
        if (id != null) for (int i = 0; i < rows.size(); i++)
            if (rows.get(i).id().equals(id)) regionTable.getSelectionModel().setSelectionInterval(i,i);
        canvas.repaint();
    }
    private boolean selectedIsProposal() {
        return session != null && session.proposals().stream().anyMatch(p -> p.id().equals(selectionId));
    }
    private void acceptProposal() {
        needImage();
        if (!selectedIsProposal()) throw new IllegalStateException("Seleccione una propuesta naranja");
        RegionProposal p = session.proposals().stream().filter(q -> q.id().equals(selectionId)).findFirst().orElseThrow();
        String classId = selectedCategory();
        int confirm = JOptionPane.showConfirmDialog(this,
                "¿Aceptar esta región como '" + classId + "'?\nSKU sugerido: " +
                (p.sku().isEmpty()?"(sin SKU)":p.sku()) + "\nLa categoría es responsabilidad del operador.",
                "Anotación supervisada",JOptionPane.YES_NO_OPTION);
        if (confirm != JOptionPane.YES_OPTION) return;
        String boxId = session.accept(p.id(),classId);
        selectionId = boxId;
        refreshRegions();
    }
    private void rejectProposal() {
        needImage();
        if (!selectedIsProposal()) throw new IllegalStateException("Seleccione una propuesta naranja");
        String id = selectionId;
        if (JOptionPane.showConfirmDialog(this,"Descartar la región sugerida " + id + "?",
                "Revisión",JOptionPane.YES_NO_OPTION) != JOptionPane.YES_OPTION) return;
        session.reject(id);
        selectionId = null;
        refreshRegions();
    }
    private void editBoxPrecisely() {
        needImage();
        if (selectionId == null || selectedIsProposal())
            throw new IllegalStateException("Seleccione una caja verde");
        Box b = session.boxes().stream().filter(v -> v.id().equals(selectionId)).findFirst()
                .orElseThrow(() -> new IllegalStateException("Seleccione una caja existente"));
        JTextField x = new JTextField(Double.toString(b.x()));
        JTextField y = new JTextField(Double.toString(b.y()));
        JTextField w = new JTextField(Double.toString(b.width()));
        JTextField h = new JTextField(Double.toString(b.height()));
        JPanel fields = new JPanel(new GridLayout(4,2,5,5));
        fields.add(new JLabel("X (px):")); fields.add(x);
        fields.add(new JLabel("Y (px):")); fields.add(y);
        fields.add(new JLabel("Ancho (px):")); fields.add(w);
        fields.add(new JLabel("Alto (px):")); fields.add(h);
        if (JOptionPane.showConfirmDialog(this,fields,"Editar región y asignar categoría seleccionada",
                JOptionPane.OK_CANCEL_OPTION,JOptionPane.PLAIN_MESSAGE) != JOptionPane.OK_OPTION) return;
        session.editBox(b.id(), selectedCategory(), Double.parseDouble(x.getText().strip()),
                Double.parseDouble(y.getText().strip()),Double.parseDouble(w.getText().strip()),
                Double.parseDouble(h.getText().strip()));
        refreshRegions();
    }
    private void showReviewHistory() {
        needImage();
        StringBuilder text = new StringBuilder("DECISIONES HISTÓRICAS Y CAMBIOS PENDIENTES\n\n");
        try {
            for (RegionDecision d : repository.current().decisions()) {
                if (d.originalProposal().imageId().equals(session.image().id())) {
                    text.append(d.reviewedAt()).append(" | ").append(d.reviewer())
                            .append(" | ").append(d.action()).append(" | ")
                            .append(d.categoryId()).append(" | ").append(d.originalProposal().id())
                            .append(" | SKU=").append(d.originalProposal().sku())
                            .append(" | Marqo=").append(d.originalProposal().matchStatus()).append('\n');
                }
            }
        } catch (IOException ex) { throw new IllegalStateException(ex); }
        for (RegionDecision d : session.decisions()) {
            text.append("[SIN GUARDAR] ").append(d.action()).append(" | ")
                    .append(d.categoryId()).append(" | ").append(d.originalProposal().id()).append('\n');
        }
        JTextArea area = new JTextArea(text.toString(),18,90);
        area.setEditable(false);
        area.setFont(new Font(Font.MONOSPACED,Font.PLAIN,12));
        JOptionPane.showMessageDialog(this,new JScrollPane(area),"Auditoría YOLOX/Marqo",
                JOptionPane.INFORMATION_MESSAGE);
    }
    private void deleteBox() {
        needImage();
        if (selectionId == null || selectedIsProposal())
            throw new IllegalStateException("Seleccione una caja verde, no una propuesta naranja");
        session.deleteBox(selectionId);
        selectionId = null;
        refreshRegions();
    }
    private void persist(Review state) {
        needImage();
        if (state == Review.APPROVED && JOptionPane.showConfirmDialog(this,
                "¿Confirmar manualmente todas las cajas como anotaciones correctas?",
                "Aprobación humana",JOptionPane.YES_NO_OPTION,JOptionPane.WARNING_MESSAGE)
                != JOptionPane.YES_OPTION) return;
        try {
            session.setReview(state);
            Snapshot saved = session.save();
            String id = session.image().id();
            refreshPhotos(id);
            info("Guardado en revisión inmutable " + saved.revision() + " | " + state);
        } catch (IOException | RuntimeException ex) { error(ex); }
    }
    private void reload() {
        if (!okayToDiscard()) return;
        try { refreshPhotos(session == null ? null : session.image().id()); }
        catch (IOException ex) { error(ex); }
    }
    private void importPhoto() {
        if (!okayToDiscard()) return;
        JFileChooser chooser = new JFileChooser();
        if (chooser.showOpenDialog(this) != JFileChooser.APPROVE_OPTION) return;
        String suggested = "image-"+UUID.randomUUID().toString().substring(0,8);
        String id = JOptionPane.showInputDialog(this,"ID único de fotografía:",suggested);
        if (id == null || id.isBlank()) return;
        String group = JOptionPane.showInputDialog(this,"Grupo visual (opcional, para evitar fuga TRAIN/TEST):","");
        if (group == null) return;
        try {
            KAIVisualLearningRepository.Editor editor = repository.edit();
            editor.importImage(chooser.getSelectedFile().toPath(), id.strip(), group.strip());
            editor.commit();
            refreshPhotos(id.strip());
        } catch (IOException | RuntimeException ex) { error(ex); }
    }
    private void createCategory() {
        if (!okayToDiscard()) return;
        String id = JOptionPane.showInputDialog(this,"ID de categoría (ej. person, plant, apple):");
        if (id == null || id.isBlank()) return;
        String name = JOptionPane.showInputDialog(this,"Nombre visible de la categoría:");
        if (name == null || name.isBlank()) return;
        try {
            KAIVisualLearningRepository.Editor editor = repository.edit();
            editor.putCategory(id.strip(), name.strip());
            editor.commit();
            refreshPhotos(session == null ? null : session.image().id());
        } catch (IOException | RuntimeException ex) { error(ex); }
    }

    private final class PictureCanvas extends JComponent {
        private Point start;
        private Box editing;
        private Rectangle2D.Double preview;
        private boolean resizing;
        PictureCanvas() {
            MouseAdapter mouse = new MouseAdapter() {
                @Override public void mousePressed(MouseEvent e) { pressed(e); }
                @Override public void mouseDragged(MouseEvent e) { dragged(e); }
                @Override public void mouseReleased(MouseEvent e) { released(e); }
            };
            addMouseListener(mouse);
            addMouseMotionListener(mouse);
        }
        private double scale() { return ((Number)zoom.getValue()).doubleValue() / 100d; }
        void resizePicture() {
            if (photograph == null) setPreferredSize(new Dimension(700,520));
            else setPreferredSize(new Dimension((int)Math.ceil(photograph.getWidth()*scale()),
                    (int)Math.ceil(photograph.getHeight()*scale())));
            revalidate(); repaint();
        }
        private Point picturePoint(MouseEvent e) {
            if (photograph == null) return new Point(0,0);
            return new Point((int)Math.max(0,Math.min(photograph.getWidth(),e.getX()/scale())),
                    (int)Math.max(0,Math.min(photograph.getHeight(),e.getY()/scale())));
        }
        private void pressed(MouseEvent e) {
            if (session == null || !SwingUtilities.isLeftMouseButton(e)) return;
            Point loc = picturePoint(e);
            start = loc;
            editing = null; preview = null;
            if (drawing) return;
            for (int i=session.boxes().size()-1; i>=0; i--) {
                Box b = session.boxes().get(i);
                Rectangle2D r = new Rectangle2D.Double(b.x(),b.y(),b.width(),b.height());
                if (r.contains(loc)) {
                    editing=b;
                    resizing = Math.abs(loc.x-(b.x()+b.width())) <= 12/scale() &&
                            Math.abs(loc.y-(b.y()+b.height())) <= 12/scale();
                    selectOnCanvas(b.id());
                    return;
                }
            }
            for (int i=session.proposals().size()-1; i>=0; i--) {
                RegionProposal p = session.proposals().get(i);
                if (new Rectangle2D.Double(p.x(),p.y(),p.width(),p.height()).contains(loc)) {
                    selectOnCanvas(p.id()); return;
                }
            }
            selectOnCanvas(null);
        }
        private void dragged(MouseEvent e) {
            if (start == null || photograph == null) return;
            Point end = picturePoint(e);
            if (drawing) {
                double x = Math.min(start.x,end.x), y = Math.min(start.y,end.y);
                preview = new Rectangle2D.Double(x,y,Math.abs(end.x-start.x),Math.abs(end.y-start.y));
            } else if (editing != null) {
                double dx=end.x-start.x,dy=end.y-start.y;
                if (resizing) {
                    preview = new Rectangle2D.Double(editing.x(),editing.y(),
                            Math.max(2,Math.min(photograph.getWidth()-editing.x(),editing.width()+dx)),
                            Math.max(2,Math.min(photograph.getHeight()-editing.y(),editing.height()+dy)));
                } else {
                    preview = new Rectangle2D.Double(
                            Math.max(0,Math.min(photograph.getWidth()-editing.width(),editing.x()+dx)),
                            Math.max(0,Math.min(photograph.getHeight()-editing.height(),editing.y()+dy)),
                            editing.width(),editing.height());
                }
            }
            repaint();
        }
        private void released(MouseEvent e) {
            if (start == null) return;
            try {
                if (preview != null && preview.width >= 2 && preview.height >= 2 && session != null) {
                    if (drawing) {
                        selectionId = session.addBox(selectedCategory(),preview.x,preview.y,
                                preview.width,preview.height);
                        drawing = false;
                        setCursor(Cursor.getDefaultCursor());
                    } else if (editing != null) {
                        session.editBox(editing.id(),editing.categoryId(),preview.x,preview.y,
                                preview.width,preview.height);
                    }
                    refreshRegions();
                }
            } catch (RuntimeException ex) { error(ex); }
            finally {start=null;editing=null;preview=null;repaint();}
        }
        @Override protected void paintComponent(Graphics g) {
            super.paintComponent(g);
            if (photograph == null || session == null) return;
            Graphics2D g2=(Graphics2D)g.create();
            try {
                g2.scale(scale(),scale());
                g2.drawImage(photograph,0,0,null);
                g2.setStroke(new BasicStroke((float)(2/scale())));
                for (RegionProposal p : session.proposals()) {
                    g2.setColor(p.id().equals(selectionId)?Color.YELLOW:new Color(255,155,20));
                    g2.draw(new Rectangle2D.Double(p.x(),p.y(),p.width(),p.height()));
                    write(g2,"YOLOX: "+p.detectorClassId()+" "+p.matchStatus(),p.x(),p.y());
                }
                for (Box b : session.boxes()) {
                    g2.setColor(b.id().equals(selectionId)?Color.CYAN:new Color(70,255,125));
                    Rectangle2D r = new Rectangle2D.Double(b.x(),b.y(),b.width(),b.height());
                    g2.draw(r);
                    write(g2,b.categoryId(),b.x(),b.y());
                    if (b.id().equals(selectionId)) g2.fill(new Rectangle2D.Double(
                            b.x()+b.width()-3/scale(),b.y()+b.height()-3/scale(),6/scale(),6/scale()));
                }
                if (preview != null) {
                    g2.setColor(Color.CYAN);
                    g2.draw(preview);
                }
            } finally {g2.dispose();}
        }
        private void write(Graphics2D g2,String text,double x,double y) {
            g2.setFont(new Font(Font.SANS_SERIF,Font.BOLD,(int)Math.max(9,Math.min(30,12/scale()))));
            g2.drawString(text,(float)x,(float)Math.max(12/scale(),y-3/scale()));
        }
    }

    /** Works independently of KAI main Swing console; application may embed this JPanel. */
    public static void main(String[] args) {
        if (GraphicsEnvironment.isHeadless()) {
            System.err.println("The annotation editor requires a graphical Swing desktop");
            return;
        }
        SwingUtilities.invokeLater(() -> {
            try {
                Path root;
                if (args.length > 0) root = Path.of(args[0]);
                else {
                    JFileChooser chooser = new JFileChooser();
                    chooser.setFileSelectionMode(JFileChooser.DIRECTORIES_ONLY);
                    chooser.setDialogTitle("Seleccione el repositorio KAI de aprendizaje visual");
                    if (chooser.showOpenDialog(null) != JFileChooser.APPROVE_OPTION) return;
                    root = chooser.getSelectedFile().toPath();
                }
                String reviewer = args.length > 1 ? args[1]
                        : JOptionPane.showInputDialog(null,"Identificador del revisor:","operator");
                if (reviewer == null || reviewer.isBlank()) return;
                var panel = new KAIVisualLearningAnnotationSwing(new KAIVisualLearningRepository(root),reviewer);
                JFrame frame = new JFrame("MC3D KAI-Vision — Anotaciones YOLOX/Marqo");
                frame.setDefaultCloseOperation(WindowConstants.DO_NOTHING_ON_CLOSE);
                frame.addWindowListener(new WindowAdapter() {
                    @Override public void windowClosing(WindowEvent e) {
                        if (panel.okayToDiscard()) frame.dispose();
                    }
                });
                frame.setContentPane(panel);frame.pack();frame.setLocationRelativeTo(null);frame.setVisible(true);
            } catch (Exception ex) {
                JOptionPane.showMessageDialog(null,ex.getMessage(),"KAI-Vision",JOptionPane.ERROR_MESSAGE);
            }
        });
    }
}
