package cl.mc3d.kai.vision.marqo;

import java.io.ByteArrayInputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/** Versioned, integrity-checked, atomic snapshots; not a CSF index or model registry. */
final class KAIMarqoSkuCatalogStore {
    private static final int MAGIC=0x4b4d5337; // KMS7
    private static final int FORMAT=1;
    private static final int DIGEST_BYTES=32;
    private static final long MAX_FILE_BYTES=96L*1024*1024;
    private KAIMarqoSkuCatalogStore() {}
    static String fingerprint(String raw) {
        if (raw==null || !raw.matches("[0-9a-fA-F]{64}"))
            throw new IllegalArgumentException("MARQO_CATALOG_CHECKPOINT_SHA256_REQUIRED");
        return raw.toLowerCase(java.util.Locale.ROOT);
    }
    static String sha256(Path file) throws IOException {
        try (var input=Files.newInputStream(file)) {
            MessageDigest digest=sha();byte[] buffer=new byte[64*1024];int n;
            while((n=input.read(buffer))!=-1)digest.update(buffer,0,n);
            return java.util.HexFormat.of().formatHex(digest.digest());
        }
    }
    static KAIMarqoSkuCatalog.Snapshot load(Path file,String sha) throws IOException {
        if (!Files.exists(file)) return new KAIMarqoSkuCatalog.Snapshot(0,Map.of());
        long size=Files.size(file);
        if (size<DIGEST_BYTES+20 || size>MAX_FILE_BYTES)
            throw new IOException("MARQO_CATALOG_FILE_SIZE_INVALID");
        byte[] bytes=Files.readAllBytes(file);
        int payloadLength=bytes.length-DIGEST_BYTES;
        MessageDigest digest=sha();digest.update(bytes,0,payloadLength);
        if (!MessageDigest.isEqual(digest.digest(),Arrays.copyOfRange(bytes,payloadLength,bytes.length)))
            throw new IOException("MARQO_CATALOG_CHECKSUM_MISMATCH");
        try(DataInputStream in=new DataInputStream(new ByteArrayInputStream(bytes,0,payloadLength))) {
            if (in.readInt()!=MAGIC || in.readInt()!=FORMAT)
                throw new IOException("MARQO_CATALOG_FORMAT_UNSUPPORTED");
            if (!KAIMarqoSkuCatalog.MODEL_ID.equals(in.readUTF()))
                throw new IOException("MARQO_CATALOG_MODEL_MISMATCH");
            String storedSha=in.readUTF();
            if (!storedSha.equals(sha)) throw new IOException("MARQO_CATALOG_CHECKPOINT_CHANGED_REINDEX_REQUIRED");
            long version=in.readLong();int n=in.readInt();
            if (version<0 || n<0 || n>KAIMarqoSkuCatalog.MAX_REFERENCES ||
                    (long)n*KAIMarqoSkuCatalog.DIMENSIONS*4 > bytes.length)
                throw new IOException("MARQO_CATALOG_RECORD_COUNT_INVALID");
            Map<String,KAIMarqoSkuCatalog.Reference> refs=new LinkedHashMap<>();
            for(int i=0;i<n;i++) {
                String sku=in.readUTF(),sample=in.readUTF(),title=in.readUTF(),barcode=in.readUTF();
                float[] vector=new float[KAIMarqoSkuCatalog.DIMENSIONS];
                for(int j=0;j<vector.length;j++) vector[j]=in.readFloat();
                KAIMarqoSkuCatalog.Reference ref=new KAIMarqoSkuCatalog.Reference(sku,sample,title,barcode,vector);
                if (refs.putIfAbsent(KAIMarqoSkuCatalog.key(sku,sample),ref)!=null)
                    throw new IOException("MARQO_CATALOG_DUPLICATE_REFERENCE");
            }
            if (in.available()!=0) throw new IOException("MARQO_CATALOG_TRAILING_BYTES");
            return new KAIMarqoSkuCatalog.Snapshot(version,refs);
        } catch (RuntimeException ex) {throw new IOException("MARQO_CATALOG_CORRUPT_PAYLOAD",ex);}
    }
    static void save(Path file,String sha,KAIMarqoSkuCatalog.Snapshot state) throws IOException {
        if (state.references.size()>KAIMarqoSkuCatalog.MAX_REFERENCES)
            throw new IOException("MARQO_CATALOG_CAPACITY_EXCEEDED");
        Path parent=Objects.requireNonNull(file.toAbsolutePath().getParent(),"parent");
        Files.createDirectories(parent);
        Path temp=Files.createTempFile(parent,".kai-marqo-sku-", ".pending");
        boolean moved=false;
        try {
            try(FileChannel channel=FileChannel.open(temp,StandardOpenOption.WRITE,StandardOpenOption.TRUNCATE_EXISTING)) {
                MessageDigest digest=sha();
                DigestOutputStream hashing=new DigestOutputStream(Channels.newOutputStream(channel),digest);
                DataOutputStream out=new DataOutputStream(hashing);
                out.writeInt(MAGIC);out.writeInt(FORMAT);
                out.writeUTF(KAIMarqoSkuCatalog.MODEL_ID);out.writeUTF(sha);
                out.writeLong(state.version);out.writeInt(state.references.size());
                for(var ref:state.references.values()) {
                    out.writeUTF(ref.sku());out.writeUTF(ref.sampleId());out.writeUTF(ref.title());out.writeUTF(ref.barcode());
                    for(float value:ref.embedding()) out.writeFloat(value);
                }
                out.flush();
                hashing.on(false);
                out.write(digest.digest());
                out.flush();
                if (channel.size()>MAX_FILE_BYTES) throw new IOException("MARQO_CATALOG_FILE_SIZE_EXCEEDED");
                channel.force(true);
            }
            try {
                Files.move(temp,file,StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING);
            } catch(AtomicMoveNotSupportedException ex) {
                throw new IOException("MARQO_CATALOG_ATOMIC_REPLACE_REQUIRED",ex);
            }
            moved=true;
            // Directory fsync is not supported on every OS/filesystem; best effort only.
            try(FileChannel dir=FileChannel.open(parent,StandardOpenOption.READ)) {dir.force(true);} catch(IOException|UnsupportedOperationException ignored) {}
        } finally {if(!moved) Files.deleteIfExists(temp);}
    }
    private static MessageDigest sha() {
        try {return MessageDigest.getInstance("SHA-256");}
        catch(NoSuchAlgorithmException ex) {throw new IllegalStateException(ex);}
    }
}
