package cl.mc3d.kai.vision.marqo;

import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Small, strict JSON reader for model metadata. No external dependency, no code execution. */
final class KAIMarqoJson {
    private final String input;
    private int pos;
    private int depth;
    private KAIMarqoJson(String text) { this.input = text; }

    static Object parse(String json) throws IOException {
        if (json == null || json.length() > 16_777_216) throw new IOException("MARQO_JSON_SIZE_LIMIT");
        KAIMarqoJson p = new KAIMarqoJson(json);
        Object value = p.value();
        p.whitespace();
        if (p.pos != json.length()) throw p.fail("Trailing content");
        return value;
    }

    static Map<String, Object> object(Object value, String where) throws IOException {
        if (!(value instanceof Map<?, ?> map)) throw new IOException("MARQO_EXPECTED_OBJECT: " + where);
        @SuppressWarnings("unchecked") Map<String, Object> cast = (Map<String, Object>) map;
        return cast;
    }

    static Map<String, Object> memberObject(Map<String, Object> map, String key) throws IOException {
        return object(map.get(key), key);
    }

    static String string(Map<String, Object> map, String key) throws IOException {
        Object v = map.get(key);
        if (!(v instanceof String s)) throw new IOException("MARQO_EXPECTED_STRING: " + key);
        return s;
    }

    static int integer(Map<String, Object> map, String key) throws IOException {
        Object v = map.get(key);
        if (!(v instanceof Long n) || n < Integer.MIN_VALUE || n > Integer.MAX_VALUE)
            throw new IOException("MARQO_EXPECTED_INTEGER: " + key);
        return n.intValue();
    }

    private Object value() throws IOException {
        whitespace();
        if (pos == input.length()) throw fail("Unexpected end");
        if (++depth > 64) throw fail("Excessive nesting");
        try {
            return switch (input.charAt(pos)) {
                case '{' -> map();
                case '[' -> array();
                case '"' -> quoted();
                case 't' -> keyword("true", Boolean.TRUE);
                case 'f' -> keyword("false", Boolean.FALSE);
                case 'n' -> keyword("null", null);
                default -> number();
            };
        } finally { depth--; }
    }

    private Object keyword(String token, Object result) throws IOException {
        if (!input.startsWith(token, pos)) throw fail("Unexpected token");
        pos += token.length();
        return result;
    }

    private Map<String, Object> map() throws IOException {
        pos++;
        Map<String, Object> out = new LinkedHashMap<>();
        whitespace();
        if (eat('}')) return out;
        do {
            whitespace();
            if (!at('"')) throw fail("Expected key");
            String k = quoted();
            whitespace();
            if (!eat(':')) throw fail("Expected colon");
            Object v = value();
            if (out.containsKey(k)) throw fail("Duplicate JSON key: " + k);
            out.put(k, v);
            whitespace();
            if (eat('}')) return out;
            if (!eat(',')) throw fail("Expected comma");
        } while (true);
    }

    private List<Object> array() throws IOException {
        pos++;
        List<Object> out = new ArrayList<>();
        whitespace();
        if (eat(']')) return out;
        do {
            if (out.size() >= 100_000) throw fail("Array too large");
            out.add(value());
            whitespace();
            if (eat(']')) return out;
            if (!eat(',')) throw fail("Expected comma");
        } while (true);
    }

    private String quoted() throws IOException {
        if (!eat('"')) throw fail("Expected quote");
        StringBuilder out = new StringBuilder();
        while (pos < input.length()) {
            char c = input.charAt(pos++);
            if (c == '"') return out.toString();
            if (c < 32) throw fail("Control char in string");
            if (c != '\\') { out.append(c); continue; }
            if (pos >= input.length()) throw fail("Unterminated escape");
            char e = input.charAt(pos++);
            switch (e) {
                case '"', '\\', '/' -> out.append(e);
                case 'b' -> out.append('\b');
                case 'f' -> out.append('\f');
                case 'n' -> out.append('\n');
                case 'r' -> out.append('\r');
                case 't' -> out.append('\t');
                case 'u' -> {
                    if (pos + 4 > input.length()) throw fail("Invalid unicode escape");
                    try { out.append((char) Integer.parseInt(input.substring(pos, pos + 4), 16)); }
                    catch (NumberFormatException x) { throw fail("Invalid unicode escape"); }
                    pos += 4;
                }
                default -> throw fail("Invalid JSON escape");
            }
        }
        throw fail("Unterminated string");
    }

    private Number number() throws IOException {
        int start = pos;
        if (eat('-')) { /* sign */ }
        if (eat('0')) {
            if (pos < input.length() && Character.isDigit(input.charAt(pos))) throw fail("Leading zero");
        } else {
            if (pos >= input.length() || input.charAt(pos) < '1' || input.charAt(pos) > '9')
                throw fail("Invalid number");
            while (pos < input.length() && digit(input.charAt(pos))) pos++;
        }
        boolean floating = false;
        if (eat('.')) {
            floating = true;
            if (pos == input.length() || !digit(input.charAt(pos))) throw fail("Invalid fraction");
            while (pos < input.length() && digit(input.charAt(pos))) pos++;
        }
        if (eat('e') || eat('E')) {
            floating = true;
            if (!eat('+')) eat('-');
            if (pos == input.length() || !digit(input.charAt(pos))) throw fail("Invalid exponent");
            while (pos < input.length() && digit(input.charAt(pos))) pos++;
        }
        try {
            if (floating) return Double.valueOf(input.substring(start, pos));
            return Long.valueOf(input.substring(start, pos));
        }
        catch (NumberFormatException x) { throw fail("Invalid number range"); }
    }

    private static boolean digit(char c) { return c >= '0' && c <= '9'; }
    private void whitespace() { while (pos < input.length()) {
        char c = input.charAt(pos);
        if (c == ' ' || c == '\r' || c == '\n' || c == '\t') pos++;
        else break;
    } }
    private boolean at(char c) { return pos < input.length() && input.charAt(pos) == c; }
    private boolean eat(char c) { if (at(c)) { pos++; return true; } return false; }
    private IOException fail(String detail) { return new IOException("MARQO_INVALID_JSON: " + detail + " at " + pos); }
}
