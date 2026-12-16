import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * The ground truth of the sim's HashMap iteration mirror (movement._java_node_order,
 * TODO T-388): puts key sequences into a real java.util.HashMap and prints its
 * values() order. No MegaMek, no Gradle: run with the single-file launcher,
 *
 *     java -Xmx256m tools/validation/HashMapOrder.java < cases.txt
 *
 * (tools/validation/hashmap_order.py writes the cases and reads the answer).
 *
 * The keys mirror MegaMek's pathfinder node, the record
 * megamek.common.pathfinder.CoordsWithFacing(Coords coords, int facing): the
 * record's own hashCode (31 * coords.hashCode() + facing), its equals, and
 * Coords.hashCode() = Objects.hash(x, y). Neither type is Comparable, so a tree
 * bin orders two keys of one hash by HashMap.tieBreakOrder (identity hash
 * codes): such an order is not reproducible. The answer marks a case in which
 * two distinct keys share a hash code with "TIE" (on 16x17 / 32x17 boards none
 * can: the hash is 29791 + 961 x + 31 y + facing).
 *
 * Input: one case per line, keys in put order as "x,y,f" separated by spaces
 * (a repeated key is a put that replaces the value: the order is unchanged). The
 * line "hash x,y,f ..." prints the keys' hash codes instead.
 * Output: one line per case: the insertion index (first put) of each value in
 * values() order, space-separated, prefixed with "TIE " when ties exist.
 */
public class HashMapOrder {

    /** megamek.common.board.Coords: equality and hashCode on (x, y) only. */
    static final class Coords {
        final int x;
        final int y;

        Coords(int x, int y) {
            this.x = x;
            this.y = y;
        }

        @Override
        public boolean equals(Object o) {
            if (this == o) {
                return true;
            }
            if (o == null || getClass() != o.getClass()) {
                return false;
            }
            Coords c = (Coords) o;
            return c.x == x && c.y == y;
        }

        @Override
        public int hashCode() {
            return Objects.hash(x, y);
        }
    }

    /** megamek.common.pathfinder.CoordsWithFacing: a record, hashCode the record's own. */
    record CoordsWithFacing(Coords coords, int facing) {
        @Override
        public boolean equals(Object obj) {
            if (!(obj instanceof CoordsWithFacing(Coords coords1, int facing1))) {
                return false;
            }
            return (facing == facing1) && Objects.equals(coords, coords1);
        }
    }

    static CoordsWithFacing parse(String tok) {
        String[] p = tok.split(",");
        return new CoordsWithFacing(new Coords(Integer.parseInt(p[0]), Integer.parseInt(p[1])),
              Integer.parseInt(p[2]));
    }

    public static void main(String[] args) throws Exception {
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in));
        StringBuilder out = new StringBuilder();
        String line;
        while ((line = in.readLine()) != null) {
            line = line.trim();
            if (line.startsWith("hash")) {
                String[] toks = line.substring(4).trim().split("\\s+");
                List<String> hs = new ArrayList<>();
                for (String t : toks) {
                    if (!t.isEmpty()) {
                        hs.add(Integer.toString(parse(t).hashCode()));
                    }
                }
                out.append(String.join(" ", hs)).append('\n');
                continue;
            }
            Map<CoordsWithFacing, Integer> map = new HashMap<>();
            Set<Integer> hashes = new HashSet<>();
            boolean tie = false;
            int i = 0;
            if (!line.isEmpty()) {
                for (String t : line.split("\\s+")) {
                    CoordsWithFacing k = parse(t);
                    if (!map.containsKey(k)) {
                        tie |= !hashes.add(k.hashCode());
                        map.put(k, i);
                    } else {
                        map.put(k, map.get(k));     // a replacing put
                    }
                    i++;
                }
            }
            List<String> order = new ArrayList<>();
            for (Integer v : map.values()) {
                order.add(Integer.toString(v));
            }
            out.append(tie ? "TIE " : "").append(String.join(" ", order)).append('\n');
        }
        System.out.print(out);
    }
}
