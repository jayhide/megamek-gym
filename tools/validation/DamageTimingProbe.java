// When a critical hit or a lost leg starts to count in Java's rules: a
// Hunchback HBK-4G's hip / upper-leg / gyro slot hit, a leg destroyed by
// damage, a leg blown off -- each read before and after Entity.applyDamage()
// through Java's own methods (hasHipCrit, getWalkMP / getRunMP, the base
// piloting roll, checkRunningWithDamage, checkLandingWithDamage). The output
// is tests/test_damage_timing.py's EXPECTED table.
//
// Run from megamek/megamek (single-file source launch, classes compiled):
//   java -cp "$(cat rl_classpath.txt)" <this file>
// MTF path: the mm-data checkout beside megamek (MM_DATA env var overrides).
import java.io.File;
import megamek.common.*;
import megamek.common.units.*;
import megamek.common.loaders.MekFileParser;
import megamek.common.game.Game;


public class DamageTimingProbe {
    static Mek load() throws Exception {
        Mek m = (Mek) new MekFileParser(new File(
            java.lang.System.getenv().getOrDefault("MM_DATA", "../../mm-data/data") + "/mekfiles/meks/3039u/Hunchback HBK-4G.mtf")).getEntity();
        Game g = new Game();
        m.setGame(g);
        m.setId(1);
        return m;
    }
    static void hitSystem(Mek m, int loc, int sys) {
        for (int i = 0; i < m.getNumberOfCriticalSlots(loc); i++) {
            CriticalSlot cs = m.getCritical(loc, i);
            if (cs != null && cs.getType() == CriticalSlot.TYPE_SYSTEM && cs.getIndex() == sys) {
                cs.setHit(true); return;
            }
        }
        throw new RuntimeException("no slot");
    }
    static void show(String tag, Mek m) {
        int LL = Mek.LOC_LEFT_LEG;
        java.lang.System.out.println(tag
            + " | legHasHipCrit=" + m.legHasHipCrit(LL)
            + " hasHipCrit=" + m.hasHipCrit()
            + " walkMP=" + m.getWalkMP()
            + " runMP=" + m.getRunMP()
            + " badHip=" + m.getBadCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_HIP, LL)
            + " badUpper=" + m.getBadCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_UPPER_LEG, LL)
            + " badGyro=" + m.getBadCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.SYSTEM_GYRO, Mek.LOC_CENTER_TORSO)
            + " workingUpper=" + m.hasWorkingSystem(Mek.ACTUATOR_UPPER_LEG, LL)
            + " legActCrit=" + m.hasLegActuatorCrit()
            + " locBad=" + m.isLocationBad(LL)
            + " basePSR=" + m.getBasePilotingRoll(EntityMovementType.MOVE_WALK).getValue()
            + " runDmg=" + m.checkRunningWithDamage(EntityMovementType.MOVE_RUN).getValue()
            + " landDmg=" + m.checkLandingWithDamage(EntityMovementType.MOVE_JUMP).getValue());
    }
    public static void main(String[] a) throws Exception {
        megamek.common.equipment.EquipmentType.initializeTypes();
        Mek m = load(); show("pristine          ", m);
        m = load(); hitSystem(m, Mek.LOC_LEFT_LEG, Mek.ACTUATOR_HIP); show("hip hit           ", m);
        m.applyDamage(); show("hip after apply   ", m);
        m = load(); hitSystem(m, Mek.LOC_LEFT_LEG, Mek.ACTUATOR_UPPER_LEG); show("upper hit         ", m);
        m.applyDamage(); show("upper after apply ", m);
        m = load(); hitSystem(m, Mek.LOC_CENTER_TORSO, Mek.SYSTEM_GYRO); show("gyro hit          ", m);
        m.applyDamage(); show("gyro after apply  ", m);
        m = load(); m.setInternal(0, Mek.LOC_LEFT_LEG); m.destroyLocation(Mek.LOC_LEFT_LEG); show("leg destroyed     ", m);
        m.applyDamage(); show("destroyed applied ", m);
        m = load(); m.destroyLocation(Mek.LOC_LEFT_LEG, true); show("leg blown off     ", m);
        m.applyDamage(); show("blown off applied ", m);
    }
}
