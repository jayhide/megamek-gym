// What the observation and Princess read of damage taken in the current phase,
// before and after Entity.applyDamage(), through Java's own methods on a Jenner
// JR7-D: getJumpMP (Mounted::isOperable jets), Mounted.isDestroyed of a weapon
// (ObservationBuilder's weapon "destroyed"), getBadCriticalSlots of a leg's
// actuators (ObservationBuilder's crit_state leg fields) and isLocationBad.
// Each state: a jump-jet slot hit, a side torso destroyed by damage (two jets in
// it), an arm weapon's slot hit, an arm destroyed by damage, an arm blown off, a
// leg destroyed by damage, a leg blown off; since 2026-12-09 also an upper leg /
// hip hit and a leg lost after its hip was destroyed, with legHasHipCrit and
// hasWorkingSystem of the leg actuators (Princess's kick guess).
//
// Since 2026-12-09 (review of branch hit-now-readers) also torsoJumpJets (the
// jump MP in depth-1 water, Mek.getJumpMP, and the long-range search's torso
// jets), getMaxWeaponRange and isReady per weapon (what the sim's
// "cannot be used" readers mean: reward.weapon_unusable), with three more
// states: a jet hit and then its torso breached, and a unit whose only weapons
// left are in its right arm, which is then destroyed by damage / blown off.
//
// The raw output is tests/data/damage_timing_obs_probe.txt, which
// tests/test_damage_timing.py reads (no transcription).
//
// Run (single-file source launch, megamek classes compiled) from a scratch
// directory that has the megamek module's mmconf/ and data/ linked into it
// (log4j and the equipment tables read them relative to the cwd; it writes
// logs/ there):
//   ln -s <megamek>/megamek/mmconf mmconf; ln -s <megamek>/megamek/data data
//   MM_DATA=<mm-data>/data java -cp "$(cat <megamek>/megamek/rl_classpath.txt)" <this file>
// MTF path: MM_DATA env var (default ../../mm-data/data).
import java.io.File;
import megamek.common.*;
import megamek.common.equipment.Mounted;
import megamek.common.equipment.MiscType;
import megamek.common.equipment.WeaponMounted;
import megamek.common.units.*;
import megamek.common.loaders.MekFileParser;
import megamek.common.game.Game;


public class DamageTimingObsProbe {
    static Mek load() throws Exception {
        Mek m = (Mek) new MekFileParser(new File(
            java.lang.System.getenv().getOrDefault("MM_DATA", "../../mm-data/data") + "/mekfiles/meks/3039u/Jenner JR7-D.mtf")).getEntity();
        Game g = new Game();
        m.setGame(g);
        m.setId(1);
        return m;
    }

    static void hitSlot(Mek m, int loc, java.util.function.Predicate<CriticalSlot> which) {
        for (int i = 0; i < m.getNumberOfCriticalSlots(loc); i++) {
            CriticalSlot cs = m.getCritical(loc, i);
            if (cs != null && which.test(cs)) {
                cs.setHit(true);
                if (cs.getMount() != null) {
                    cs.getMount().setHit(true);
                }
                return;
            }
        }
        throw new RuntimeException("no slot");
    }

    static boolean isJet(CriticalSlot cs) {
        return cs.getType() == CriticalSlot.TYPE_EQUIPMENT && cs.getMount() != null
              && cs.getMount().getType().hasFlag(MiscType.F_JUMP_JET);
    }

    static boolean isWeaponIn(CriticalSlot cs) {
        return cs.getType() == CriticalSlot.TYPE_EQUIPMENT && cs.getMount() instanceof WeaponMounted;
    }

    static String weapons(Mek m, int loc) {
        StringBuilder sb = new StringBuilder();
        for (WeaponMounted w : m.getWeaponList()) {
            if (w.getLocation() == loc) {
                sb.append(w.isDestroyed() ? "1" : "0");
            }
        }
        return sb.toString();
    }

    /** isReady per weapon, in getWeaponList order: LOC:0/1 (Entity.getMaxWeaponRange's test). */
    static String ready(Mek m) {
        StringBuilder sb = new StringBuilder();
        for (WeaponMounted w : m.getWeaponList()) {
            if (sb.length() > 0) {
                sb.append(",");
            }
            sb.append(m.getLocationAbbr(w.getLocation())).append(":").append(w.isReady() ? "1" : "0");
        }
        return sb.toString();
    }

    /** Hit every weapon outside the right arm and apply it: destroyed in an earlier phase. */
    static void onlyArmWeaponsLeft(Mek m) {
        for (WeaponMounted w : m.getWeaponList()) {
            if (w.getLocation() != Mek.LOC_RIGHT_ARM) {
                w.setHit(true);
                for (int i = 0; i < m.getNumberOfCriticalSlots(w.getLocation()); i++) {
                    CriticalSlot cs = m.getCritical(w.getLocation(), i);
                    if (cs != null && cs.getMount() == w) {
                        cs.setHit(true);
                    }
                }
            }
        }
        m.applyDamage();
    }

    /** TWGameManager.breachLocation's mek part (TWGameManager.java:23501-23535, 23579-23584: a side
     *  torso takes its arm with it; without the PSRs / reports / location status). */
    static void breach(Mek m, int loc) {
        if (loc == Mek.LOC_RIGHT_TORSO) {
            breach(m, Mek.LOC_RIGHT_ARM);
        } else if (loc == Mek.LOC_LEFT_TORSO) {
            breach(m, Mek.LOC_LEFT_ARM);
        }
        for (Mounted<?> mounted : m.getEquipment()) {
            if (mounted.getLocation() == loc) {
                mounted.setBreached(true);
            }
        }
        for (int i = 0; i < m.getNumberOfCriticalSlots(loc); i++) {
            CriticalSlot cs = m.getCritical(loc, i);
            if (cs != null) {
                cs.setBreached(true);
            }
        }
    }

    static String leg(Mek m, int loc) {
        return m.getBadCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_HIP, loc) + ","
            + m.getBadCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_UPPER_LEG, loc) + ","
            + m.getBadCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_LOWER_LEG, loc) + ","
            + m.getBadCriticalSlots(CriticalSlot.TYPE_SYSTEM, Mek.ACTUATOR_FOOT, loc);
    }

    static String working(Mek m, int loc) {
        return (m.hasWorkingSystem(Mek.ACTUATOR_UPPER_LEG, loc) ? "1" : "0")
            + (m.hasWorkingSystem(Mek.ACTUATOR_LOWER_LEG, loc) ? "1" : "0")
            + (m.hasWorkingSystem(Mek.ACTUATOR_FOOT, loc) ? "1" : "0");
    }

    static boolean isLegSystem(CriticalSlot cs, int index) {
        return cs.getType() == CriticalSlot.TYPE_SYSTEM && cs.getIndex() == index;
    }

    static void show(String state, String when, Mek m) {
        java.lang.System.out.println(state + "|" + when
            + "|jump=" + m.getJumpMP()
            + "|ra_weapons=" + weapons(m, Mek.LOC_RIGHT_ARM)
            + "|ll_slots=" + leg(m, Mek.LOC_LEFT_LEG)
            + "|ll_bad=" + m.isLocationBad(Mek.LOC_LEFT_LEG)
            + "|ra_bad=" + m.isLocationBad(Mek.LOC_RIGHT_ARM)
            + "|ll_internal=" + m.getInternal(Mek.LOC_LEFT_LEG)
            + "|ra_internal=" + m.getInternal(Mek.LOC_RIGHT_ARM)
            + "|ll_hip_crit=" + m.legHasHipCrit(Mek.LOC_LEFT_LEG)
            + "|ll_working=" + working(m, Mek.LOC_LEFT_LEG)
            + "|torso_jets=" + m.torsoJumpJets()
            + "|max_range=" + m.getMaxWeaponRange()
            + "|ready=" + ready(m));
    }

    interface Damage { void apply(Mek m); }

    static void state(String name, Damage d) throws Exception {
        Mek m = load();
        d.apply(m);
        show(name, "hit", m);
        m.applyDamage();
        show(name, "applied", m);
    }

    public static void main(String[] a) throws Exception {
        megamek.common.equipment.EquipmentType.initializeTypes();
        state("pristine", m -> { });
        state("jet hit", m -> hitSlot(m, Mek.LOC_RIGHT_TORSO, DamageTimingObsProbe::isJet));
        state("side torso destroyed", m -> {
            m.setInternal(0, Mek.LOC_RIGHT_TORSO);
            m.destroyLocation(Mek.LOC_RIGHT_TORSO);
        });
        state("arm weapon hit", m -> hitSlot(m, Mek.LOC_RIGHT_ARM, DamageTimingObsProbe::isWeaponIn));
        state("arm destroyed", m -> {
            m.setInternal(0, Mek.LOC_RIGHT_ARM);
            m.destroyLocation(Mek.LOC_RIGHT_ARM);
        });
        state("arm blown off", m -> m.destroyLocation(Mek.LOC_RIGHT_ARM, true));
        state("leg destroyed", m -> {
            m.setInternal(0, Mek.LOC_LEFT_LEG);
            m.destroyLocation(Mek.LOC_LEFT_LEG);
        });
        state("leg blown off", m -> m.destroyLocation(Mek.LOC_LEFT_LEG, true));
        // added 2026-12-09 (branch hit-now-readers): a leg actuator / hip hit, and a
        // leg lost while its hip was destroyed in an earlier phase
        state("upper leg hit", m -> hitSlot(m, Mek.LOC_LEFT_LEG, cs -> isLegSystem(cs, Mek.ACTUATOR_UPPER_LEG)));
        state("hip hit", m -> hitSlot(m, Mek.LOC_LEFT_LEG, cs -> isLegSystem(cs, Mek.ACTUATOR_HIP)));
        state("old hip, leg destroyed", m -> {
            hitSlot(m, Mek.LOC_LEFT_LEG, cs -> isLegSystem(cs, Mek.ACTUATOR_HIP));
            m.applyDamage();
            m.setInternal(0, Mek.LOC_LEFT_LEG);
            m.destroyLocation(Mek.LOC_LEFT_LEG);
        });
        state("old hip, leg blown off", m -> {
            hitSlot(m, Mek.LOC_LEFT_LEG, cs -> isLegSystem(cs, Mek.ACTUATOR_HIP));
            m.applyDamage();
            m.destroyLocation(Mek.LOC_LEFT_LEG, true);
        });
        // added 2026-12-09 (review of hit-now-readers)
        state("jet hit, torso breached", m -> {
            hitSlot(m, Mek.LOC_RIGHT_TORSO, DamageTimingObsProbe::isJet);
            breach(m, Mek.LOC_RIGHT_TORSO);
        });
        state("only arm weapons, arm destroyed", m -> {
            onlyArmWeaponsLeft(m);
            m.setInternal(0, Mek.LOC_RIGHT_ARM);
            m.destroyLocation(Mek.LOC_RIGHT_ARM);
        });
        state("only arm weapons, arm blown off", m -> {
            onlyArmWeaponsLeft(m);
            m.destroyLocation(Mek.LOC_RIGHT_ARM, true);
        });
    }
}
