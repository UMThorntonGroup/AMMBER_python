"""
Al-Cu eutectic phase diagram from the TDB vs one reconstructed from
temperature-dependent quadratic free energies.

By default the quadratic system is fitted at only two isotherms, the eutectic
temperature T_e and T_e - 50 K, and each parameter is taken as linear in T
(TemperatureDependentQuadraticSystem.from_isothermal; with more than two
isotherms, a least-squares line). At or below T_e, the common tangent of
FCC_A1 (Al) and AL2CU (theta) sets the tangent plane: the two solids are fitted
near their equilibrium compositions and the (metastable or marginal) liquid
near the eutectic liquid composition. Above T_e (--tangent stable, the
default), the stable FCC_A1 + LIQUID tangent on the Al-rich side sets it:
FCC_A1 and LIQUID are fitted near their equilibrium (solidus and liquidus)
compositions and AL2CU near its eutectic composition. With --tangent solids,
the FCC_A1/AL2CU tangent is used at every temperature, metastable above T_e,
and the liquid is always fitted near the eutectic liquid composition.

Reference diagram: the lower convex hull of the TDB's sampled Gibbs energies at
each temperature. Quadratic diagram: exact common tangents of the parabolas.
Only LIQUID, FCC_A1 and AL2CU are included, on the Al-rich side up to Al2Cu.

Usage: python examples/alcu_temperature_dependent_phase_diagram.py [--offsets -50 0 40]
                                                                   [--tangent stable|solids]
                                                                   [--c-ref fit|mean]
(--offsets: fit temperatures relative to T_e, default -50 0; --c-ref mean:
recenter each phase's isotherms to their mean c_ref before fitting the lines;
writes examples/alcu_temperature_dependent_phase_diagram.png for the defaults
and alcu_temperature_dependent_phase_diagram[_<offsets>][_solids-tangent][_mean-c-ref].png
otherwise)
"""

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pycalphad import Database
from scipy.optimize import brentq

from ammber.Systems import (
    IsothermalDiscreteSystem,
    IsothermalQuadraticSystem,
    TemperatureDependentQuadraticSystem,
    get_lower_convex_hull,
)

HERE = Path(__file__).parent
DB = Database(str(HERE.parent / "test" / "databases" / "AlCu.TDB"))
PHASES = ["FCC_A1", "LIQUID", "AL2CU"]
LABELS = {"FCC_A1": "FCC", "LIQUID": "L", "AL2CU": r"$\theta$"}
X_MAX = 1.0 / 3.0  # AL2CU, (Al)2(Al,Cu)1, reaches x_Cu = 1/3
N_GRID = 2000  # site-fraction grid divisions (spacing 5e-4 in x_Cu)
XDIST = {"FCC_A1": 0.01, "LIQUID": 0.03, "AL2CU": 0.01}  # fit radius per phase
X_PLANE = 0.2  # a composition between the solids, where they set the tangent
X_AL_SIDE = 0.05  # a composition in the L + FCC field above T_e
T_RANGE = (720.0, 950.0)


# ---------------------------------------------------------------------------
# TDB side
# ---------------------------------------------------------------------------


def sample(T):
    system = IsothermalDiscreteSystem()
    system.fromTDB(DB, ["CU"], "AL", T, phase_list=PHASES, n=N_GRID)
    return system


def solid_tangent(system):
    """Equilibrium of FCC_A1 + AL2CU alone at X_PLANE: their common tangent."""
    solids = IsothermalDiscreteSystem(["CU"], "AL")
    solids.phases = {name: system.phases[name] for name in ("FCC_A1", "AL2CU")}
    return solids.get_equilibrium([X_PLANE])


def liquid_margin_tdb(T):
    """Lowest G_liquid - (FCC/AL2CU tangent); zero at the eutectic temperature."""
    system = sample(T)
    slope, intercept = solid_tangent(system).get_tangent_plane()
    liquid = system.phases["LIQUID"]
    return float(np.min(liquid.Gdata - (liquid.xdata @ slope + intercept)))


def tdb_two_phase_regions(T):
    """
    Two-phase regions at T from the lower convex hull of the sampled energies:
    a list of (left phase, x_left, right phase, x_right).
    """
    system = sample(T)
    points, labels = [], []
    for name in PHASES:
        phase = system.phases[name]
        keep = phase.xdata[:, 0] <= X_MAX + 1e-12
        points.append(np.column_stack((phase.xdata[keep], phase.Gdata[keep])))
        labels += [name] * int(keep.sum())
    points = np.vstack(points)
    hull = get_lower_convex_hull(points)
    lookup = {tuple(np.round(p, 9)): label for p, label in zip(points, labels)}
    hull = hull[np.argsort(hull[:, 0])]
    hull_labels = [lookup[tuple(np.round(p, 9))] for p in hull]
    regions = []
    for (p, a), (q, b) in zip(zip(hull, hull_labels), zip(hull[1:], hull_labels[1:])):
        if a != b and q[0] - p[0] > 3.0 / N_GRID:
            regions.append((a, p[0], b, q[0]))
    return regions


# ---------------------------------------------------------------------------
# Quadratic fits
# ---------------------------------------------------------------------------


def fit_isotherm(T, Te, eutectic_centers, tangent="stable"):
    """
    Quadratic fits at T. At or below Te, or at any T with tangent="solids",
    against the FCC_A1/AL2CU tangent; above Te with tangent="stable", against
    the stable FCC_A1/LIQUID tangent at X_AL_SIDE. Phases in that equilibrium
    are fitted near their equilibrium compositions, the others near their
    eutectic compositions (eutectic_centers).
    """
    system = sample(T)
    if tangent == "solids" or T <= Te + 1e-6:
        equilibrium = solid_tangent(system)
    else:
        equilibrium = system.get_equilibrium([X_AL_SIDE])
        found = sorted(name.split("_")[0] for name, _, _ in equilibrium)
        if found != ["FCC", "LIQUID"]:
            raise ValueError(f"T={T:g} K: expected L + FCC at x_Cu={X_AL_SIDE}, found {found}")
    centers = dict(eutectic_centers)
    # Equilibrium labels miscibility-gap branches, e.g. FCC_A1_0 (Al) vs FCC_A1_1 (Cu)
    centers.update({("FCC_A1" if name.startswith("FCC_A1") else name): comp for name, comp, _ in equilibrium})
    data = IsothermalDiscreteSystem(["CU"], "AL")
    for name in PHASES:
        data.phases[name] = system.phases[name].mask_near_xpoint(centers[name], xdist=XDIST[name])
    return IsothermalQuadraticSystem().from_discrete(data, equilibrium=equilibrium)


def grand_potential(phase, mu):
    """min over c of G - mu c for a 1-component parabola, and the minimizing c."""
    A, B, C, c_ref = phase.A[0, 0], phase.B[0], phase.C, phase.c_ref[0]
    return C - mu * c_ref - (mu - B) ** 2 / (2 * A), c_ref + (mu - B) / A


def common_tangent(a, b):
    """
    Slope mu of the common tangent of parabolas a (left) and b (right), from
    Omega_a(mu) = Omega_b(mu), choosing the root with c_a < c_b.
    """
    Aa, Ba, Ca, ra = a.A[0, 0], a.B[0], a.C, a.c_ref[0]
    Ab, Bb, Cb, rb = b.A[0, 0], b.B[0], b.C, b.c_ref[0]
    # Omega_a - Omega_b = k2 mu^2 + k1 mu + k0
    k2 = -1 / (2 * Aa) + 1 / (2 * Ab)
    k1 = -ra + rb + Ba / Aa - Bb / Ab
    k0 = Ca - Cb - Ba**2 / (2 * Aa) + Bb**2 / (2 * Ab)
    roots = np.roots([k2, k1, k0]) if abs(k2) > 1e-30 else np.array([-k0 / k1])
    for mu in sorted(roots.real[np.isreal(roots)]):
        if grand_potential(a, mu)[1] < grand_potential(b, mu)[1]:
            return float(mu)
    return None


def quadratic_two_phase_regions(system, T):
    """Two-phase regions at T from the parabolas' common tangents."""
    phases = system.at_temperature(T).phases
    order = sorted(phases, key=lambda name: phases[name].c_ref[0])
    regions = []
    for a, b in itertools.combinations(order, 2):
        mu = common_tangent(phases[a], phases[b])
        if mu is None:
            continue
        omega, c_a = grand_potential(phases[a], mu)
        _, c_b = grand_potential(phases[b], mu)
        others = [grand_potential(phases[k], mu)[0] for k in order if k not in (a, b)]
        if all(o >= omega - 1e-9 for o in others) and 0.0 <= c_a and c_b <= X_MAX:
            regions.append((a, c_a, b, c_b))
    return regions


def liquid_margin_quadratic(system, T):
    phases = system.at_temperature(T).phases
    mu = common_tangent(phases["FCC_A1"], phases["AL2CU"])
    return grand_potential(phases["LIQUID"], mu)[0] - grand_potential(phases["FCC_A1"], mu)[0]


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def boundaries(regions_by_T):
    """{(left, right): (T, x_left, x_right) arrays} from per-temperature region lists."""
    out = {}
    for T, regions in regions_by_T:
        for a, xa, b, xb in regions:
            out.setdefault((a, b), []).append((T, xa, xb))
    return {pair: np.array(rows) for pair, rows in out.items()}


def plot_boundaries(ax, bounds, style, label):
    first = True
    for rows in bounds.values():
        # split where temperatures are not contiguous (a region that vanishes and reappears)
        breaks = np.where(np.diff(rows[:, 0]) > 1.5 * np.median(np.diff(rows[:, 0])))[0] + 1
        for part in np.split(rows, breaks):
            for column in (1, 2):
                ax.plot(part[:, column], part[:, 0], **style, label=label if first else None)
                first = False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offsets", type=float, nargs="+", default=[-50.0, 0.0],
                        help="fit temperatures relative to T_e (K)")
    parser.add_argument("--tangent", choices=["stable", "solids"], default="stable",
                        help="tangent above T_e: the stable FCC_A1/LIQUID one, or always FCC_A1/AL2CU")
    parser.add_argument("--c-ref", choices=["fit", "mean"], default="fit",
                        help="fit c_ref as a line in T, or recenter each phase to the mean c_ref first")
    args = parser.parse_args()
    offsets = sorted(args.offsets)

    Te = brentq(liquid_margin_tdb, 805.0, 835.0, xtol=1e-3)
    system_e = sample(Te)
    eq_e = solid_tangent(system_e)
    slope, intercept = eq_e.get_tangent_plane()
    liquid = system_e.phases["LIQUID"]
    x_liquid_e = float(liquid.xdata[np.argmin(liquid.Gdata - (liquid.xdata @ slope + intercept)), 0])
    print(f"TDB eutectic: T_e = {Te:.2f} K, x_L = {x_liquid_e:.4f}, "
          + ", ".join(f"{n} {c[0]:.4f}" for n, c, _ in eq_e))

    eutectic_centers = {("FCC_A1" if name.startswith("FCC_A1") else name): comp for name, comp, _ in eq_e}
    eutectic_centers["LIQUID"] = np.array([x_liquid_e])
    fit_temperatures = [Te + offset for offset in offsets]
    fits = [fit_isotherm(T, Te, eutectic_centers, args.tangent) for T in fit_temperatures]
    system = TemperatureDependentQuadraticSystem.from_isothermal(
        fits, c_ref=None if args.c_ref == "fit" else "mean")
    for name, phase in system.phases.items():
        A_zero = -phase.A[0, 0] / phase.A1[0, 0] if phase.A1[0, 0] else float("inf")
        print(f"{name}: A = {phase.A[0, 0]:.4g} + {phase.A1[0, 0]:.4g} T (zero at {A_zero:.0f} K), "
              f"c_ref = {phase.c_ref[0]:.4f} + {phase.c_ref_1[0]:.3g} T, "
              f"largest residuals {({k: float(f'{r:.3g}') for k, r in phase.fit_residuals.items()})}")
    Te_fit = brentq(lambda T: liquid_margin_quadratic(system, T), 780.0, 880.0, xtol=1e-4)
    print(f"Quadratic eutectic: T_e = {Te_fit:.2f} K")

    temperatures = np.arange(T_RANGE[0], T_RANGE[1] + 0.1, 2.0)
    tdb = boundaries((T, tdb_two_phase_regions(T)) for T in temperatures)
    fine = np.arange(T_RANGE[0], T_RANGE[1] + 0.01, 0.25)
    quad = boundaries((T, quadratic_two_phase_regions(system, T)) for T in fine)
    # Highest temperature with a quadratic L + FCC region inside 0 <= x_Cu
    T_fcc_top = quad[("FCC_A1", "LIQUID")][:, 0].max()
    print(f"Quadratic L + FCC region reaches up to {T_fcc_top:.1f} K (TDB: Al melts at about 933 K)")

    ink, accent, muted = "#1f1f1f", "#d1495b", "#8a8a8a"
    fig, ax = plt.subplots(figsize=(7.0, 5.2), constrained_layout=True)
    ax.axhspan(fit_temperatures[0], fit_temperatures[-1], color="#f2e6e8", zorder=0)
    for T in fit_temperatures:
        ax.axhline(T, color=accent, lw=0.8, ls=":", zorder=1)
    ax.text(0.335, fit_temperatures[0] + 12.0, "fit range", color=accent, ha="right", va="center", fontsize=9)
    plot_boundaries(ax, tdb, dict(color=ink, lw=1.8), "TDB (convex hull)")
    plot_boundaries(ax, quad, dict(color=accent, lw=1.6, ls="--"), "quadratic, linear in T")
    ax.hlines(Te, 0.026, 0.3257, color=ink, lw=1.8)
    ax.hlines(Te_fit, quad[("FCC_A1", "AL2CU")][-1, 1], quad[("FCC_A1", "AL2CU")][-1, 2],
              color=accent, lw=1.6, ls="--")

    for x, T, text, ha in [(0.15, 915, "L", "center"), (0.065, 868, "L + FCC", "center"),
                           (0.27, 850, r"L + $\theta$", "center"), (0.17, 760, r"FCC + $\theta$", "center"),
                           (0.002, 810, "FCC", "left")]:
        ax.text(x, T, text, color=muted, ha=ha, va="center", fontsize=10)
    if T_fcc_top < T_RANGE[1] - 5.0:
        # Where the quadratic L + FCC region leaves the diagram (pure Al melts at 933 K in the TDB)
        ax.plot([0.0], [T_fcc_top], "o", color=accent, ms=5, clip_on=False, zorder=5)
        ax.text(0.03, 836, f"quadratic L + FCC\nends at {T_fcc_top:.0f} K\n(Al melts at 933 K)",
                color=accent, fontsize=8.5, ha="left", va="center", linespacing=1.3)
    ax.set_xlim(0.0, 0.34)
    ax.set_ylim(*T_RANGE)
    ax.set_xlabel(r"mole fraction Cu, $x_\mathrm{Cu}$")
    ax.set_ylabel("temperature (K)")
    names = [f"{T:.0f} K" + (" (T$_e$)" if offset == 0 else "") for T, offset in zip(fit_temperatures, offsets)]
    listed = " and ".join(names) if len(names) == 2 else ", ".join(names[:-1]) + " and " + names[-1]
    notes = []
    if args.tangent == "solids":
        notes.append(r"FCC/$\theta$ tangent at every temperature")
    if args.c_ref == "mean":
        notes.append("each phase recentered to its mean c$_{ref}$")
    method = "\n" + ", ".join(notes) if notes else ""
    ax.set_title(f"Al-Cu: TDB vs quadratic fits at {listed}{method}", fontsize=11)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    suffix = "" if offsets == [-50.0, 0.0] else "_" + "_".join(f"{o:+g}" for o in offsets)
    suffix += "_solids-tangent" if args.tangent == "solids" else ""
    suffix += "_mean-c-ref" if args.c_ref == "mean" else ""
    out = HERE / f"alcu_temperature_dependent_phase_diagram{suffix}.png"
    fig.savefig(out, dpi=160)
    print("Saved", out)


if __name__ == "__main__":
    main()
