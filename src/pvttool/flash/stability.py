"""Phase stability tests (Michelsen 1982, Fluid Phase Equilib. 9, 1-19)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pvttool.classes.flash_options import FlashOptions
from pvttool.classes.mixture import Mixture
from pvttool.classes.thermo_model import ThermoModel
from pvttool.flash._fluid import LIQUID, STABLE, VAPOR, Fluid

#: A trial phase this far (in G / RT) below the feed's tangent plane makes the feed unstable.
TPD_MIN = -1e-9
#: Mole fraction of the main component in a near-pure trial phase.
_CORNER = 0.99


@dataclass
class Trial:
    """A stationary point of the tangent-plane distance.

    ``ln_Y`` are its (logarithmic) mole numbers, ``S`` their sum and ``tpd`` its tangent-plane
    distance over RT, ``-ln S`` when converged."""

    ln_Y: np.ndarray
    S: float
    tpd: float
    status: int  # the public flag: 1 stable, 2 unstable, 3 inconclusive


def run_trial(fluid: Fluid, d: np.ndarray, Z_feed: float, ln_Y: np.ndarray, phase: str,
              options: FlashOptions,
              refs: list[tuple[np.ndarray, float]] | None = None,
              tpd_min: float = TPD_MIN) -> Trial:
    """Minimise the tangent-plane distance from ``ln_Y``.

    Successive substitution; after ten steps, Newton's method in the variables 2 sqrt(Y), with the
    absolute values of the Hessian's eigenvalues, so that it goes downhill and finds no saddle
    points.  Near a critical point substitution alone takes hundreds of steps.

    If ``refs`` is supplied, it lists ``(ln_x, Z)`` pairs for already-existing phases; convergence
    to any reference phase counts as trivial.  The tangent-plane distance at such a phase is not 0 but
    as large as the error of the equilibrium between them, which ``tpd_min``, the distance below which
    the trial counts as unstable, has to allow for."""
    def residual(u):
        w = np.exp(u)
        ln_phi, Z, _ = fluid.ln_phi(w, phase)
        return d - ln_phi - u, Z

    def distance(u, r):
        """Michelsen's modified tangent-plane distance, for mole numbers."""
        return 1.0 - float(np.exp(u) @ (r + 1.0))

    ref_list = [(fluid.ln_z, Z_feed)] if refs is None else refs
    r, Z = residual(ln_Y)
    converged = False
    for j in range(options.max_iteration):
        converged = float(r @ r) <= options.convergence_max_error
        trivial = any(
            float(np.sum((ln_Y - ref_ln_x) ** 2)) <= options.trivial_solution_max_error
            and abs(np.log(Z / ref_Z)) < 1e-2
            for ref_ln_x, ref_Z in ref_list
        )
        if converged or trivial:
            converged = True
            break
        if j >= 10:
            root = np.exp(0.5 * ln_Y)
            J = np.eye(fluid.n) + fluid.derivatives(np.exp(ln_Y), phase)[0]
            H = J * np.outer(root, 1.0 / np.maximum(root, 1e-150))
            if np.all(np.isfinite(H)):
                value, vector = np.linalg.eigh(0.5 * (H + H.T))
                step = vector @ (vector.T @ (root * r) / np.maximum(np.abs(value), 1e-4))
                step = step / np.maximum(root, 1e-150)
                step *= min(1.0, 1.0 / np.abs(step).max())
                old = distance(ln_Y, r), r @ r
                for _ in range(8):
                    new = ln_Y + step
                    r_new, Z_new = residual(new)
                    if distance(new, r_new) < old[0] or r_new @ r_new < 0.25 * old[1]:
                        break
                    step *= 0.3
                else:
                    new = None
                if new is not None:
                    ln_Y, r, Z = new, r_new, Z_new
                    continue
        ln_Y = ln_Y + r
        r, Z = residual(ln_Y)

    # At the normalised composition, so that its error is of second order in that of ln_Y
    S = float(np.exp(ln_Y).sum())
    w = np.exp(ln_Y) / S
    tpd = float(w @ (-r)) - np.log(S)
    status = 2 if tpd < tpd_min else 1 if converged else 3
    return Trial(ln_Y, S, tpd, status)


def corners(fluid: Fluid) -> list[np.ndarray]:
    """``ln Y`` of a trial phase rich in each component in turn."""
    out = []
    for i in range(fluid.n):
        w = fluid.z * (1.0 - _CORNER) / max(1.0 - fluid.z[i], 1e-300)
        w[i] = _CORNER
        out.append(np.log(w / w.sum()))
    return out


def feed_potential(fluid: Fluid, phase: str = STABLE) -> tuple[np.ndarray, float, str]:
    """``ln z + ln phi(z)``, the compressibility factor and the phase of the feed."""
    ln_phi, Z, phase = fluid.ln_phi(fluid.z, phase)
    return fluid.ln_z + ln_phi, Z, phase


def vle_trials(fluid: Fluid, options: FlashOptions) -> tuple[list[Trial], list[Trial]]:
    """The vapour-like trial, and the liquid-like ones."""
    d, Z, _ = feed_potential(fluid)
    ln_K = fluid.ln_k_wilson()
    vapor = [run_trial(fluid, d, Z, fluid.ln_z + ln_K, VAPOR, options)]
    starts = [fluid.ln_z - ln_K] + (corners(fluid) if fluid.n > 1 else [])
    return vapor, [run_trial(fluid, d, Z, u, LIQUID, options) for u in starts]


def lle_trials(fluid: Fluid, options: FlashOptions) -> tuple[list[Trial], list[Trial]]:
    """The trials rich in one of the more volatile components, and those rich in one of the less
    volatile ones, all liquid like the feed."""
    d, Z, _ = feed_potential(fluid, LIQUID)
    if fluid.n == 1:
        trial = run_trial(fluid, d, Z, fluid.ln_z, LIQUID, options)
        return [trial], [trial]
    order = np.argsort(-fluid.ln_k_wilson())
    starts = corners(fluid)
    trials = [run_trial(fluid, d, Z, starts[i], LIQUID, options) for i in order]
    half = fluid.n // 2
    return trials[:half], trials[half:]


def stability_test(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> tuple[list[int], float, float, dict]:
    """Michelsen stability test of a single phase at fixed temperature and pressure.

    The feed is taken at the root of the equation of state with the lower Gibbs energy.  It is
    unstable if a trial phase lies below the tangent plane to its Gibbs energy, that is, if the
    trial's mole numbers sum to S > 1.  Test 1 looks for a vapor-like phase, from Wilson's K-values;
    Test 2 for a liquid-like one, from the inverse of Wilson's K-values and from a phase rich in
    each component, so it also detects a split into two liquids.

    Parameters
    ----------
    mixture : Mixture
        Mixture state (temperature, pressure, mole_fraction, bip, components).
    thermo : ThermoModel
        EOS configuration.
    options : FlashOptions, optional
        Convergence tolerances.  Uses FlashOptions defaults if None.

    Returns
    -------
    stability_flags : list[int]
        Two-element list, for Test 1 and Test 2:

        * 1 = stable in this direction (no trial phase with S > 1),
        * 2 = unstable (a trial phase with S > 1: a split is expected),
        * 3 = maximum iterations reached (inconclusive).
    SL : float
        Largest sum of the trial mole numbers in Test 2 (liquid-like).
    SV : float
        Sum of the trial mole numbers in Test 1 (vapor-like).
    result : dict
        Human-readable result with keys ``overall``, ``message``,
        ``test1_message``, ``test2_message``, ``SL``, ``SV``.
    """
    fluid = Fluid(mixture, thermo)
    trials = vle_trials(fluid, options or FlashOptions())
    return _report(fluid, trials, "", ("vapor-like", "liquid-like"), ("vapor", "liquid"))


def stability_lle_test(
    mixture: Mixture,
    thermo: ThermoModel,
    options: FlashOptions | None = None,
) -> tuple[list[int], float, float, dict]:
    """Michelsen stability test of a liquid against a split into two liquids.

    The feed and the trial phases are all evaluated as liquid (``phase="liquid"``).  The trial phases start
    rich in each component in turn: the more volatile components in Test 1, the others in Test 2.

    Parameters
    ----------
    mixture : Mixture
        Mixture state.
    thermo : ThermoModel
        EOS configuration.
    options : FlashOptions, optional
        Convergence tolerances.

    Returns
    -------
    stability_flags : list[int]
        Two-element list (1=stable, 2=unstable, 3=inconclusive), as for :func:`stability_test`.
    SL : float
        Largest sum of the trial mole numbers in Test 2.
    SV : float
        Largest sum of the trial mole numbers in Test 1.
    result : dict
        Human-readable result dict.
    """
    fluid = Fluid(mixture, thermo)
    trials = lle_trials(fluid, options or FlashOptions())
    return _report(fluid, trials, " (LLE)", ("phase A", "phase B"), ("second liquid",) * 2)


def _report(fluid, tests, label, names, phases):
    flags, sums, messages = [], [], []
    for k, trials in enumerate(tests):
        status = {t.status for t in trials}
        flag = 2 if 2 in status else 3 if 3 in status else 1
        flags.append(flag)
        sums.append(max(t.S for t in trials))
        messages.append(f"Test {k + 1} ({names[k]}): " + {
            1: f"stable — no {phases[k]} phase forms.",
            2: f"unstable — a {phases[k]} phase can form.",
            3: "maximum iterations reached — inconclusive."}[flag])
    overall = "unstable" if 2 in flags else "inconclusive" if 3 in flags else "stable"
    state = f"at T={fluid.T:.2f} K, P={fluid.P:.4g} Pa.\n  " + "\n  ".join(messages)
    message = {
        "unstable": f"Mixture is UNSTABLE{label}. Phase split expected {state}",
        "stable": f"Mixture is stable{label}. No phase split detected {state}",
        "inconclusive": f"Stability result is inconclusive{label} {state}"}[overall]
    SV, SL = sums
    return flags, SL, SV, {"overall": overall, "message": message, "test1_message": messages[0],
                           "test2_message": messages[1], "SL": SL, "SV": SV}
