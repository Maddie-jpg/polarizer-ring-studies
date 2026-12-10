"""
Misaligned and corrected seed tracking of the FULL injected distribution.

The seed study from macroparticles.py on its own: every particle in the beam
file (not the moment-based core, not a 500-particle sample) is matched into
the ring at the injection marker and tracked for NUM_TURNS turns with quantum
radiation, on each misaligned seed and on the same seed after orbit
correction.

Needs macroparticles.py to have been run for the same lattice, because the
matching uses the injected beam's core Twiss and dispersion from its
TwissResults.json (exactly the values macroparticles.py matches with).
The tracking energy is the optimal energy of the perfect ring from the
macroparticles.py energy scan, set as E_TRACK_MEV below (2825.3 MeV).

Settings (environment variables, all optional)
    DESIGN, CONFIG, PHASE, CHANGES   lattice, as for every other script
    SEEDS              e.g. "100,200,300,400,500" (default, as macroparticles.py)
    NUM_TURNS          default 7000
    N_PARTICLES        track a random sample of this many instead of every particle
    SEED_ENERGY_MEV    tracking energy [MeV] instead of E_TRACK_MEV
    ENERGY_COMPRESSOR  1 to apply the energy compressor, as in macroparticles.py
    OMP_THREADS        cores for the tracking: 'auto' (default, all) or a number
    REPLOT             1 to only redraw the figure from survival_counts.csv

Output: Results/D*/C*/<phase>deg_<changes>/InjectionEfficiency/SeedStudyFullBeam/
    survival_vs_turns_seeds.pdf / .png   (a) misaligned, (b) corrected
    survival_counts.csv     surviving particles after every turn, per seed
    seed_summary.csv        tunes, Bmag and final efficiency per seed
"""

import os
import time
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xtrack as xt
import xpart as xp
import xobjects as xo

import config as cfg
import paths
import LatticeBuild.misalignments_corrections as mc

xo.context_cpu.allow_no_prebuilt_kernel = True

# %% Settings
study = paths.study_from_env()
design, config, phase, changes = (study['design'], study['config'],
                                  study['phase'], study['changes'])

SEEDS = [int(s) for s in os.environ.get('SEEDS', '100,200,300,400,500').split(',')]
NUM_TURNS = int(os.environ.get('NUM_TURNS', 7000))
N_PARTICLES = os.environ.get('N_PARTICLES')
# Optimal injection energy of the perfect ring (from the macroparticles.py
# energy scan) [MeV]. Change it here for another lattice, or per run with
# SEED_ENERGY_MEV.
E_TRACK_MEV = float(os.environ.get('SEED_ENERGY_MEV', 2825.3))
RF_VOLTAGE = 8e6                      # per cavity, as in macroparticles.py
MARKER = 'TripletInject'
RAND_NUM = 74

ENERGY_COMPRESSOR_ON = os.environ.get('ENERGY_COMPRESSOR', 'false').strip().lower() \
    not in ('0', 'false', 'off', 'no')

out_dir = paths.results_dir(design, config, phase, changes=changes,
                            metric='InjectionEfficiency', sub='SeedStudyFullBeam')
# Setup (misalignments, orbit correction, twiss) runs serially; the long
# tracking runs on OMP_THREADS cores ('auto' = all, or a number).
OMP_THREADS = os.environ.get('OMP_THREADS', 'auto')
OMP_THREADS = OMP_THREADS if OMP_THREADS == 'auto' else int(OMP_THREADS)
context = xo.ContextCpu(omp_num_threads=0)
context_mt = xo.ContextCpu(omp_num_threads=OMP_THREADS)


# %% Plot: (a) misaligned and (b) corrected, dissertation style
INSET_TURNS = 300           # the first turns, shown in the corrected panel's inset
FIG_WIDTH = 6.3             # A4 text width [in]


def plot_survival(counts, seeds, num_turns, out_dir):
    """Two-panel survival figure from the surviving-particle counts per turn
    ({'misaligned_<seed>': array, 'corrected_<seed>': array, ...}).

    (a) misaligned seeds on 0-100 %.
    (b) corrected seeds zoomed on the plateau they settle on, so the seeds
        can be told apart; the inset shows the first INSET_TURNS turns, where
        the losses happen, from 100 % down.
    """
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['cmr10', 'Computer Modern Roman',
                                               'DejaVu Serif'],
        'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True,
        'axes.unicode_minus': False,
        'font.size': 10, 'axes.labelsize': 11, 'legend.fontsize': 9,
        'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'xtick.major.size': 4, 'ytick.major.size': 4,
        'xtick.minor.size': 2, 'ytick.minor.size': 2,
        'axes.linewidth': 0.8, 'grid.color': '0.88', 'grid.linewidth': 0.6,
        'legend.edgecolor': '0.8', 'legend.fancybox': True,
        'savefig.bbox': 'tight', 'savefig.facecolor': 'white',
    })
    colors = dict(zip(seeds, [f'C{i}' for i in range(len(seeds))]))
    turns = np.arange(num_turns + 1)
    pct = {k: 100 * np.asarray(v, dtype=float) / v[0] for k, v in counts.items()}

    def seed_curves(ax, tag, decimals, **legend_kw):
        for seed in seeds:
            y = pct[f'{tag}_{seed}']
            ax.plot(turns, y, color=colors[seed], lw=1.3, drawstyle='steps-post',
                    label=f'seed {seed} ({y[-1]:.{decimals}f}%)')
        ax.set_xlim(0, num_turns)
        ax.grid(True, which='major')
        legend_kw.setdefault('columnspacing', 2.0)
        ax.legend(framealpha=1.0, handlelength=2.2, **legend_kw)

    def panel_title(ax, letter, text):
        ax.text(0.0, 1.015, f'({letter})', transform=ax.transAxes, ha='left',
                va='bottom', fontsize=12, fontfamily=['cmb10', 'serif'])
        ax.text(0.08, 1.015, text, transform=ax.transAxes, ha='left', va='bottom',
                fontsize=12)

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(FIG_WIDTH, 0.81 * FIG_WIDTH),
                                     sharex=True)
    fig.subplots_adjust(hspace=0.16)

    seed_curves(ax_a, 'misaligned', 1, loc='upper right',
                bbox_to_anchor=(0.97, 0.82), ncol=3)
    ax_a.set_ylim(-1.5, 101.5)
    ax_a.set_ylabel('Surviving beam [%]')
    panel_title(ax_a, 'a', 'Misaligned')

    # (b) zoomed on the plateau after the first INSET_TURNS turns, with room
    # above it for the inset and the legend.
    n_in = min(INSET_TURNS, num_turns)
    plateau = np.concatenate([pct[f'corrected_{s}'][n_in:] for s in seeds])
    lo, hi = plateau.min(), plateau.max()
    span = max(hi - lo, 0.05)
    ax_b.set_ylim(lo - 0.35 * span, min(hi + 2.6 * span, 100.3))
    seed_curves(ax_b, 'corrected', 2, loc='upper right',
                bbox_to_anchor=(0.995, 0.975), ncol=1)
    ax_b.set_ylabel('Surviving beam [%]')
    ax_b.set_xlabel('Turn')
    panel_title(ax_b, 'b', 'Corrected')

    axin = ax_b.inset_axes([0.11, 0.45, 0.42, 0.48])
    for seed in seeds:
        axin.plot(turns[:n_in + 1], pct[f'corrected_{seed}'][:n_in + 1],
                  color=colors[seed], lw=1.0, drawstyle='steps-post')
    # Every seed starts with the whole beam: mark it, and start the axis just
    # before turn 0 so the first-turn drop is not hidden behind the spine.
    axin.axhline(100, color='0.5', lw=0.7, ls='--', zorder=0)
    axin.plot(0, 100, 'o', ms=4, color='black', zorder=5)
    low_in = min(pct[f'corrected_{s}'][:n_in + 1].min() for s in seeds)
    pad_in = max(0.06 * (100 - low_in), 0.05)
    axin.set_xlim(-0.03 * n_in, n_in)
    axin.set_ylim(low_in - pad_in, 100 + pad_in)
    axin.tick_params(labelsize=9)
    axin.set_xlabel('Turn', fontsize=9, labelpad=1)
    axin.grid(True, which='major')

    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'survival_vs_turns_seeds.{ext}'), dpi=300)
    return fig


# Redraw the figure from a finished run's survival_counts.csv, no tracking.
if os.environ.get('REPLOT', '').strip().lower() in ('1', 'true', 'yes', 'on'):
    counts_df = pd.read_csv(os.path.join(out_dir, 'survival_counts.csv'), index_col=0)
    seeds_done = sorted({int(c.split('_')[1]) for c in counts_df.columns})
    plot_survival({c: counts_df[c].values for c in counts_df.columns},
                  seeds_done, len(counts_df) - 1, out_dir)
    print(f'Replotted from {out_dir}/survival_counts.csv')
    plt.show()
    raise SystemExit


# %% Helpers (the same as in macroparticles.py)
def insert_marker_in_drift(pdr, ring, drift_name='DrTripl', occurrence=3,
                           marker_name=MARKER):
    """Marker at the middle of the `occurrence`-th plain `drift_name`."""
    names = ring.element_names
    pattern = re.compile(rf'^{re.escape(drift_name)}(::\d+)?$')
    idx = [i for i, n in enumerate(names) if pattern.match(n)][occurrence]
    s_start = ring.get_s_position()[idx]
    s_center = s_start + ring.element_dict[names[idx]].length / 2
    ring.insert(pdr.new(marker_name, xt.Marker), at=s_center)
    return marker_name


def optics_match_transform(pos, ang, beta1, alpha1, beta2, alpha2):
    pos_m = np.sqrt(beta2 / beta1) * pos
    ang_m = ((alpha1 - alpha2) / np.sqrt(beta1 * beta2)) * pos + np.sqrt(beta1 / beta2) * ang
    return pos_m, ang_m


def betatron_mismatch(beta1, alpha1, beta2, alpha2):
    gamma1 = (1 + alpha1**2) / beta1
    gamma2 = (1 + alpha2**2) / beta2
    H = 0.5 * (beta2 * gamma1 - 2 * alpha1 * alpha2 + beta1 * gamma2)
    return H, H + np.sqrt(max(H**2 - 1, 0.0))


def match_coordinates(df_in, p0c_ref, beta0_ref, ring_row, beam):
    """Particle coordinates matched to the ring optics at the marker: remove
    the beam's own dispersion, transform the betatron part from the beam's
    Twiss to the ring's, then add the ring's dispersion."""
    delta = (df_in['p[MeV/c]'].values * 1e6 - p0c_ref) / p0c_ref
    bxb, axb = beam['x']['beta'], beam['x']['alpha']
    byb, ayb = beam['y']['beta'], beam['y']['alpha']
    dxb, ddxb = beam['x']['dispersion'] * 1e-3, beam['x']['dispersion_prime'] * 1e-3
    dyb, ddyb = beam['y']['dispersion'] * 1e-3, beam['y']['dispersion_prime'] * 1e-3

    x = df_in['x[mm]'].values * 1e-3 - dxb * delta
    px = df_in['xp[mrad]'].values * 1e-3 - ddxb * delta
    y = df_in['y[mm]'].values * 1e-3 - dyb * delta
    py = df_in['yp[mrad]'].values * 1e-3 - ddyb * delta
    x, px = optics_match_transform(x, px, bxb, axb, ring_row['betx'], ring_row['alfx'])
    y, py = optics_match_transform(y, py, byb, ayb, ring_row['bety'], ring_row['alfy'])
    x += ring_row['dx'] * delta
    px += ring_row['dpx'] * delta
    y += ring_row['dy'] * delta
    py += ring_row['dpy'] * delta

    t_mm = df_in['t[mm/c]'].values
    zeta = (np.mean(t_mm) - t_mm) * 1e-3 * beta0_ref
    return x, px, y, py, delta, zeta


def optics_at_marker(tw):
    row = tw.rows[MARKER]
    return {k: float(row[k][0]) for k in ('betx', 'alfx', 'bety', 'alfy',
                                          'dx', 'dpx', 'dy', 'dpy')}


def make_particles(df_in, e_mev, ring_row):
    p0c = e_mev * 1e6
    ref = xp.Particles(p0c=p0c, mass0=xp.ELECTRON_MASS_EV)
    x, px, y, py, delta, zeta = match_coordinates(df_in, p0c, ref.beta0[0], ring_row, beam)
    return xp.Particles(_context=context_mt, p0c=p0c, mass0=xp.ELECTRON_MASS_EV,
                        x=x, px=px, y=y, py=py, zeta=zeta, delta=delta)


def survival_per_turn(line, particles, num_turns):
    """Track without a turn-by-turn monitor (the full beam for 7000 turns would
    not fit in memory) and rebuild the survival count of every turn from the
    turn each lost particle was lost on. counts[t] = alive after t turns."""
    n = len(particles.x)
    line.track(particles, num_turns=num_turns, with_progress=True)
    state = context_mt.nparray_from_context_array(particles.state)
    at_turn = context_mt.nparray_from_context_array(particles.at_turn)
    lost_turn = np.sort(at_turn[state <= 0])
    turns = np.arange(num_turns + 1)
    return n - np.searchsorted(lost_turn, turns, side='left')


# %% The full injected beam
df = pd.read_csv(cfg.INJECTED_BEAM_FILE, sep=r'\s+')
if ENERGY_COMPRESSOR_ON:
    R56, Vdeb, Phasdeb = 0.352963, -0.048365, 0.29229
    k_rf = 2 * np.pi * 3e9 / 299792458
    Eref = df['p[MeV/c]'].mean()
    delta_i = df['p[MeV/c]'] / Eref - 1
    z_f = df['t[mm/c]'] * 1e-3 + R56 * delta_i
    df['t[mm/c]'] = z_f
    df['p[MeV/c]'] = Eref * (1 + delta_i + Vdeb * np.sin(k_rf * z_f + Phasdeb))
if N_PARTICLES:
    df = df.sample(n=min(int(N_PARTICLES), len(df)), random_state=RAND_NUM)
print(f'Tracking {len(df)} particles of the full injected distribution '
      f'(energy compressor {"ON" if ENERGY_COMPRESSOR_ON else "OFF"}), '
      f'OpenMP threads: {OMP_THREADS}')

beam = paths.load_injected_beam(design, config, phase, changes)
p_ref_mev = float(beam.get('metadata', {}).get('p_mean_mev', df['p[MeV/c]'].mean()))
print(f"Beam core Twiss (macroparticles.py): beta_x={beam['x']['beta']:.3f} m, "
      f"alpha_x={beam['x']['alpha']:.3f}, beta_y={beam['y']['beta']:.3f} m, "
      f"alpha_y={beam['y']['alpha']:.3f}")


# %% Perfect ring, started at the injection marker
pdr = paths.load_lattice(design, config, 'perfect', phase, changes)
ring = pdr.lines['ring']
insert_marker_in_drift(pdr, ring)
ring.cycle(name_first_element=MARKER, inplace=True)
ring.element_dict['RFCav'].voltage = RF_VOLTAGE
ring.element_dict['RFCav_1'].voltage = RF_VOLTAGE
mc.insert_bpms_and_correctors(pdr, design, config)
ring.configure_radiation(model='mean')
ring.build_tracker(_context=context)
tw_perfect = ring.twiss6d()
opt_perfect = optics_at_marker(tw_perfect)
print(f'Perfect ring: Qx={tw_perfect.qx:.4f}, Qy={tw_perfect.qy:.4f}')


# %% Tracking energy
print(f'Tracking energy: {E_TRACK_MEV:.3f} MeV')
e_track = E_TRACK_MEV

# As in macroparticles.py: the ring's reference momentum (which the RF keys
# off) is left at the mean momentum of the beam core after its energy scan,
# and the seed lines are copies of that ring; the particles carry e_track.
ring.particle_ref = xp.Particles(p0c=p_ref_mev * 1e6, mass0=xp.ELECTRON_MASS_EV)


# %% Seeds
records, counts = [], {}
for correct, tag in ((False, 'misaligned'), (True, 'corrected')):
    for seed in SEEDS:
        print(f'\n=== Seed {seed} ({tag}) ===')
        t0 = time.time()
        line = mc.prepare_seed_line(ring, seed, correct=correct,
                                    sigma=cfg.MISALIGN_SIGMA, context=context)

        # Match to this seed's optics at the marker, as macroparticles.py does.
        # A misaligned ring often has no closed orbit: then the beam is matched
        # to the design optics, which is what the transfer line delivers anyway.
        try:
            tw = line.twiss6d()
            opt, qx, qy, matched_to = optics_at_marker(tw), tw.qx, tw.qy, 'seed'
        except Exception as err:
            print(f'  no closed orbit / twiss for this seed ({type(err).__name__}): '
                  f'matching to the perfect-ring optics')
            opt, qx, qy, matched_to = opt_perfect, np.nan, np.nan, 'perfect'

        _, bmag_x = betatron_mismatch(opt['betx'], opt['alfx'],
                                      opt_perfect['betx'], opt_perfect['alfx'])
        _, bmag_y = betatron_mismatch(opt['bety'], opt['alfy'],
                                      opt_perfect['bety'], opt_perfect['alfy'])

        line.discard_tracker()
        line.build_tracker(_context=context_mt)
        line.configure_radiation(model='quantum')
        particles = make_particles(df, e_track, opt)
        n_alive = survival_per_turn(line, particles, NUM_TURNS)

        eff = 100 * n_alive[-1] / n_alive[0]
        print(f'  Qx={qx:.4f}, Qy={qy:.4f}, Bmag_x={bmag_x:.4f}, Bmag_y={bmag_y:.4f}; '
              f'survival after {NUM_TURNS} turns: {n_alive[-1]}/{n_alive[0]} '
              f'({eff:.2f}%)  [{time.time() - t0:.0f} s]')
        counts[f'{tag}_{seed}'] = n_alive
        records.append(dict(mode=tag, seed=seed, qx=qx, qy=qy,
                            bmag_x=bmag_x, bmag_y=bmag_y, matched_to=matched_to,
                            n_injected=int(n_alive[0]), n_survived=int(n_alive[-1]),
                            efficiency_pct=eff))

        # Save as we go, so a stopped run keeps the seeds already done.
        pd.DataFrame(counts).rename_axis('turn').to_csv(
            os.path.join(out_dir, 'survival_counts.csv'))
        pd.DataFrame(records).to_csv(os.path.join(out_dir, 'seed_summary.csv'), index=False)


# %% Plot
plot_survival(counts, SEEDS, NUM_TURNS, out_dir)
print('\n' + pd.DataFrame(records).to_string(index=False))
print(f'\nSaved to {out_dir}')
plt.show()
