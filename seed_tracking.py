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
The tracking energy is the optimal energy of the perfect ring, read from the
OptimalEnergy.json macroparticles.py writes; if that file is not there yet it
is found here with the same perfect-ring energy scan (on a 500-particle
sample), or it can be given with SEED_ENERGY_MEV.

Settings (environment variables, all optional)
    DESIGN, CONFIG, PHASE, CHANGES   lattice, as for every other script
    SEEDS              e.g. "100,200,300,400,500" (default, as macroparticles.py)
    NUM_TURNS          default 7000
    N_PARTICLES        track a random sample of this many instead of every particle
    SEED_ENERGY_MEV    tracking energy [MeV]; overrides OptimalEnergy.json
    ENERGY_COMPRESSOR  1 to apply the energy compressor, as in macroparticles.py

Output: Results/D*/C*/<phase>deg_<changes>/InjectionEfficiency/SeedStudyFullBeam/
    survival_vs_turns_seeds.pdf / .png   (a) misaligned, (b) corrected
    survival_counts.csv     surviving particles after every turn, per seed
    seed_summary.csv        tunes, Bmag and final efficiency per seed
"""

import os
import json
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
RF_VOLTAGE = 8e6                      # per cavity, as in macroparticles.py
MARKER = 'TripletInject'
RAND_NUM = 74

ENERGY_COMPRESSOR_ON = os.environ.get('ENERGY_COMPRESSOR', 'false').strip().lower() \
    not in ('0', 'false', 'off', 'no')

out_dir = paths.results_dir(design, config, phase, changes=changes,
                            metric='InjectionEfficiency', sub='SeedStudyFullBeam')
context = xo.ContextCpu(omp_num_threads=0)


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
    return xp.Particles(_context=context, p0c=p0c, mass0=xp.ELECTRON_MASS_EV,
                        x=x, px=px, y=y, py=py, zeta=zeta, delta=delta)


def survival_per_turn(line, particles, num_turns):
    """Track without a turn-by-turn monitor (the full beam for 7000 turns would
    not fit in memory) and rebuild the survival count of every turn from the
    turn each lost particle was lost on. counts[t] = alive after t turns."""
    n = len(particles.x)
    line.track(particles, num_turns=num_turns, with_progress=True)
    state = context.nparray_from_context_array(particles.state)
    at_turn = context.nparray_from_context_array(particles.at_turn)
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
      f'(energy compressor {"ON" if ENERGY_COMPRESSOR_ON else "OFF"})')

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


# %% Tracking energy: the perfect ring's optimal energy
energy_file = os.path.join(paths.results_dir(design, config, phase, changes=changes,
                                             metric='InjectionEfficiency', sub='perfect'),
                           'OptimalEnergy.json')
if os.environ.get('SEED_ENERGY_MEV'):
    e_track = float(os.environ['SEED_ENERGY_MEV'])
    e_source = 'SEED_ENERGY_MEV'
elif os.path.exists(energy_file):
    with open(energy_file) as f:
        e_track = float(json.load(f)['optimal_energy_mev'])
    e_source = energy_file
else:
    print('No OptimalEnergy.json yet: running the perfect-ring energy scan '
          '(500 particles, 1000 turns per point), as macroparticles.py does')
    df_scan = df.sample(n=min(500, len(df)), random_state=RAND_NUM)
    p0c_avg = p_ref_mev * 1e6
    ref_avg = xp.Particles(p0c=p0c_avg, mass0=xp.ELECTRON_MASS_EV)
    x, px, y, py, _, zeta = match_coordinates(df_scan, p0c_avg, ref_avg.beta0[0],
                                              opt_perfect, beam)
    energies = np.linspace(2.5e3, 3.2e3, 100)
    eff = []
    for e_mev in energies:
        ring.particle_ref = xp.Particles(p0c=e_mev * 1e6, mass0=xp.ELECTRON_MASS_EV)
        p = xp.Particles(_context=context, p0c=e_mev * 1e6, mass0=xp.ELECTRON_MASS_EV,
                         x=x, px=px, y=y, py=py, zeta=zeta,
                         delta=(df_scan['p[MeV/c]'].values - e_mev) / e_mev)
        ring.track(p, num_turns=1000)
        eff.append(100 * np.mean(context.nparray_from_context_array(p.state) > 0))
    e_track = float(energies[int(np.argmax(eff))])
    e_source = 'energy scan in this script'
print(f'Tracking energy: {e_track:.3f} MeV (from {e_source})')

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

        particles = make_particles(df, e_track, opt)
        line.configure_radiation(model='quantum')
        n_alive = survival_per_turn(line, particles, NUM_TURNS)
        line.configure_radiation(model='mean')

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


# %% Plot: (a) misaligned and (b) corrected, dissertation style
INSET_TURNS = 300           # zoom of the first turns in the corrected panel
FIG_WIDTH = 6.3             # A4 text width [in]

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

summary = pd.DataFrame(records)
colors = dict(zip(SEEDS, [f'C{i}' for i in range(len(SEEDS))]))
turns = np.arange(NUM_TURNS + 1)
pct = {k: 100 * v / v[0] for k, v in counts.items()}


def seed_curves(ax, tag, legend_loc, anchor):
    for seed in SEEDS:
        y = pct[f'{tag}_{seed}']
        ax.plot(turns, y, color=colors[seed], lw=1.3, drawstyle='steps-post',
                label=f'seed {seed} ({y[-1]:.1f}%)')
    ax.set_xlim(0, NUM_TURNS)
    ax.grid(True, which='major')
    ax.legend(loc=legend_loc, bbox_to_anchor=anchor, ncol=3, framealpha=1.0,
              handlelength=2.2, columnspacing=2.0)


def panel_title(ax, letter, text):
    ax.text(0.0, 1.015, f'({letter})', transform=ax.transAxes, ha='left',
            va='bottom', fontsize=12, fontfamily=['cmb10', 'serif'])
    ax.text(0.08, 1.015, text, transform=ax.transAxes, ha='left', va='bottom',
            fontsize=12)


fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(FIG_WIDTH, 0.81 * FIG_WIDTH),
                                 sharex=True)
fig.subplots_adjust(hspace=0.16)

seed_curves(ax_a, 'misaligned', 'upper right', (0.97, 0.82))
ax_a.set_ylim(-1.5, 101.5)
ax_a.set_ylabel('Surviving beam [%]')
panel_title(ax_a, 'a', 'Misaligned')

seed_curves(ax_b, 'corrected', 'lower right', (0.99, 0.02))
low = min(pct[f'corrected_{s}'].min() for s in SEEDS)
pad = max(0.06 * (100 - low), 0.2)
ax_b.set_ylim(low - pad, 100 + pad)
ax_b.set_ylabel('Surviving beam [%]')
ax_b.set_xlabel('Turn')
panel_title(ax_b, 'b', 'Corrected')

# Inset: the first INSET_TURNS turns of the corrected seeds, where the
# losses happen.
n_in = min(INSET_TURNS, NUM_TURNS)
low_in = min(pct[f'corrected_{s}'][:n_in + 1].min() for s in SEEDS)
if low_in < 100:
    axin = ax_b.inset_axes([0.30, 0.50, 0.42, 0.46])
    for seed in SEEDS:
        axin.plot(turns[:n_in + 1], pct[f'corrected_{seed}'][:n_in + 1],
                  color=colors[seed], lw=1.0, drawstyle='steps-post')
    pad_in = max(0.06 * (100 - low_in), 0.05)
    axin.set_xlim(0, n_in)
    axin.set_ylim(low_in - pad_in, 100 + pad_in)
    axin.tick_params(labelsize=9)
    axin.set_xlabel('Turn', fontsize=9, labelpad=1)
    axin.grid(True, which='major')
    ax_b.indicate_inset_zoom(axin, edgecolor='0.55', alpha=0.8)

for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(out_dir, f'survival_vs_turns_seeds.{ext}'), dpi=300)

print('\n' + summary.to_string(index=False))
print(f'\nSaved to {out_dir}')
plt.show()
