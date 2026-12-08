"""Physical constants and unit conventions for via1.eos.

UNITS (used everywhere in via1.eos unless stated otherwise)
  number densities n          : fm^-3
  energy density eps, P, M_U, M_R, Delta M : MeV fm^-3  (eps INCLUDES rest mass)
  chemical potentials, T, masses : MeV  (mu_i are relativistic, i.e. include rest mass)
  entropy density s_dens       : fm^-3 (k_B = 1);  entropy per baryon s = s_dens/n (k_B)
  Conversion: 1 MeV fm^-3 = 1.602176634e33 dyn cm^-2 = 1.782662e12 g cm^-3 (x c^-2)
"""
import numpy as np

HBARC = 197.3269804          # MeV fm
ME = 0.51099895              # MeV
MMU = 105.6583755            # MeV
N0 = 0.16                    # fm^-3 : reference density used for "n/n0" axes in ALL outputs
MEV_FM3_TO_DYN_CM2 = 1.602176634e33
MEV_FM3_TO_G_CM3 = 1.602176634e33 / 2.99792458e10**2   # eps/c^2
MSUN_G = 1.98847e33
G_CGS = 6.67430e-8
C_CGS = 2.99792458e10
PI2 = np.pi ** 2


def zeta_max_cgs(dM_mev_fm3, f_hz=1e3):
    """Peak bulk viscosity zeta_max = Delta M / (2 omega) in g cm^-1 s^-1."""
    return np.asarray(dM_mev_fm3) * MEV_FM3_TO_DYN_CM2 / (2 * 2 * np.pi * f_hz)


def dM_from_zeta_cgs(zeta, f_hz=1e3):
    """Inverse of zeta_max_cgs: Delta M [MeV fm^-3] = 2 omega zeta."""
    return 2 * 2 * np.pi * f_hz * np.asarray(zeta) / MEV_FM3_TO_DYN_CM2
