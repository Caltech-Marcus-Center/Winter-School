"""Generate the precomputed data used by ../03_solids.ipynb.

Diamond in its two-atom cell (a = 3.567 Angstrom), GTH pseudopotential, minimal basis gth-szv. Writes

    C_k222_*.h5         density-fitted Coulomb integrals for the seven 2x2x2 k-point meshes of the notebook
    C_gamma_edges.json  band edges at Gamma on n x n x n meshes:
                        Hartree-Fock for n = 2 ... 6, EOM-CCSD for n = 2 and 3

Usage:  python generate.py [integrals] [hf] [ccsd]     (default: all three; existing files and entries are kept)

The functions diamond, hartree_fock, k_index and eom_bands are the ones of the notebook. On a laptop the
integrals take about 5 minutes, Hartree-Fock up to 6x6x6 about 30 minutes, and coupled cluster on the
3x3x3 mesh about 50 minutes: each CCSD iteration costs about 100 times more than on the 2x2x2 mesh.
"""
import json
import os
import sys
import time

import numpy as np
from pyscf.pbc import cc as pbc_cc
from pyscf.pbc import gto as pbc_gto
from pyscf.pbc import scf as pbc_scf
from pyscf.pbc.cc.eom_kccsd_rhf import EOMEA, EOMIP
from pyscf.pbc.tools import madelung

HERE = os.path.dirname(os.path.abspath(__file__))
JSON = os.path.join(HERE, "C_gamma_edges.json")
EV = 27.2114
X, L = np.array([0.5, 0.0, 0.5]), np.array([0.5, 0.5, 0.5])        # in units of the reciprocal lattice vectors


def diamond(element="C", a=3.567, symmetry=False):
    """Two-atom cell of the diamond structure with cubic lattice constant a (Angstrom)."""
    cell = pbc_gto.Cell()
    cell.atom = [[element, (0, 0, 0)], [element, (a / 4, a / 4, a / 4)]]
    cell.a = a / 2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    cell.basis = "gth-szv"
    cell.pseudo = "gth-pade"
    cell.verbose = 0
    cell.space_group_symmetry = symmetry
    return cell.build()


def hartree_fock(cell, kpts, integrals=None):
    """Restricted Hartree-Fock on the k-point mesh `kpts`.

    `integrals` is the file with the density-fitted integrals. It is read if it exists and written otherwise.
    """
    kmf = pbc_scf.KRHF(cell, kpts, exxdiv=None).density_fit(auxbasis="weigend")
    if integrals is not None and os.path.exists(integrals):
        kmf.with_df._cderi = integrals
    elif integrals is not None:
        kmf.with_df._cderi_to_save = integrals
    kmf.kernel()
    assert kmf.converged
    return kmf


def k_index(cell, kpts, k):
    """Index of the mesh point that equals k (scaled coordinates) up to a reciprocal lattice vector."""
    d = cell.get_scaled_kpts(kpts) - k
    return int(np.argmin(np.abs(d - np.round(d)).sum(axis=1)))


def eom_bands(kcc, eris, k_indices, nroots=3):
    """Band energies (eV) at the mesh points `k_indices` from EOM-CCSD, with quasiparticle weights."""
    nocc, nvir = kcc.nocc, kcc.nmo - kcc.nocc
    ip, ea = EOMIP(kcc), EOMEA(kcc)
    imds_ip, imds_ea = ip.make_imds(eris), ea.make_imds(eris)
    valence, conduction, w_val, w_con = [], [], [], []
    for k in k_indices:
        e, r = ip.kernel(nroots=nroots, kptlist=[k], imds=imds_ip)
        assert np.all(ip.converged)
        valence.append(-e[0] * EV)
        w_val.append(np.linalg.norm(r[0][:, :nocc], axis=1) ** 2)
        e, r = ea.kernel(nroots=nroots, kptlist=[k], imds=imds_ea)
        assert np.all(ea.converged)
        conduction.append(e[0] * EV)
        w_con.append(np.linalg.norm(r[0][:, :nvir], axis=1) ** 2)
    return np.array(valence), np.array(conduction), np.array(w_val), np.array(w_con)


DESCRIPTION = ("Diamond, gth-szv, gth-pade, GDF with weigend auxiliary basis, exxdiv=None. Band edges at Gamma "
               "in eV on n x n x n meshes that contain Gamma: highest valence and lowest conduction level. "
               "madelung is the Madelung constant of the supercell in eV.")


def load():
    data = json.load(open(JSON)) if os.path.exists(JSON) else {}
    for key, default in (("description", DESCRIPTION), ("hf", {}), ("ccsd", {})):
        data.setdefault(key, default)
    return data


def save(method, n, entry):
    data = load()                                 # read again: another step may have written in the meantime
    data[method][str(n)] = entry
    with open(JSON, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    print(method, n, entry, flush=True)


def main(steps):
    cell = diamond()
    nocc = cell.nelectron // 2

    # --- integrals for the 2x2x2 meshes of the band structure: Gamma-centred, and shifted along Gamma-X and Gamma-L
    meshes = [("G", np.zeros(3))]
    meshes += [(f"X{t:.3f}", t * X) for t in (0.125, 0.25, 0.375, 0.5)]
    meshes += [(f"L{t:.3f}", t * L) for t in (0.25, 0.5)]
    for name, shift in meshes if "integrals" in steps else []:
        path = os.path.join(HERE, f"C_k222_{name}.h5")
        if not os.path.exists(path):
            t0 = time.time()
            hartree_fock(cell, cell.make_kpts([2, 2, 2], scaled_center=shift), path)
            print(f"{os.path.basename(path)}: {time.time() - t0:.0f} s", flush=True)

    # --- Hartree-Fock: the symmetry of the crystal reduces n^3 k-points to a few inequivalent ones
    symmetric_cell = diamond(symmetry=True)
    for n in (2, 3, 4, 5, 6) if "hf" in steps else []:
        if str(n) in load()["hf"]:
            continue
        t0 = time.time()
        kpts = symmetric_cell.make_kpts([n] * 3, space_group_symmetry=True, time_reversal_symmetry=True)
        kmf = hartree_fock(symmetric_cell, kpts)
        k_gamma = int(np.argmin(np.abs(kpts.kpts_scaled_ibz).sum(axis=1)))
        e = np.array(kmf.mo_energy[k_gamma]) * EV
        save("hf", n, {"nk": n**3, "madelung": float(madelung(cell, kpts.kpts) * EV),
                       "valence": float(e[nocc - 1]), "conduction": float(e[nocc]),
                       "seconds": round(time.time() - t0)})

    # --- coupled cluster
    for n in (2, 3) if "ccsd" in steps else []:
        if str(n) in load()["ccsd"]:
            continue
        t0 = time.time()
        kpts = cell.make_kpts([n] * 3)
        kmf = hartree_fock(cell, kpts, os.path.join(HERE, "C_k222_G.h5") if n == 2 else None)
        kcc = pbc_cc.KRCCSD(kmf)
        kcc.max_memory = 8000                     # keep the integrals in memory (about 2 GB are used for n = 3)
        eris = kcc.ao2mo()
        kcc.kernel(eris=eris)
        assert kcc.converged
        k_gamma = k_index(cell, kpts, np.zeros(3))
        valence, conduction, w_val, w_con = eom_bands(kcc, eris, [k_gamma])
        e = np.array(kmf.mo_energy[k_gamma]) * EV
        save("ccsd", n, {"nk": n**3, "madelung": float(madelung(cell, kpts) * EV),
                         "hf_valence": float(e[nocc - 1]), "hf_conduction": float(e[nocc]),
                         "valence": float(valence[0, 0]), "conduction": float(conduction[0, 0]),
                         "weight_valence": float(w_val[0, 0]), "weight_conduction": float(w_con[0, 0]),
                         "e_corr": float(kcc.e_corr), "seconds": round(time.time() - t0)})


if __name__ == "__main__":
    main(sys.argv[1:] or ["integrals", "hf", "ccsd"])
