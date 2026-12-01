'''KSCED on GPU4PySCF's multigrid (multigrid_v2.MultiGridNumInt), Gamma point
and k-points (SCF only; k-point forces stay on mono/kgrad.py).

With k-points nothing below changes except step 1, which averages D_A(k) over
k, and step 3, which returns one Fock matrix per k-point: rho_B and B's
potential are real, k-independent mesh arrays.

Multigrid splits a KS potential build into three steps, and KSCED only changes
the middle one:

  1. D_A -> rho_A(G) (and its gradient for GGA) by per-shell-pair collocation,
     then rho_A(r) on the mesh by one inverse FFT;
  2. pointwise on the mesh: XC(rho_A + rho_B), T_nad = T(rho_A + rho_B) - T(rho_A),
     plus B's stored potential (v_J^B, or v_es^B = v_J^B + v_loc^B) and an
     optional external potential (QM/MM field), all as one weighted potential;
  3. FFT to G, GGA divergence folded in, J[rho_A] added in G, and one
     convert_xc_on_g_mesh_to_fock for the matrix, or
     convert_xc_on_g_mesh_to_fock_gradient for the AO-centre (Pulay) force.

rho_B and B's potential live on the same mesh (A's multigrid numint must use
the FFTDF mesh B was stored on). Nothing scales with the cell's empty space:
multigrid tasks are local to each shell pair.
'''
import functools

import numpy

from pyscf.ksced.arrays import to_host as _host


def is_multigrid(ni):
    try:
        from gpu4pyscf.pbc.dft import multigrid_v2
    except ImportError:
        return False
    return isinstance(ni, multigrid_v2.MultiGridNumInt)


def check_same_cell(cell, mg_cell):
    '''Raise unless cell is the geometry the multigrid numint was built on.

    The multigrid route collocates on mg_cell's shell pairs and mesh; a
    different cell passed to get_veff would be ignored, giving a wrong veff.
    '''
    if cell is mg_cell:
        return
    same = (cell.nao == mg_cell.nao and cell.natm == mg_cell.natm
            and numpy.array_equal(numpy.asarray(cell.mesh), numpy.asarray(mg_cell.mesh))
            and numpy.allclose(cell.lattice_vectors(), mg_cell.lattice_vectors())
            and numpy.allclose(cell.atom_coords(), mg_cell.atom_coords()))
    if not same:
        raise ValueError(
            'KSCED multigrid: get_veff was given a cell that differs from the '
            'one the multigrid numint was built on. Call mf.reset(cell) (and '
            'rebuild the environment if B moved) before using a new geometry.')


def check_hermi(hermi):
    if hermi != 1:
        raise NotImplementedError(
            'KSCED multigrid supports hermi=1 only; got %r' % hermi)


def _kpts_for(mf, env):
    '''(nk, 3) k-points of the multigrid collocation: (1, 3) zeros at Gamma,
    else B's k-point set, which A must share. None when they differ.'''
    if env.kpts is None:
        return numpy.zeros((1, 3))
    kq = numpy.reshape(_host(env.kpts), (-1, 3))
    ka = numpy.reshape(_host(getattr(mf, 'kpts', kq)), (-1, 3))
    if ka.shape != kq.shape or not numpy.allclose(ka, kq, rtol=0, atol=1e-12):
        return None
    return kq


# Thomas-Fermi on the GPU, written out. Through eval_xc_eff, LDA_K_TF takes 50x
# longer than PBE on the same mesh (1.5 s per call on 54 M points, H200).
# e = C_F rho^(2/3) per electron, v = 5/3 C_F rho^(2/3); like libxc, points with
# rho < TF_DENS_THRESHOLD (libxc's default dens_threshold) give e = v = 0.
TF_CF = 0.3 * (3 * numpy.pi**2)**(2. / 3)
TF_DENS_THRESHOLD = 1e-15


XC_LDA_K_TF = 50        # libxc id


@functools.lru_cache(maxsize=64)
def _is_tf(code):
    from pyscf.dft import libxc
    try:
        hyb, fn_facs = libxc.parse_xc(code)
    except (KeyError, ValueError, TypeError):
        return False
    return (not any(hyb) and len(fn_facs) == 1
            and fn_facs[0][0] == XC_LDA_K_TF and fn_facs[0][1] == 1)


def is_tf(code):
    '''True when code is plain Thomas-Fermi in any libxc spelling
    ('LDA_K_TF', 'lda_k_tf,', 'XC_LDA_K_TF', 50).'''
    if not isinstance(code, (str, int)):
        return False
    return _is_tf(code)


def tf_eval(rho0, nvar=1):
    '''(exc, v) of LDA_K_TF at density rho0 (ngrids,); v padded to (nvar, ngrids).'''
    import cupy as cp
    r = cp.where(rho0 >= TF_DENS_THRESHOLD, rho0, 0.0)
    r23 = cp.cbrt(r)**2
    exc = TF_CF * r23
    v = cp.zeros((nvar, rho0.size))
    v[0] = (5. / 3) * TF_CF * r23
    return exc, v


def ksced_potential_g(mf, dm):
    '''Folded G-space KS potential of A in B, and its energies.

    Returns a dict with
      w_g       (ngrids,) complex: FFT(w * v_total(r)), GGA divergence folded in,
                plus coulG * rho_A(G); feed to convert_xc_on_g_mesh_to_fock(_gradient)
      rho_a     (nvar, ngrids) rho_A(r) and its gradient on the mesh (e / Bohr^3)
      e_xc_t, t_t, t_a, ecoul_aa, e_ab_half, e_vloc_b, e_ext
    or None when this route does not apply (then the caller raises).
    '''
    import cupy as cp
    from gpu4pyscf.pbc.dft import multigrid_v2 as mg2
    from gpu4pyscf.pbc import tools
    ni = mf._numint
    cell = ni.cell
    env = mf.with_env
    if env.polarized:
        return None
    # rho_B and v_J[rho_B] are real, k-independent mesh arrays (B's k-point
    # dm_B is averaged over k when collocated), so only A's side sees k.
    kq = _kpts_for(mf, env)
    if kq is None:
        return None
    xct, tt = ni._xc_type(mf.xc), ni._xc_type(mf.t_nad)
    if xct not in ('LDA', 'GGA') or tt not in ('LDA', 'GGA'):
        return None
    ftype = 'GGA' if 'GGA' in (xct, tt) else 'LDA'
    nvar = 4 if ftype == 'GGA' else 1
    # rho_B and B's potential are stored on B's FFTDF mesh by B's own numint.
    mesh_b = env._mesh_data(env.mf_b._numint, env._k(None))
    if mesh_b is None:
        return None
    mesh = tuple(int(n) for n in ni.mesh)
    if mesh != tuple(int(n) for n in env.mol_b.mesh):
        return None
    ngrids = int(numpy.prod(mesh))
    w = cell.vol / ngrids
    if ni.sorted_gaussian_pairs is None or getattr(ni, '_ksced_xc_type', None) != ftype:
        ni.build(ftype)
        ni._ksced_xc_type = ftype

    dm = cp.asarray(dm)
    if env.kpts is None and cp.iscomplexobj(dm):
        dm = dm.real
    # k-averaged over the (nk, nao, nao) dm at k; one 2-D dm at Gamma.
    density = mg2.evaluate_density_on_g_mesh(ni, dm, kq, ftype)   # (1, nvar, N) in G
    rho_a_g = density[0, 0].copy()
    rho_a = mg2.ifft_in_place(density.reshape(-1, *mesh)).real.reshape(-1, ngrids)[:nvar] / w
    rho_a = cp.ascontiguousarray(rho_a)
    rho_t = rho_a + cp.asarray(mesh_b.rho())[:nvar]

    # Functionals through B's uniform numint: the multigrid numint's libxc
    # hook is not set up for every functional (kinetic ones raise).
    xcni = env.mf_b._numint

    def functional(code, rho):
        if is_tf(code):
            return tf_eval(rho[0], nvar)
        xctype = xcni._xc_type(code)
        r = rho[:1] if xctype == 'LDA' else rho[:4]
        exc, v = xcni.eval_xc_eff(code, r, deriv=1, xctype=xctype, spin=0)[:2]
        v = v.reshape(-1, ngrids)
        if v.shape[0] < nvar:
            v = cp.concatenate([v, cp.zeros((nvar - v.shape[0], ngrids))])
        return cp.ravel(exc), v

    exc_x, v_x = functional(mf.xc, rho_t)
    e_tt, v_tt = functional(mf.t_nad, rho_t)
    e_ta, v_ta = functional(mf.t_nad, rho_a)
    den_t, den_a = rho_t[0] * w, rho_a[0] * w
    out = dict(rho_a=rho_a,
               e_xc_t=float(den_t.dot(exc_x)),
               t_t=float(den_t.dot(e_tt)),
               t_a=float(den_a.dot(e_ta)),
               n_total=float(den_t.sum()))

    # B's potential (weight folded in), real space on the same mesh.
    if env.ves_on_mesh():
        v_b = cp.asarray(env.v_es_b_weighted()).reshape(-1)
        out['e_vloc_b'] = float(rho_a[0].dot(cp.asarray(env.vloc_b_weighted()).reshape(-1)))
    else:
        v_b = cp.asarray(mesh_b.vj()).reshape(-1)
        out['e_vloc_b'] = 0.0
    out['e_ab_half'] = 0.5 * float(rho_a[0].dot(v_b))
    wv = (v_x + v_tt - v_ta) * w
    wv[0] += v_b
    out['e_ext'] = 0.0
    ext = getattr(mf, 'ext_potential', None)
    if ext is not None:
        v_ext = cp.asarray(ext, dtype=float).reshape(-1) * w
        wv[0] += v_ext
        out['e_ext'] = float(rho_a[0].dot(v_ext))

    # To G: GGA divergence folded in, as multigrid_v2.nr_rks does; J[rho_A] in G.
    w_g = mg2.fft_in_place(cp.asarray(wv, dtype=numpy.complex128).reshape(-1, *mesh)).reshape(-1, ngrids)
    Gv = mg2.get_Gv(cell, mesh)
    if ftype == 'GGA':
        w_g = w_g[0] - cp.einsum('gp,pg->p', w_g[1:4], Gv) * 1j
    else:
        w_g = w_g[0]
    coul_g = rho_a_g * tools.get_coulG(cell, Gv=Gv)
    out['ecoul_aa'] = float((rho_a_g.conj().dot(coul_g)).real) * 0.5 / cell.vol
    out['w_g'] = w_g + coul_g
    out['rho_a_g'] = rho_a_g
    out['kq'] = kq
    return out


def ksced_veff(mf, dm):
    '''(veff, ecoul, exc, e_tnad, e_ab_half, e_vloc_b): the fused-route tuple, on multigrid.'''
    import cupy as cp
    from gpu4pyscf.pbc.dft import multigrid_v2 as mg2
    p = ksced_potential_g(mf, dm)
    if p is None:
        return None
    env, ni, cell = mf.with_env, mf._numint, mf._numint.cell
    hermi = 1
    max_memory = mf.max_memory
    t_b = env.e_tnad_b_pbc(env.mf_b._numint, cell, mf.grids, mf.t_nad, hermi, None, max_memory)
    e_xc_b = env.e_xc_pbc(env.mf_b._numint, cell, mf.grids, mf.xc, hermi, None, max_memory)
    e_tnad = p['t_t'] - p['t_a'] - t_b
    exc = p['e_xc_t'] + e_tnad - e_xc_b
    kq = p['kq']
    veff = mg2.convert_xc_on_g_mesh_to_fock(ni, p['w_g'].reshape(1, -1), hermi, kq)
    veff = cp.asarray(veff).reshape(len(kq), cell.nao, cell.nao)
    if env.kpts is None:
        veff = veff[0].real          # Gamma RKS: one real matrix
    ecoul = p['ecoul_aa'] + p['e_ab_half'] + p['e_ext']
    mf.e_ext = p['e_ext']
    mf._log_electron_counts(p['n_total'])
    return veff, ecoul, exc, e_tnad, p['e_ab_half'], p['e_vloc_b']


def ksced_grid_gradient(mf, dm, fold_local=False):
    '''((natm, 3) AO-centre gradient, rho_A(G)) of every grid-represented term
    (XC, T_nad, J, B's potential, external); rho_A on the mesh is left on
    mf.grid_density_a. With fold_local, A's own v_loc(G) is added to the
    potential first, so its AO-centre term comes out of the same contraction
    (grad_pp.vne_gradient(fold_local=rho_A(G)) then skips it).'''
    import cupy as cp
    from gpu4pyscf.pbc.dft import multigrid_v2 as mg2
    if mf.with_env.kpts is not None:
        return None         # Gamma only; k-point forces use mono/kgrad.py
    p = ksced_potential_g(mf, dm)
    if p is None:
        return None
    mf.grid_density_a = p['rho_a'][0]
    w_g = p['w_g']
    if fold_local:
        from pyscf.ksced.mono.grad_pp import local_g
        w_g = w_g + cp.asarray(local_g(mf._numint.cell, mf._numint.mesh)).reshape(-1)
    g = mg2.convert_xc_on_g_mesh_to_fock_gradient(
        mf._numint, w_g.reshape(1, 1, -1), cp.asarray(dm), 1, numpy.zeros((1, 3)))
    return cp.asnumpy(cp.asarray(g)).real, p['rho_a_g']
