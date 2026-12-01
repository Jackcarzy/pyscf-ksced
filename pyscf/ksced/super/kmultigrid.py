'''Supermolecular KSCED with k-points on GPU4PySCF's multigrid (multigrid_v2).

A and B share one AO basis (ghost atoms), so rho_A and rho_B are both
collocated by A's multigrid numint from their k-point density matrices:

  1. D_A(k) -> rho_A(G) by multigrid collocation (averaged over k), one inverse
     FFT to the mesh; rho_B the same way, once per environment (cached);
  2. pointwise on the mesh: XC(rho_A + rho_B), T(rho_A + rho_B) - T(rho_A),
     and the B energies XC(rho_B), T(rho_B), all real-space and k-independent;
  3. FFT to G, GGA divergence folded in, J[rho_A + rho_B] added in G, and one
     convert_xc_on_g_mesh_to_fock for the (nk, nao, nao) matrices.

The energy terms are the ones super/kpbcrks.py builds with FFTDF:
  vhf.ecoul          1/2 <rho_A | v_J[rho_A + rho_B]>
  vhf.exc            E_xc[rho_t] + T_nad - E_xc[rho_B]
  vhf.e_coul_ab_half 1/2 <rho_A | v_J[rho_B]>, so energy_elec skips the FFTDF J_B
'''
import numpy


def ksced_veff_k(mf, dm, kpts, single=False):
    '''Tagged (nk, nao, nao) KSCED potential of A on multigrid; sets mf.e_tnad.
    With single (Gamma RKS, see ksced_veff_gamma), dm, env.dm_b and the
    returned veff are (nao, nao).'''
    import cupy as cp
    from gpu4pyscf.pbc import tools
    from gpu4pyscf.pbc.dft import multigrid_v2 as mg2
    from gpu4pyscf.lib.cupy_helper import tag_array
    from pyscf.ksced.mono.multigrid import is_tf, tf_eval

    ni = mf._numint
    cell = ni.cell
    env = mf.with_env
    kpts = numpy.asarray(kpts).reshape(-1, 3)
    xct, tt = ni._xc_type(mf.xc), ni._xc_type(mf.t_nad)
    if xct not in ('LDA', 'GGA') or tt not in ('LDA', 'GGA'):
        raise NotImplementedError(
            'KSCED k-point multigrid supports LDA and GGA only; got %s and %s'
            % (xct, tt))
    ftype = 'GGA' if 'GGA' in (xct, tt) else 'LDA'
    nvar = 4 if ftype == 'GGA' else 1
    mesh = tuple(int(n) for n in ni.mesh)
    ngrids = int(numpy.prod(mesh))
    w = cell.vol / ngrids
    if ni.sorted_gaussian_pairs is None or getattr(ni, '_ksced_xc_type', None) != ftype:
        ni.build(ftype)
        ni._ksced_xc_type = ftype

    def density(d):
        d = cp.asarray(d)
        g = mg2.evaluate_density_on_g_mesh(ni, d, kpts, ftype)   # (1, nvar, N), G space
        rho_g = g[0, 0].copy()
        r = mg2.ifft_in_place(g.reshape(-1, *mesh)).real.reshape(-1, ngrids)[:nvar] / w
        return cp.ascontiguousarray(r), rho_g

    # Functionals through a uniform numint, as in mono/multigrid.py: the
    # multigrid numint's libxc hook is not set up for every functional
    # (kinetic ones raise). eval_xc_eff is pointwise, so the mesh is the same.
    xcni = getattr(ni, '_ksced_xcni', None)
    if xcni is None:
        from gpu4pyscf.pbc.dft.numint import NumInt
        xcni = ni._ksced_xcni = NumInt()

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

    # rho_B and B's functional energies: fixed for this environment and mesh.
    # id(env.dm_b) catches a new dm_b assigned without env.reset(); reset()
    # also drops the cache (super/env.py).
    key = (id(ni), id(env.dm_b), mesh, ftype, str(mf.xc), str(mf.t_nad),
           kpts.tobytes())
    cache = getattr(env, '_kmg_cache', None)
    if cache is None or cache['key'] != key:
        rho_b, rho_b_g = density(env.dm_b)
        exc_b, _ = functional(mf.xc, rho_b)
        tb, _ = functional(mf.t_nad, rho_b)
        den_b = rho_b[0] * w
        cache = dict(key=key, rho_b=rho_b, rho_b_g=rho_b_g,
                     e_xc_b=float(den_b.dot(exc_b)), t_b=float(den_b.dot(tb)))
        env._kmg_cache = cache
    rho_b, rho_b_g = cache['rho_b'], cache['rho_b_g']

    rho_a, rho_a_g = density(dm)
    rho_t = rho_a + rho_b
    exc_x, v_x = functional(mf.xc, rho_t)
    e_tt, v_tt = functional(mf.t_nad, rho_t)
    e_ta, v_ta = functional(mf.t_nad, rho_a)
    den_t, den_a = rho_t[0] * w, rho_a[0] * w
    e_xc_t = float(den_t.dot(exc_x))
    e_tnad = float(den_t.dot(e_tt)) - float(den_a.dot(e_ta)) - cache['t_b']
    mf.e_tnad = e_tnad
    from pyscf.lib import logger
    if mf.verbose >= logger.DEBUG:      # the sums sync the GPU; skip when silent
        logger.debug(mf, 'KSCED multigrid electrons: total %.6f, B %.6f',
                     float(den_t.sum()), float(rho_b[0].sum()) * w)

    wv = (v_x + v_tt - v_ta) * w
    w_g = mg2.fft_in_place(cp.asarray(wv, dtype=numpy.complex128).reshape(-1, *mesh)).reshape(-1, ngrids)
    Gv = mg2.get_Gv(cell, mesh)
    if ftype == 'GGA':
        w_g = w_g[0] - cp.einsum('gp,pg->p', w_g[1:4], Gv) * 1j
    else:
        w_g = w_g[0]
    coulg = tools.get_coulG(cell, Gv=Gv)
    vj_t_g = (rho_a_g + rho_b_g) * coulg
    ecoul = float(cp.vdot(rho_a_g, vj_t_g).real) * .5 / cell.vol
    e_ab_half = float(cp.vdot(rho_a_g, rho_b_g * coulg).real) * .5 / cell.vol
    veff = mg2.convert_xc_on_g_mesh_to_fock(ni, (w_g + vj_t_g).reshape(1, -1), 1, kpts)
    veff = cp.asarray(veff).reshape(len(kpts), cell.nao, cell.nao)
    if single:
        # Gamma-point RKS: one (nao, nao) matrix, real at k = 0.
        veff = veff[0]
        if not numpy.any(kpts):
            veff = veff.real
    exc = e_xc_t + e_tnad - cache['e_xc_b']
    return tag_array(veff, ecoul=ecoul, exc=exc, vj=None, vk=None,
                     e_coul_ab_half=e_ab_half)


def ksced_veff_gamma(mf, dm, kpt):
    '''The same at one k-point (pbc RKS, normally Gamma): dm and veff are
    (nao, nao). multigrid_v2 collocates a 2-D dm at a (1, 3) kpts, as
    mono/multigrid.py does, so this is ksced_veff_k with nk = 1.'''
    if kpt is None:
        kpt = numpy.zeros(3)
    return ksced_veff_k(mf, dm, numpy.reshape(kpt, (1, 3)), single=True)
