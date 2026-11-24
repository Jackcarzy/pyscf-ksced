'''A-B pseudopotential terms without the A+B AO basis (GPU4PySCF, Gamma point).

The frozen-B pieces live on the uniform mesh, next to v_J[rho_B]:

  v_es^B(r) = v_J[rho_B](r) + v_loc^B(r)
      built once per trajectory (B is fixed); its long-range Coulomb tails cancel
      on the same grid. A's SCF and gradient see it as one local potential, so B's
      local pseudopotential costs nothing per step.

What still depends on A's geometry scales with A:

  B nonlocal on A   V_pq = sum_ijl <phi_p|p_i> h_ij <p_j|phi_q> over B's projectors and
                    A's AOs (analytic); gradient on A's AO centres.
  A local on rho_B  E = (1/V) Re sum_G conj(rho_B(G)) sum_a S_a(G) v_loc,a(G); gradient
                    with -iG (GPU4PySCF eval_vpplocG_SI_gradient).
  A nonlocal on D_B the same projector algebra with A's projectors and B's AOs;
                    gradient on A's projector centres.

G = 0 of the local part keeps PySCF's alpha (the non-Coulomb part), as get_pp does.
'''
import numpy


def local_pp_g(cell, mesh):
    '''sum_a S_a(G) v_loc,a(G) on the mesh (C order, cupy), G = 0 is sum_a alpha_a.

    Fourier coefficients of the local pseudopotential, so that
    v_loc(r) = (1/V) sum_G v(G) exp(iG.r).
    '''
    import cupy as cp
    from gpu4pyscf.pbc.dft import multigrid as mg
    from gpu4pyscf.pbc import tools
    Gv, (basex, basey, basez) = mg.get_Gv_weights(cell, mesh)[:2]
    b = cell.reciprocal_vectors()
    rb = cp.asarray(cell.atom_coords().dot(b.T))
    six = cp.exp(-1j * rb[:, 0, None] * basex)
    siy = cp.exp(-1j * rb[:, 1, None] * basey)
    siz = cp.exp(-1j * rb[:, 2, None] * basez)
    g2 = mg.batched_vec_norm2(Gv)
    coulg = tools.get_coulG(cell, Gv=Gv)
    charges = cell.atom_charges()
    vlocg = cp.zeros(len(g2), dtype=numpy.complex128)
    for ia in range(cell.natm):
        symb = cell.atom_symbol(ia)
        if symb not in cell._pseudo:
            continue
        rloc, nexp, cexp = cell._pseudo[symb][1:4]
        mg._append_vpplocG_one_atom_without_gamma(
            ia, cell.natm, rloc, nexp, cexp, charges[ia], mesh, g2, coulg,
            six, siy, siz, vlocg)
    # G = 0: keep the non-Coulomb part of each atom's local PP (PySCF's alpha,
    # as get_pp_loc_part1 does); the divergent Coulomb part cancels against
    # the electrons. Constant in space, so it shifts energies, not forces.
    from pyscf.pbc.gto.pseudo.pp import get_alphas
    vlocg[0] = float(numpy.sum(get_alphas(cell)))
    return vlocg


def local_pp_weighted(cell, mesh):
    '''v_loc(r) * w on the mesh (linear order, cupy real), w = V / N_grid.'''
    import cupy as cp
    vlocg = local_pp_g(cell, mesh).reshape(tuple(int(n) for n in mesh))
    # v(r_n) w = (N/V) ifftn(v_G)[n] * (V/N) = ifftn(v_G)[n]
    return cp.fft.ifftn(vlocg).real.reshape(-1)


def a_local_on_rho_b(cell_a, mesh, rho_b_g, with_grad=True):
    '''Energy and (natm_a, 3) gradient of A's local PP in the field of rho_B.

    rho_b_g: (ngrids,) sum_r rho_B(r) exp(-iG.r) w (cupy), C order like get_Gv.
    '''
    import cupy as cp
    from gpu4pyscf.pbc.dft import multigrid as mg
    energy = float(cp.vdot(rho_b_g, local_pp_g(cell_a, mesh)).real) / cell_a.vol
    grad = None
    if with_grad:
        grad = cp.asnumpy(mg.eval_vpplocG_SI_gradient(cell_a, mesh, rho_b_g))
    return energy, grad


def _projector_blocks(cell_basis, cell_pp, with_grad):
    '''Per projector block of cell_pp: (atom, h, ilp, dilp) against cell_basis AOs.

    ilp[i, l, p] = <p_i^l | phi_p>; dilp the derivative with respect to the
    projector centre (as gpu4pyscf.pbc.grad.pp.vppnl_nuc_grad builds it).
    '''
    import cupy as cp
    from pyscf.pbc.gto.pseudo.pp_int import fake_cell_vnl
    from gpu4pyscf.pbc.gto.pseudo.pp_int import _int_vnl_gpu
    fakecell, hl_blocks = fake_cell_vnl(cell_pp)
    if not hl_blocks:
        return
    k0 = numpy.zeros((1, 3))
    half = [cp.asarray(h) if len(h) else h
            for h in _int_vnl_gpu(cell_basis, fakecell, hl_blocks, k0)]
    half_ip2 = None
    if with_grad:
        intors = ('int1e_ipovlp', 'int1e_r2_origi_ip2', 'int1e_r4_origi_ip2')
        half_ip2 = [cp.asarray(h) if len(h) else h
                    for h in _int_vnl_gpu(cell_basis, fakecell, hl_blocks, k0, intors, comp=3)]
        if len(half_ip2[0]):
            half_ip2[0][0] *= -1          # as in vppnl_nuc_grad
    nao = cell_basis.nao
    offset = [0] * 3
    for ib, hl in enumerate(hl_blocks):
        nd = 2 * fakecell.bas_angular(ib) + 1
        hd = hl.shape[0]
        ilp = cp.zeros((hd, nd, nao), dtype=cp.complex128)
        dilp = cp.zeros((hd, 3, nd, nao), dtype=cp.complex128) if with_grad else None
        for i in range(hd):
            p0 = offset[i]
            if len(half[i]):
                ilp[i] = half[i][0, p0:p0 + nd]
            if with_grad and len(half_ip2[i]):
                dilp[i] = half_ip2[i][0, :, p0:p0 + nd]
            offset[i] = p0 + nd
        yield int(fakecell._bas[ib, 0]), cp.asarray(hl), ilp, dilp


# Projector-AO overlaps below this are dropped. Projectors are short-ranged, so
# for a large frozen B only the B atoms / AOs near A survive, and the A-B
# nonlocal cross terms stop growing with B. Dropped terms are <= EPS * |h| * |D|.
SCREEN_EPS = 1e-14


def _support(ilp, dilp=None, eps=SCREEN_EPS):
    '''AO columns where |<p|phi>| (or its derivative) exceeds eps (cupy indices).'''
    import cupy as cp
    mag = cp.abs(ilp).max(axis=(0, 1))
    if dilp is not None:
        mag = cp.maximum(mag, cp.abs(dilp).max(axis=(0, 1, 2)))
    return cp.nonzero(mag > eps)[0]


def _real_dm(dm):
    import cupy as cp
    d = cp.asarray(dm)
    return cp.ascontiguousarray(d.real if cp.iscomplexobj(d) else d)


def a_nonlocal_on_dm_b(cell_b, cell_a, dm_b, with_grad=True):
    '''Energy and (natm_a, 3) projector-centre gradient of A's nonlocal PP on D_B.'''
    import cupy as cp
    d = _real_dm(dm_b)
    nao = d.shape[-1]
    dd = d + d.T
    energy = 0.0
    grad = cp.zeros((cell_a.natm, 3))
    for atom, h, ilp, dilp in _projector_blocks(cell_b, cell_a, with_grad):
        # Only B AOs that overlap this A projector enter: D_B shrinks to that
        # block, so the cost no longer grows as nao_B^2.
        idx = _support(ilp, dilp if with_grad else None)
        if idx.size == 0:
            continue
        hd, nd = ilp.shape[:2]
        n = int(idx.size)
        il = ilp[:, :, idx]
        flat = il.reshape(hd * nd, n)
        y = (flat @ d[idx[:, None], idx]).reshape(hd, nd, n)
        energy += float((il.conj() * cp.einsum('ij,jlp->ilp', h, y)).sum().real)
        if with_grad:
            y2 = (flat @ dd[idx[:, None], idx]).reshape(hd, nd, n)
            r = cp.einsum('idlp,ilp->dp', dilp[..., idx].conj(), cp.einsum('ij,jlp->ilp', h, y2))
            grad[atom] += r.sum(axis=1).real
    return energy, cp.asnumpy(grad)


def b_nonlocal_matrix(cell_a, cell_b):
    '''B's nonlocal PP in A's basis, (nao_a, nao_a) real (cupy).'''
    import cupy as cp
    v = cp.zeros((cell_a.nao, cell_a.nao))
    for _, h, ilp, _ in _projector_blocks(cell_a, cell_b, False):
        if _support(ilp).size == 0:      # B projector far from all A AOs
            continue
        v += cp.einsum('ilp,ij,jlq->pq', ilp.conj(), h, ilp).real
    return v


def b_nonlocal_grad_on_a(cell_a, cell_b, dm_a):
    '''(natm_a, 3) gradient of Tr[D_A V_nl^B] with respect to A's AO centres.'''
    import cupy as cp
    d = _real_dm(dm_a)
    nao = d.shape[-1]
    dd = d + d.T
    rows = cp.zeros((3, nao))
    for _, h, ilp, dilp in _projector_blocks(cell_a, cell_b, True):
        if _support(ilp, dilp).size == 0:   # B projector far from all A AOs
            continue
        hd, nd = ilp.shape[:2]
        y2 = (ilp.reshape(hd * nd, nao) @ dd).reshape(hd, nd, nao)
        rows += cp.einsum('idlp,ilp->dp', dilp.conj(), cp.einsum('ij,jlp->ilp', h, y2)).real
    rows = cp.asnumpy(rows)
    grad = numpy.zeros((cell_a.natm, 3))
    for atom, (_, _, p0, p1) in enumerate(cell_a.aoslice_by_atom()):
        # Translational invariance per AO-projector pair: AO centre = -projector centre.
        grad[atom] -= rows[:, p0:p1].sum(axis=1)
    return grad
