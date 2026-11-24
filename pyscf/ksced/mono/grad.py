'''Analytic fixed-lattice A gradients of the monomolecular embedded energy.

The FFT quadrature is fixed in space. Only A's AO values move in the density
terms; B's basis and density do not. Differentiating the AO values (including
their spatial derivatives for GGA) therefore includes the complete grid
contribution. The overlap derivative supplies the remaining Pulay term.
'''

import numpy as np

from pyscf import lib
from pyscf.grad import rhf as mol_grad
from pyscf.pbc.grad import rhf as pbc_grad
from pyscf.ksced.common import _spin_sum
from pyscf.ksced.arrays import to_host
from pyscf.ksced.mono.meshdata import is_fft_df


def _backend(mf):
    if type(mf._numint).__module__.startswith('gpu4pyscf'):
        import cupy as xp
        from gpu4pyscf.pbc.dft import numint
        from gpu4pyscf.pbc import tools
    else:
        xp = np
        from pyscf.pbc.dft import numint
        from pyscf.pbc import tools
    return xp, numint, tools


def _validate(mf):
    from pyscf.ksced.mono.grad_pp import _validate_fft_grid, uniform_grid_matches
    env = mf.with_env
    cell = mf.cell
    for obj in (mf, env.mf_b):
        if np.any(np.abs(to_host(obj.kpt)) > 1e-12):
            raise NotImplementedError('KSCED gradients support Gamma point only')
        if not is_fft_df(obj.with_df):
            raise NotImplementedError('KSCED gradients require FFTDF for both subsystems')
        if getattr(obj, 'rsjk', None) is not None or getattr(obj, 'j_engine', False):
            raise NotImplementedError('KSCED gradients require the FFTDF Hartree operator')
        if obj.cell.dimension != 3:
            raise NotImplementedError('KSCED gradients currently require a 3D periodic cell')
        if obj.cell._ecp:
            raise NotImplementedError('KSCED periodic ECP gradients are not implemented')
        if np.any(obj.cell.atom_charges() == 0):
            raise NotImplementedError('KSCED M gradients require separate bases without ghost atoms')
        if getattr(obj, 'with_x2c', None):
            raise NotImplementedError('KSCED X2C gradients are not implemented')
        if not np.array_equal(obj.with_df.mesh, cell.mesh):
            raise ValueError('KSCED gradients require identical cell and FFTDF meshes')
        _validate_fft_grid(obj, obj.cell)
    if getattr(mf, 'disp', None) or getattr(mf, 'nlc', None):
        raise NotImplementedError('KSCED gradients do not include dispersion or nonlocal XC')
    for code in (mf.xc, mf.t_nad):
        if mf._numint._xc_type(code) not in ('LDA', 'GGA') or mf._numint.libxc.is_hybrid_xc(code):
            raise NotImplementedError('KSCED gradients support pure LDA/GGA functionals only')
    if (type(mf.grids).__name__ != 'UniformGrids'
            or not np.array_equal(mf.grids.mesh, cell.mesh)):
        raise NotImplementedError('KSCED gradients require the fixed uniform FFT grid')
    if not uniform_grid_matches(mf.grids, cell):
        raise NotImplementedError('KSCED gradients do not support modified quadrature points or weights')
    if not np.allclose(env.mol_a.atom_coords(), cell.atom_coords(), rtol=0, atol=1e-12):
        raise ValueError('The frozen environment was rebound to a different A geometry')
    # The cross terms assume the concatenation is ordered A then B.
    from pyscf.ksced.mono.env import _conc
    expected = _conc(cell, env.mol_b)
    ab = env.mol_ab
    if (ab.natm != expected.natm or not np.array_equal(ab._bas, expected._bas)
            or not np.allclose(ab.atom_coords(), expected.atom_coords(), rtol=0, atol=1e-12)
            or not np.array_equal(ab.atom_charges(), expected.atom_charges())
            or not np.array_equal(ab.mesh, cell.mesh)
            or not np.allclose(ab.lattice_vectors(), cell.lattice_vectors(), rtol=0, atol=1e-12)):
        raise ValueError('KSCED gradients require mol_ab to be the A-then-B concatenation')
    mf.energy_potential()  # Check convergence and the finite-temperature contract.


def _block_size(mf, xp, ncomp, nk, nao, itemsize=16):
    '''Grid points per block for AOs at nk k-points (itemsize 16 complex, 8 real).

    Each point holds ncomp AO components at every k (itemsize bytes per value), plus
    about as much again for the products formed from them. On GPU the limit is
    free device memory (half of it); host memory (max_memory) governs on CPU.
    '''
    per_point = 2 * itemsize * (ncomp + 4) * nk * max(1, nao)
    if xp is np:
        memory = max(64, mf.max_memory - lib.current_memory()[0]) * 1e6
    else:
        free = xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes()
        memory = 0.5 * free
    return int(max(64, min(32768, memory // per_point)))


def _ao_blocks(mf, deriv):
    xp, ni, _ = _backend(mf)
    cell = mf.cell
    coords = cell.get_uniform_grids()
    ncomp = (deriv + 1) * (deriv + 2) * (deriv + 3) // 6
    block = _block_size(mf, xp, ncomp, 1, cell.nao, itemsize=8)
    if xp is np:
        def evaluate(c):
            return ni.eval_ao(cell, c, kpt=np.zeros(3), deriv=deriv)
    else:
        # Build GPU4PySCF's AO setup once rather than on every block.
        kpts = np.zeros((1, 3))
        opt = ni._GTOvalOpt(cell, kpts, deriv=deriv)

        def evaluate(c):
            return ni.eval_ao_kpts(cell, c, kpts=kpts, deriv=deriv, opt=opt)[0]
        # GPU4PySCF per-tile AO screening (ni.screen_ao): only grid tiles some
        # AO reaches, with only those AOs; values elsewhere are exactly zero.
        blocks = _screened_blocks_for(mf, deriv, block) if getattr(
            mf._numint, 'screen_ao', False) else None
        if blocks is not None:
            coords_d = xp.asarray(coords)
            for pidx, aoidx in blocks:
                pidx, aoidx = xp.asarray(pidx), xp.asarray(aoidx)
                ao = xp.asarray(evaluate(coords_d[pidx])).real[..., aoidx]
                yield pidx, aoidx, xp.ascontiguousarray(ao)
            return
    for p0 in range(0, len(coords), block):
        p1 = min(len(coords), p0 + block)
        yield slice(p0, p1), None, xp.asarray(evaluate(coords[p0:p1])).real


def _screened_blocks_for(mf, deriv, block):
    '''GPU4PySCF tile-screened (point_index, ao_index) blocks, or None.'''
    try:
        from gpu4pyscf.pbc.dft.numint import _screened_blocks
        from gpu4pyscf.pbc.dft.gen_grid import UniformGrids
    except ImportError:
        return None
    grids = getattr(mf, 'grids', None)
    if not isinstance(grids, UniformGrids):
        return None
    return _screened_blocks(mf.cell, grids, deriv, block)


def _density(ao, dms, xp):
    '''Spin channels of (density, dx, dy, dz) on one grid block.'''
    out = []
    for dm in dms:
        c = ao[0].dot(dm)
        rho = xp.empty((4, ao.shape[1]))
        rho[0] = xp.einsum('gi,gi->g', c, ao[0])
        rho[1:] = 2 * xp.einsum('gi,xgi->xg', c, ao[1:4])
        out.append(rho)
    return xp.stack(out)


def _potential(ni, code, rho, polarized, xp):
    '''Functional derivative with respect to density and its three gradients.'''
    kind = ni._xc_type(code)
    r = rho[:, :1] if kind == 'LDA' else rho
    if not polarized:
        r = r[0]
    v = ni.eval_xc_eff(code, r, deriv=1, xctype=kind, spin=int(polarized))[1]
    v = xp.asarray(v).reshape(rho.shape[0], -1, rho.shape[-1])
    out = xp.zeros_like(rho)
    out[:, :v.shape[1]] = v
    return out


_HESS = ((4, 5, 6), (5, 7, 8), (6, 8, 9))


def _ao_response(ao, dao, w, xp):
    '''S[axis, i] = sum_g of the AO-i part of (d rho/dR_axis) . w, before the -2/nk factor.

    ao: (10, g, nao) AO values and derivatives (at one k-point, or real at gamma); dao[j] = conj((d^j phi D)_i),
    j = value, x, y, z; w: (4, g) potential for the density and its gradient.
    Summing S over the AOs of an atom gives that atom's gradient (see _grid_gradient).
    '''
    out = xp.empty((3, ao.shape[2]), dtype=xp.result_type(ao, dao))
    gga = bool(xp.any(w[1:] != 0))
    e = xp.einsum('jgi,jg->gi', dao[1:4], w[1:]) if gga else None
    for axis in range(3):
        t = ao[axis + 1] * w[0][:, None]
        if gga:
            t = t + xp.einsum('jgi,jg->gi', ao[list(_HESS[axis])], w[1:])
        s = xp.einsum('gi,gi->i', dao[0], t)
        if gga:
            s = s + xp.einsum('gi,gi->i', ao[axis + 1], e)
        out[axis] = s
    return out


def _grid_gradient(mf, dm, fold_local=False):
    '''Grid-term gradient components. With fold_local (multigrid only), A's own
    v_loc rides in the same AO-response contraction, and rho_A(G) is returned
    under the key '_rho_a_g' for vne_gradient(fold_local=...).'''
    from pyscf.ksced.mono import multigrid as _mg
    if _mg.is_multigrid(mf._numint):
        # GPU4PySCF multigrid: one AO-centre contraction of the whole folded
        # potential (XC, T_nad, J, B's potential, external) built as in get_veff.
        out = _mg.ksced_grid_gradient(mf, dm, fold_local=fold_local)
        if out is None:
            raise NotImplementedError('KSCED multigrid gradient: see mono/multigrid.py')
        g, rho_a_g = out
        return {'grid': g, '_rho_a_g': rho_a_g} if fold_local else {'grid': g}
    if fold_local:
        raise ValueError('fold_local needs the multigrid numint')
    xp, _, tools = _backend(mf)
    env, cell = mf.with_env, mf.cell
    polarized = dm.ndim == 3 or env.polarized
    dm = xp.asarray(dm)
    dms = dm if dm.ndim == 3 else (xp.stack([dm * .5] * 2) if polarized else dm[None])
    ngrids = int(np.prod(cell.mesh))
    # Zeros: screened blocks skip grid points where A has no AOs (rho_A = 0).
    rho_a = xp.zeros((len(dms), 4, ngrids))
    for sel, aoidx, ao in _ao_blocks(mf, 1):
        d = dms if aoidx is None else dms[:, aoidx[:, None], aoidx]
        rho_a[..., sel] = _density(ao, d, xp)
    mesh_b = env._mesh_data(mf._numint, mf.kpt)
    rho_b = xp.asarray(to_host(mesh_b.rho())) if xp is np else xp.asarray(mesh_b.rho())
    if rho_b.ndim == 2:
        rho_b = xp.stack([rho_b * .5] * 2) if polarized else rho_b[None]
    weight = cell.vol / ngrids
    rho_g = tools.fft(rho_a[:, 0].sum(axis=0), cell.mesh)
    vj = tools.ifft(rho_g * tools.get_coulG(cell, mesh=cell.mesh), cell.mesh).real * weight
    # B's potential: v_J^B, or v_es^B = v_J^B + v_loc^B on the mesh route, whose
    # Pulay term (B's local PP on A's moving AOs) then comes with the Hartree one.
    vb = env.v_es_b_weighted() if (xp is not np and env.ves_on_mesh(mf._numint)) else mesh_b.vj()
    vj = vj.reshape(-1) + (xp.asarray(to_host(vb)) if xp is np else xp.asarray(vb)).reshape(-1)
    # rho_A on the full mesh, for callers that need it next (QM/MM reaction
    # forces): electrons per Bohr^3, linear mesh order.
    mf.grid_density_a = rho_a[:, 0].sum(axis=0)
    # An external local potential (mf.ext_potential, Hartree per electron) is
    # in the Fock matrix through get_veff; its AO-centre (Pulay) derivative is
    # the same contraction as the Hartree term, so it rides along here.
    ext = getattr(mf, 'ext_potential', None)
    if ext is not None:
        ext = xp.asarray(ext, dtype=float).reshape(-1) * weight
    names = ('hartree', 'xc', 'kinetic_nad') + (('external',) if ext is not None else ())
    acc = {name: xp.zeros((3, cell.nao)) for name in names}
    vj = vj.reshape(-1)
    for sel, aoidx, ao in _ao_blocks(mf, 2):
        ra = rho_a[..., sel]
        rt = ra + rho_b[..., sel]
        vx = _potential(mf._numint, mf.xc, rt, polarized, xp) * weight
        vt = (_potential(mf._numint, mf.t_nad, rt, polarized, xp)
              - _potential(mf._numint, mf.t_nad, ra, polarized, xp)) * weight
        wj = xp.zeros((4, ao.shape[1]))
        wj[0] = vj[sel]
        terms = [('hartree', wj), ('xc', None), ('kinetic_nad', None)]
        if ext is not None:
            we = xp.zeros((4, ao.shape[1]))
            we[0] = ext[sel]
            terms.append(('external', we))
        for s, d in enumerate(dms):
            if aoidx is not None:
                d = d[aoidx[:, None], aoidx]
            # d/dR phi_mu(r-R) = -d/dr phi_mu. Both AO factors move; the
            # potentials are contracted per AO first (_ao_response).
            dao = xp.einsum('xgi,ij->xgj', ao[:4], d)
            spin_terms = [(n, w if w is not None else (vx[s] if n == 'xc' else vt[s]))
                          for n, w in terms]
            for name, w in spin_terms:
                r = _ao_response(ao, dao, w, xp)
                if aoidx is None:
                    acc[name] += r
                else:
                    acc[name][:, aoidx] += r
    owner = np.zeros((cell.nao, cell.natm))
    for atom, (_, _, a0, a1) in enumerate(cell.aoslice_by_atom()):
        owner[a0:a1, atom] = 1
    owner = xp.asarray(owner)
    return {name: to_host(-2 * acc[name].dot(owner).T) for name in names}


def _contract_ip(cell, integral, dm):
    return np.asarray([2 * np.einsum('xij,ji->x', integral[:, p0:p1], dm[:, p0:p1]).real
                       for _, _, p0, p1 in cell.aoslice_by_atom()])


class Gradients(pbc_grad.GradientsBase):
    '''dE_potential/dR_A in Hartree/Bohr; physical forces have the opposite sign.'''

    _keys = {'components'}

    def __init__(self, mf):
        super().__init__(mf)
        self.components = {}

    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        from pyscf.ksced.mono.grad_pp import vne_gradient
        mf, cell = self.base, self.cell
        _validate(mf)
        mo_energy = mf.mo_energy if mo_energy is None else mo_energy
        mo_coeff = mf.mo_coeff if mo_coeff is None else mo_coeff
        mo_occ = mf.mo_occ if mo_occ is None else mo_occ
        dm_backend = mf.make_rdm1(mo_coeff, mo_occ)
        dm = to_host(dm_backend)
        if np.iscomplexobj(dm) and np.max(abs(dm.imag)) > 1e-12:
            raise NotImplementedError('KSCED Gamma gradients require real density matrices')
        dm = dm.real
        total = _spin_sum(dm)
        coeff, occ, energy = map(to_host, (mo_coeff, mo_occ, mo_energy))
        if coeff.ndim == 2:
            weighted = (coeff * (occ * energy)).dot(coeff.conj().T).real
        else:
            weighted = sum((c * (o * e)).dot(c.conj().T).real
                           for c, o, e in zip(coeff, occ, energy))
        env = mf.with_env
        mesh_route = env.ves_on_mesh(mf._numint)
        # Multigrid + mesh route: A's own local PP joins the grid term's single
        # AO-response contraction and reuses its rho_A(G) (exact, one pass less).
        from pyscf.ksced.mono import multigrid as _mg
        plain = mf.undo_ksced()
        fold = (mesh_route and _mg.is_multigrid(mf._numint)
                and getattr(plain, '_numint', None) is mf._numint)
        self.components = _grid_gradient(mf, dm_backend, fold_local=fold)
        rho_a_g = self.components.pop('_rho_a_g', None)
        self.components['kinetic'] = -_contract_ip(cell, cell.pbc_intor('int1e_ipkin'), total)
        self.components['pulay'] = _contract_ip(cell, cell.pbc_intor('int1e_ipovlp'), weighted)
        if mesh_route:
            # Mesh route: A's own PP (native) + the A-B cross terms in A's size:
            # B's projectors on A's AO centres, A's PP on the frozen rho_B / D_B.
            # B's local PP on A's AOs is in the grid term (v_es^B, 'hartree').
            pp = vne_gradient(plain, cell, total, fold_local=rho_a_g)
            pp += env.grad_vne_cross(total)
        else:
            ab = env.mol_ab
            padded = np.zeros((ab.nao, ab.nao))
            padded[:cell.nao, :cell.nao] = total
            padded[cell.nao:, cell.nao:] = to_host(_spin_sum(env.dm_b))
            # B's backend builds both cross operators. A's own operator may use
            # a different backend; keep all three terms to preserve that energy.
            pp = vne_gradient(env._mf_on(ab), ab, padded)[:cell.natm]
            pp -= vne_gradient(env._mf_on(cell), cell, total)
            pp += vne_gradient(mf.undo_ksced(), cell, total)
        self.components['electron_nuclear'] = pp
        out = sum(self.components.values())
        return out if atmlst is None else out[atmlst]

    def grad_nuc(self, cell=None, atmlst=None):
        out = pbc_grad.grad_nuc(self.base.mol_ab)[:self.cell.natm]
        self.components['nuclear'] = out
        return out if atmlst is None else out[atmlst]

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        if atmlst is None:
            atmlst = self.atmlst
        if atmlst is not None:
            atmlst = list(atmlst)
            if any(i < 0 or i >= self.cell.natm for i in atmlst):
                raise ValueError('atmlst must contain subsystem-A atom indices')
        self.atmlst = atmlst
        self.de = (self.grad_elec(mo_energy, mo_coeff, mo_occ, atmlst)
                   + self.grad_nuc(atmlst=atmlst))
        self._finalize()
        return self.de

    grad = lib.alias(kernel, alias_name='grad')

    def as_scanner(self):
        if isinstance(self, lib.GradScanner):
            return self
        return lib.set_class(_Scanner(self), (_Scanner, self.__class__), 'KSCEDGradScanner')


class _Scanner(mol_grad.SCF_GradScanner):
    def __call__(self, mol_or_geom, **kwargs):
        _, gradient = super().__call__(mol_or_geom, **kwargs)
        return self.base.energy_potential(), gradient
