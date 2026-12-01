'''Periodic KSCED for restricted Kohn-Sham at the gamma point, monomolecular basis.

    pyscf.ksced.mono.kpbcrks : the same with k-points (KRKS)

rho_B is a real-space density, so the offset numint, the mesh density,
v_J[rho_B] and the functional energies of B come from the environment.
energy_elec, energy_nuc and get_hcore are inherited from KSCEDMixin.
'''

import os

import numpy
from pyscf import lib
from pyscf.ksced.common import _tag_array
from pyscf.ksced.arrays import like as _like
from pyscf.ksced.mono.mixin import KSCEDMBMixin

# One grid pass for rho_A and one for the combined potential (GPU4PySCF, Gamma).
# Opt-in until validated: PYSCF_KSCED_FUSED=1.
FUSED_VEFF = os.environ.get('PYSCF_KSCED_FUSED', '0') == '1'


class KSCEDMBPBCRKS(KSCEDMBMixin):
    '''KSCED embedding for pyscf.pbc.dft.rks.RKS, monomolecular basis.

    ext_potential: optional external local potential on A's uniform mesh
    (linear order, Hartree per electron), e.g. a QM/MM field. It enters the
    Fock matrix through get_veff (folded into the fused grid pass, or as a
    cached quadrature matrix on the default route) and its derivative enters
    the analytic gradient's grid term, so the external Pulay force needs no
    separate pass. e_ext = sum_r rho_A(r) v(r) w is included in ecoul; the
    last get_veff stores it here. grid_density_a: rho_A on the full mesh
    (electrons per Bohr^3, linear order), left by the last gradient call.
    '''

    _keys = {'ext_potential', 'e_ext', 'grid_density_a'}
    ext_potential = None
    e_ext = 0.0
    grid_density_a = None

    def _ext_matrix(self):
        '''Quadrature matrix of ext_potential in A's basis; cached per potential.'''
        from pyscf.ksced.mono.meshdata import grid_matrix
        ext = self.ext_potential
        cached = self.__dict__.get('_ext_matrix_cache')
        if cached is not None and cached[0] is ext:
            return cached[1]
        weight = self.cell.vol / int(numpy.prod(self.with_df.mesh))
        mat = grid_matrix(self, numpy.asarray(ext).reshape(-1) * weight)
        self.__dict__['_ext_matrix_cache'] = (ext, mat)
        return mat

    def get_veff(self, cell=None, dm=None, dm_last=None, vhf_last=None, hermi=1,
                 kpt=None, kpts_band=None):
        '''J + V_xc for A at rho_A + rho_B, plus the non-additive kinetic potential.'''
        if cell is None:
            cell = self.cell
        if dm is None:
            dm = self.make_rdm1()
        if kpt is None:
            kpt = self.kpt
        if kpts_band is not None:
            raise NotImplementedError('KSCED does not support kpts_band')

        ni = self._numint
        if ni.libxc.is_hybrid_xc(self.xc):
            raise NotImplementedError(
                'KSCED supports pure functionals only; %s is a hybrid' % self.xc)
        self._check_xc_types(ni)
        self.initialize_grids(cell, dm, kpt)

        env = self.with_env
        from pyscf.ksced.mono import multigrid as _mg
        if _mg.is_multigrid(ni):
            # GPU4PySCF multigrid: same fused algebra, multigrid density/Fock.
            _mg.check_hermi(hermi)
            _mg.check_same_cell(cell, ni.cell)
            out = _mg.ksced_veff(self, dm)
            if out is None:
                raise NotImplementedError(
                    'KSCED on multigrid needs the Gamma point, LDA/GGA functionals, '
                    'a restricted B and A on the FFTDF mesh B was stored on')
            vxc, ecoul, exc, self.e_tnad, e_ab_half, e_vloc_b = out
            return _tag_array(vxc, ecoul=ecoul, exc=exc, vj=None, vk=None,
                              e_coul_ab_half=e_ab_half, e_vloc_b_rho_a=e_vloc_b)
        if FUSED_VEFF:
            fused = self._get_veff_fused(cell, dm, kpt)
            if fused is not None:
                vxc, ecoul, exc, self.e_tnad, e_ab_half, e_vloc_b = fused
                # e_coul_ab_half: the half of A-B electrostatics energy_elec adds
                # (common.KSCEDMixin), taken from this grid pass instead of a
                # J_B matrix trace; e_vloc_b_rho_a: B's local PP share of it x2.
                return _tag_array(vxc, ecoul=ecoul, exc=exc, vj=None, vk=None,
                                  e_coul_ab_half=e_ab_half, e_vloc_b_rho_a=e_vloc_b)
        ni_t = env.numint_for(ni, kpt)
        max_memory = self.max_memory - lib.current_memory()[0]

        dm_a = dm

        # Evaluate XC at rho_A + rho_B. Validate that the backend used the
        # density hook, including when its integration call fails.
        try:
            n, exc_t, vxc = ni_t.nr_rks(cell, self.grids, self.xc, dm_a, 0,
                                        hermi, kpt, None, max_memory=max_memory)
        except Exception as exc:
            self._assert_env_density_entered(cause=exc)
            raise
        self._assert_env_density_entered()
        self._log_electron_counts(n)
        # A screened integration (GPU4PySCF screen_ao) skips grid points where
        # A has no AOs; there rho = rho_B, so add E[rho_B] on those points.
        exc_t = exc_t + env.e_b_skipped_pbc(
            ni, self.xc, getattr(ni_t, '_screen_kept', None), kpt)
        # Non-additive kinetic energy: T[rho] - T[rho_A] - T[rho_B].
        _, t_t, v_t_t = ni_t.nr_rks(cell, self.grids, self.t_nad, dm_a, 0, hermi,
                                    kpt, None, max_memory=max_memory)
        t_t = t_t + env.e_b_skipped_pbc(
            ni, self.t_nad, getattr(ni_t, '_screen_kept', None), kpt)
        _, t_a, v_t_a = ni.nr_rks(cell, self.grids, self.t_nad, dm_a, 0, hermi,
                                  kpt, None, max_memory=max_memory)
        t_b = env.e_tnad_b_pbc(ni, cell, self.grids, self.t_nad, hermi, kpt, max_memory)
        self.e_tnad = t_t - t_a - t_b

        vxc = vxc + v_t_t - v_t_a
        exc = exc_t + self.e_tnad - env.e_xc_pbc(ni, cell, self.grids, self.xc,
                                                 hermi, kpt, max_memory)

        # Build J[rho_A + rho_B] in A's basis and on A's array backend.
        vj_a = self.get_j(cell, dm_a, hermi, kpt, None)
        vj = vj_a + _like(vj_a, env.get_j_b(self, cell))
        vxc += vj

        # Half of J_AA plus half of J_AB; energy_elec adds the other half of J_AB.
        ecoul = self._trace_dm(vj, dm_a) * .5

        self.e_ext = 0.0
        if self.ext_potential is not None:
            v_ext = _like(vxc, self._ext_matrix())
            vxc = vxc + v_ext
            self.e_ext = float(self._trace_dm(v_ext, dm_a))
            ecoul = ecoul + self.e_ext

        return _tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=None)

    def _get_veff_fused(self, cell, dm, kpt):
        '''get_veff with two AO passes over the grid instead of about eight.

        The default route integrates XC at rho_A + rho_B, T_nad at rho_A + rho_B,
        T_nad at rho_A (each nr_rks: a density pass and a matrix pass) and J[rho_A]
        (another two). Here rho_A is put on the grid once (GGA order, so it also
        feeds J), rho_B comes from the stored mesh, the three functionals are
        evaluated pointwise, v_J[rho_A] + v_J[rho_B] goes into the LDA slot of the
        same potential, and one matrix pass builds the whole V. Works with
        GPU4PySCF tile screening (ni.screen_ao); skipped points carry rho_B only
        and are accounted for as in the default route.

        Returns (veff, ecoul, exc, e_tnad), or None when this route does not apply
        (non-GPU numint, k-points, non-uniform grids, polarised environment,
        meta-GGA, no rho_B mesh), so the caller falls back to the default route.
        '''
        ni = self._numint
        if not type(ni).__module__.startswith('gpu4pyscf.pbc.dft'):
            return None
        if kpt is not None and numpy.any(numpy.asarray(kpt) != 0):
            return None
        import cupy as cp
        from gpu4pyscf.pbc import tools
        from gpu4pyscf.pbc.dft.gen_grid import UniformGrids
        from gpu4pyscf.pbc.dft import numint as gnumint
        from gpu4pyscf.lib.cupy_helper import transpose_sum
        grids = self.grids
        env = self.with_env
        if not isinstance(grids, UniformGrids) or env.polarized:
            return None
        if not numpy.array_equal(numpy.asarray(self.with_df.mesh),
                                 numpy.asarray(grids.mesh)):
            return None
        xct, tt = ni._xc_type(self.xc), ni._xc_type(self.t_nad)
        if xct not in ('LDA', 'GGA') or tt not in ('LDA', 'GGA'):
            return None
        mesh_b = env._mesh_data(ni, env._k(kpt))
        if mesh_b is None:
            return None
        gga = 'GGA' in (xct, tt)
        deriv, nvar, ftype = (1, 4, 'GGA') if gga else (0, 1, 'LDA')
        dm = cp.asarray(dm)
        if cp.iscomplexobj(dm):
            if float(cp.abs(dm.imag).max()) > 1e-12:
                return None
            dm = dm.real
        dm = cp.ascontiguousarray(dm)
        nao = dm.shape[-1]
        mesh = numpy.asarray(grids.mesh)
        ngrids = int(numpy.prod(mesh))
        w = cell.vol / ngrids
        screen = bool(getattr(ni, 'screen_ao', False))
        kpts0 = numpy.zeros((1, 3))
        order = None if screen else cp.asarray(grids.argsort(tile=8))

        def blocks():
            p1 = 0
            for ao_ks, weight, coords in ni.block_loop(cell, grids, deriv, kpts0,
                                                       sort_grids=True, screen=screen):
                bs = getattr(ni, '_block_screen', None) if screen else None
                if bs is not None:
                    pidx, aoidx = bs
                else:
                    p0, p1 = p1, p1 + weight.size
                    pidx, aoidx = order[p0:p1], None
                ao = ao_ks[0]
                if cp.iscomplexobj(ao):
                    ao = ao.real
                yield ao, pidx, aoidx

        # Pass 1: rho_A on the (kept) grid points.
        rho_a, kept = [], []
        for ao, pidx, aoidx in blocks():
            d = dm if aoidx is None else dm[aoidx[:, None], aoidx]
            rho = gnumint.eval_rho(cell, ao, d, xctype=ftype, hermi=1)
            rho_a.append(rho.reshape(nvar, -1))
            kept.append(pidx)
        rho_a = cp.concatenate(rho_a, axis=1)
        kept = cp.concatenate(kept)
        rho_t = rho_a + _like(rho_a, mesh_b.rho())[:nvar, kept]

        def functional(code, rho):
            xctype = ni._xc_type(code)
            r = rho[:1] if xctype == 'LDA' else rho[:4]
            exc, v = ni.eval_xc_eff(code, r, deriv=1, xctype=xctype, spin=0)[:2]
            v = v.reshape(-1, rho.shape[1])
            if v.shape[0] < nvar:
                v = cp.concatenate([v, cp.zeros((nvar - v.shape[0], rho.shape[1]))])
            return cp.ravel(exc), v

        exc_x, v_x = functional(self.xc, rho_t)
        e_tt, v_tt = functional(self.t_nad, rho_t)
        e_ta, v_ta = functional(self.t_nad, rho_a)
        den_t, den_a = rho_t[0] * w, rho_a[0] * w
        kept_or_none = kept if screen else None
        e_xc_t = (float(den_t.dot(exc_x))
                  + env.e_b_skipped_pbc(ni, self.xc, kept_or_none, kpt))
        t_t = (float(den_t.dot(e_tt))
               + env.e_b_skipped_pbc(ni, self.t_nad, kept_or_none, kpt))
        t_a = float(den_a.dot(e_ta))
        hermi = 1
        max_memory = self.max_memory - lib.current_memory()[0]
        t_b = env.e_tnad_b_pbc(ni, cell, grids, self.t_nad, hermi, kpt, max_memory)
        e_tnad = t_t - t_a - t_b
        exc = e_xc_t + e_tnad - env.e_xc_pbc(ni, cell, grids, self.xc, hermi, kpt,
                                             max_memory)

        # Hartree: v_J[rho_A] by FFT plus B's stored potential; weight folded in.
        # On the mesh route B's potential is v_es^B = v_J^B + v_loc^B.
        rho_r = cp.zeros(ngrids)
        rho_r[kept] = rho_a[0]
        coulg = tools.get_coulG(cell, mesh=mesh)
        v_j = tools.ifft(coulg * tools.fft(rho_r, mesh), mesh).real.ravel() * w
        if env.ves_on_mesh(ni):
            v_b = _like(v_j, env.v_es_b_weighted()).ravel()[kept]
            e_vloc_b = float(rho_a[0].dot(_like(v_j, env.vloc_b_weighted()).ravel()[kept]))
        else:
            v_b = _like(v_j, mesh_b.vj()).ravel()[kept]
            e_vloc_b = 0.0
        v_j = v_j[kept] + v_b
        ecoul = 0.5 * float(rho_a[0].dot(v_j))
        # The other half of rho_A x B's potential, added by energy_elec.
        e_ab_half = 0.5 * float(rho_a[0].dot(v_b))

        # Pass 2: one matrix for XC + T_nad + J (+ an external local potential).
        wv = (v_x + v_tt - v_ta) * w
        wv[0] += v_j
        self.e_ext = 0.0
        if self.ext_potential is not None:
            cached = self.__dict__.get('_ext_device')
            if cached is None or cached[0] is not self.ext_potential:
                cached = (self.ext_potential,
                          cp.asarray(self.ext_potential, dtype=float).reshape(-1))
                self.__dict__['_ext_device'] = cached
            v_ext = cached[1][kept] * w
            wv[0] += v_ext
            self.e_ext = float(rho_a[0].dot(v_ext))
            ecoul += self.e_ext
        vmat = cp.zeros((1, nao, nao))
        p1 = 0
        for ao, pidx, aoidx in blocks():
            p0, p1 = p1, p1 + pidx.size
            sub = ni._vxc_mat(ao[None], wv[:, p0:p1], ftype, hermi)
            if aoidx is None:
                vmat += sub
            else:
                vmat[:, aoidx[:, None], aoidx] += sub
        vmat = transpose_sum(vmat)[0]
        self._log_electron_counts(float(den_t.sum()))
        return vmat, ecoul, exc, e_tnad, e_ab_half, e_vloc_b
