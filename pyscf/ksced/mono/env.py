'''The frozen subsystem B, described in its own AO basis.

Presents exactly the interface of super.env._FrozenEnv, which is what lets
KSCEDMixin -- get_hcore, energy_nuc, energy_elec, reset -- serve both basis
modes without modification. The environment object, not the SCF class, is the
polymorphic seam.
'''

import copy
import os

import numpy
from pyscf.lib import logger

from pyscf.ksced.common import (_is_cell, _is_kscf, _kinetic_of, _spin_sum,
                                _stack_like, _trace_energy)
from pyscf.ksced.arrays import to_host as _host
from pyscf.ksced.arrays import like as _like
from pyscf.ksced.mono.griddens import _GridDensity, _MeshDensity
from pyscf.ksced.mono.meshdata import _MeshData, is_fft_df as _is_fft_df
from pyscf.ksced.mono.numint import _ksced_numint


def _grids_bound_to(grids, mol):
    '''The same quadrature points, screened against mol's shells.

    Functionals of rho_B are evaluated over mol_b but on subsystem A's grid
    object, because that is the grid the embedded SCF integrates on. block_loop
    masks AO evaluation with grids.non0tab, which is built from the grid's own
    molecule, and the periodic one does not check that the two agree:

        pbc/dft/numint.py:1075   if non0tab is None:            <- no guard
        dft/numint.py:2904       if non0tab is None and mol is grids.mol:

    So a periodic evaluation over B's shells indexes a mask of A's width. With
    nbas_B > nbas_A that reads past the buffer: the result is wrong, it moves
    when A's nuclei move, and two identical calls disagree.

    Only the mask is wrong -- the points and weights are shared -- so rebind
    them to a grid object that knows whose shells it is screening. Nothing is
    re-quadratured. The molecular path was already safe by the guard above; this
    keeps both domains on one route rather than relying on it.

    The defect hides whenever nbas_A == nbas_B, which is every ghost-built
    supermolecular comparison and every A-equals-B test system, and it is absent
    on GPU4PySCF, whose periodic block_loop passes no mask at all.
    '''
    from pyscf.pbc.dft.gen_grid import UniformGrids
    if isinstance(grids, UniformGrids):
        # Points come from the lattice and mesh alone, so they come out
        # identical; block_loop fills in the mask, and for a uniform grid its
        # build() touches nothing else.
        out = UniformGrids(mol)
        out.mesh = grids.mesh
        return out

    out = copy.copy(grids)
    is_pbc_grid = hasattr(out, 'cell')
    for owner in ('cell', 'mol'):
        if hasattr(out, owner):
            setattr(out, owner, mol)
    out.coords = grids.coords
    out.weights = grids.weights
    out.non0tab = None
    if is_pbc_grid:
        # The periodic block_loop rebuilds any grid whose non0tab is missing,
        # and for an atom-centred grid build() regenerates the coordinates from
        # the molecule too -- quietly re-quadraturing on B's atoms. Fill the
        # mask here so it never gets that far. The molecular loop is left alone:
        # it only builds when coords are missing, and its `mol is grids.mol`
        # guard already decides the mask correctly.
        out.non0tab = out.make_mask(mol, out.coords)
    return out


def _conc(mol_a, mol_b):
    '''mol_ab with A's AOs first. Both helpers guarantee that ordering.'''
    if _is_cell(mol_a):
        from pyscf.pbc.gto.cell import conc_cell
        return conc_cell(mol_a, mol_b)
    from pyscf.gto.mole import conc_mol
    return conc_mol(mol_a, mol_b)




class _FrozenEnvMB:
    '''Subsystem B in B's own basis, serving A in A's basis.

    Everything crossing between the two bases is a constant of A's SCF, because
    rho_B never changes, so it is built once at the AB dimension and sliced.
    '''

    def __init__(self, mf_b, mol_a, dm_b=None, mol_ab=None):
        self.mf_b = mf_b
        self.mol_b = mf_b.mol
        self.mol_a = mol_a

        if dm_b is None:
            if (getattr(mf_b, 'mo_coeff', None) is None
                    or getattr(mf_b, 'mo_occ', None) is None):
                raise ValueError(
                    'subsystem B has no density matrix. Call mf_b.kernel() before '
                    'embed(), or pass an explicit dm_b.')
            if not getattr(mf_b, 'converged', True):
                logger.warn(mf_b, 'KSCED: subsystem B is not converged; the frozen '
                                  'density is taken from an unconverged calculation')
            dm_b = mf_b.make_rdm1()
        self.dm_b = dm_b
        # k-point set of B, or None at the gamma point. A k-point dm_b is
        # (nk, nao, nao); with kpts set, its leading axis is k, never spin.
        self.kpts = mf_b.kpts if _is_kscf(mf_b) else None

        self.nao_b = self.mol_b.nao

        # B's grid data -- rho_B and v_J^B -- lives on the quadrature grid, so
        # whether it survives A moving is a question about that grid. A periodic
        # uniform mesh is fixed by the lattice, since get_uniform_grids reads
        # lattice_vectors() and mesh and never an atom position. A molecular
        # Becke grid is centred on the atoms and follows them. reset() keys on
        # this, and it is what makes rebind() worth having.
        self._b_side_persistent = _is_cell(self.mol_b)

        self._bind_a(mol_a, mol_ab)
        self.reset_b()

    def _bind_a(self, mol_a, mol_ab=None):
        '''Point the environment at a subsystem A and size the cross terms.'''
        self.mol_a = mol_a
        self.nao_a = mol_a.nao

        # Cross terms use slices of the concatenated A+B basis, with A first.
        # Ghost centers do not affect the resulting nuclear energy.
        if mol_ab is None:
            mol_ab = _conc(mol_a, self.mol_b)
        elif mol_ab.nao != self.nao_a + self.nao_b:
            raise ValueError(
                'KSCED monomolecular basis: mol_ab has nao %d, but the cross '
                'terms are slices of an A(+)B build and need nao_a + nao_b = '
                '%d + %d = %d. Omit mol_ab and it will be concatenated '
                'correctly; pass one only to override the concatenation itself.'
                % (mol_ab.nao, self.nao_a, self.nao_b,
                   self.nao_a + self.nao_b))
        self.mol_ab = mol_ab

    def rebind(self, mol_a, mol_ab=None):
        '''Point this environment at a displaced subsystem A.

        For driving one frozen environment along a trajectory. Only the terms
        that touch A's basis are dropped; on a periodic mesh v_J^B(r) and rho_B
        are kept, which is the entire saving -- they cost N_grid * nao_B^2 to
        build and nothing to reuse.
        '''
        self._check_displaced(mol_a)
        self._bind_a(mol_a, mol_ab)
        self.reset()
        return self

    def _check_displaced(self, mol_a):
        '''A moved A, not a different one.

        Anything that would invalidate the cached grid data, or that signals a
        different partition rather than a new geometry, is refused here rather
        than silently producing a stale potential.
        '''
        if _is_cell(mol_a) != _is_cell(self.mol_a):
            raise ValueError(
                'KSCED: rebind() cannot switch subsystem A between molecular '
                'and periodic')
        if mol_a.nao != self.nao_a:
            raise ValueError(
                'KSCED: rebind() takes a displaced subsystem A, but nao went '
                'from %d to %d. A different atom set or basis is a different '
                'partition, not a new geometry; build a new environment for it.'
                % (self.nao_a, mol_a.nao))
        if _is_cell(mol_a):
            if not numpy.allclose(mol_a.lattice_vectors(),
                                  self.mol_a.lattice_vectors()):
                raise ValueError(
                    'KSCED: rebind() requires the same lattice. The cached '
                    'v_J[rho_B] is only defined on the mesh it was built for.')
            if not numpy.array_equal(mol_a.mesh, self.mol_b.mesh):
                raise ValueError(
                    'KSCED: rebind() was given mesh %r against B\'s %r; the '
                    'two grids are not the same points'
                    % (tuple(mol_a.mesh), tuple(self.mol_b.mesh)))

    def reset(self):
        '''Clear what a change in subsystem A invalidates.

        Everything keyed to A's basis: the cross-basis one-electron terms, the
        Coulomb matrix, and the numint wrapper. B's grid data survives when the
        grid does -- see _b_side_persistent.
        '''
        self._vne_b = None
        self._vne_a_in_b = None
        self._j_b = None
        self._e_vne_a_rho_b = None
        self._numint = None
        self._gpu_mol_numint = None
        self._mfs = {}
        if not self._b_side_persistent:
            self._reset_b_side()
        return self

    def reset_b(self):
        '''Clear everything, B's grid data included.

        For when rho_B itself changes. reset() alone would leave a stale
        v_J^B(r) behind on the periodic path.
        '''
        self._reset_b_side()
        return self.reset()

    def _reset_b_side(self):
        self._e_xc = None
        self._e_tnad_b = None
        self._griddens = None
        self._grids_b = None
        self._mesh = None
        self.__dict__.pop('_ves_b', None)      # v_es^B and rho_B(G): B-only
        self.__dict__.pop('_rho_b_g', None)

    # -- B's electrostatics on the mesh (GPU4PySCF, Gamma) ----------------

    def ves_on_mesh(self, ni=None):
        '''Whether B's local pseudopotential lives on the mesh with v_J^B.

        Then A sees v_es^B = v_J^B + v_loc^B as one local potential (built once
        per trajectory), B's nonlocal projectors analytically in A's basis, and
        A's pseudopotential meets rho_B through the mesh (mono/vne_cross.py): no
        term is built in the A+B basis. Needs GPU4PySCF, the Gamma point, a
        restricted B and the stored rho_B mesh; otherwise the A+B route is used.
        '''
        # Opt-in until validated against the A+B route: PYSCF_KSCED_VES_MESH=1.
        if os.environ.get('PYSCF_KSCED_VES_MESH', '0') != '1':
            return False
        if self.kpts is not None or not _is_cell(self.mol_a) or self.polarized:
            return False
        if not type(getattr(self.mf_b, '_numint', None)).__module__.startswith('gpu4pyscf'):
            return False
        try:
            import cupy  # noqa: F401
        except ImportError:
            return False
        return self._mesh_data(ni or self.mf_b._numint) is not None

    def v_es_b_weighted(self):
        '''(v_J[rho_B] + v_loc^B) * w on the mesh, linear order; cached for the trajectory.'''
        ves = self.__dict__.get('_ves_b')
        if ves is None:
            from pyscf.ksced.mono.vne_cross import local_pp_weighted
            mesh = self._mesh_data(self.mf_b._numint)
            vj = _like(mesh.rho(), mesh.vj()).reshape(-1)
            vloc = local_pp_weighted(self.mol_b, self.mol_b.mesh)
            ves = (vj, vloc)
            self.__dict__['_ves_b'] = ves
        return ves[0] + ves[1]

    def vloc_b_weighted(self):
        '''v_loc^B * w alone (for reporting the electron-nuclear share).'''
        self.v_es_b_weighted()
        return self.__dict__['_ves_b'][1]

    def _rho_b_fourier(self):
        '''sum_r rho_B(r) exp(-iG.r) w, C order (cupy); cached for the trajectory.'''
        rho_g = self.__dict__.get('_rho_b_g')
        if rho_g is None:
            import cupy as cp
            mesh = self._mesh_data(self.mf_b._numint)
            shape = tuple(int(n) for n in self.mol_b.mesh)
            rho0 = cp.asarray(mesh.rho())[0].reshape(shape)
            rho_g = cp.fft.fftn(rho0).reshape(-1) * mesh.weight
            self.__dict__['_rho_b_g'] = rho_g
        return rho_g

    def grad_vne_cross(self, dm_a):
        '''(natm_a, 3) gradient of the A-B pseudopotential terms that move with A.

        B's nonlocal projectors on A's density (A AO centres), plus A's local and
        nonlocal pseudopotential on the frozen B density (A atom centres). B's
        local pseudopotential is not here: it is part of v_es^B, whose Pulay
        term the grid gradient takes with the Hartree potential.
        '''
        from pyscf.ksced.mono import vne_cross as vc
        g = vc.b_nonlocal_grad_on_a(self.mol_a, self.mol_b, dm_a)
        g += vc.a_local_on_rho_b(self.mol_a, self.mol_a.mesh, self._rho_b_fourier())[1]
        g += vc.a_nonlocal_on_dm_b(self.mol_b, self.mol_a, _spin_sum(self.dm_b))[1]
        return g

    # -- scratch mean-field objects --------------------------------------

    def _mf_on(self, mol):
        '''A copy of mf_b rebound to mol.
        '''
        key = id(mol)
        mf = self._mfs.get(key)
        if mf is None:
            mf = self.mf_b.copy()
            with_df = getattr(mf, 'with_df', None)
            if with_df is not None:
                mf.with_df = copy.copy(with_df)
            mf.reset(mol)
            mf._eri = None
            self._mfs[key] = mf
        return mf

    def _vne_on(self, mol, kpt=None):
        '''V_ne of mol's own nuclei, in mol's basis: hcore - T.
        '''
        mf = self._mf_on(mol)
        if _is_cell(mol):
            h1e = mf.get_hcore(mol, kpt)
        else:
            h1e = mf.get_hcore(mol)
        return _host(h1e) - _host(_kinetic_of(mol, kpt))

    # -- the _FrozenEnv interface ---------------------------------------

    @property
    def polarized(self):
        if self.kpts is not None:
            return False        # k-point environments are restricted (KRKS) only
        return getattr(self.dm_b, 'ndim', 2) == 3

    def _k(self, kpt):
        """The k argument B's own evaluations need: B's k-point set when it has
        one, else whatever single kpt the caller passed."""
        return self.kpts if self.kpts is not None else kpt

    def _nr(self, ni):
        return ni.nr_uks if self.polarized else ni.nr_rks

    def _build_vne_cross_terms(self, kpt=None):
        '''Fill both cross terms from a single V_ne[AB] build.

        The two are opposite diagonal blocks of the same matrix, less each
        subsystem's own, so one build serves both. Building it once per
        accessor -- as this did before -- doubled the only nao_AB-dimension
        cost left on the monomolecular path.

        Two alternatives were built and measured slower, both reverted:

        Scaffolds carrying one subsystem's shells each -- test/15_Au20_vne
        folders 5 and 9, 54.9 s for this against 65.3 s for two scaffold builds.
        Four builds' fixed costs outweigh 2(nao_A^2 + nao_B^2) against nao_AB^2
        whenever A and B are of similar size.

        Collocating v_ne^B(r) on the mesh and contracting it against A's AOs --
        test/16_Au20_part04_repeats, 1.06x slower on CPU and 5.3x on GPU over
        three repeats. The cost is the non-local projector term, N_grid *
        nproj_B * nao_A, which shrinking nao_A does not touch; and on GPU it
        moves work off the device, since get_hcore there is MultiGrid.
        '''
        n = self.nao_a
        kpt = self._k(kpt)
        vne_ab = self._vne_on(self.mol_ab, kpt)
        if self._vne_b is None:
            self._vne_b = vne_ab[..., :n, :n] - self._vne_on(self.mol_a, kpt)
        if self._vne_a_in_b is None:
            self._vne_a_in_b = vne_ab[..., n:, n:] - self._vne_on(self.mol_b, kpt)

    def get_vne_b(self, mol=None, kpt=None):
        '''V_ne[B] in A's basis: the A-A block of V_ne_ab, less A's own.

        On the mesh route (ves_on_mesh) only B's nonlocal projectors: B's local
        pseudopotential is part of v_es^B and reaches A through get_j_b / the
        fused grid pass.
        '''
        if self._vne_b is None:
            if self.ves_on_mesh():
                from pyscf.ksced.mono.vne_cross import b_nonlocal_matrix
                self._vne_b = _host(b_nonlocal_matrix(self.mol_a, self.mol_b))
            else:
                self._build_vne_cross_terms(kpt)
        return self._vne_b

    def _vne_a_in_bs_basis(self, kpt=None):
        '''V_ne[A] in B's basis: the B-B block of V_ne_ab, less B's own.'''
        if self._vne_a_in_b is None:
            self._build_vne_cross_terms(kpt)
        return self._vne_a_in_b

    def get_j_b(self, mf=None, mol=None):
        '''J[rho_B] in A's basis. mol is ignored.

        On a plane-wave mesh the Hartree potential of rho_B is a constant of A's
        geometry, so it is solved for once and contracted against A's AOs alone:
        N_grid * nao_A^2, and nothing at the A+B dimension after the first call.
        Everything else -- molecular, or a fitting scheme that never forms a
        real-space potential -- falls back to the A+B build, sliced.

        mf is the embedded object, needed for A's own fitting object. It is
        optional only so that the AB path stays reachable without one.
        '''
        if self._j_b is None:
            # A k-point object's kpt property raises for nk > 1, so read it
            # only at the gamma point.
            kpt = self.kpts if self.kpts is not None else getattr(mf, 'kpt', None)
            mesh = self._mesh_data(getattr(mf, '_numint', None), kpt)
            if mesh is not None and _is_fft_df(getattr(mf, 'with_df', None)):
                if self.ves_on_mesh(getattr(mf, '_numint', None)):
                    # v_es^B = v_J^B + v_loc^B: B's local pseudopotential with it.
                    from pyscf.ksced.mono.meshdata import grid_matrix
                    mesh._check_mesh(mf.with_df)
                    self._j_b = grid_matrix(mf, self.v_es_b_weighted())
                else:
                    self._j_b = mesh.matrix(mf, self.kpts)
            else:
                self._j_b = self._j_b_from_ab()
        return self._j_b

    def _mesh_data(self, ni=None, kpt=None):
        '''B's uniform-mesh data, or None when B does not live on one.

        Needs a numint the first time, to build the density evaluator. Callers
        that have one should pass it; get_j_b takes it off the embedded object.
        '''
        if not self._b_side_persistent:
            return None
        if self._mesh is None:
            if ni is None:
                return None
            data = _MeshData(self.mf_b, self._make_evaluator(ni, kpt))
            if not data.usable():
                return None
            self._mesh = data
        return self._mesh

    def _j_b_from_ab(self):
        '''J[rho_B] as the A-A block of an A+B build with a padded density.'''
        n = self.nao_a
        nao_ab = self.nao_a + self.nao_b
        mf_ab = self._mf_on(self.mol_ab)
        if self.kpts is not None:
            dm_pad = numpy.zeros((len(self.kpts), nao_ab, nao_ab), dtype=complex)
            dm_pad[:, n:, n:] = _host(self.dm_b)
            j_ab = mf_ab.get_j(self.mol_ab, dm_pad, 1, self.kpts, None)
            return _host(j_ab)[:, :n, :n]
        dm_pad = numpy.zeros((nao_ab, nao_ab))
        dm_pad[n:, n:] = _host(_spin_sum(self.dm_b)).real
        if _is_cell(self.mol_ab):
            j_ab = mf_ab.get_j(self.mol_ab, dm_pad, 1, numpy.zeros(3), None)
        else:
            j_ab = mf_ab.get_j(self.mol_ab, dm_pad, 1)
        return _host(j_ab)[:n, :n]

    def e_vne_a_rho_b(self, vne_a=None):
        '''<V_ne[A]|rho_B>.
        '''
        if self._e_vne_a_rho_b is None:
            if self.ves_on_mesh():
                # A's local PP on rho_B(G) and A's projectors on D_B: no A+B basis.
                from pyscf.ksced.mono import vne_cross as vc
                e_loc = vc.a_local_on_rho_b(self.mol_a, self.mol_a.mesh,
                                            self._rho_b_fourier(), with_grad=False)[0]
                e_nl = vc.a_nonlocal_on_dm_b(self.mol_b, self.mol_a,
                                             _spin_sum(self.dm_b), with_grad=False)[0]
                self._e_vne_a_rho_b = e_loc + e_nl
            else:
                self._e_vne_a_rho_b = _trace_energy(
                    self._vne_a_in_bs_basis(), self.dm_b, self.kpts)
        return self._e_vne_a_rho_b

    def grids_for_b(self, grids):
        '''The caller's quadrature points, screened against B's shells.

        Every functional evaluated over mol_b has to go through this. See
        _grids_bound_to for what goes wrong otherwise.
        '''
        if self._grids_b is None:
            self._grids_b = _grids_bound_to(grids, self.mol_b)
        return self._grids_b

    def e_xc(self, ni, mol, grids, xc, max_memory):
        '''E_xc[rho_B], evaluated with B's own AOs on the supermolecular grid.'''
        if self._e_xc is None:
            self._e_xc = self._nr(ni)(self.mol_b, self.grids_for_b(grids), xc,
                                      self.dm_b, max_memory=max_memory)[1]
        return self._e_xc

    def e_tnad_b(self, ni, mol, grids, t_nad, max_memory):
        if self._e_tnad_b is None:
            self._e_tnad_b = self._nr(ni)(
                self.mol_b, self.grids_for_b(grids), t_nad, self.dm_b,
                max_memory=max_memory)[1]
        return self._e_tnad_b

    def _b_energy_pbc(self, ni, grids, xc, hermi, kpt, max_memory):
        '''E[rho_B] for one functional, periodic.

        Off the cached mesh density when there is one, which is ver4's route
        and the reason that fork never met the non0tab mismatch: it reads a
        stored rho_B rather than evaluating B's AOs a second time. The fallback
        is for a periodic fit that never forms a mesh density at all, and still
        needs the grid rebound before B's shells are screened with A's mask.
        '''
        kpt = self._k(kpt)
        mesh = self._mesh_data(ni, kpt)
        if mesh is not None:
            return mesh.energy(ni, xc)
        return self._nr(ni)(
            self.mol_b, self.grids_for_b(grids), xc, self.dm_b, 0, hermi,
            kpt, None, max_memory=max_memory)[1]

    def e_b_skipped_pbc(self, ni, xc, kept, kpt=None):
        '''E[rho_B] on the grid points a screened nr_rks skipped.

        kept: grid indices the screened integration used (ni._screen_kept), or
        None when it did not screen. On the skipped points A has no AOs, so the
        integrand there is the functional of rho_B alone.
        '''
        if kept is None:
            return 0.0
        mesh = self._mesh_data(ni, self._k(kpt))
        if mesh is None:
            raise RuntimeError(
                'KSCED: screened grid integration needs the rho_B mesh density')
        e = mesh.energy_density(ni, xc)
        skipped = e.sum() - e[_like(e, kept)].sum()
        get = getattr(skipped, 'get', None)
        return float(get() if callable(get) else skipped)

    def e_xc_pbc(self, ni, cell, grids, xc, hermi, kpt, max_memory):
        if self._e_xc is None:
            self._e_xc = self._b_energy_pbc(ni, grids, xc, hermi, kpt,
                                            max_memory)
        return self._e_xc

    def e_tnad_b_pbc(self, ni, cell, grids, t_nad, hermi, kpt, max_memory):
        if self._e_tnad_b is None:
            self._e_tnad_b = self._b_energy_pbc(ni, grids, t_nad, hermi, kpt,
                                                max_memory)
        return self._e_tnad_b

    # -- MB-only ---------------------------------------------------------

    def _make_evaluator(self, ni, kpt=None):
        '''rho_B(coords) at GGA order, using B's own AOs.'''
        if self.kpts is not None:
            return kpoint_density_evaluator(ni, self.mol_b, self.dm_b, self.kpts)
        return density_evaluator(ni, self.mol_b, self.dm_b, kpt)

    def _make_griddens(self, ni, kpt=None):
        """rho_B on the quadrature grid, gathering from the mesh when it can.

        On the periodic path the KS grid and the fitting object are both
        UniformGrids over the same cell and mesh, so rho_B is collocated once
        for the Poisson solve and the exchange-correlation offset gathers from
        that array instead of evaluating B's AOs a second time. Gathering needs
        no memoisation, which is the point: the cache key was the last thing in
        the offset that had to read device coordinates on every block.

        Everything else -- the molecular path, a Becke grid in a periodic
        calculation, a fitting scheme with no mesh -- gets the memoised
        evaluator, and pays the key it is worth.
        """
        ao_eval = self._make_evaluator(ni, kpt)
        mesh = self._mesh_data(ni, kpt)
        if mesh is None:
            return _GridDensity(ao_eval)
        return _MeshDensity(mesh, ao_eval)

    def numint_for(self, ni, kpt=None):
        '''The offset twin of ni.

        Two lifetimes, deliberately separate. _griddens is bound to B's grid
        data, which survives a displacement of A; the wrapper around it is a
        shallow copy of ni and costs nothing. A new A brings its own ni, so
        reset() drops the wrapper and keeps the density.
        '''
        if self._griddens is None:
            self._griddens = self._make_griddens(ni, kpt)
        if self._numint is None:
            self._numint = _ksced_numint(ni, self._griddens)
        return self._numint


def kpoint_density_evaluator(ni, cell_b, dm_b, kpts):
    '''rho_B(coords) at GGA order from a k-point density matrix, as (4, n).

    rho_B(r) = (1/nk) sum_k sum_{mu nu} D_k,mu nu phi_k,mu(r)* phi_k,nu(r), which
    is what KNumInt.eval_rho returns for a list of per-k AO values. It is real:
    hermi=1 tells the backend each D_k is Hermitian. ni must be a k-point
    numint (pyscf.pbc.dft.numint.KNumInt or GPU4PySCF's).
    '''
    def evaluator(coords):
        ao = ni.eval_ao(cell_b, coords, kpts, deriv=1)
        return ni.eval_rho(cell_b, ao, dm_b, xctype='GGA', hermi=1).real
    return evaluator


def density_evaluator(ni, mol_b, dm_b, kpt=None):
    '''rho_B(coords) at GGA order, from B's own AOs.

    Returns (4, n) for a restricted environment and (2, 4, n) for a polarised
    one. Module level so that a validation script can collocate exactly the
    density the plugin uses rather than re-deriving it.

    The periodic branch probes both gamma-point conventions because the
    backends disagree on whether eval_ao/eval_rho want a bare kpt and a 2-D
    density matrix or a (1, 3) kpts array and a 3-D one.
    '''
    polarized = getattr(dm_b, 'ndim', 2) == 3

    def eval_channels(ao, dm):
        if getattr(dm, 'ndim', 2) == 2:
            return ni.eval_rho(mol_b, ao, dm, xctype='GGA')
        rhos = [ni.eval_rho(mol_b, ao, dm[s], xctype='GGA')
                for s in range(2)]
        return _stack_like(rhos[0], rhos)

    if not _is_cell(mol_b):
        def evaluator(coords):
            ao = ni.eval_ao(mol_b, coords, deriv=1)
            return eval_channels(ao, dm_b)
        return evaluator

    k1 = numpy.zeros(3) if kpt is None else numpy.asarray(kpt).reshape(3)
    probe = numpy.zeros((1, 3))
    errors = []
    for kk, add_k_axis in ((k1, False), (k1.reshape(1, 3), True)):
        dd = dm_b[None] if add_k_axis and numpy.ndim(dm_b) == 2 else dm_b
        try:
            ao = ni.eval_ao(mol_b, probe, kk, deriv=1)
            if polarized:
                for s in range(2):
                    ds = dm_b[s][None] if add_k_axis else dm_b[s]
                    ni.eval_rho(mol_b, ao, ds, xctype='GGA')
            else:
                ni.eval_rho(mol_b, ao, dd, xctype='GGA')
        except Exception as exc:          # noqa: BLE001 - probing
            errors.append('%s: %s' % (type(exc).__name__, exc))
            continue

        def evaluator(coords, _kk=kk, _add=add_k_axis):
            ao = ni.eval_ao(mol_b, coords, _kk, deriv=1)
            if not polarized:
                dd = dm_b[None] if _add else dm_b
                return ni.eval_rho(mol_b, ao, dd, xctype='GGA')
            rhos = []
            for s in range(2):
                dd = dm_b[s][None] if _add else dm_b[s]
                rhos.append(ni.eval_rho(mol_b, ao, dd, xctype='GGA'))
            return _stack_like(rhos[0], rhos)
        return evaluator

    raise RuntimeError(
        'KSCED: cannot evaluate the environment density with %s. Neither '
        'gamma-point convention worked:\n  1-D kpt: %s\n  2-D kpts: %s'
        % (type(ni).__name__, errors[0], errors[1]))
