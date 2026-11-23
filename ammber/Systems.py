import itertools
import math
import warnings

from scipy.spatial import ConvexHull, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.interpolate import LinearNDInterpolator
import numpy as np
from pycalphad import Model, calculate
from pycalphad.core.utils import filter_phases
from pycalphad import variables as v


def _as_composition_array(xdata, Gdata):
    """
    Coerce composition and energy data to shapes (npts, n_indep) and (npts,).

    A 1D xdata is treated as (npts, 1) when it matches Gdata length, otherwise
    as a single composition point (1, n_indep) when Gdata is scalar/length-1.
    """
    xdata = np.asarray(xdata, dtype=float)
    Gdata = np.asarray(Gdata, dtype=float).ravel()
    if xdata.ndim == 1:
        if Gdata.size == 1 and xdata.size != 1:
            xdata = xdata.reshape(1, -1)
        else:
            xdata = xdata.reshape(-1, 1)
    elif xdata.ndim != 2:
        raise ValueError("xdata must be 1D or 2D (npts, n_indep)")
    if xdata.shape[0] != Gdata.shape[0]:
        raise ValueError(
            f"xdata and Gdata length mismatch: {xdata.shape[0]} vs {Gdata.shape[0]}"
        )
    return xdata, Gdata


def _simplex_grid_size(k, n):
    """Number of points of an n-division grid on the (k-1)-simplex."""
    return math.comb(n + k - 1, k - 1)


def _simplex_grid(k, n):
    """
    All points of a regular n-division grid on the (k-1)-simplex, shape (m, k).

    Generated directly by stars and bars (each choice of k-1 bar positions
    among n+k-1 slots is one point), so the cost is the number of grid points,
    not the (n+1)^(k-1) cube around them.
    """
    if k == 1:
        return np.ones((1, 1))
    bars = np.array(list(itertools.combinations(range(n + k - 1), k - 1)), dtype=float)
    edges = np.column_stack([np.full(len(bars), -1.0), bars, np.full(len(bars), n + k - 1.0)])
    return (np.diff(edges, axis=1) - 1) / n


def _grid_divisions(sizes, n, max_points):
    """
    Divisions per sublattice simplex for a phase whose sublattices have the
    given numbers of constituents: n, coarsened by factors of 0.8 until the
    Cartesian product of the sublattice grids has at most max_points points.
    Only counts points, so no oversized grid is ever built.
    """
    m = n
    while m > 1 and _grid_points(sizes, m) > max_points:
        m = max(1, int(m * 0.8))
    return m


def _grid_points(sizes, m):
    """Number of site-fraction points in the product of m-division sublattice grids."""
    return math.prod(_simplex_grid_size(k, m) for k in sizes)


def _sample_phase_grid(db, elements, components, phase, temperature, n, max_points):
    """
    Sample a phase on a regular grid of its sublattice site fractions.

    Each sublattice gets an n-division simplex grid; the grids are combined as
    a Cartesian product, coarsened until it has at most max_points points.
    Points that map to the same overall composition keep the lowest G, which is
    the phase's free energy after minimising over internal degrees of freedom.
    Returns xdata (npts, n_indep) and Gdata (npts,).
    """
    constituents = Model(db, elements, phase).constituents
    sizes = [len(sublattice) for sublattice in constituents]
    m = _grid_divisions(sizes, n, max_points)
    grids = [_simplex_grid(k, m) for k in sizes]
    if m < n:
        warnings.warn(
            f"phase {phase!r}: site-fraction grid coarsened from n={n} to n={m} "
            f"to stay under max_points={max_points}",
            UserWarning,
            stacklevel=3,
        )
    points = np.array([np.concatenate(parts) for parts in itertools.product(*grids)])
    result = calculate(db, elements, phase, P=101325, T=temperature, points=points,
                       output="GM")
    Gdata = result.GM.values.reshape(-1)
    xdata = np.column_stack(
        [result.X.sel(component=c).values.reshape(-1) for c in components]
    )
    ok = np.isfinite(Gdata) & np.all(np.isfinite(xdata), axis=1)
    xdata, Gdata = xdata[ok], Gdata[ok]
    # Lowest G first within each composition; IsothermalDiscretePhase keeps the
    # first point of each unique composition
    key = np.round(xdata, 10)
    order = np.lexsort((Gdata,) + tuple(key[:, i] for i in reversed(range(key.shape[1]))))
    return key[order], Gdata[order]


def _rows_in(points, reference, tol=1e-8):
    """
    Boolean mask of rows in points that match any row in reference within tol
    (in every coordinate). Uses a KD-tree, so memory grows linearly with the
    number of points.
    """
    if points.size == 0 or reference.size == 0:
        return np.zeros(points.shape[0], dtype=bool)
    # Chebyshev (max-coordinate) distance to the nearest reference row
    dist, _ = cKDTree(reference).query(points, k=1, p=np.inf)
    return dist < tol


def _point_in_simplex(x, simplex_vertices, tol=1e-10):
    """
    Test whether composition x lies in the simplex spanned by simplex_vertices.

    Parameters
    ----------
    x : array (n_indep,)
    simplex_vertices : array (n_indep + 1, n_indep)

    Returns
    -------
    inside : bool
    lambdas : array or None
        barycentric coordinates if inside
    """
    x = np.asarray(x, dtype=float).ravel()
    verts = np.asarray(simplex_vertices, dtype=float)
    n = x.size
    if verts.shape != (n + 1, n):
        return False, None
    A = (verts[1:] - verts[0]).T
    try:
        lambdas_rest = np.linalg.solve(A, x - verts[0])
    except np.linalg.LinAlgError:
        return False, None
    lambdas = np.concatenate(([1.0 - lambdas_rest.sum()], lambdas_rest))
    if np.all(lambdas >= -tol):
        return True, lambdas
    return False, None


def _simplex_distance(x, xref):
    """Return Euclidean distance including the dependent solvent fraction."""
    delta = np.asarray(x, dtype=float) - np.asarray(xref, dtype=float)
    return np.sqrt(np.sum(delta**2, axis=-1) + np.sum(delta, axis=-1) ** 2)


def _write_system_dict(system_dict, components, solution_component, phase_values,
                       n_indep, add_templates, c0, Vm, convert_to_volumetric_energy,
                       phase_templates, phase_matrix_keys):
    """
    Shared body of the quadratic systems' ``add_to_dict``.

    Writes the system-level fit fields and, for each phase, the entries of
    ``phase_values[name]`` into ``system_dict["phases"][name]``, keeping every
    other key. Maintains ``phase_order`` (existing order kept, new phases
    appended) and warns when a phase-indexed matrix in ``phase_matrix_keys``
    does not match it. With ``add_templates``, missing per-phase component
    matrices named in ``phase_templates``, ``c0``, the phase-indexed matrices
    and the other system-level fields are filled with placeholder -1 values.
    """
    if not isinstance(system_dict, dict):
        raise TypeError("system_dict must be a dict")
    if not isinstance(add_templates, (bool, np.bool_)):
        raise TypeError("add_templates must be a bool")
    if c0 is not None and not isinstance(c0, dict):
        raise TypeError("c0 must be a dict mapping phase names to compositions")

    system_dict["solution_component"] = solution_component
    system_dict["components"] = list(components)
    system_dict["convert_fractional_to_volumetric_energy"] = bool(
        convert_to_volumetric_energy
    )

    phases = system_dict.setdefault("phases", {})
    if not isinstance(phases, dict):
        raise TypeError("system_dict['phases'] must be a dict keyed by phase name")
    for phase_name, phase_data in phases.items():
        if not isinstance(phase_data, dict):
            raise ValueError(f"phase entry {phase_name!r} must be a dict")

    phase_order = _existing_phase_order(system_dict, phases)

    for phase_name, values in phase_values.items():
        phase_data = phases.setdefault(phase_name, {})
        phase_data.update(values)
        if add_templates:
            _add_phase_templates(phase_data, phase_name, n_indep[phase_name],
                                 phase_templates, c0)

    # Every phase in the dict appears in phase_order exactly once
    unknown = [name for name in phase_order if name not in phases]
    if unknown:
        raise ValueError(f"phase_order names phases with no entry: {unknown}")
    phase_order.extend(name for name in phases if name not in phase_order)
    system_dict["phase_order"] = phase_order

    n_phases = len(phase_order)
    for key in phase_matrix_keys:
        matrix = system_dict.get(key)
        if matrix is not None and np.shape(matrix) != (n_phases, n_phases):
            warnings.warn(
                f"system_dict[{key!r}] has shape {np.shape(matrix)} but "
                f"phase_order has {n_phases} phases",
                UserWarning,
                stacklevel=3,
            )

    if add_templates:
        system_dict.setdefault("l_int", -1.0)
        system_dict.setdefault("Vm", Vm if Vm is not None else -1.0)
        system_dict.setdefault("order_parameters", list(phase_order))
        system_dict.setdefault(
            "dimensions",
            {"length_scale": 0.0, "time_scale": 0.0, "energy_density_scale": 0.0},
        )
        for key in phase_matrix_keys:
            system_dict.setdefault(key, np.full((n_phases, n_phases), -1.0).tolist())
    return system_dict


def _existing_phase_order(system_dict, phases):
    """system_dict's phase_order (or the phases' order if absent), checked."""
    phase_order = system_dict.get("phase_order")
    if phase_order is None:
        return list(phases)
    if not isinstance(phase_order, list):
        raise TypeError("system_dict['phase_order'] must be a list of phase names")
    if len(set(phase_order)) != len(phase_order):
        raise ValueError("phase_order contains duplicate phase names")
    return list(phase_order)


def _add_phase_templates(phase_data, phase_name, n_indep, matrix_keys, c0):
    """Placeholder (-1) component matrices and c0 for a phase entry, unless present."""
    for key in matrix_keys:
        phase_data.setdefault(key, np.full((n_indep, n_indep), -1.0).tolist())
    if "c0" in phase_data:
        return
    initial_composition = None if c0 is None else c0.get(phase_name)
    if initial_composition is None:
        phase_data["c0"] = np.full(n_indep, -1.0).tolist()
        return
    initial_composition = np.asarray(initial_composition, dtype=float).reshape(-1)
    if initial_composition.size != n_indep:
        raise ValueError(f"c0 for phase {phase_name!r} must contain {n_indep} values")
    phase_data["c0"] = initial_composition.tolist()


class IsothermalEquilibrium:
    """Labeled vertices of a lower-hull facet containing an equilibrium."""

    def __init__(self, points, query=None):
        self.points = list(points)
        self.query = None if query is None else np.asarray(query, dtype=float).copy()

    def __iter__(self):
        return iter(self.points)

    def __len__(self):
        return len(self.points)

    def __getitem__(self, index):
        return self.points[index]

    def get_tangent_plane(self):
        """
        Return the affine tangent plane ``G = c @ potential + intercept``.

        Raises
        ------
        ValueError
            If the points are empty or do not uniquely define a plane.
        """
        if not self.points:
            raise ValueError("cannot determine a tangent plane from empty points")

        compositions = np.asarray([point[1] for point in self.points], dtype=float)
        energies = np.asarray([point[2] for point in self.points], dtype=float)
        n_indep = compositions.shape[1]
        design = np.column_stack((compositions, np.ones(compositions.shape[0])))
        coefficients, _, rank, _ = np.linalg.lstsq(design, energies, rcond=None)
        if rank < n_indep + 1:
            raise ValueError(
                "facet points do not uniquely determine a tangent plane"
            )
        return coefficients[:-1], float(coefficients[-1])


def get_lower_convex_hull(inputpoints):
    """
    Returns the set of points that lie on the lower convex hull of inputpoints
    with respect to the last coordinate (energy).

    Parameters
    ----------
    inputpoints : numpy array (N, n_indep + 1)
        points in composition-energy space; last column is energy

    Returns
    -------
    numpy array
        unique vertices on the lower convex hull
    """
    inputpoints = np.asarray(inputpoints, dtype=float)
    if inputpoints.ndim != 2:
        raise ValueError("inputpoints must be 2D")
    npts, ndim = inputpoints.shape
    if npts == 0:
        return inputpoints
    if npts <= ndim:
        return np.unique(inputpoints, axis=0)

    hull = ConvexHull(inputpoints)
    # Outward normals: equations[:, :-1]; offset in equations[:, -1].
    # Lower envelope in energy has outward normals pointing toward -G.
    lower_mask = hull.equations[:, -2] < 0
    if not np.any(lower_mask):
        # Degenerate / flipped orientation fallback: keep all hull vertices
        return np.unique(inputpoints[hull.vertices], axis=0)

    lower_vertex_inds = np.unique(hull.simplices[lower_mask].ravel())
    lower_points = inputpoints[lower_vertex_inds]
    # Stable ordering: lexicographic on composition then energy
    order = np.lexsort(lower_points.T[::-1])
    return lower_points[order]


def get_lower_convex_hull_facets(inputpoints):
    """
    Returns lower-hull facet vertex coordinates.

    Parameters
    ----------
    inputpoints : numpy array (N, n_indep + 1)

    Returns
    -------
    list of numpy arrays
        each array has shape (n_indep + 1, n_indep + 1) for one lower facet
    """
    inputpoints = np.asarray(inputpoints, dtype=float)
    npts, ndim = inputpoints.shape
    if npts <= ndim:
        return [inputpoints] if npts else []

    hull = ConvexHull(inputpoints)
    lower_mask = hull.equations[:, -2] < 0
    if not np.any(lower_mask):
        return [inputpoints[simplex] for simplex in hull.simplices]
    return [inputpoints[simplex] for simplex in hull.simplices[lower_mask]]


class IsothermalDiscretePhase:
    """
    A single phase at one temperature described by points in
    multicomponent composition-Gibbs free energy space.
    """

    def __init__(self, name, xdata, Gdata, T):
        """
        Constructor. Initializes the phase object from points in
        composition-Gibbs free energy space.

        Parameters
        ----------
        name : string
            name of phase to be added
        xdata : list, array
            compositions, shape (npts, n_indep) or 1D for a single independent
            component / single point
        Gdata : list, array
            Gibbs free energies corresponding to compositions
        T : float
            temperature of this isotherm
        """
        xdata, Gdata = _as_composition_array(xdata, Gdata)
        _, ordering = np.unique(xdata, axis=0, return_index=True)
        ordering = np.sort(ordering)
        self.name = name
        self.xdata = xdata[ordering]
        self.Gdata = Gdata[ordering]
        self.T = T

    @property
    def n_indep(self):
        return self.xdata.shape[1]

    def remove_potential(self, potential, xref=0, Gref=0):
        """
        Removes a potential from the free energy of this phase.
        G = G - (x - xref) · potential - Gref

        Parameters
        ----------
        potential : float or array
            chemical potential(s) for the independent components
        xref : float or array
            composition corresponding to Gref
        Gref : float
            an energy that will be mapped to zero at composition xref,
            after removing the potential
        """
        potential = np.asarray(potential, dtype=float).ravel()
        xref = np.asarray(xref, dtype=float).ravel()
        if xref.size == 1:
            xref = np.full(self.n_indep, float(xref))
        if potential.size == 1:
            potential = np.full(self.n_indep, float(potential))
        self.Gdata = self.Gdata - (self.xdata - xref) @ potential - Gref

    def add_potential(self, potential, xref=0, Gref=0):
        """
        Adds a potential to the free energy of this phase.
        G = G + (x - xref) · potential + Gref

        Parameters
        ----------
        potential : float or array
            chemical potential(s) for the independent components
        xref : float or array
            composition corresponding to Gref
        Gref : float
            an energy that will be mapped to zero at composition xref,
            after adding the potential
        """
        potential = np.asarray(potential, dtype=float).ravel()
        xref = np.asarray(xref, dtype=float).ravel()
        if xref.size == 1:
            xref = np.full(self.n_indep, float(xref))
        if potential.size == 1:
            potential = np.full(self.n_indep, float(potential))
        self.Gdata = self.Gdata + (self.xdata - xref) @ potential + Gref

    def resample(self, xpoints):
        """
        Returns a new IsothermalDiscretePhase by interpolating onto xpoints
        (LinearNDInterpolator).

        Parameters
        ----------
        xpoints : list, array
            compositions to be resampled over, shape (npts, n_indep)

        Returns
        -------
        IsothermalDiscretePhase
        """
        xpoints = np.asarray(xpoints, dtype=float)
        if xpoints.ndim == 1:
            if self.n_indep == 1:
                xpoints = xpoints.reshape(-1, 1)
            else:
                xpoints = xpoints.reshape(1, -1)
        mins = self.xdata.min(axis=0)
        maxs = self.xdata.max(axis=0)
        mask = np.all((xpoints >= mins) & (xpoints <= maxs), axis=1)
        newx = xpoints[mask]
        min_pts = self.n_indep + 1
        if newx.shape[0] >= min_pts and self.xdata.shape[0] >= min_pts:
            interp = LinearNDInterpolator(self.xdata, self.Gdata)
            newG = interp(newx)
            valid = np.isfinite(newG)
            if np.count_nonzero(valid) >= min_pts:
                return IsothermalDiscretePhase(self.name, newx[valid], newG[valid], self.T)
        return self

    def resample_near_xpoint(self, x, xdist=0.04, npts=21):
        """
        Resample this phase within a solvent-invariant distance of x.

        Parameters
        ----------
        x : list, array
            Composition of the independent components, shape (n_indep,) or
            (1, n_indep).
        xdist : float
            Radius in full mole-fraction space, including the solvent.
        npts : positive integer
            Number of grid points along each independent composition axis.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_indep:
            raise ValueError(f"x must contain {self.n_indep} independent components")
        if xdist < 0:
            raise ValueError("xdist must be non-negative")

        extent = xdist / np.sqrt(2)
        axes = [np.linspace(value - extent, value + extent, npts) for value in x]
        grid = np.meshgrid(*axes, indexing="ij")
        xpoints = np.stack([axis.ravel() for axis in grid], axis=-1)
        in_simplex = np.all(xpoints >= 0, axis=1) & (xpoints.sum(axis=1) <= 1)
        in_ball = _simplex_distance(xpoints, x) <= xdist
        return self.resample(xpoints[in_simplex & in_ball])

    def mask_near_xpoint(self, x, xdist=0.04):
        """
        Keep the points of this phase within a solvent-invariant distance of x.

        Unlike ``resample_near_xpoint``, no new points are made: the result is
        the subset of the original data, so its energies are exact but its
        point density follows the original sampling.

        Parameters
        ----------
        x : list, array
            Composition of the independent components, shape (n_indep,) or
            (1, n_indep).
        xdist : float
            Radius in full mole-fraction space, including the solvent.

        Returns
        -------
        IsothermalDiscretePhase

        Raises
        ------
        ValueError
            If no point lies within xdist of x.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.n_indep:
            raise ValueError(f"x must contain {self.n_indep} independent components")
        if xdist < 0:
            raise ValueError("xdist must be non-negative")
        distance = _simplex_distance(self.xdata, x)
        mask = distance <= xdist
        if not mask.any():
            raise ValueError(
                f"phase {self.name!r} has no points within {xdist} of {x.tolist()} "
                f"(nearest is {distance.min():.3g} away)"
            )
        return IsothermalDiscretePhase(self.name, self.xdata[mask], self.Gdata[mask], self.T)

    def free_energy(self, x):
        """
        Returns the estimated free energy by interpolating at composition x
        (LinearNDInterpolator).

        Parameters
        ----------
        x : float, list, or array
            composition to be sampled; shape (n_indep,) or (npts, n_indep)

        Returns
        -------
        float or array
            free energy at composition x
        """
        x = np.asarray(x, dtype=float)
        single = x.ndim == 0 or (x.ndim == 1 and self.n_indep > 1) or (
            x.ndim == 1 and self.n_indep == 1 and x.size == 1
        )
        if self.n_indep == 1:
            x_eval = np.atleast_1d(x).reshape(-1, 1)
            single = np.size(x) == 1
        elif x.ndim == 1:
            x_eval = x.reshape(1, -1)
            single = True
        else:
            x_eval = x
            single = False

        if self.xdata.shape[0] == 1:
            if np.allclose(x_eval, self.xdata[0]):
                vals = np.full(x_eval.shape[0], self.Gdata[0])
                return float(vals[0]) if single else vals
            print(
                "Attempted to evaluate free energy of a compound outside its range. "
                "This will cause errors."
            )
            return None

        if self.xdata.shape[0] < self.n_indep + 1:
            print(
                "Attempted to evaluate free energy with too few points for interpolation. "
                "This will cause errors."
            )
            return None

        interp = LinearNDInterpolator(self.xdata, self.Gdata)
        vals = interp(x_eval)
        if single:
            val = vals.ravel()[0]
            if not np.isfinite(val):
                print(
                    "Attempted to evaluate free energy of a compound outside its range. "
                    "This will cause errors."
                )
                return None
            return float(val)
        return vals


class IsothermalQuadraticPhase:
    """
    A single phase at one temperature described by a multicomponent quadratic
    Gibbs free energy.

    The free energy is
    ``G = 0.5 * (c - c_ref).T @ A @ (c - c_ref) + B.T @ (c - c_ref) + C``.
    """

    def __init__(self, name, A, B, C, c_ref, T=0.0):
        """
        Initialize a quadratic phase.

        Parameters
        ----------
        name : str
            Name of the phase.
        A : array_like, shape (n_indep, n_indep)
            Symmetric quadratic coefficient matrix.
        B : array_like, shape (n_indep,)
            Linear coefficient vector.
        C : float
            Free energy at ``c_ref``.
        c_ref : array_like, shape (n_indep,)
            Reference composition in independent-component coordinates.
        T : float
            Temperature of this isotherm.
        """
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[0] == 0 or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a non-empty square matrix")
        if not np.array_equal(A, A.T):
            raise ValueError("A must be symmetric")

        self.n_indep = A.shape[0]
        self.A = A.copy()
        self.B = np.asarray(B, dtype=float).reshape(-1).copy()
        self.c_ref = np.asarray(c_ref, dtype=float).reshape(-1).copy()
        if self.B.size != self.n_indep:
            raise ValueError(f"B must contain {self.n_indep} coefficients")
        if self.c_ref.size != self.n_indep:
            raise ValueError(f"c_ref must contain {self.n_indep} compositions")

        self.name = name
        self.C = float(C)
        self.T = T

    @staticmethod
    def _quadratic_features(delta):
        features = []
        for i in range(delta.shape[1]):
            for j in range(i, delta.shape[1]):
                if i == j:
                    features.append(0.5 * delta[:, i] ** 2)
                else:
                    features.append(delta[:, i] * delta[:, j])
        return np.column_stack(features)

    def fit_phase(self, discrete_phase, equilibrium=None):
        """
        Fit this quadratic phase to a discrete phase.

        Parameters
        ----------
        discrete_phase : IsothermalDiscretePhase
            Discrete phase data to fit.
        equilibrium : IsothermalEquilibrium, optional
            Equilibrium result from ``IsothermalDiscreteSystem.get_equilibrium``.
            When provided, its common tangent plane is removed before fitting
            curvature and restored afterward.
        """
        if not isinstance(discrete_phase, IsothermalDiscretePhase):
            raise TypeError("discrete_phase must be an IsothermalDiscretePhase")
        if equilibrium is not None and not isinstance(
            equilibrium, IsothermalEquilibrium
        ):
            raise TypeError("equilibrium must be an IsothermalEquilibrium or None")

        xdata = discrete_phase.xdata
        Gdata = discrete_phase.Gdata
        n_points, n_indep = xdata.shape
        self.name = discrete_phase.name
        self.n_indep = n_indep
        self.T = discrete_phase.T

        if equilibrium is not None:
            potential, intercept = equilibrium.get_tangent_plane()
            potential = np.asarray(potential, dtype=float).reshape(-1)
            if potential.size != n_indep:
                raise ValueError(
                    f"equilibrium potential must contain {n_indep} values"
                )
        else:
            potential = None
            intercept = 0.0

        if n_points == 1:
            self.c_ref = xdata[0].copy()
            self.C = float(Gdata[0])
            self.A = 5e8 * (np.eye(n_indep) + np.ones((n_indep, n_indep)))
            self.B = np.zeros(n_indep) if potential is None else potential.copy()
            return self

        fit_G = Gdata.copy()
        if potential is not None:
            fit_G = fit_G - (xdata @ potential + intercept)

        if potential is None:
            self.c_ref = np.mean(xdata, axis=0)
            delta = xdata - self.c_ref
            features = self._quadratic_features(delta)
            design = np.column_stack((features, delta, np.ones(n_points)))
            coefficients, _, rank, _ = np.linalg.lstsq(design, Gdata, rcond=None)
            n_coefficients = design.shape[1]
            if n_points < n_coefficients:
                warnings.warn(
                    f"Fitting phase {self.name!r} with {n_points} points but "
                    f"{n_coefficients} coefficients; the fit is underdetermined",
                    UserWarning,
                    stacklevel=2,
                )
            if rank < n_coefficients and n_points >= n_coefficients:
                warnings.warn(
                    f"Composition data for phase {self.name!r} do not "
                    "independently determine all quadratic coefficients",
                    UserWarning,
                    stacklevel=2,
                )

            n_quad = n_indep * (n_indep + 1) // 2
            self.A = np.zeros((n_indep, n_indep))
            k = 0
            for i in range(n_indep):
                for j in range(i, n_indep):
                    self.A[i, j] = coefficients[k]
                    self.A[j, i] = coefficients[k]
                    k += 1
            self.B = coefficients[n_quad : n_quad + n_indep].copy()
            self.C = float(coefficients[-1])
            return self

        matching_eq_points = [
            (name, comp, energy)
            for name, comp, energy in equilibrium.points
            if name == self.name or name.startswith(self.name + "_")
        ]
        if matching_eq_points:
            eq_compositions = np.asarray(
                [comp for _, comp, _ in matching_eq_points], dtype=float
            )
            eq_in_phase = _rows_in(eq_compositions, xdata)
            x_eq_in_phase = eq_compositions[eq_in_phase]
        else:
            x_eq_in_phase = np.empty((0, n_indep))

        if x_eq_in_phase.shape[0] > 0:
            self.c_ref = np.mean(x_eq_in_phase, axis=0)
            self.C = 0.0
            delta = xdata - self.c_ref
            target = fit_G
        else:
            minimum = int(np.argmin(fit_G))
            self.c_ref = xdata[minimum].copy()
            self.C = float(fit_G[minimum])
            delta = xdata - self.c_ref
            target = fit_G - self.C

        features = self._quadratic_features(delta)
        n_coefficients = features.shape[1]
        if n_points < n_coefficients:
            warnings.warn(
                f"Fitting phase {self.name!r} with {n_points} points but "
                f"{n_coefficients} quadratic coefficients; the fit is "
                "underdetermined",
                UserWarning,
                stacklevel=2,
            )
        coefficients, _, rank, _ = np.linalg.lstsq(features, target, rcond=None)
        if rank < n_coefficients and n_points >= n_coefficients:
            warnings.warn(
                f"Composition data for phase {self.name!r} do not "
                "independently determine all quadratic coefficients",
                UserWarning,
                stacklevel=2,
            )

        self.A = np.zeros((n_indep, n_indep))
        k = 0
        for i in range(n_indep):
            for j in range(i, n_indep):
                self.A[i, j] = coefficients[k]
                self.A[j, i] = coefficients[k]
                k += 1
        self.B = np.zeros(n_indep)

        plane_energy_at_ref = self.c_ref @ potential + intercept
        self.add_potential(
            potential, xref=self.c_ref, Gref=plane_energy_at_ref
        )
        return self

    def free_energy(self, c):
        """
        Evaluate the free energy at one or more compositions.

        For one independent component, a one-dimensional input is interpreted
        as multiple compositions. For multiple independent components, a
        one-dimensional input is interpreted as one composition.
        """
        c = np.asarray(c, dtype=float)
        single = self.n_indep > 1 and c.ndim == 1
        if self.n_indep == 1:
            c_eval = np.atleast_1d(c).reshape(-1, 1)
            single = c.ndim == 0
        elif c.ndim == 1:
            c_eval = c.reshape(1, -1)
        else:
            c_eval = c
        if c_eval.ndim != 2 or c_eval.shape[1] != self.n_indep:
            raise ValueError(
                f"compositions must have shape (npts, {self.n_indep})"
            )

        delta = c_eval - self.c_ref
        values = (
            0.5 * np.einsum("ni,ij,nj->n", delta, self.A, delta)
            + delta @ self.B
            + self.C
        )
        return float(values[0]) if single else values

    def add_potential(self, potential, xref=0, Gref=0):
        """
        Add ``(c - xref) @ potential + Gref`` to the free energy.
        """
        potential = np.asarray(potential, dtype=float).reshape(-1)
        xref = np.asarray(xref, dtype=float).reshape(-1)
        if potential.size == 1:
            potential = np.full(self.n_indep, potential[0])
        if xref.size == 1:
            xref = np.full(self.n_indep, xref[0])
        if potential.size != self.n_indep:
            raise ValueError(f"potential must contain {self.n_indep} values")
        if xref.size != self.n_indep:
            raise ValueError(f"xref must contain {self.n_indep} values")

        self.B += potential
        self.C += (self.c_ref - xref) @ potential + Gref

    def remove_potential(self, potential, xref=0, Gref=0):
        """
        Remove ``(c - xref) @ potential + Gref`` from the free energy.
        """
        self.add_potential(-np.asarray(potential, dtype=float), xref=xref, Gref=-Gref)

    def recenter_c_ref(self, c_ref):
        """
        Move the reference composition to ``c_ref`` without changing the free
        energy function.

        A is unchanged; B becomes the slope at the new reference,
        ``B + A @ (c_ref - c_ref_old)``, and C the energy there,
        ``G(c_ref)``, so ``free_energy`` gives the same values everywhere.

        Parameters
        ----------
        c_ref : array_like, shape (n_indep,)
            New reference composition (a scalar is accepted for one
            independent component).

        Returns
        -------
        IsothermalQuadraticPhase
            This phase, for chaining.
        """
        c_ref = np.asarray(c_ref, dtype=float).reshape(-1)
        if c_ref.size != self.n_indep:
            raise ValueError(f"c_ref must contain {self.n_indep} compositions")
        delta = c_ref - self.c_ref
        self.C = float(self.C + self.B @ delta + 0.5 * delta @ self.A @ delta)
        self.B = self.B + self.A @ delta
        self.c_ref = c_ref.copy()
        return self

    def discretize(self, xdata):
        """
        Sample this phase at the supplied compositions.

        Returns
        -------
        IsothermalDiscretePhase
        """
        xdata = np.asarray(xdata, dtype=float)
        if xdata.ndim == 0 and self.n_indep == 1:
            xdata = xdata.reshape(1, 1)
        xdata, Gdata = _as_composition_array(xdata, self.free_energy(xdata))
        return IsothermalDiscretePhase(self.name, xdata, Gdata, self.T)


class IsothermalDiscreteSystem:
    """
    A set of phases at one temperature described by points in
    multicomponent composition-Gibbs free energy space.
    """

    def __init__(self, components=None, solution_component=""):
        """
        Constructor. Initializes with an empty set of phases.

        Parameters
        ----------
        components : list (string)
            names of the independent composition components
        solution_component : string
            name of the solvent / dependent component
        """
        self.components = list(components) if components is not None else []
        self.solution_component = solution_component
        self.phases = {}
        self.lc_hull = None
        self._lower_facets = None
        self._is_equilibrium_system = False

    def fromTDB(self, db, components, solution_component, temperature, phase_list=None,
                sampling="grid", n=None, max_points=100000, pdens=None):
        """
        Constructs discrete phases from a pycalphad database.

        Parameters
        ----------
        db : pycalphad database
        components : list (string)
            Element abbreviations for independent components (all-caps)
        solution_component : string
            Element abbreviation for the solvent / dependent component
        temperature : float
            isotherm temperature
        phase_list : list (string)
            If specified, only listed phases will be constructed; otherwise,
            all phases that can form from the components will be constructed.
        sampling : {"grid", "pycalphad"}
            "grid" (default): each phase is sampled on a regular grid of its
            sublattice site fractions, and points with the same overall
            composition keep the lowest G (the free energy minimised over
            internal degrees of freedom). The composition coverage is even, so
            the hull and fits near equilibrium are reproducible.
            "pycalphad": pycalphad's own sampling (``calculate`` with
            ``pdens``), which is random away from the endmembers.
        n : int
            Grid only. Divisions of each sublattice's site-fraction simplex
            (default 400). The Cartesian product over sublattices is coarsened
            until it has at most max_points points, with a warning.
        max_points : int
            Grid only. Maximum number of site-fraction points per phase.
        pdens : int
            pycalphad only. Points per degree of freedom passed to
            ``calculate`` (default 1001).
        """
        if sampling not in ("grid", "pycalphad"):
            raise ValueError('sampling must be "grid" or "pycalphad"')
        if sampling == "grid" and pdens is not None:
            raise ValueError('pdens only applies to sampling="pycalphad"')
        if sampling == "pycalphad" and n is not None:
            raise ValueError('n only applies to sampling="grid"')
        n = 400 if n is None else int(n)
        pdens = 1001 if pdens is None else pdens

        components = list(components)
        elements = components + [solution_component, "VA"]
        self.components = components
        self.solution_component = solution_component
        if phase_list is None:
            if sampling == "grid":
                species = [v.Species(e) for e in elements]
                phase_list = sorted(filter_phases(db, species))
            else:
                phase_list = list(db.phases.keys())
                cal = calculate(db, elements, phase_list, P=101325, T=temperature,
                                output="GM", pdens=pdens)
                phase_list = set(cal.Phase.data[0][0][0])
        for phase_name in phase_list:
            if sampling == "grid":
                xdata, Gdata = _sample_phase_grid(db, elements, components, phase_name,
                                                  temperature, n, max_points)
            else:
                result = calculate(db, elements, phase_name, P=101325, T=temperature,
                                   output="GM", pdens=pdens)
                x_cols = [result.X.sel(component=c).data[0][0][0] for c in components]
                xdata = np.stack(x_cols, axis=-1)
                Gdata = result.GM.data[0][0][0]
            self.phases[phase_name] = IsothermalDiscretePhase(
                phase_name, xdata, Gdata, T=temperature
            )

    def add_phase(self, name, xdata, Gdata, T=0.0):
        """
        Constructs a new IsothermalDiscretePhase from points in
        composition-Gibbs free energy space.

        Parameters
        ----------
        name : string
            name of phase to be added
        xdata : list, array
            compositions, shape (npts, n_indep)
        Gdata : list, array
            Gibbs free energies corresponding to compositions
        T : float
            temperature of this isotherm
        """
        self.phases[name] = IsothermalDiscretePhase(name, xdata, Gdata, T)

    def _all_points(self):
        xdata_list = []
        Gdata_list = []
        for phase in self.phases:
            xdata_list.append(self.phases[phase].xdata)
            Gdata_list.append(self.phases[phase].Gdata)
        x_all = np.vstack(tuple(xdata_list))
        G_all = np.concatenate(tuple(Gdata_list))
        return np.hstack((x_all, G_all[:, None]))

    def get_lc_hull(self, recalculate=False):
        """
        Returns the set of composition-G points on the lower convex hull of
        all points in all phases.

        Parameters
        ----------
        recalculate : bool
            if true, forces recalculation

        Returns
        -------
        numpy array
            points on the lower convex hull of all phases
        """
        if self.lc_hull is None or recalculate:
            allpoints = self._all_points()
            self.lc_hull = get_lower_convex_hull(allpoints)
            self._lower_facets = get_lower_convex_hull_facets(allpoints)
        return self.lc_hull

    def get_equilibrium_system(self, miscibility_gap_threshold=0.1):
        """
        Returns the phases that may be present at any composition at equilibrium.

        Parameters
        ----------
        miscibility_gap_threshold : float
            (optional) Composition-space distance threshold used to separate
            miscibility-gap branches of the same phase

        Returns
        -------
        IsothermalDiscreteSystem
        """
        lc_hull = self.get_lc_hull()
        equilibrium_system = IsothermalDiscreteSystem(
            components=self.components, solution_component=self.solution_component
        )
        equilibrium_system._is_equilibrium_system = True

        for phase in self.phases:
            phase_pts = np.hstack(
                (self.phases[phase].xdata, self.phases[phase].Gdata[:, None])
            )
            mask = _rows_in(phase_pts, lc_hull)
            if np.count_nonzero(mask) > 0:
                equilibrium_system.phases[phase] = IsothermalDiscretePhase(
                    phase,
                    self.phases[phase].xdata[mask],
                    self.phases[phase].Gdata[mask],
                    self.phases[phase].T,
                )

        # Split miscibility-gap branches by connected components in composition space
        phases_to_split = list(equilibrium_system.phases.keys())
        for phase in phases_to_split:
            phase_obj = equilibrium_system.phases[phase]
            xdata = phase_obj.xdata
            Gdata = phase_obj.Gdata
            n = xdata.shape[0]
            if n <= 1:
                continue
            # Graph of points within the threshold of each other (KD-tree pairs,
            # avoiding an n x n distance matrix)
            pairs = cKDTree(xdata).query_pairs(
                miscibility_gap_threshold, output_type="ndarray"
            )
            graph = coo_matrix(
                (np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                shape=(n, n),
            )
            n_comp, labels = connected_components(graph, directed=False)
            if n_comp <= 1:
                continue
            equilibrium_system.phases.pop(phase)
            for i in range(n_comp):
                mask = labels == i
                n_pts = np.count_nonzero(mask)
                new_name = phase + "_" + str(i)
                if n_pts >= 1:
                    if n_pts == 1:
                        print(
                            "phase "
                            + new_name
                            + " is represented by a single point, a finer "
                            "discretization may be needed"
                        )
                    equilibrium_system.phases[new_name] = IsothermalDiscretePhase(
                        new_name, xdata[mask], Gdata[mask], phase_obj.T
                    )
        return equilibrium_system

    def get_equilibrium(self, x):
        """
        Returns the composition(s) and free energy of the phase(s) present at
        equilibrium at composition x.

        Parameters
        ----------
        x : list, array
            composition of the independent components, shape (n_indep,)

        Returns
        -------
        IsothermalEquilibrium
            Labeled vertices of the containing facet as
            ``(phase_name, composition, G)`` entries.
        """
        x = np.asarray(x, dtype=float).ravel()
        self.get_lc_hull()
        if self._is_equilibrium_system:
            equilibrium_system = self
        else:
            equilibrium_system = self.get_equilibrium_system()

        facets = self._lower_facets
        if facets is None:
            facets = get_lower_convex_hull_facets(self._all_points())

        containing = None
        for facet in facets:
            comps = facet[:, :-1]
            inside, _ = _point_in_simplex(x, comps)
            if inside:
                containing = facet
                break
        if containing is None:
            return IsothermalEquilibrium([], query=x)

        # Map facet vertices to phases that own them
        vertex_phase_comp = []
        for vertex in containing:
            for phase_name, phase_obj in equilibrium_system.phases.items():
                phase_pts = np.hstack((phase_obj.xdata, phase_obj.Gdata[:, None]))
                if _rows_in(vertex.reshape(1, -1), phase_pts)[0]:
                    vertex_phase_comp.append(
                        (phase_name, vertex[:-1].copy(), float(vertex[-1]))
                    )
                    break

        if not vertex_phase_comp:
            return IsothermalEquilibrium([], query=x)

        return IsothermalEquilibrium(vertex_phase_comp, query=x)

    def resample_near_equilibrium(self, x, xdist=0.001, npts=21):
        """
        Resample phases near their equilibrium compositions at x.

        Parameters
        ----------
        x : list, array
            Composition of the independent components.
        xdist : float
            Radius in full mole-fraction space around each equilibrium
            composition.
        npts : positive integer
            Number of grid points along each independent composition axis.
        """
        return self._near_equilibrium(
            x, lambda phase, xeq: phase.resample_near_xpoint(xeq, xdist=xdist, npts=npts)
        )

    def mask_near_equilibrium(self, x, xdist=0.001):
        """
        Keep the points of each phase near its equilibrium compositions at x.

        Unlike ``resample_near_equilibrium``, no new points are made: each phase
        is the subset of its original data within xdist of an equilibrium
        composition (see ``IsothermalDiscretePhase.mask_near_xpoint``). The
        equilibrium compositions are hull vertices, so every phase keeps at
        least that point.

        Parameters
        ----------
        x : list, array
            Composition of the independent components.
        xdist : float
            Radius in full mole-fraction space around each equilibrium
            composition.
        """
        return self._near_equilibrium(
            x, lambda phase, xeq: phase.mask_near_xpoint(xeq, xdist=xdist)
        )

    def _near_equilibrium(self, x, select):
        """
        New system with, for each phase at the equilibrium at x,
        ``select(source_phase, x_equilibrium)``; points from several vertices of
        the same phase are merged.
        """
        equilibrium = self.get_equilibrium(x)
        new_system = IsothermalDiscreteSystem(
            components=self.components,
            solution_component=self.solution_component,
        )
        if equilibrium.points and len({name for name, _, _ in equilibrium}) == 1:
            equilibrium_points = [
                (equilibrium.points[0][0], equilibrium.query, equilibrium.points[0][2])
            ]
        else:
            equilibrium_points = equilibrium.points
        for phase, xeq, _ in equilibrium_points:
            if phase in self.phases:
                source_phase_name = phase
            elif phase[:-2] in self.phases:
                source_phase_name = phase[:-2]
            else:
                continue
            source_phase = self.phases[source_phase_name]
            resampled = select(source_phase, xeq)
            if phase in new_system.phases:
                existing = new_system.phases[phase]
                xdata = np.vstack((existing.xdata, resampled.xdata))
                Gdata = np.concatenate((existing.Gdata, resampled.Gdata))
            else:
                xdata = resampled.xdata
                Gdata = resampled.Gdata
            new_system.phases[phase] = IsothermalDiscretePhase(
                phase, xdata, Gdata, source_phase.T
            )
        return new_system


class IsothermalQuadraticSystem:
    """
    A set of multicomponent quadratic phases at one temperature.
    """

    def __init__(
        self, components=None, solution_component="", phases=None, T=0.0
    ):
        """
        Initialize a quadratic system.

        Parameters
        ----------
        components : list of str, optional
            Names of the independent composition components.
        solution_component : str
            Name of the solvent / dependent component.
        phases : dict, optional
            Mapping from phase names to ``IsothermalQuadraticPhase`` objects.
        T : float
            Temperature of this isotherm.
        """
        self.components = list(components) if components is not None else []
        self.solution_component = solution_component
        self.phases = dict(phases) if phases is not None else {}
        self.T = T
        expected_n_indep = len(self.components)
        for name, phase in self.phases.items():
            if expected_n_indep == 0:
                expected_n_indep = phase.n_indep
            if phase.n_indep != expected_n_indep:
                raise ValueError(
                    f"phase {name!r} has {phase.n_indep} independent components; "
                    f"expected {expected_n_indep}"
                )

    def from_discrete(self, discrete_system, equilibrium=None):
        """
        Fit quadratic phases from a discrete system.

        Parameters
        ----------
        discrete_system : IsothermalDiscreteSystem
            System containing the discrete phase data to fit.
        equilibrium : IsothermalEquilibrium, optional
            Equilibrium result passed to each phase fit.

        Returns
        -------
        IsothermalQuadraticSystem
            This system, populated with the fitted phases.
        """
        if not isinstance(discrete_system, IsothermalDiscreteSystem):
            raise TypeError("discrete_system must be an IsothermalDiscreteSystem")
        if equilibrium is not None and not isinstance(
            equilibrium, IsothermalEquilibrium
        ):
            raise TypeError("equilibrium must be an IsothermalEquilibrium or None")

        self.components = list(discrete_system.components)
        self.solution_component = discrete_system.solution_component
        fitted_phases = {}
        for name, discrete_phase in discrete_system.phases.items():
            n_indep = discrete_phase.n_indep
            phase = IsothermalQuadraticPhase(
                name,
                A=np.zeros((n_indep, n_indep)),
                B=np.zeros(n_indep),
                C=0.0,
                c_ref=np.zeros(n_indep),
                T=discrete_phase.T,
            )
            phase.fit_phase(discrete_phase, equilibrium=equilibrium)
            fitted_phases[name] = phase
        self.phases = fitted_phases
        if fitted_phases:
            self.T = next(iter(fitted_phases.values())).T
        return self

    def add_phase(self, name, A, B, C, c_ref):
        """
        Add a quadratic phase to the system.
        """
        phase = IsothermalQuadraticPhase(name, A, B, C, c_ref, T=self.T)
        if self.components:
            expected_n_indep = len(self.components)
        elif self.phases:
            expected_n_indep = next(iter(self.phases.values())).n_indep
        else:
            expected_n_indep = phase.n_indep
        if phase.n_indep != expected_n_indep:
            raise ValueError(
                f"phase {name!r} has {phase.n_indep} independent components; "
                f"expected {expected_n_indep}"
            )
        self.phases[name] = phase

    def add_potential(self, potential, xref=0, Gref=0):
        """
        Add a linear potential to every phase in the system.
        """
        for phase in self.phases.values():
            phase.add_potential(potential, xref=xref, Gref=Gref)

    def remove_potential(self, potential, xref=0, Gref=0):
        """
        Remove a linear potential from every phase in the system.
        """
        for phase in self.phases.values():
            phase.remove_potential(potential, xref=xref, Gref=Gref)

    def add_to_dict(
        self,
        system_dict,
        add_templates=False,
        c0=None,
        Vm=None,
        convert_to_volumetric_energy=True,
    ):
        """
        Write this system's thermodynamic parameters into a AMMBER-PRISMS-PF dict.

        ``system_dict["phases"]`` maps phase names to their parameters, and
        ``system_dict["phase_order"]`` lists the phase names in the order used
        for the phase-indexed matrices (``sigma``, ``mu_int``). Existing phase
        entries are updated by name, leaving their other properties (for
        example ``D``) intact; phases new to the dict are appended to
        ``phase_order``. Existing system-level template and metadata values are
        also preserved.

        Parameters
        ----------
        system_dict : dict
            Dictionary to update in place.
        add_templates : bool
            Add missing kinetic parameters and system-level template fields.
        c0 : dict, optional
            Optional mapping from phase names to initial composition vectors.
            Used only when adding templates.
        Vm : float, optional
            Nominal molar or number-volume value for the system template.
        convert_to_volumetric_energy : bool
            Value for ``convert_fractional_to_volumetric_energy``.

        Returns
        -------
        dict
            The updated ``system_dict``.
        """
        phase_values = {
            name: {
                "c_ref": phase.c_ref.tolist(),
                "A": phase.A.tolist(),
                "B": phase.B.tolist(),
                "C": phase.C,
            }
            for name, phase in self.phases.items()
        }
        n_indep = {name: phase.n_indep for name, phase in self.phases.items()}
        _write_system_dict(
            system_dict, self.components, self.solution_component, phase_values,
            n_indep, add_templates, c0, Vm, convert_to_volumetric_energy,
            phase_templates=("D",), phase_matrix_keys=("sigma", "mu_int"),
        )
        return system_dict

    def to_discrete(self, xdata=None, npts=21):
        """
        Sample all phases into an ``IsothermalDiscreteSystem``.

        Parameters
        ----------
        xdata : array_like, optional
            Compositions to sample, with shape ``(npts, n_indep)``. If omitted,
            a regular grid over the composition simplex is generated.
        npts : int
            Number of grid points along each independent composition axis when
            ``xdata`` is omitted.

        Returns
        -------
        IsothermalDiscreteSystem
        """
        if xdata is None:
            if not self.phases:
                return IsothermalDiscreteSystem(
                    components=self.components,
                    solution_component=self.solution_component,
                )
            n_indep = next(iter(self.phases.values())).n_indep
            if isinstance(npts, bool) or not isinstance(npts, (int, np.integer)):
                raise ValueError("npts must be a positive integer")
            if npts < 1:
                raise ValueError("npts must be a positive integer")
            axes = [np.linspace(0.0, 1.0, npts) for _ in range(n_indep)]
            grid = np.meshgrid(*axes, indexing="ij")
            xdata = np.stack([axis.ravel() for axis in grid], axis=-1)
            xdata = xdata[np.sum(xdata, axis=1) <= 1.0]
        else:
            xdata = np.asarray(xdata, dtype=float)
            if xdata.ndim == 0 and self.phases:
                if next(iter(self.phases.values())).n_indep == 1:
                    xdata = xdata.reshape(1, 1)
            elif xdata.ndim == 1:
                if len(self.phases) and next(iter(self.phases.values())).n_indep == 1:
                    xdata = xdata.reshape(-1, 1)
                else:
                    xdata = xdata.reshape(1, -1)
            if xdata.ndim != 2:
                raise ValueError("xdata must be 1D or 2D")

        discrete_system = IsothermalDiscreteSystem(
            components=self.components,
            solution_component=self.solution_component,
        )
        for name, phase in self.phases.items():
            if xdata.shape[1] != phase.n_indep:
                raise ValueError(
                    f"xdata must have {phase.n_indep} independent components"
                )
            discrete_system.phases[name] = phase.discretize(xdata)
        return discrete_system


def _linear_fit_in_T(temperatures, values):
    """
    Least-squares fit of values(T) = value0 + value1 * T, entrywise.

    Parameters
    ----------
    temperatures : array, shape (n_T,)
    values : array, shape (n_T, ...)

    Returns
    -------
    value0, value1 : arrays of shape values.shape[1:]
    max_residual : float
        Largest absolute deviation of the samples from the fitted line.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    values = np.asarray(values, dtype=float)
    flat = values.reshape(len(temperatures), -1)
    design = np.column_stack((np.ones_like(temperatures), temperatures))
    coefficients, *_ = np.linalg.lstsq(design, flat, rcond=None)
    residual = flat - design @ coefficients
    shape = values.shape[1:]
    return (coefficients[0].reshape(shape), coefficients[1].reshape(shape),
            float(np.max(np.abs(residual))) if residual.size else 0.0)


def _recentered(phases, c_ref):
    """
    Copies of isothermal quadratic phases recentered to one common reference:
    the mean of their c_ref for "mean", otherwise the composition given.
    """
    if isinstance(c_ref, str):
        if c_ref != "mean":
            raise ValueError('c_ref must be None, "mean" or a composition')
        target = np.mean([p.c_ref for p in phases], axis=0)
    else:
        target = np.asarray(c_ref, dtype=float).reshape(-1)
    copies = []
    for p in phases:
        copy = IsothermalQuadraticPhase(p.name, p.A, p.B, p.C, p.c_ref, T=p.T)
        copies.append(copy.recenter_c_ref(target))
    return copies


class TemperatureDependentQuadraticPhase:
    """
    A single phase described by a multicomponent quadratic Gibbs free energy
    whose parameters are linear in temperature:

    ``G(c, T) = 0.5 * (c - c_ref(T)).T @ A(T) @ (c - c_ref(T))
    + B(T).T @ (c - c_ref(T)) + C(T)``

    with ``A(T) = A + A1 * T``, ``B(T) = B + B1 * T``, ``C(T) = C + C1 * T`` and
    ``c_ref(T) = c_ref + c_ref_1 * T`` (T absolute, in K). This is the form read
    by AMMBER-PRISMS-PF's ``TemperatureDependentQuadraticSystem``.
    """

    def __init__(self, name, A, B, C, c_ref, A1=None, B1=None, C1=0.0, c_ref_1=None):
        """
        Parameters
        ----------
        name : str
            Name of the phase.
        A, A1 : array_like, shape (n_indep, n_indep)
            Symmetric curvature matrix at T = 0 and its temperature slope
            (A1 defaults to zero).
        B, B1 : array_like, shape (n_indep,)
            Linear coefficients at T = 0 and their temperature slope.
        C, C1 : float
            Free energy at c_ref at T = 0 and its temperature slope.
        c_ref, c_ref_1 : array_like, shape (n_indep,)
            Reference composition at T = 0 and its temperature slope.
        """
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[0] == 0 or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a non-empty square matrix")
        n = A.shape[0]
        A1 = np.zeros((n, n)) if A1 is None else np.asarray(A1, dtype=float)
        B1 = np.zeros(n) if B1 is None else B1
        c_ref_1 = np.zeros(n) if c_ref_1 is None else c_ref_1
        for label, matrix in (("A", A), ("A1", A1)):
            if matrix.shape != (n, n):
                raise ValueError(f"{label} must have shape ({n}, {n})")
            if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0.0):
                raise ValueError(f"{label} must be symmetric")
        self.name = name
        self.n_indep = n
        self.A = 0.5 * (A + A.T)
        self.A1 = 0.5 * (A1 + A1.T)
        self.B = self._vector(B, "B")
        self.B1 = self._vector(B1, "B1")
        self.c_ref = self._vector(c_ref, "c_ref")
        self.c_ref_1 = self._vector(c_ref_1, "c_ref_1")
        self.C = float(C)
        self.C1 = float(C1)
        self.fit_residuals = None

    def _vector(self, value, label):
        value = np.asarray(value, dtype=float).reshape(-1).copy()
        if value.size != self.n_indep:
            raise ValueError(f"{label} must contain {self.n_indep} values")
        return value

    @classmethod
    def from_isothermal(cls, phases, c_ref=None):
        """
        Fit each parameter as a line in T, by least squares, to isothermal
        quadratic fits of one phase at several temperatures.

        The largest deviation of each parameter's samples from its line is
        stored in ``fit_residuals`` (a dict with keys "A", "B", "C", "c_ref").

        Parameters
        ----------
        phases : list of IsothermalQuadraticPhase
            The phase at two or more distinct temperatures (each phase's ``T``).
            They are not modified.
        c_ref : None, "mean" or array_like, optional
            None (default): fit c_ref as a line in T like the other
            parameters. Because c_ref enters G quadratically, G(c, T) is then
            not linear in T at a fixed composition, but each isotherm's c_ref
            (e.g. an equilibrium composition) is followed.
            "mean" or a composition: first move every isotherm's reference
            to one common composition (``IsothermalQuadraticPhase.recenter_c_ref``,
            which does not change its free energy), the mean of their c_ref
            or the composition given, so c_ref_1 = 0. Then only A, B and C
            vary, and G(c, T) is linear in T at every composition; with two
            isotherms it is exactly the linear interpolation of their energies.

        Returns
        -------
        TemperatureDependentQuadraticPhase
        """
        phases = list(phases)
        if not phases or not all(isinstance(p, IsothermalQuadraticPhase) for p in phases):
            raise TypeError("phases must be a non-empty list of IsothermalQuadraticPhase")
        temperatures = np.array([p.T for p in phases], dtype=float)
        if len(np.unique(temperatures)) < 2:
            raise ValueError("phases must cover at least two distinct temperatures")
        n_indep = {p.n_indep for p in phases}
        if len(n_indep) != 1:
            raise ValueError("phases must all have the same number of independent components")
        if c_ref is not None:
            phases = _recentered(phases, c_ref)

        A, A1, res_A = _linear_fit_in_T(temperatures, [p.A for p in phases])
        B, B1, res_B = _linear_fit_in_T(temperatures, [p.B for p in phases])
        C, C1, res_C = _linear_fit_in_T(temperatures, [p.C for p in phases])
        c_ref, c_ref_1, res_c = _linear_fit_in_T(temperatures, [p.c_ref for p in phases])
        phase = cls(phases[0].name, A, B, float(C), c_ref, A1=A1, B1=B1, C1=float(C1),
                    c_ref_1=c_ref_1)
        phase.fit_residuals = {"A": res_A, "B": res_B, "C": res_C, "c_ref": res_c}

        T_min, T_max = temperatures.min(), temperatures.max()
        for T in (T_min, T_max):
            if not phase.is_positive_definite(T):
                warnings.warn(
                    f"phase {phase.name!r}: A(T) is not positive definite at T={T:g}",
                    UserWarning,
                    stacklevel=2,
                )
        return phase

    def get_A(self, T):
        return self.A + self.A1 * T

    def get_B(self, T):
        return self.B + self.B1 * T

    def get_C(self, T):
        return self.C + self.C1 * T

    def get_c_ref(self, T):
        return self.c_ref + self.c_ref_1 * T

    def is_positive_definite(self, T):
        """
        Whether A(T) is positive definite. Since A(T) is linear in T, it is
        positive definite on a whole interval if it is at both ends.
        """
        return bool(np.all(np.linalg.eigvalsh(self.get_A(T)) > 0))

    def at_temperature(self, T):
        """The phase at temperature T, as an IsothermalQuadraticPhase."""
        return IsothermalQuadraticPhase(
            self.name, self.get_A(T), self.get_B(T), self.get_C(T), self.get_c_ref(T), T=T
        )

    def free_energy(self, c, T):
        """
        Free energy at composition(s) c and temperature T (a scalar). Accepts
        compositions as for ``IsothermalQuadraticPhase.free_energy``.
        """
        return self.at_temperature(T).free_energy(c)


class TemperatureDependentQuadraticSystem:
    """
    A set of multicomponent quadratic phases with parameters linear in
    temperature (see ``TemperatureDependentQuadraticPhase``).
    """

    def __init__(self, components=None, solution_component="", phases=None):
        """
        Parameters
        ----------
        components : list of str
            Names of the independent composition components.
        solution_component : str
            Name of the solvent / dependent component.
        phases : dict, optional
            Mapping from phase names to ``TemperatureDependentQuadraticPhase``.
        """
        self.components = list(components) if components is not None else []
        self.solution_component = solution_component
        self.phases = dict(phases) if phases is not None else {}

    @classmethod
    def from_isothermal(cls, systems, c_ref=None):
        """
        Fit every phase's parameters as lines in T to isothermal quadratic
        systems at several temperatures (for example one
        ``IsothermalQuadraticSystem.from_discrete`` fit per temperature).

        Phases are matched by name, so each system must contain the same
        phases, and all must share components and solvent.

        Parameters
        ----------
        systems : list of IsothermalQuadraticSystem
            Fits at two or more distinct temperatures (each system's ``T``).
            They are not modified.
        c_ref : None, "mean" or dict, optional
            How each phase's c_ref is treated (see
            ``TemperatureDependentQuadraticPhase.from_isothermal``): None fits
            it as a line in T for every phase, "mean" recenters every phase to
            the mean of its isotherms' c_ref, and a dict maps phase names to
            None, "mean" or a composition (phases not listed use None).

        Returns
        -------
        TemperatureDependentQuadraticSystem
        """
        systems = list(systems)
        if not systems or not all(isinstance(s, IsothermalQuadraticSystem) for s in systems):
            raise TypeError("systems must be a non-empty list of IsothermalQuadraticSystem")
        first = systems[0]
        for s in systems[1:]:
            if list(s.components) != list(first.components) or s.solution_component != first.solution_component:
                raise ValueError("systems must share components and solution_component")
            if set(s.phases) != set(first.phases):
                raise ValueError(
                    f"systems must contain the same phases; T={first.T:g} has {sorted(first.phases)} "
                    f"but T={s.T:g} has {sorted(s.phases)}"
                )
        for s in systems:
            for name, phase in s.phases.items():
                if phase.T != s.T:
                    raise ValueError(
                        f"phase {name!r} has T={phase.T:g} in a system with T={s.T:g}"
                    )
        if isinstance(c_ref, dict):
            unknown = sorted(set(c_ref) - set(first.phases))
            if unknown:
                raise ValueError(f"c_ref names phases {unknown} that are not in the systems")
            per_phase = {name: c_ref.get(name) for name in first.phases}
        else:
            per_phase = dict.fromkeys(first.phases, c_ref)
        phases = {
            name: TemperatureDependentQuadraticPhase.from_isothermal(
                [s.phases[name] for s in systems], c_ref=per_phase[name]
            )
            for name in first.phases
        }
        return cls(first.components, first.solution_component, phases)

    def add_phase(self, phase):
        """Add a TemperatureDependentQuadraticPhase, keyed by its name."""
        if not isinstance(phase, TemperatureDependentQuadraticPhase):
            raise TypeError("phase must be a TemperatureDependentQuadraticPhase")
        expected = len(self.components) or phase.n_indep
        if phase.n_indep != expected:
            raise ValueError(
                f"phase {phase.name!r} has {phase.n_indep} independent components; expected {expected}"
            )
        self.phases[phase.name] = phase

    def at_temperature(self, T):
        """The system at temperature T, as an IsothermalQuadraticSystem."""
        return IsothermalQuadraticSystem(
            components=self.components,
            solution_component=self.solution_component,
            phases={name: phase.at_temperature(T) for name, phase in self.phases.items()},
            T=T,
        )

    def add_to_dict(
        self,
        system_dict,
        add_templates=False,
        c0=None,
        Vm=None,
        convert_to_volumetric_energy=True,
    ):
        """
        Write this system's parameters into an AMMBER-PRISMS-PF dict for
        ``TemperatureDependentQuadraticSystem``.

        Each phase gets ``A``, ``A1``, ``B``, ``B1``, ``C``, ``C1``, ``c_ref`` and
        ``c_ref_1`` (parameter = value + value_1 * T). Everything else behaves as
        in ``IsothermalQuadraticSystem.add_to_dict``: phases are keyed by name,
        ``phase_order`` is kept and extended, and other entries are preserved.
        Templates additionally include each phase's activation energy matrix
        ``Q`` (for ``D * exp(-Q / RT)``) and the system's ``mu_int_Q``.

        Parameters
        ----------
        system_dict : dict
            Dictionary to update in place.
        add_templates : bool
            Add missing kinetic parameters and system-level template fields.
        c0 : dict, optional
            Mapping from phase names to initial composition vectors, used only
            when adding templates.
        Vm : float, optional
            Molar volume for the system template.
        convert_to_volumetric_energy : bool
            Value for ``convert_fractional_to_volumetric_energy``.

        Returns
        -------
        dict
            The updated ``system_dict``.
        """
        phase_values = {
            name: {
                "c_ref": phase.c_ref.tolist(),
                "c_ref_1": phase.c_ref_1.tolist(),
                "A": phase.A.tolist(),
                "A1": phase.A1.tolist(),
                "B": phase.B.tolist(),
                "B1": phase.B1.tolist(),
                "C": phase.C,
                "C1": phase.C1,
            }
            for name, phase in self.phases.items()
        }
        n_indep = {name: phase.n_indep for name, phase in self.phases.items()}
        return _write_system_dict(
            system_dict, self.components, self.solution_component, phase_values,
            n_indep, add_templates, c0, Vm, convert_to_volumetric_energy,
            phase_templates=("D", "Q"), phase_matrix_keys=("sigma", "mu_int", "mu_int_Q"),
        )
