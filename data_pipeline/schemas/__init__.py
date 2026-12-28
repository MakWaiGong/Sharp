"""Small keyed views over already-cleared in-memory observations, not file readers."""
from dataclasses import dataclass
from ..local import check, numeric, token


def _keys(values):
    return bool(values) and all(isinstance(v, str) and v.strip() for v in values) and len(set(values)) == len(values)


@dataclass(frozen=True)
class ObservationSource:
    dataset_id: str
    version: str
    product_id: str
    h5ad_sha256: str


@dataclass(frozen=True)
class MatrixView:
    assay: str
    unit: str
    layer: str
    value_unit: str
    obs_ids: tuple[str, ...]
    feature_ids: tuple[str, ...]
    values: tuple[tuple, ...]
    source: ObservationSource | None = None

    def __post_init__(self):
        for name in (self.assay, self.unit, self.layer, self.value_unit):
            token(name)
        for name in ('obs_ids', 'feature_ids'):
            keys = tuple(getattr(self, name))
            check(_keys(keys), 'empty or duplicate matrix keys')
            object.__setattr__(self, name, keys)
        rows = tuple(tuple(row) for row in self.values)
        check(len(rows) == len(self.obs_ids) and all(len(row) == len(self.feature_ids)
              and all(v is None or numeric(v) for v in row) for row in rows), 'invalid matrix shape or value')
        object.__setattr__(self, 'values', rows)

    @property
    def shape(self):
        return len(self.obs_ids), len(self.feature_ids)


class TissueView:
    """One scene and one observation unit. Does not infer registration or scale."""
    def __init__(self, *, scene_id, version, matrix, frame, length_unit, coordinates):
        self.scene_id, self.version = token(scene_id), token(version)
        self.frame = token(frame)
        check(length_unit in ('pixel', 'um', 'mm', 'unknown'), 'unknown scale')
        self.length_unit = length_unit
        check(isinstance(matrix, MatrixView), 'expected a keyed matrix')
        self._matrix = matrix
        points = {}
        for key, x, y in coordinates:
            check(key not in points and numeric(x) and numeric(y), 'invalid or duplicate coordinate')
            points[key] = (x, y)
        check(points.keys() == set(matrix.obs_ids), 'coordinate keys differ from observations')
        self._points = tuple((key, *points[key]) for key in matrix.obs_ids)

    def matrix(self, *, assay, unit, layer):
        m = self._matrix
        check((assay, unit, layer) == (m.assay, m.unit, m.layer), 'measurement not available')
        return m

    def coordinates(self, *, unit, frame, length_unit):
        check(unit == self._matrix.unit and frame == self.frame, 'unregistered frame or unit')
        check(length_unit == self.length_unit, 'physical scale not available')
        return self._points
