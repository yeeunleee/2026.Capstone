from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collision_cloud import mask_fine_region, valid_fine_region, xyz_view


def test_fine_region_masks_all_nearby_points_and_keeps_outside_points():
    angles = np.linspace(0., 2 * np.pi, 32, endpoint=False)
    region = np.column_stack((.60 + .30 * np.cos(angles), .30 * np.sin(angles)))
    values = np.array([
        [.60, 0., .20], [.40, .12, .30], [.43, -.17, .22],  # target and two surrounding objects
        [.35, .22, .40], [.97, 0., .20], [np.nan, 0., .20],
    ], dtype=np.float32)
    cloud = SimpleNamespace(width=len(values), height=1, point_step=12, row_step=values.nbytes,
                            is_bigendian=False, fields=[SimpleNamespace(name=name, count=1, datatype=7, offset=4 * i)
                                                        for i, name in enumerate('xyz')])
    raw = bytearray(values.tobytes())
    assert valid_fine_region(region)
    assert mask_fine_region(cloud, raw, region) == 3
    points = xyz_view(cloud, raw)[0]
    for i, axis in enumerate('xyz'):
        assert np.isnan(points[axis][:3]).all()
        np.testing.assert_array_equal(points[axis][3:], values[3:, i])


def test_fine_region_rejects_degenerate_polygon():
    assert not valid_fine_region(np.zeros((32, 2)))
