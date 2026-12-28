r"""GPU-accelerated spatial indexing data structures and geometric representations.

Bounding volume hierarchies over triangles, Gaussians and generic primitives, a KD-tree for
$O(\log N)$ neighbour queries, a half-edge triangle mesh carrying the discrete differential
geometry operators, voxel grid construction, and Morton Z-curve sorting.
"""

from .._C import (
    KDTree,
    BVH,
    GSBVH,
    PGSBVH,
    MeshBVH,
    TriangleMesh
)
from .grid import (
    create_voxel_grid, 
    compute_grid_normal, 
    compute_active_voxels, 
    create_voxel_grid_from_tmesh,
    get_active_voxel_ids_from_depth,
    build_sparse_grid_from_active_voxels,
    create_random_points_ball
)
from .sort import z_curve_sort

spatial_data_structures = ['KDTree', 'BVH', 'GSBVH', 'PGSBVH', 'MeshBVH']
mesh_data_structures = ['TriangleMesh']
grid_data_structures = [
    'create_voxel_grid', 
    'compute_grid_normal', 
    'compute_active_voxels', 
    'create_voxel_grid_from_tmesh',
    'get_active_voxel_ids_from_depth',
    'build_sparse_grid_from_active_voxels',
    'create_random_points_ball',
]
sort_data_structures = ['z_curve_sort']

__all__ = spatial_data_structures + mesh_data_structures + grid_data_structures + sort_data_structures
