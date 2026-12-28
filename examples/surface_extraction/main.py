"""Surface extraction evaluation script across Conquer3D isosurface extractors."""

import argparse
import json
import os
import torch
from tqdm import tqdm

import conquer3d.data_structure as ds
from conquer3d.conversion.tmesh import tmesh2sparse
from conquer3d.data.dataset import MeshDataset, ToyMeshDataset
from conquer3d.io.obj import write_obj
from conquer3d.ops import (
    dual_contouring,
    dual_marching_cubes,
    marching_cubes,
    marching_cubes_asymptotic,
    marching_tetrahedra,
    marching_tetrahedra_grid,
    tetrahedralize,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surface extraction benchmark evaluation")
    parser.add_argument("--ds", type=str, required=True, help="Dataset name ('toy' or directory dataset).")
    parser.add_argument("--ds_root", type=str, default=None, help="Root directory for non-toy datasets.")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["mc", "mca", "mt", "mtg", "dc", "dmc"],
        help="Surface extraction method.",
    )
    parser.add_argument("--res", type=int, required=True, help="Resolution for the voxel grid.")
    parser.add_argument("--sign_mode", type=int, default=5, choices=[0, 1, 2, 3, 4, 5, 6],
                        help="SDF sign evaluation mode passed to tmesh2sparse.")
    parser.add_argument("--dilation_radius", type=int, default=2,
                        help="Chebyshev dilation radius for sign_mode=6.")
    parser.add_argument("--chunk_size", type=int, default=5000000, help="Chunk size for SDF computation.")
    parser.add_argument("--out_dir", type=str, default="outputs", help="Root output directory.")
    parser.add_argument("--recompute", action="store_true", help="Force recomputation even if outputs exist.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output.")
    args = parser.parse_args()

    if args.ds != "toy" and not args.ds_root:
        parser.error("--ds_root is required when --ds is not 'toy'.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.ds == "toy":
        dataset = ToyMeshDataset(return_hash_id=True)
    else:
        dataset = MeshDataset(root=args.ds_root, return_hash_id=True)
    num_samples = len(dataset)

    save_dir = os.path.join(args.out_dir, args.ds, args.method, str(args.res))
    os.makedirs(save_dir, exist_ok=True)

    pad = 1 if args.method in ("dc", "dmc") else 0
    return_normals = args.method == "dc"

    for idx in tqdm(range(num_samples), desc="Processing samples"):
        sample_name = (
            dataset.names[idx] if hasattr(dataset, "names") and idx < len(dataset.names) else f"sample_{idx}"
        )
        try:
            vertices, faces, hash_id = dataset[idx]
        except Exception as e:
            if args.verbose:
                print(f"Skipping sample {idx} ({sample_name}) due to load error: {e}")
            continue

        properties_save_path = os.path.join(save_dir, f"{hash_id}_properties.json")
        mesh_save_path = os.path.join(save_dir, f"{hash_id}.obj")
        if not args.recompute and os.path.exists(properties_save_path) and os.path.exists(mesh_save_path):
            if args.verbose:
                print(f"Skipping {hash_id}: result files already exist.")
            continue

        vertices = vertices.float()
        faces = faces.to(torch.int32)

        # Normalize vertices to [-0.9, 0.9]
        vmin, vmax = vertices.min(dim=0)[0], vertices.max(dim=0)[0]
        scale = 1.8 / torch.max(vmax - vmin).item()
        vertices = (vertices - (vmax + vmin) / 2) * scale

        vertices = vertices.to(device)
        faces = faces.to(device)

        if args.verbose:
            print("Building TriangleMesh and fixing normals...")
        tm = ds.TriangleMesh(vertices, faces)
        tm.fix_normals()

        if args.verbose:
            print("Creating sparse voxel grid and computing SDF...")
        sparse_out = tmesh2sparse(
            tm,
            args.res,
            grid_min=[-1.0, -1.0, -1.0],
            grid_max=[1.0, 1.0, 1.0],
            chunk_size=args.chunk_size,
            device=device,
            show_progress=args.verbose,
            sign_mode=args.sign_mode,
            pad=pad,
            return_normals=return_normals,
            dilation_radius=args.dilation_radius,
        )
        if return_normals:
            grid_vertices, active_voxels, sdf, grid_normals = sparse_out
        else:
            grid_vertices, active_voxels, sdf = sparse_out
            grid_normals = None

        with torch.inference_mode():
            if args.method == "mc":
                out_vertices, out_faces, _, _ = marching_cubes(grid_vertices, active_voxels, sdf)
            elif args.method == "mca":
                out_vertices, out_faces = marching_cubes_asymptotic(grid_vertices, active_voxels, sdf)
            elif args.method == "mt":
                tets = tetrahedralize(grid_vertices)
                out_vertices, out_faces = marching_tetrahedra(grid_vertices, tets, sdf)
            elif args.method == "mtg":
                out_vertices, out_faces, _, _ = marching_tetrahedra_grid(grid_vertices, active_voxels, sdf)
            elif args.method == "dc":
                out_vertices, out_faces = dual_contouring(
                    grid_vertices, active_voxels, sdf, grid_normals=grid_normals
                )
            elif args.method == "dmc":
                out_vertices, out_faces = dual_marching_cubes(grid_vertices, active_voxels, sdf)
            else:
                raise NotImplementedError(f"Method {args.method} is not implemented in this script.")

        properties = {
            "#grid_vertices": grid_vertices.shape[0],
            "#active_voxels": active_voxels.shape[0],
            "#vertices": out_vertices.shape[0],
            "#faces": out_faces.shape[0],
        }
        with open(properties_save_path, "w") as f:
            json.dump(properties, f, indent=4)

        write_obj(mesh_save_path, out_vertices, out_faces)
