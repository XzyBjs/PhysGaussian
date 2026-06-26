import sys

sys.path.append("gaussian-splatting")

import argparse
import math
import cv2
import torch
import os
import numpy as np
import json
from tqdm import tqdm

# Gaussian splatting dependencies
from utils.sh_utils import eval_sh
from scene.gaussian_model import GaussianModel
from diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from scene.cameras import Camera as GSCamera
from gaussian_renderer import render, GaussianModel
from utils.system_utils import searchForMaxIteration
from utils.graphics_utils import focal2fov

# MPM dependencies
from mpm_solver_warp.engine_utils import *
from mpm_solver_warp.mpm_solver_warp import MPM_Simulator_WARP
import warp as wp

# Particle filling dependencies
from particle_filling.filling import *

# Utils
from utils.decode_param import *
from utils.transformation_utils import *
from utils.camera_view_utils import *
from utils.render_utils import *

wp.init()
wp.config.verify_cuda = True


def get_particle_volume_torch(pos, grid_n, grid_dx):
    """PyTorch replacement for get_particle_volume (taichi-based)."""
    indices = (pos / grid_dx).long().clamp(0, grid_n - 1)
    flat_idx = indices[:, 0] * grid_n * grid_n + indices[:, 1] * grid_n + indices[:, 2]
    counts = torch.bincount(flat_idx, minlength=grid_n**3)
    cell_counts = counts[flat_idx].float()
    vol = (grid_dx ** 3) / cell_counts
    return vol

ti.init(arch=ti.cuda, device_memory_GB=8.0)


class PipelineParamsNoparse:
    """Same as PipelineParams but without argument parser."""

    def __init__(self):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False


def load_checkpoint(model_path, sh_degree=3, iteration=-1):
    # Find checkpoint
    checkpt_dir = os.path.join(model_path, "point_cloud")
    if iteration == -1:
        iteration = searchForMaxIteration(checkpt_dir)
    checkpt_path = os.path.join(
        checkpt_dir, f"iteration_{iteration}", "point_cloud.ply"
    )

    # Load guassians
    gaussians = GaussianModel(sh_degree)
    gaussians.load_ply(checkpt_path)
    return gaussians


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output_ply", action="store_true")
    parser.add_argument("--output_h5", action="store_true")
    parser.add_argument("--render_img", action="store_true")
    parser.add_argument("--compile_video", action="store_true")
    parser.add_argument("--white_bg", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        AssertionError("Model path does not exist!")
    if not os.path.exists(args.config):
        AssertionError("Scene config does not exist!")
    if args.output_path is not None and not os.path.exists(args.output_path):
        os.makedirs(args.output_path)

    # load scene config
    print("Loading scene config...")
    (
        material_params,
        bc_params,
        time_params,
        preprocessing_params,
        camera_params,
    ) = decode_param_json(args.config)

    # load gaussians
    print("Loading gaussians...")
    model_path = args.model_path
    gaussians = load_checkpoint(model_path)

    # DBSCAN denoising on point cloud
    print("Running DBSCAN denoising...")
    from sklearn.cluster import DBSCAN
    xyz_np = gaussians.get_xyz.detach().cpu().numpy()
    db = DBSCAN(eps=0.1, min_samples=5, n_jobs=-1).fit(xyz_np)
    labels = db.labels_
    noise_mask = labels == -1
    n_noise = int(noise_mask.sum())
    if n_noise > 0:
        with torch.no_grad():
            gaussians._opacity[torch.from_numpy(noise_mask).to(gaussians._opacity.device)] = 0.0
        print(f"  DBSCAN removed {n_noise} noise points ({100.0 * n_noise / len(labels):.1f}%)")
    else:
        print("  No noise points found by DBSCAN")

    pipeline = PipelineParamsNoparse()
    pipeline.compute_cov3D_python = True
    background = (
        torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
        if args.white_bg
        else torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    )

    # init the scene
    print("Initializing scene and pre-processing...")
    params = load_params_from_gs(gaussians, pipeline)

    init_pos = params["pos"]
    init_cov = params["cov3D_precomp"]
    init_screen_points = params["screen_points"]
    init_opacity = params["opacity"]
    init_shs = params["shs"]

    # throw away low opacity kernels
    mask = init_opacity[:, 0] > preprocessing_params["opacity_threshold"]
    init_pos = init_pos[mask, :]
    init_cov = init_cov[mask, :]
    init_opacity = init_opacity[mask, :]
    init_screen_points = init_screen_points[mask, :]
    init_shs = init_shs[mask, :]

    # rorate and translate object
    if args.debug:
        if not os.path.exists("./log"):
            os.makedirs("./log")
        particle_position_tensor_to_ply(
            init_pos,
            "./log/init_particles.ply",
        )
    rotation_matrices = generate_rotation_matrices(
        torch.tensor(preprocessing_params["rotation_degree"]),
        preprocessing_params["rotation_axis"],
    )
    rotated_pos = apply_rotations(init_pos, rotation_matrices)

    if args.debug:
        particle_position_tensor_to_ply(rotated_pos, "./log/rotated_particles.ply")

    # select a sim area and save params of unslected particles
    unselected_pos, unselected_cov, unselected_opacity, unselected_shs = (
        None,
        None,
        None,
        None,
    )
    if preprocessing_params["sim_area"] is not None:
        boundary = preprocessing_params["sim_area"]
        assert len(boundary) == 6
        mask = torch.ones(rotated_pos.shape[0], dtype=torch.bool).to(device="cuda")
        for i in range(3):
            mask = torch.logical_and(mask, rotated_pos[:, i] > boundary[2 * i])
            mask = torch.logical_and(mask, rotated_pos[:, i] < boundary[2 * i + 1])

        unselected_pos = init_pos[~mask, :]
        unselected_cov = init_cov[~mask, :]
        unselected_opacity = init_opacity[~mask, :]
        unselected_shs = init_shs[~mask, :]

        rotated_pos = rotated_pos[mask, :]
        init_cov = init_cov[mask, :]
        init_opacity = init_opacity[mask, :]
        init_shs = init_shs[mask, :]

    transformed_pos, scale_origin, original_mean_pos = transform2origin(rotated_pos, preprocessing_params["scale"])
    transformed_pos = shift2center111(transformed_pos)

    # modify covariance matrix accordingly
    init_cov = apply_cov_rotations(init_cov, rotation_matrices)
    init_cov = scale_origin * scale_origin * init_cov

    if args.debug:
        particle_position_tensor_to_ply(
            transformed_pos,
            "./log/transformed_particles.ply",
        )

    # fill particles if needed
    gs_num = transformed_pos.shape[0]
    device = "cuda:0"
    filling_params = preprocessing_params["particle_filling"]

    if filling_params is not None:
        print("Filling internal particles...")
        mpm_init_pos = fill_particles(
            pos=transformed_pos,
            opacity=init_opacity,
            cov=init_cov,
            grid_n=filling_params["n_grid"],
            max_samples=filling_params["max_particles_num"],
            grid_dx=material_params["grid_lim"] / filling_params["n_grid"],
            density_thres=filling_params["density_threshold"],
            search_thres=filling_params["search_threshold"],
            max_particles_per_cell=filling_params["max_partciels_per_cell"],
            search_exclude_dir=filling_params["search_exclude_direction"],
            ray_cast_dir=filling_params["ray_cast_direction"],
            boundary=filling_params["boundary"],
            smooth=filling_params["smooth"],
        ).to(device=device)

        if args.debug:
            particle_position_tensor_to_ply(mpm_init_pos, "./log/filled_particles.ply")
    else:
        mpm_init_pos = transformed_pos.to(device=device)

    # init the mpm solver
    print("Initializing MPM solver and setting up boundary conditions...")
    mpm_init_vol = get_particle_volume_torch(
        mpm_init_pos,
        material_params["n_grid"],
        material_params["grid_lim"] / material_params["n_grid"],
    ).to(device=device)

    if filling_params is not None and filling_params["visualize"] == True:
        shs, opacity, mpm_init_cov = init_filled_particles(
            mpm_init_pos[:gs_num],
            init_shs,
            init_cov,
            init_opacity,
            mpm_init_pos[gs_num:],
        )
        gs_num = mpm_init_pos.shape[0]
    else:
        mpm_init_cov = torch.zeros((mpm_init_pos.shape[0], 6), device=device)
        mpm_init_cov[:gs_num] = init_cov
        shs = init_shs
        opacity = init_opacity

    if args.debug:
        print("check *.ply files to see if it's ready for simulation")

    # set up the mpm solver
    mpm_solver = MPM_Simulator_WARP(10)
    mpm_solver.load_initial_data_from_torch(
        mpm_init_pos,
        mpm_init_vol,
        mpm_init_cov,
        n_grid=material_params["n_grid"],
        grid_lim=material_params["grid_lim"],
    )
    mpm_solver.set_parameters_dict(material_params)

    # Note: boundary conditions may depend on mass, so the order cannot be changed!
    set_boundary_conditions(mpm_solver, bc_params, time_params)

    mpm_solver.finalize_mu_lam()

    # Set multi-material and initial velocity for truck
    sphere_velocity = preprocessing_params.get("sphere_velocity", None)
    if sphere_velocity is not None:
        print("Setting up truck material and velocity...")
        pos_mpm = mpm_solver.export_particle_x_to_torch()
        
        # Use truck_y_threshold from config to separate truck from dozer
        truck_y_threshold = preprocessing_params.get("truck_y_threshold", None)
        if truck_y_threshold is not None:
            sphere_mask = pos_mpm[:, 1] < truck_y_threshold
        else:
            # fallback: use original Z-gap detection
            z_values = pos_mpm[:, 2].cpu().numpy()
            sorted_z = np.sort(z_values)
            gaps = np.diff(sorted_z)
            mid_idx = len(sorted_z) // 2
            max_gap_idx = mid_idx + np.argmax(gaps[mid_idx:])
            z_threshold = float((sorted_z[max_gap_idx] + sorted_z[max_gap_idx + 1]) / 2.0)
            sphere_mask = pos_mpm[:, 2] > z_threshold
        
        n_sphere = int(sphere_mask.sum().item())
        n_dozer = pos_mpm.shape[0] - n_sphere
        print(f"  Truck particles (bbox): {n_sphere}, Dozer particles: {n_dozer}")
        
        if n_sphere > 0:
            # Read sphere params from config (with defaults)
            sphere_E = float(preprocessing_params.get("sphere_params", {}).get("E", 5e5))
            sphere_nu = float(preprocessing_params.get("sphere_params", {}).get("nu", 0.4))
            sphere_density = float(preprocessing_params.get("sphere_params", {}).get("density", 500.0))
            
            E_torch = wp.to_torch(mpm_solver.mpm_model.E)
            E_torch[sphere_mask] = sphere_E
            nu_torch = wp.to_torch(mpm_solver.mpm_model.nu)
            nu_torch[sphere_mask] = sphere_nu
            density_torch = wp.to_torch(mpm_solver.mpm_state.particle_density)
            density_torch[sphere_mask] = sphere_density
            
            # Recompute mu, lam, mass
            mpm_solver.finalize_mu_lam(device=device)
            mpm_solver.reset_densities_and_update_masses(
                wp.to_torch(mpm_solver.mpm_state.particle_density), device=device
            )
            sphere_density_actual = float(wp.to_torch(mpm_solver.mpm_state.particle_density)[sphere_mask].mean().item())
            print(f"  Truck params: E={sphere_E:.0e}, nu={sphere_nu}, density={sphere_density_actual:.0f}")
            
            # Apply optional position offset
            sphere_offset = preprocessing_params.get("sphere_offset", None)
            if sphere_offset is not None:
                pos_offset = torch.tensor(sphere_offset, dtype=torch.float32, device=device)
                pos_mpm_modified = pos_mpm.clone()
                pos_mpm_modified[sphere_mask] += pos_offset
                mpm_solver.import_particle_x_from_torch(pos_mpm_modified, device=device)
                print(f"  Truck position offset: {sphere_offset}")
            
            # Arbitrary direction velocity
            vel_dir = preprocessing_params.get("sphere_velocity_direction", [0.0, 0.0, -1.0])
            vel_dir = np.array(vel_dir, dtype=np.float64)
            vel_dir = vel_dir / np.linalg.norm(vel_dir)
            vel_vec = vel_dir * sphere_velocity
            
            v_tensor = torch.zeros_like(pos_mpm)
            v_tensor[sphere_mask, 0] = vel_vec[0]
            v_tensor[sphere_mask, 1] = vel_vec[1]
            v_tensor[sphere_mask, 2] = vel_vec[2]
            mpm_solver.import_particle_v_from_torch(v_tensor, device=device)
            print(f"  Truck initial velocity: [{vel_vec[0]:.3f}, {vel_vec[1]:.3f}, {vel_vec[2]:.3f}]")

    # Fix the base (bottom layer) to prevent dozer from flying away
    # Only fix dozer bottom, not truck
    fix_base = preprocessing_params.get("fix_base", True)
    if fix_base:
        pos_mpm = mpm_solver.export_particle_x_to_torch()
        
        # Exclude truck particles, only fix dozer bottom
        truck_y_threshold = preprocessing_params.get("truck_y_threshold", None)
        if truck_y_threshold is not None:
            dozer_only_mask = pos_mpm[:, 1] >= truck_y_threshold
            z_vals = pos_mpm[dozer_only_mask, 2].cpu().numpy()
        else:
            z_vals = pos_mpm[:, 2].cpu().numpy()
        
        base_z_threshold = float(np.percentile(z_vals, 10))
        
        if truck_y_threshold is not None:
            base_mask = dozer_only_mask & (pos_mpm[:, 2] < base_z_threshold)
        else:
            base_mask = pos_mpm[:, 2] < base_z_threshold
        
        n_base = int(base_mask.sum().item())
        if n_base > 0:
            base_pos = pos_mpm[base_mask]
            b_min = base_pos.min(dim=0)[0]
            b_max = base_pos.max(dim=0)[0]
            b_center = ((b_min + b_max) / 2.0).cpu().numpy().tolist()
            b_size = ((b_max - b_min) / 2.0).cpu().numpy().tolist()
            for i in range(3):
                b_size[i] = max(b_size[i], 0.01)
            print(f"Fixing dozer base region: Z < {base_z_threshold:.4f}, particles={n_base}")
            print(f"  Base region (MPM): center={b_center}, size={b_size}")
            mpm_solver.enforce_particle_velocity_translation(
                point=b_center,
                size=b_size,
                velocity=[0.0, 0.0, 0.0],
                start_time=0.0,
                end_time=999.0,
                device=device,
            )
        else:
            print("Warning: no base particles found to fix")
    else:
        print("Base fixing disabled. Dozer can move freely (supported by bounding box).")

    # camera setting
    mpm_space_viewpoint_center = (
        torch.tensor(camera_params["mpm_space_viewpoint_center"]).reshape((1, 3)).cuda()
    )
    mpm_space_vertical_upward_axis = (
        torch.tensor(camera_params["mpm_space_vertical_upward_axis"])
        .reshape((1, 3))
        .cuda()
    )
    (
        viewpoint_center_worldspace,
        observant_coordinates,
    ) = get_center_view_worldspace_and_observant_coordinate(
        mpm_space_viewpoint_center,
        mpm_space_vertical_upward_axis,
        rotation_matrices,
        scale_origin,
        original_mean_pos,
    )

    # run the simulation
    if args.output_ply or args.output_h5:
        directory_to_save = os.path.join(args.output_path, "simulation_ply")
        if not os.path.exists(directory_to_save):
            os.makedirs(directory_to_save)

        save_data_at_frame(
            mpm_solver,
            directory_to_save,
            0,
            save_to_ply=args.output_ply,
            save_to_h5=args.output_h5,
        )

    substep_dt = time_params["substep_dt"]
    frame_dt = time_params["frame_dt"]
    frame_num = time_params["frame_num"]
    step_per_frame = int(frame_dt / substep_dt)
    opacity_render = opacity
    shs_render = shs
    height = None
    width = None
    for frame in tqdm(range(frame_num)):
        current_camera = get_camera_view(
            model_path,
            default_camera_index=camera_params["default_camera_index"],
            center_view_world_space=viewpoint_center_worldspace,
            observant_coordinates=observant_coordinates,
            show_hint=camera_params["show_hint"],
            init_azimuthm=camera_params["init_azimuthm"],
            init_elevation=camera_params["init_elevation"],
            init_radius=camera_params["init_radius"],
            move_camera=camera_params["move_camera"],
            current_frame=frame,
            delta_a=camera_params["delta_a"],
            delta_e=camera_params["delta_e"],
            delta_r=camera_params["delta_r"],
        )

        # Pull back camera along viewing direction
        pull_back = camera_params.get("pull_back", 0)
        if pull_back > 0:
            forward = current_camera.R.T[:, 2]  # camera forward in world coords
            new_center = current_camera.camera_center.cpu().numpy() - forward * pull_back
            new_T = -current_camera.R @ new_center
            from utils.graphics_utils import getWorld2View2
            new_w2c = getWorld2View2(current_camera.R, new_T, current_camera.trans, current_camera.scale)
            current_camera.world_view_transform = torch.tensor(new_w2c, dtype=torch.float32).transpose(0, 1).cuda()
            current_camera.full_proj_transform = (current_camera.world_view_transform.unsqueeze(0).bmm(current_camera.projection_matrix.unsqueeze(0))).squeeze(0)
            current_camera.camera_center = current_camera.world_view_transform.inverse()[3, :3]
            if frame == 0:
                print(f"Camera pulled back by {pull_back}: center={new_center.tolist()}")

        for step in range(step_per_frame):
            mpm_solver.p2g2p(frame, substep_dt, device=device)

        if args.output_ply or args.output_h5:
            save_data_at_frame(
                mpm_solver,
                directory_to_save,
                frame + 1,
                save_to_ply=args.output_ply,
                save_to_h5=args.output_h5,
            )

        if args.render_img:
            # Move rasterizer creation AFTER p2g2p to avoid CUDA context conflict
            rasterize = initialize_resterize(
                current_camera, gaussians, pipeline, background
            )
            
            pos = mpm_solver.export_particle_x_to_torch()[:gs_num].to(device)
            cov3D = mpm_solver.export_particle_cov_to_torch()
            rot = mpm_solver.export_particle_R_to_torch()
            cov3D = cov3D.view(-1, 6)[:gs_num].to(device)
            rot = rot.view(-1, 3, 3)[:gs_num].to(device)

            pos = apply_inverse_rotations(
                undotransform2origin(
                    undoshift2center111(pos), scale_origin, original_mean_pos
                ),
                rotation_matrices,
            )
            cov3D = cov3D / (scale_origin * scale_origin)
            cov3D = apply_inverse_cov_rotations(cov3D, rotation_matrices)
            opacity = opacity_render
            shs = shs_render
            if preprocessing_params["sim_area"] is not None:
                pos = torch.cat([pos, unselected_pos], dim=0)
                cov3D = torch.cat([cov3D, unselected_cov], dim=0)
                opacity = torch.cat([opacity_render, unselected_opacity], dim=0)
                shs = torch.cat([shs_render, unselected_shs], dim=0)

            colors_precomp = convert_SH(shs, current_camera, gaussians, pos, rot)
            rasterize_outputs = rasterize(
                means3D=pos,
                means2D=init_screen_points,
                shs=None,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=None,
                rotations=None,
                cov3D_precomp=cov3D,
            )
            rendering, raddi = rasterize_outputs[:2]
            cv2_img = rendering.permute(1, 2, 0).detach().cpu().numpy()
            cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
            if height is None or width is None:
                height = cv2_img.shape[0] // 2 * 2
                width = cv2_img.shape[1] // 2 * 2
            assert args.output_path is not None
            cv2.imwrite(
                os.path.join(args.output_path, f"{frame}.png".rjust(8, "0")),
                255 * cv2_img,
            )

    if args.render_img and args.compile_video:
        fps = int(1.0 / time_params["frame_dt"])
        os.system(
            f"ffmpeg -framerate {fps} -i {args.output_path}/%04d.png -c:v libx264 -s {width}x{height} -y -pix_fmt yuv420p {args.output_path}/output.mp4"
        )
