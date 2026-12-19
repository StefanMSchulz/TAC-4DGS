"""
Differentiable renderer for TAC-4DGS.

Extends RD4DGS's wavelet renderer with the delta-rotation composition and
companding inverse-transform needed to turn a Gaussian's stored (companded,
delta-encoded) parameters back into the absolute position/rotation the
rasterizer expects, on both the training-time differentiable path and the
VQ-decode (bitstream) path. See docs/DIFF_VS_RD4DGS.md for the full change list.
"""

import math

import torch
from torch.nn import functional as F
from diff_gaussian_rasterization_df import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)
from utils.sh_utils import eval_sh
from utils.interpolations import quat_slerp_interp_uniiterval
from utils.wavelet_utils import (
    generate_haar_matrix,
    points_to_wavelet_coeffs,
    wavelet_coeffs_to_points,
)
from scene_wavelet.c_gaussian_model import (
    quat_compand_torch,
    quat_expand_torch,
    compand_vector_torch,
    expand_vector_torch,
)

def _grad_norm_stats(grad: torch.Tensor) -> dict:
    """Per-Gaussian gradient-norm summary (median / p95 / max / max-over-median)."""
    norms = grad.detach().norm(dim=-1)
    median = torch.median(norms).item()
    p95 = torch.quantile(norms, 0.95).item()
    max_norm = norms.max().item()
    ratio = max_norm / median if median > 0 else float("inf")
    return {"median": median, "p95": p95, "max": max_norm, "max_over_median": ratio}


def _append_grad_stats(path, iteration, stats_companded, stats_raw):
    import json
    import os

    record = {
        "iteration": iteration,
        "companded": stats_companded,
        "raw_no_companding": stats_raw,
    }
    records = []
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                records = json.load(f)
        except (json.JSONDecodeError, OSError):
            records = []
    records.append(record)
    with open(path, "w") as f:
        json.dump(records, f, indent=2)


index_cache_global_dict = {
    "scale": None,
    "rot": None,
    "dc": None,
    "sh1": None,
    "sh2": None,
    "sh3": None,
    "wv": None,  # wavelet coefficient ECVQ cache
}


def render(
    viewpoint_camera,
    pc,
    pipe,
    bg_color: torch.Tensor,
    timestamp=None,
    scaling_modifier=1.0,
    override_color=None,
    subpixel_offset=None,
    mode=0,
    training=False,
    near=0.2,
    far=100.0,
    # RDO-related parameters
    activate_shprune=False,
    activate_gsprune=False,
    activate_vq=False,
    activate_wavelet=False,
    vq_cfg=None,
    update_index=False,
    lst_prune_mask=[None, None, None],
    lst_extract_dynamic_mask=[None, None],
    # Gradient-diagnostics-only parameters (see --log_grad_stats in train.py) —
    # purely additive logging, never read by the training/loss logic.
    iteration=None,
    log_grad_stats=False,
    grad_stats_path=None,
):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """
    # prune index cache if nan_prune_mask is not None
    if index_cache_global_dict["scale"] is not None:
        if lst_extract_dynamic_mask[0] is not None:
            ex_static_prune_mask = lst_extract_dynamic_mask[0]
            static_num = ex_static_prune_mask.shape[0]
            for key in index_cache_global_dict.keys():
                if key == "rot":
                    index_cache_global_dict[key] = torch.cat(
                        [
                            index_cache_global_dict[key][:static_num][
                                ~ex_static_prune_mask
                            ],
                            index_cache_global_dict[key][static_num:],
                            torch.repeat_interleave(
                                index_cache_global_dict[key][:static_num][
                                    ex_static_prune_mask
                                ],
                                (
                                    (pc.keyframe_num - 1)
                                    if pc.use_delta_rot
                                    else pc.keyframe_num
                                ),
                                dim=0,
                            ),
                        ]
                    )
                else:
                    if key == "wv":
                        continue  # wv cache managed separately — shape is N_d*half_kf
                    index_cache_global_dict[key] = torch.cat(
                        [
                            index_cache_global_dict[key][:static_num][
                                ~ex_static_prune_mask
                            ],
                            index_cache_global_dict[key][static_num:],
                            index_cache_global_dict[key][:static_num][
                                ex_static_prune_mask
                            ],
                        ]
                    )

        for msk in lst_prune_mask:
            if msk is not None:
                msk_static, msk_dynamic = msk
                for key in index_cache_global_dict.keys():
                    if key == "rot":
                        index_cache_global_dict[key] = index_cache_global_dict[key][
                            ~torch.cat(
                                [
                                    msk_static,
                                    torch.repeat_interleave(
                                        msk_dynamic,
                                        (
                                            (pc.keyframe_num - 1)
                                            if pc.use_delta_rot
                                            else pc.keyframe_num
                                        ),
                                        dim=0,
                                    ),
                                ]
                            )
                        ]
                    else:
                        if key == "wv":
                            # wv cache is (N_d * half_kf, 1) — prune with expanded dynamic mask
                            is_even_wv = pc.keyframe_num % 2 == 0
                            half_kf = (
                                pc.keyframe_num // 2
                                if is_even_wv
                                else (pc.keyframe_num + 1) // 2
                            )
                            wv_mask = torch.cat(
                                [
                                    msk_static.repeat_interleave(
                                        1
                                    ),  # static part: no wv entries
                                    torch.repeat_interleave(
                                        msk_dynamic, half_kf, dim=0
                                    ),
                                ]
                            )
                            # wv cache has no static entries — only dynamic
                            wv_dynamic_mask = torch.repeat_interleave(
                                msk_dynamic, half_kf, dim=0
                            )
                            if index_cache_global_dict["wv"] is not None:
                                index_cache_global_dict["wv"] = index_cache_global_dict[
                                    "wv"
                                ][~wv_dynamic_mask]
                            # ── Clear wv coefficient cache after pruning ──────
                            # N_d changed so cached coefficients are stale
                            if hasattr(pc, "_wv_coeffs_cache"):
                                del pc._wv_coeffs_cache
                            # ─────────────────────────────────────────────────
                        else:
                            index_cache_global_dict[key] = index_cache_global_dict[key][
                                ~torch.cat([msk_static, msk_dynamic])
                            ]

        if lst_extract_dynamic_mask[1] is not None:
            ex_static_prune_mask = lst_extract_dynamic_mask[1]
            static_num = ex_static_prune_mask.shape[0]
            for key in index_cache_global_dict.keys():
                if key == "rot":
                    index_cache_global_dict[key] = torch.cat(
                        [
                            index_cache_global_dict[key][:static_num][
                                ~ex_static_prune_mask
                            ],
                            index_cache_global_dict[key][static_num:],
                            torch.repeat_interleave(
                                index_cache_global_dict[key][:static_num][
                                    ex_static_prune_mask
                                ],
                                (
                                    (pc.keyframe_num - 1)
                                    if pc.use_delta_rot
                                    else pc.keyframe_num
                                ),
                                dim=0,
                            ),
                        ]
                    )
                else:
                    if key == "wv":
                        continue  # wv cache managed separately
                    index_cache_global_dict[key] = torch.cat(
                        [
                            index_cache_global_dict[key][:static_num][
                                ~ex_static_prune_mask
                            ],
                            index_cache_global_dict[key][static_num:],
                            index_cache_global_dict[key][:static_num][
                                ex_static_prune_mask
                            ],
                        ]
                    )

    timestamp = timestamp if timestamp is not None else viewpoint_camera.timestamp
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = (
        torch.zeros_like(
            pc.get_xyz_at_t(timestamp, mode=mode),
            dtype=pc._xyz.dtype,
            requires_grad=True,
            device="cuda",
        )
        + 0
    )
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    if subpixel_offset is None:
        subpixel_offset = torch.zeros(
            (int(viewpoint_camera.image_height), int(viewpoint_camera.image_width), 2),
            dtype=torch.float32,
            device="cuda",
        )

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=pc.kernel_size,
        subpixel_offset=subpixel_offset,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        min_depth=near,
        max_depth=far,
        debug=pipe.debug,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    means3D = pc.get_xyz_at_t(timestamp, mode=mode, training=training)

    means2D = screenspace_points
    opacity = pc.get_opacity_at_t(timestamp, mode=mode, training=training)

    num_static = pc._xyz.shape[0]
    num_dynamic = pc._xyz_motion.shape[0]
    num_gs = num_static + num_dynamic
    if activate_wavelet and mode != 1 and num_dynamic > 0:
        xyz_motion = pc.apply_wv_mask_at_t(timestamp)["xyz_motion"]
        means3D = torch.cat([pc._xyz, xyz_motion], dim=0)

    flow = torch.zeros_like(means3D, requires_grad=True) + 0
    try:
        flow.retain_grad()
    except:
        pass

    scales = None
    rotations = None
    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        # warning: this may not work correctly with the video model
        cov3D_precomp = pc.get_covariance_at_t(timestamp, scaling_modifier, mode=mode)
    else:
        scales = pc.get_scaling(mode=mode)
        rotations = pc.get_rotation_at_t(timestamp, mode=mode)

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = (
                pc.get_features(motion=mode)
                .transpose(1, 2)
                .view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            )
            dir_pp = pc.get_xyz_at_t(
                timestamp, motion=mode
            ) - viewpoint_camera.camera_center.repeat(
                pc.get_features(mode=mode).shape[0], 1
            )
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features(mode=mode)
    else:
        colors_precomp = override_color

    # Process Gaussian pruning mask if activated
    if activate_gsprune:
        gs_prune_result_dict = pc.apply_gs_mask_at_t(
            timestamp, mode=mode, training=training
        )
        scales = gs_prune_result_dict["scale"]
        opacity = gs_prune_result_dict["opacity"]
        gs_soft_mask = gs_prune_result_dict["gs_soft_mask"]
        gs_hard_mask = gs_prune_result_dict["gs_hard_mask"]
        gs_bitmask = gs_prune_result_dict["gs_bitmask"]
        gs_mask_loss = torch.mean(gs_soft_mask)
        # calculate mask percentage
        gs_mask_percent = 1 - gs_hard_mask.sum() / max(gs_hard_mask.numel(), 1)
        gs_mask_percent_static = 1 - gs_hard_mask[:num_static].sum() / max(
            gs_hard_mask[:num_static].numel(), 1
        )
        gs_mask_percent_dynamic = 1 - gs_hard_mask[num_static:].sum() / max(
            gs_hard_mask[num_static:].numel(), 1
        )
    else:
        gs_mask_loss = torch.tensor(0.0, device="cuda")
        gs_mask_percent = 0.0
        gs_mask_percent_static = 0.0
        gs_mask_percent_dynamic = 0.0

    # Process RDO masks if activated
    if activate_shprune:
        sh_prune_result_dict = pc.apply_sh_mask(mode=mode)
        features_rest = sh_prune_result_dict["features_rest"]
        sh_soft_mask = sh_prune_result_dict["sh_soft_mask"]
        sh_hard_mask = sh_prune_result_dict["sh_hard_mask"]
        sh1_bitmask = sh_prune_result_dict["sh1_bitmask"]
        sh2_bitmask = sh_prune_result_dict["sh2_bitmask"]
        sh3_bitmask = sh_prune_result_dict["sh3_bitmask"]
        if activate_gsprune:
            sh_hard_mask = sh_hard_mask[gs_bitmask]
            sh_soft_mask = sh_soft_mask[gs_bitmask]
            sh1_bitmask = torch.logical_and(sh1_bitmask, gs_bitmask)
            sh2_bitmask = torch.logical_and(sh2_bitmask, gs_bitmask)
            sh3_bitmask = torch.logical_and(sh3_bitmask, gs_bitmask)
        sh_mask_loss = torch.mean(sh_soft_mask)
        # calculate mask percentage
        sh_mask_percent = 1 - sh_hard_mask.sum() / sh_hard_mask.numel()
        sh_mask_percent_static = (
            1 - sh_hard_mask[:num_static].sum() / sh_hard_mask[:num_static].numel()
        )
        sh_mask_percent_dynamic = (
            1 - sh_hard_mask[num_static:].sum() / sh_hard_mask[num_static:].numel()
        )
        shs[:, 1:, :] = features_rest
    else:
        sh_mask_loss = torch.tensor(0.0, device="cuda")
        sh_mask_percent = 0.0
        sh_mask_percent_static = 0.0
        sh_mask_percent_dynamic = 0.0

    def ste(y_hat, y):
        return (y_hat - y).detach() + y

    # Initialize RDO-related variables
    rate_loss = [torch.tensor(0.0, device="cuda")]
    vq_loss = [torch.tensor(0.0, device="cuda")]
    bits_dict = {}
    index_cache_dict = {}
    vq_dim = 0

    # Vector Quantization if activated
    if activate_vq:
        vq_inputs = pc.vector_dict
        vq_inputs = pc.vector_dict
        vq_out = {}
        vq_inputs["sh1"] = features_rest[sh1_bitmask, :3, :].flatten(start_dim=1)
        vq_inputs["sh2"] = features_rest[sh2_bitmask, 3:8, :].flatten(start_dim=1)
        vq_inputs["sh3"] = features_rest[sh3_bitmask, 8:, :].flatten(start_dim=1)
        vq_inputs["scale"] = scales[gs_bitmask, :]

        static_num = pc._xyz.shape[0]
        dynamic_num = pc._xyz_motion.shape[0]
        keyframe_num = pc.keyframe_num
        masked_static_num = gs_bitmask[:static_num].sum()
        masked_dynamic_num = gs_bitmask[static_num:].sum()
        rot_static = vq_inputs["rot"][:static_num, 0, :][gs_bitmask[:static_num]]

        # ── Delta rotation: quantize residuals instead of absolute values ─────────
        rot_dyn_full = vq_inputs["rot"][static_num:, :, :][gs_bitmask[static_num:]]
        # rot_dyn_full: (masked_dynamic_num, K, 4) in wxyz convention

        if pc.use_delta_rot:
            # Compute inter-frame residuals: δ_k = q_{k-1}^{-1} · q_k
            rot_prev = rot_dyn_full[:, :-1, :]  # (N_d, K-1, 4)
            rot_curr = rot_dyn_full[:, 1:, :]  # (N_d, K-1, 4)

            # Conjugate in wxyz: negate xyz (indices 1,2,3), keep w (index 0)
            rot_prev_conj = torch.cat(
                [rot_prev[..., :1], -rot_prev[..., 1:]],  # w unchanged  # xyz negated
                dim=-1,
            )

            # Hamilton product in wxyz: q1*q2
            w1, x1, y1, z1 = (
                rot_prev_conj[..., 0],
                rot_prev_conj[..., 1],
                rot_prev_conj[..., 2],
                rot_prev_conj[..., 3],
            )
            w2, x2, y2, z2 = (
                rot_curr[..., 0],
                rot_curr[..., 1],
                rot_curr[..., 2],
                rot_curr[..., 3],
            )
            rot_delta = torch.stack(
                [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ],
                dim=-1,
            )
            # Normalize
            rot_delta = rot_delta / rot_delta.norm(dim=-1, keepdim=True).clamp(min=1e-8)

            rot_dynamic = rot_delta.reshape(masked_dynamic_num * (keyframe_num - 1), 4)
            rot_bitmask = torch.cat(
                [
                    gs_bitmask[:static_num],
                    torch.repeat_interleave(
                        gs_bitmask[static_num:], keyframe_num - 1, dim=0
                    ),
                ]
            )
        else:
            rot_dynamic = rot_dyn_full.reshape(masked_dynamic_num * keyframe_num, 4)
            rot_bitmask = torch.cat(
                [
                    gs_bitmask[:static_num],
                    torch.repeat_interleave(
                        gs_bitmask[static_num:], keyframe_num, dim=0
                    ),
                ]
            )
        # ─────────────────────────────────────────────────────────────────────────

        vq_inputs["rot"] = torch.cat([rot_static, rot_dynamic], dim=0)

        vq_inputs["dc"] = vq_inputs["dc"][gs_bitmask, :]
        if not update_index:
            # use cached indexes
            index_cache_dict["scale"] = index_cache_global_dict["scale"][gs_bitmask]
            index_cache_dict["rot"] = index_cache_global_dict["rot"][rot_bitmask]
            index_cache_dict["dc"] = index_cache_global_dict["dc"][gs_bitmask]
            index_cache_dict["sh1"] = index_cache_global_dict["sh1"][sh1_bitmask]
            index_cache_dict["sh2"] = index_cache_global_dict["sh2"][sh2_bitmask]
            index_cache_dict["sh3"] = index_cache_global_dict["sh3"][sh3_bitmask]

        for vq_key in vq_cfg["keys"]:
            if vq_key == "wv":
                continue  # handled separately in wavelet VQ block below

            if vq_key == "rot":
                # ── Companding: same transform used at k-means init (train.py)
                # and at export (apply_and_save_vq/load_vq). mu is fixed once,
                # data-drivenly, at vq_start_iter — reused identically here.
                mu_rot = pc._rot_compand_mu
                rot_input_comp = quat_compand_torch(vq_inputs[vq_key], mu_rot)
                result = pc._quantizer[vq_key](
                    rot_input_comp,
                    index_cache=None if update_index else index_cache_dict[vq_key],
                )
                # Expand back to real quaternion space immediately — every
                # downstream use of vq_out["rot"] (Hamilton-product
                # reconstruction, actual rendering) expects real units.
                x_hat_for_loss = quat_expand_torch(result["x_hat"], mu_rot)
                vq_out[vq_key] = ste(y_hat=x_hat_for_loss, y=vq_inputs[vq_key])
            else:
                result = pc._quantizer[vq_key](
                    vq_inputs[vq_key],
                    index_cache=None if update_index else index_cache_dict[vq_key],
                )
                x_hat_for_loss = result["x_hat"]
                vq_out[vq_key] = ste(y_hat=x_hat_for_loss, y=vq_inputs[vq_key])
                vq_out[vq_key] = pc.vq_post_process(vq_key, vq_out[vq_key])

            bits_dict[vq_key] = result["bits"]
            rate_loss.append(bits_dict[vq_key] / vq_cfg["lmbda"][vq_key])
            index_cache_dict[vq_key] = result["x_index"]
            vq_loss.append(
                torch.sum(torch.norm(x_hat_for_loss - vq_inputs[vq_key], dim=-1))
            )
            vq_dim += vq_inputs[vq_key].shape[-1]

        # ── Wavelet coefficient ECVQ ──────────────────────────────────────────
        if "wv" in pc._quantizer:
            import time

            t0 = time.time()
            # Cache wavelet coefficients — only recompute every 50 iterations
            # _xyz_motion changes slowly under RDO so 50-iter staleness is fine
            _wv_iter = getattr(pc, "_wv_iter", 0)

            if (
                _wv_iter % 50 == 0
                or not hasattr(pc, "_wv_coeffs_cache")
                or pc._wv_coeffs_cache.shape[0]
                != (
                    pc._xyz_motion.shape[0]
                    * (
                        pc.keyframe_num // 2
                        if pc.keyframe_num % 2 == 0
                        else (pc.keyframe_num + 1) // 2
                    )
                )
            ):
                # Recompute — either first time, every 50 iters, or after pruning
                is_even_wv = pc.keyframe_num % 2 == 0
                half_kf = (
                    pc.keyframe_num // 2 if is_even_wv else (pc.keyframe_num + 1) // 2
                )
                wv_matrix = generate_haar_matrix(pc.keyframe_num).to("cuda")
                xyz_m = pc._xyz_motion.detach()
                # ── Reference-frame delta coding (gated by config flag) ──
                if pc.use_pos_delta:
                    xyz_m = xyz_m - xyz_m[:, 0:1, :]
                # ─────────────────────────────────────────────────────────
                if not is_even_wv:
                    xyz_m = torch.cat([xyz_m, xyz_m[:, -1:, :]], dim=1)
                coeffs = points_to_wavelet_coeffs(xyz_m, wv_matrix)
                pc._wv_coeffs_cache = coeffs[:, :half_kf, :].reshape(-1, 3).contiguous()
                pc._wv_half_kf = half_kf
                pc._wv_is_even = is_even_wv

            pc._wv_iter = _wv_iter + 1
            coeffs_flat = pc._wv_coeffs_cache
            half_kf = pc._wv_half_kf
            t1 = time.time()
            # ── Companding: same transform used at k-means init (train.py)
            # and at export (apply_and_save_vq/load_vq). mu is fixed once,
            # data-drivenly, at vq_start_iter — reused identically here.
            mu_wv = pc._wv_compand_mu
            coeffs_flat_comp = compand_vector_torch(coeffs_flat, mu_wv)
            wv_result = pc._quantizer["wv"](coeffs_flat_comp, index_cache=None)
            wv_x_hat_real = expand_vector_torch(wv_result["x_hat"], mu_wv)
            t2 = time.time()

            # ── Gradient diagnostics (opt-in via --log_grad_stats) ──
            # Two things make this harder to measure than it looks:
            #
            # 1) A hook on wv_x_hat_real never fires in the live graph: the
            #    RD loss below compares in companded space (never touches
            #    wv_x_hat_real), and the image-loss path routes it through
            #    ste() (see xyz_motion_ste below), whose (y_hat-y).detach()
            #    term severs the graph edge before expand_vector_torch.
            #
            # 2) ECVQ.quant() (vq/ecvq.py) selects the codeword via
            #    dist.argmin() and reads it out with torch.index_select on
            #    self.codebook -- x_hat has NO differentiable dependence on
            #    its input at all (only on the learnable codebook). So a
            #    surrogate distortion loss routed through the quantizer
            #    (an earlier version of this diagnostic did exactly that)
            #    always yields a trivial, data-independent unit gradient
            #    from the loss's direct "-input" term and hides the effect
            #    entirely -- confirmed empirically: both branches measured
            #    exactly max_over_median ~= 1.0 regardless of companding.
            #
            # What we actually want is the quantity the code comment above
            # names directly: the local Jacobian of expand_vector_torch
            # itself, evaluated at the real companded coefficients from
            # this iteration's data -- i.e. "if an STE-style quantizer (as
            # used for every other vq_key via ste(y_hat=..., y=...) above)
            # delivered gradient with unit sensitivity at the companded
            # level, how much would expand_vector_torch amplify it by the
            # time it reaches real space for rendering". Bypassing the
            # quantizer for this measurement is deliberate, not a
            # simplification -- per (2), routing through it would measure
            # zero regardless of the actual effect size.
            if (
                log_grad_stats
                and grad_stats_path is not None
                and iteration is not None
                and iteration % 200 == 0
            ):
                y_comp = coeffs_flat_comp.detach().clone().requires_grad_(True)
                z_real = expand_vector_torch(y_comp, mu_wv)
                (grad_companded,) = torch.autograd.grad(z_real.sum(), y_comp)
                stats_companded = _grad_norm_stats(grad_companded)

                # Without companding, coefficients would pass straight into
                # the quantizer/renderer with the same identity-sensitivity
                # STE used elsewhere in this codebase (d(ste_output)/d(y) =
                # 1 exactly, by construction of ste() above -- not
                # data-dependent, so no autograd call needed here).
                stats_raw = _grad_norm_stats(torch.ones_like(coeffs_flat))

                _append_grad_stats(
                    grad_stats_path, iteration, stats_companded, stats_raw
                )
            # ─────────────────────────────────────────────────────────

            if getattr(pc, "_wv_iter", 0) % 100 == 0:
                print(
                    f"[WVQ timing] transform: {(t1-t0)*1000:.1f}ms  ecvq: {(t2-t1)*1000:.1f}ms"
                )

            bits_dict["wv"] = wv_result["bits"]
            rate_loss.append(bits_dict["wv"] / vq_cfg["lmbda"]["wv"])
            # NOTE: compare in COMPANDED space (wv_result["x_hat"] vs
            # coeffs_flat_comp), NOT real/expanded space. Backpropagating
            # through expand_vector_torch's derivative (which grows
            # exponentially -- up to ~25000x for the largest wavelet
            # coefficients in this dataset) caused wildly oversized,
            # unstable gradient updates specifically for the large-motion
            # codewords once the codebook-gradient detach (above) was
            # removed. Comparing in companded space keeps the loss the
            # codebook actually trains on well-scaled and stable, while
            # wv_x_hat_real is still computed (from the same wv_result) for
            # anything downstream that needs the real-space reconstruction.
            vq_loss.append(
                torch.sum(torch.norm(wv_result["x_hat"] - coeffs_flat_comp, dim=-1))
            )
            vq_dim += 3

            # ── Route the QUANTIZED reconstruction into what actually gets
            # rendered, via STE -- mirroring exactly how rotation already
            # does this (see rotations[gs_bitmask, :] = rot_q below).
            # Without this, means3D (finalized earlier, unquantized, via
            # apply_wv_mask_at_t) never reflects what hard quantization does
            # to positions at all: training optimizes an image loss against
            # positions that are never actually quantized, so it has no way
            # to learn positions that survive quantization well. This is
            # very likely the dominant reason training-time PSNR (~28) and
            # validation-time PSNR (~20) have been so far apart regardless
            # of codebook fixes -- those fixes make quantization itself
            # better, but training was never even aware quantization would
            # happen to positions.
            coeffs_approx_q = wv_x_hat_real.reshape(num_dynamic, half_kf, 3)
            coeffs_detail_zero = torch.zeros_like(coeffs_approx_q)
            coeffs_full_q = torch.cat([coeffs_approx_q, coeffs_detail_zero], dim=1)
            wv_matrix_q = generate_haar_matrix(pc.keyframe_num).to("cuda")
            restored_points_q = wavelet_coeffs_to_points(coeffs_full_q, wv_matrix_q)
            if pc.keyframe_num % 2 != 0:
                restored_points_q = restored_points_q[:, :-1, :]
            # ── Add back the per-Gaussian reference position (see
            # apply_and_save_vq / train.py comments) -- restored_points_q is
            # currently a pure MOTION-relative delta trajectory, since that's
            # what got quantized. Detached: this is the y_hat side of the STE
            # below, whose gradient is bypassed entirely by the STE formula,
            # so a detached reference is correct and cheaper.
            if pc.use_pos_delta:
                restored_points_q = (
                    restored_points_q + pc._xyz_motion[:, 0:1, :].detach()
                )
            # ─────────────────────────────────────────────────────────────

            t_q = timestamp + pc.time_shift
            t_idx_q = t_q // pc.interval
            delta_t_q = (t_q % pc.interval) / pc.interval
            if isinstance(t_q, torch.Tensor) and t_q.dim() > 0:
                t_idx_q = t_idx_q.view(-1, 1, 1).long()
                delta_t_q = delta_t_q.view(-1, 1, 1)
            else:
                t_idx_q = int(t_idx_q)
            xyz_motion_q_at_t = pc.interpolator(restored_points_q, t_idx_q, delta_t_q)

            # y = the unquantized-but-masked reconstruction already computed
            # above (line ~256) for this same timestamp -- differentiable
            # w.r.t. pc._xyz_motion, giving the main image loss a real
            # gradient path back to the raw position parameters.
            xyz_motion_ste = ste(y_hat=xyz_motion_q_at_t, y=xyz_motion)
            means3D = torch.cat([pc._xyz, xyz_motion_ste], dim=0)

            if index_cache_global_dict["wv"] is None:
                index_cache_global_dict["wv"] = wv_result["x_index"].detach()
            else:
                index_cache_global_dict["wv"] = wv_result["x_index"].detach()
        # ─────────────────────────────────────────────────────────────────────

        scales[gs_bitmask, :] = vq_out["scale"]

        rot_q_static = vq_out["rot"][:masked_static_num, :]
        if pc.use_delta_rot:
            # Reconstruct absolute rotations from quantized residuals
            rot_deltas_hat = vq_out["rot"][masked_static_num:, :].reshape(
                masked_dynamic_num, keyframe_num - 1, 4
            )
            # We need the reference frame for reconstruction.
            # During training, use the first keyframe of the current rotations as reference.
            rot_ref = rot_dyn_full[
                :, 0, :
            ]  # (masked_dynamic_num, 4) — already computed above

            # Build absolute rotations without inplace ops (autograd-safe)
            frames = [rot_ref.unsqueeze(1)]  # list of (N_d, 1, 4) tensors
            prev = rot_ref
            for k in range(keyframe_num - 1):
                delta = rot_deltas_hat[:, k, :]
                w1, x1, y1, z1 = prev[:, 0], prev[:, 1], prev[:, 2], prev[:, 3]
                w2, x2, y2, z2 = delta[:, 0], delta[:, 1], delta[:, 2], delta[:, 3]
                q = torch.stack(
                    [
                        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                    ],
                    dim=-1,
                )
                q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                frames.append(q.unsqueeze(1))
                prev = q.detach()  # detach prev to avoid gradient through chain

            rot_q_dynamic = torch.cat(frames, dim=1)  # (N_d, K, 4)
        else:
            rot_q_dynamic = vq_out["rot"][masked_static_num:, :].reshape(
                masked_dynamic_num, keyframe_num, 4
            )
        t = timestamp + pc.time_shift
        t_idx = t // pc.interval
        delta_t = (t % pc.interval) / pc.interval
        t_idx = int(t_idx)
        rot_q_dynamic = quat_slerp_interp_uniiterval(
            rot_q_dynamic[:, t_idx, :], rot_q_dynamic[:, t_idx + 1, :], delta_t
        ).squeeze(1)
        rot_q = torch.cat([rot_q_static, rot_q_dynamic], dim=0)
        rot_q = pc.vq_post_process("rot", rot_q)
        rotations[gs_bitmask, :] = rot_q

        shs[gs_bitmask, 0:1, :] = vq_out["dc"]
        shs[sh1_bitmask, 1:4, :] = vq_out["sh1"]
        shs[sh2_bitmask, 4:9, :] = vq_out["sh2"]
        shs[sh3_bitmask, 9:, :] = vq_out["sh3"]

        if index_cache_global_dict["scale"] is None:
            for key in index_cache_global_dict.keys():
                if key == "rot":
                    n_rot_frames = (
                        (pc.keyframe_num - 1) if pc.use_delta_rot else pc.keyframe_num
                    )
                    index_cache_global_dict[key] = torch.zeros(
                        num_static + num_dynamic * n_rot_frames,
                        1,
                        device="cuda",
                        dtype=torch.long,
                    )
                else:
                    if key == "wv":
                        continue  # wavelet cache initialized in wavelet VQ block
                    index_cache_global_dict[key] = torch.zeros(
                        num_gs, 1, device="cuda", dtype=torch.long
                    )

        index_cache_global_dict["scale"][gs_bitmask] = index_cache_dict["scale"]
        index_cache_global_dict["rot"][rot_bitmask] = index_cache_dict["rot"]
        index_cache_global_dict["dc"][gs_bitmask] = index_cache_dict["dc"]
        index_cache_global_dict["sh1"][sh1_bitmask] = index_cache_dict["sh1"]
        index_cache_global_dict["sh2"][sh2_bitmask] = index_cache_dict["sh2"]
        index_cache_global_dict["sh3"][sh3_bitmask] = index_cache_dict["sh3"]

        # Set final VQ losses
        if vq_dim != 0:
            rate_loss = sum(rate_loss) / num_gs / vq_dim
            vq_loss = sum(vq_loss) / num_gs / vq_dim
        else:
            rate_loss = sum(rate_loss) / num_gs
            vq_loss = sum(vq_loss) / num_gs

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    rendered_image, radii, rendered_depth, out_flow, acc, idxs = rasterizer(
        means3D=means3D,
        means2D=means2D,
        dir3D=flow,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )

    torch.cuda.synchronize()

    # Create result dictionary with all outputs
    result = {
        "render": rendered_image,
        "depth": rendered_depth,
        "opticalflow": out_flow,
        "acc": acc,
        "viewspace_points": screenspace_points,
        "viewspace_l1points": flow,
        "dominent_idxs": idxs,
        "visibility_filter": radii > 0,
        "radii": radii,
        # RDO-related outputs
        "vq_loss": vq_loss,
        "rate_loss": rate_loss,
        "bits": bits_dict,
        "sh_mask_loss": sh_mask_loss,
        "sh_mask_percent": sh_mask_percent * 100,
        "sh_mask_percent_static": sh_mask_percent_static * 100,
        "sh_mask_percent_dynamic": sh_mask_percent_dynamic * 100,
        "gs_mask_loss": gs_mask_loss,
        "gs_mask_percent": gs_mask_percent * 100,
        "gs_mask_percent_static": gs_mask_percent_static * 100,
        "gs_mask_percent_dynamic": gs_mask_percent_dynamic * 100,
    }

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return result
