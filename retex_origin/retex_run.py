import os
import torch
import cv2
import math
import numpy as np
from nvdiffrast_utils import *
from mesh_utils import *
from rasterize import NVDiffRasterizerContext
from feature_baking import bake_image_feature_to_uv
from typing import (
    Dict,
    Union,
)

def get_rank():
    # SLURM_PROCID can be set even if SLURM is not managing the multiprocessing,
    # therefore LOCAL_RANK needs to be checked first
    rank_keys = ("RANK", "LOCAL_RANK", "SLURM_PROCID", "JSM_NAMESPACE_RANK")
    for key in rank_keys:
        rank = os.environ.get(key)
        if rank is not None:
            return int(rank)
    return 0

def get_device():
    return torch.device(f"cuda:{get_rank()}")

def vertex_transform(mesh):
    pre_vertices = mesh['v_pos']

    vertices = torch.clone(pre_vertices)
    # vertices[:, 1] = -pre_vertices[:, 2]  # -z --> y
    # vertices[:, 2] = pre_vertices[:, 1]  # y --> z

    bounding_box_max = vertices.max(0)[0]
    bounding_box_min = vertices.min(0)[0]
    mesh_scale = 1.0
    scale = mesh_scale / ((bounding_box_max - bounding_box_min).max() + 1e-6)
    center_offset = (bounding_box_max + bounding_box_min) * 0.5
    vertices = (vertices - center_offset) * scale

    mesh['v_pos'] = vertices

    return mesh

def convert_data(data):
        if data is None:
            return None
        elif isinstance(data, np.ndarray):
            return data
        elif isinstance(data, torch.Tensor):
            if data.dtype in [torch.float16, torch.bfloat16]:
                data = data.float()
            return data.detach().cpu().numpy()
        elif isinstance(data, list):
            return [convert_data(d) for d in data]
        elif isinstance(data, dict):
            return {k:convert_data(v) for k, v in data.items()}
        else:
            raise TypeError(
                "Data must be in type numpy.ndarray, torch.Tensor, list or dict, getting",
                type(data),
            )

def get_rgb_image_(img, data_format, data_range, rgba=False):
        img = convert_data(img)
        assert data_format in ["CHW", "HWC"]
        if data_format == "CHW":
            img = img.transpose(1, 2, 0)
        if img.dtype != np.uint8:
            img = img.clip(min=data_range[0], max=data_range[1])
            img = (
                (img - data_range[0]) / (data_range[1] - data_range[0]) * 255.0
            ).astype(np.uint8)
        nc = 4 if rgba else 3
        imgs = [img[..., start : start + nc] for start in range(0, img.shape[-1], nc)]
        imgs = [
            img_
            if img_.shape[-1] == nc
            else np.concatenate(
                [
                    img_,
                    np.zeros(
                        (img_.shape[0], img_.shape[1], nc - img_.shape[2]),
                        dtype=img_.dtype,
                    ),
                ],
                axis=-1,
            )
            for img_ in imgs
        ]
        img = np.concatenate(imgs, axis=1)
        if rgba:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img

def get_grayscale_image_(img, cmap, data_range = None):
        img = convert_data(img)
        img = np.nan_to_num(img)
        if data_range is None:
            img = (img - img.min()) / (img.max() - img.min())
        else:
            img = img.clip(data_range[0], data_range[1])
            img = (img - data_range[0]) / (data_range[1] - data_range[0])
        assert cmap in [None, "jet", "magma", "spectral"]
        if cmap == None:
            img = (img * 255.0).astype(np.uint8)
            img = np.repeat(img[..., None], 3, axis=2)
        elif cmap == "jet":
            img = (img * 255.0).astype(np.uint8)
            img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
        return img


def save_image_grid(filename, imgs, align="max"):
        DEFAULT_RGB_KWARGS = {"data_format": "HWC", "data_range": (0, 1)}
        DEFAULT_GRAYSCALE_KWARGS = {"data_range": None, "cmap": "jet"}
        if isinstance(imgs[0], list):
            return np.concatenate(
                [save_image_grid(row, align) for row in imgs], axis=0
            )
        cols = []
        for col in imgs:
            assert col["type"] in ["rgb", "uv", "grayscale"]
            if col["type"] == "rgb":
                rgb_kwargs = DEFAULT_RGB_KWARGS.copy()
                rgb_kwargs.update(col["kwargs"])
                cols.append(get_rgb_image_(col["img"], **rgb_kwargs))
            elif col["type"] == "grayscale":
                grayscale_kwargs = DEFAULT_GRAYSCALE_KWARGS.copy()
                # grayscale_kwargs.update(col["kwargs"])
                cols.append(get_grayscale_image_(col["img"], **grayscale_kwargs))

        if align == "max":
            h = max([col.shape[0] for col in cols])
        elif align == "min":
            h = min([col.shape[0] for col in cols])
        elif isinstance(align, int):
            h = align
        else:
            raise ValueError(
                f"Unsupported image grid align: {align}, should be min, max, or int"
            )

        for i in range(len(cols)):
            if cols[i].shape[0] != h:
                w = int(cols[i].shape[1] * h / cols[i].shape[0])
                cols[i] = cv2.resize(cols[i], (w, h), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(filename, np.concatenate(cols, axis=1))
        return 

def get_projection_matrix(
    fovy: Union[float, Float[Tensor, "B"]], aspect_wh: float, near: float, far: float
) -> Float[Tensor, "*B 4 4"]:
    if isinstance(fovy, float):
        proj_mtx = torch.zeros(4, 4, dtype=torch.float32)
        proj_mtx[0, 0] = 1.0 / (math.tan(fovy / 2.0) * aspect_wh)
        proj_mtx[1, 1] = -1.0 / math.tan(
            fovy / 2.0
        )  # add a negative sign here as the y axis is flipped in nvdiffrast output
        proj_mtx[2, 2] = -(far + near) / (far - near)
        proj_mtx[2, 3] = -2.0 * far * near / (far - near)
        proj_mtx[3, 2] = -1.0
    else:
        batch_size = fovy.shape[0]
        proj_mtx = torch.zeros(batch_size, 4, 4, dtype=torch.float32)
        proj_mtx[:, 0, 0] = 1.0 / (torch.tan(fovy / 2.0) * aspect_wh)
        proj_mtx[:, 1, 1] = -1.0 / torch.tan(
            fovy / 2.0
        )  # add a negative sign here as the y axis is flipped in nvdiffrast output
        proj_mtx[:, 2, 2] = -(far + near) / (far - near)
        proj_mtx[:, 2, 3] = -2.0 * far * near / (far - near)
        proj_mtx[:, 3, 2] = -1.0
    return proj_mtx


def get_mvp_matrix(
    c2w: Float[Tensor, "*B 4 4"], proj_mtx: Float[Tensor, "*B 4 4"]
) -> Float[Tensor, "*B 4 4"]:
    # calculate w2c from c2w: R' = Rt, t' = -Rt * t
    # mathematically equivalent to (c2w)^-1
    if c2w.ndim == 2:
        assert proj_mtx.ndim == 2
        w2c: Float[Tensor, "4 4"] = torch.zeros(4, 4).to(c2w)
        w2c[:3, :3] = c2w[:3, :3].permute(1, 0)
        w2c[:3, 3:] = -c2w[:3, :3].permute(1, 0) @ c2w[:3, 3:]
        w2c[3, 3] = 1.0
    else:
        w2c: Float[Tensor, "B 4 4"] = torch.zeros(c2w.shape[0], 4, 4).to(c2w)
        w2c[:, :3, :3] = c2w[:, :3, :3].permute(0, 2, 1)
        w2c[:, :3, 3:] = -c2w[:, :3, :3].permute(0, 2, 1) @ c2w[:, :3, 3:]
        w2c[:, 3, 3] = 1.0
    # calculate mvp matrix by proj_mtx @ w2c (mv_mtx)
    mvp_mtx = proj_mtx @ w2c
    return mvp_mtx

def get_c2w(
        azimuth_deg,
        elevation_deg,
        camera_distances,):
    assert len(azimuth_deg) == len(elevation_deg) == len(camera_distances)
    n_views = len(azimuth_deg)
    #camera_distances = torch.full_like(elevation_deg, dis)
    elevation = elevation_deg * math.pi / 180
    azimuth = azimuth_deg * math.pi / 180
    camera_positions = torch.stack(
        [
            camera_distances * torch.cos(elevation) * torch.cos(azimuth),
            camera_distances * torch.cos(elevation) * torch.sin(azimuth),
            camera_distances * torch.sin(elevation),
        ],
        dim=-1,
    )
    center = torch.zeros_like(camera_positions)
    up = torch.as_tensor([0, 0, 1], dtype=torch.float32)[None, :].repeat(n_views, 1)
    lookat = F.normalize(center - camera_positions, dim=-1)
    right = F.normalize(torch.cross(lookat, up), dim=-1)
    up = F.normalize(torch.cross(right, lookat), dim=-1)
    c2w3x4 = torch.cat(
        [torch.stack([right, up, -lookat], dim=-1), camera_positions[:, :, None]],
        dim=-1,
    )
    c2w = torch.cat([c2w3x4, torch.zeros_like(c2w3x4[:, :1])], dim=1)
    c2w[:, 3, 3] = 1.0
    return c2w

def camera_strategy_test_1_to_4_90deg(
        mesh: Dict,
        cond_views: int = 1,
        sup_vies: int = 4,
        **kwargs) -> Dict:
    """
    For sup views: Random elevation and azimuth, fixed distance and close fov.
    :param cond_views: number of conditional views
    :param sup_views: number of supervision views
    :param kwargs: additional arguments
    """
    # Default camera intrinsics
    assert cond_views == 1 and sup_vies == 4
    default_elevation = 0
    default_camera_views = 4
    distance = 4.0
    default_fovy = np.deg2rad(30)
    # default_camera_lens = 50
    # default_camera_sensor_width = 36
    # default_fovy = 2 * np.arctan(default_camera_sensor_width / (2 * default_camera_lens))

    # bbox_size = mesh['v_pos'].max(dim=0)[0] - mesh['v_pos'].min(dim=0)[0]
    # distance = default_camera_lens / default_camera_sensor_width * \
    #            math.sqrt(bbox_size[0] ** 2 + bbox_size[1] ** 2 + bbox_size[2] ** 2)

    all_azimuth_deg = torch.linspace(0, 360.0, default_camera_views + 1)[:default_camera_views] 

    all_elevation_deg = torch.full_like(all_azimuth_deg, default_elevation)
    # all_view_idxs = torch.arange(default_camera_views)

    cond_view_idxs = torch.arange(0, 1)
    sup_view_idxs = torch.arange(0, 4)

    # Get the corresponding azimuth and elevation
    view_idxs = torch.cat([cond_view_idxs, sup_view_idxs])
    azimuth = all_azimuth_deg[view_idxs]
    elevation = all_elevation_deg[view_idxs]
    camera_distances = torch.full_like(elevation, distance)
    c2w = get_c2w(azimuth, elevation, camera_distances)

    fovy = torch.full_like(azimuth, default_fovy)

    return {
        'cond_sup_view_idxs': view_idxs,
        'cond_sup_c2w': c2w,
        'cond_sup_fovy': fovy,
    }

def get_camera_info(mesh, height=512, width=512):
    camera_info = camera_strategy_test_1_to_4_90deg(mesh)

    cond_sup_fovy = camera_info["cond_sup_fovy"]
    cond_sup_c2w = camera_info["cond_sup_c2w"]
    cond_sup_proj_mtx: Float[Tensor, "B 4 4"] = get_projection_matrix(cond_sup_fovy, width / height, 0.1, 1000.0)
    cond_sup_mvp_mtx: Float[Tensor, "B 4 4"] = get_mvp_matrix(cond_sup_c2w, cond_sup_proj_mtx)
    return cond_sup_mvp_mtx[:1], cond_sup_mvp_mtx[1:5]




ctx = NVDiffRasterizerContext('cuda', get_device())
image_height = 512
image_width = 512
uv_height = 1024
uv_width = 1024

output_path = 'outputs/dps/owl/'
os.makedirs(output_path, exist_ok=True)
mesh_file_path = '/home/dingguanqi/codes/3d/TEXGen/assets/meshes/kunkun_pixel_dream_3.obj'
uv_image_path = '/home/dingguanqi/codes/3d/TEXGen/assets/meshes/kunkun_pixel_dream_3.png'

# mesh_file_path = 'assets/models/7d/7d63b577c581444b99f8bc4f92d1b8ed/model.obj'
# uv_image_path = 'assets/models/7d/7d63b577c581444b99f8bc4f92d1b8ed/model.png'

mesh, uv_map = load_mesh_and_uv(
            mesh_file_path,
            uv_image_path,
        )

for key in mesh.keys():
    mesh[key] = mesh[key].to('cuda')

uv_map = uv_map.unsqueeze(0).to('cuda')

# mesh = vertex_transform(mesh)
mvp_mtx_cond, mvp_mtx = get_camera_info(mesh, image_height, image_width)
mvp_mtx_cond = mvp_mtx_cond.unsqueeze(0).to('cuda')
mvp_mtx = mvp_mtx.unsqueeze(0).to('cuda')

mesh = [mesh]
position_map_, mask_map_ = rasterize_batched_geometry_maps(
        ctx, 
        mesh,
        uv_height,
        uv_width
    )
mask_map = rearrange(mask_map_, "B H W C-> B C H W").to(dtype=torch.float32, device='cuda')
position_map = rearrange(position_map_, "B H W C -> B C H W").to(dtype=torch.float32, device='cuda')


background_color = torch.tensor([0., 0., 0.], device='cuda')
rgb_cond = render_batched_meshes(ctx, mesh, uv_map, mvp_mtx, image_height, image_width, background_color)

img_format = [{
    "type": "rgb",
    "img": rearrange(rgb_cond, "B (V1 V2) H W C -> (B V1 H) (V2 W) C", V1=1),
    "kwargs": {"data_format": "HWC"},
}]


save_image_grid(
    f"{output_path}rgb_cond.jpg",
    img_format,
)


cond_image_info = {
            "rgb": rgb_cond,
            "mvp_mtx": mvp_mtx_cond,
        }

baked_texture, baked_weights = bake_image_feature_to_uv(ctx, mesh, cond_image_info, position_map.permute(0, 2, 3, 1))
baked_texture = (2 * baked_texture - 1)


img = (baked_texture * 0.5 + 0.5) * mask_map
flip_img = torch.flip(img, dims=[2])

img_format = [{
    "type": "rgb",
    "img": rearrange(flip_img, "B C H W-> (B H) W C"),
    "kwargs": {"data_format": "HWC"},
}]

save_image_grid(
    f"{output_path}texture.jpg",
    img_format,
)

img = rearrange(img, "B C H W -> B H W C")
pad_img = uv_padding(img.squeeze(0), mask_map.squeeze(0).squeeze(0), iterations=2)
            
render_out = render_batched_meshes(ctx, mesh, pad_img, mvp_mtx, image_height, image_width, background_color)

img_format = [{
    "type": "rgb",
    "img": rearrange(render_out, "B (V1 V2) H W C -> (B V1 H) (V2 W) C", V1=4),
    "kwargs": {"data_format": "HWC"},
}]


save_image_grid(
    f"{output_path}render.jpg",
    img_format,
)

# 生成mask，将非黑色像素设为1，黑色像素设为0
render_mask = (render_out.sum(dim=-1) > 0).float()

img_format = [{
    "type": "grayscale", 
    "img": rearrange(render_mask, "B (V1 V2) H W -> (B V1 H) (V2 W)", V1=4),
    "kwargs": {"data_format": "HW"},
}]

save_image_grid(
    f"{output_path}render_mask.jpg",
    img_format,
)