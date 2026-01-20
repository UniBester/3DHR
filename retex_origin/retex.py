import os
import torch
import cv2
import math
import numpy as np
from kornia.filters import gaussian_blur2d
from .nvdiffrast_utils import *
from .mesh_utils import *
from .rasterize import NVDiffRasterizerContext
from .feature_baking import bake_image_feature_to_uv, bake_image_feature_to_uv_multi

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
    # camera_positions = torch.stack(
    #     [
    #         camera_distances * torch.cos(elevation) * torch.sin(azimuth),
    #         camera_distances * torch.sin(elevation),
    #         camera_distances * torch.cos(elevation) * torch.cos(azimuth),
    #     ],
    #     dim=-1,
    # )
    # up = torch.as_tensor([0, 1, 0], dtype=torch.float32)[None, :].repeat(n_views, 1)
    camera_positions = torch.stack(
        [
            camera_distances * torch.cos(elevation) * torch.cos(azimuth),
            camera_distances * torch.cos(elevation) * torch.sin(azimuth),
            camera_distances * torch.sin(elevation),
        ],
        dim=-1,
    )
    up = torch.as_tensor([0, 0, 1], dtype=torch.float32)[None, :].repeat(n_views, 1)
    center = torch.zeros_like(camera_positions)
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


def get_camera_info(mesh, azimuth, elevation, height=512, width=512, fov=30.0, distance=4.0):
    default_fovy = np.deg2rad(fov)
    azimuth = torch.tensor(azimuth, dtype=torch.float32)
    elevation = torch.tensor(elevation, dtype=torch.float32)
    camera_distances = torch.full_like(elevation, distance)

    c2w = get_c2w(azimuth, elevation, camera_distances)
    fovy = torch.full_like(azimuth, default_fovy)

    cond_sup_proj_mtx: Float[Tensor, "B 4 4"] = get_projection_matrix(fovy, width / height, 0.1, 1000.0)
    cond_sup_mvp_mtx: Float[Tensor, "B 4 4"] = get_mvp_matrix(c2w, cond_sup_proj_mtx)

    return cond_sup_mvp_mtx


def save_image(imgs, output_path):
    imgs = imgs.detach().cpu().numpy()
    imgs = (imgs.clip(0., max=1.)* 255).astype(np.uint8)
    for i, img in enumerate(imgs):
        if img.shape[-1] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(output_path, f"{i}.png"), img)

class Mesh:
    def __init__(self, mesh_file_path, uv_image_path, img_size, azimuth, elevation, output_path, distance):
        
        self.output_path = output_path
        self.mesh_file_path = mesh_file_path
        self.uv_image_path = uv_image_path
        self.ctx = NVDiffRasterizerContext('cuda', get_device())

        self.image_height = img_size
        self.image_width = img_size
        self.uv_height = 1024
        self.uv_width = 1024

        mesh, uv_map = load_mesh_and_uv(
            self.mesh_file_path,
            self.uv_image_path,
        )
        mesh = vertex_transform(mesh)
        for key in mesh.keys():
            mesh[key] = mesh[key].to('cuda')
        self.mesh = [mesh]
        self.uv_map = uv_map.unsqueeze(0).to('cuda')

        position_map_, mask_map_ = rasterize_batched_geometry_maps(
                self.ctx, 
                self.mesh,
                self.uv_height,
                self.uv_width
            )
        self.mask_map = rearrange(mask_map_, "B H W C-> B C H W").to(dtype=torch.float32, device='cuda')
        self.position_map = rearrange(position_map_, "B H W C -> B C H W").to(dtype=torch.float32, device='cuda')
        self.mvp_mtx = get_camera_info(self.mesh, azimuth, elevation, self.image_height, self.image_width, distance=distance)
        self.mvp_mtx = self.mvp_mtx.unsqueeze(0).to('cuda')
        # self.background_color = torch.tensor([0., 0., 0.], device='cuda')
        # self.background_color = torch.tensor([1., 1., 1.], device='cuda')


    def render(self, save=False):
        background_color = torch.tensor([1., 1., 1.], device='cuda')
        render_out, render_mask = render_batched_meshes(self.ctx, self.mesh, self.uv_map, self.mvp_mtx, self.image_height, self.image_width, background_color)

        render_out = render_out[0]
        render_mask = render_mask[0]
        
        if save:
            os.makedirs(os.path.join(self.output_path, "rgb"), exist_ok=True)
            save_image(render_out, os.path.join(self.output_path, "rgb"))
            # os.makedirs(os.path.join(self.output_path, "mask"), exist_ok=True)
            # save_image(render_mask, os.path.join(self.output_path, "mask"))
            # torch.save(render_mask, os.path.join(self.output_path, "mask", "mask.pt"))
        return render_out, render_mask
    
    def bake_texture(self, cam_ind, rgb_cond, save=False):
        cond_image_info = {
            "rgb": rgb_cond[:, cam_ind].unsqueeze(1),
            "mvp_mtx": self.mvp_mtx[:, cam_ind].unsqueeze(1),
        }
        baked_texture, baked_weights = bake_image_feature_to_uv(self.ctx, self.mesh, cond_image_info, self.position_map.permute(0, 2, 3, 1))
        baked_texture = (2 * baked_texture - 1)
        img = (baked_texture * 0.5 + 0.5) * self.mask_map
        #保存texture需要在H维度flip
        if save:
            flip_img = torch.flip(img, dims=[2])
            os.makedirs(os.path.join(self.output_path, "bake_texture"), exist_ok=True)
            save_image(flip_img, os.path.join(self.output_path, "bake_texture"))


        img = rearrange(img, "B C H W -> B H W C")
        pad_img = uv_padding(img.squeeze(0), self.mask_map.squeeze(0).squeeze(0), iterations=2)
        
        background_color = torch.tensor([0., 0., 0.], device='cuda')
        render_out, render_mask = render_batched_meshes(self.ctx, self.mesh, pad_img, self.mvp_mtx, self.image_height, self.image_width, background_color)
        # 生成mask，将非黑色像素设为1，黑色像素设为0
        render_mask = (render_out.sum(dim=-1) > 0).float()
        
        if save:
            os.makedirs(os.path.join(self.output_path, "bake_render"), exist_ok=True)
            save_image(render_out[0], os.path.join(self.output_path, "bake_render"))
            os.makedirs(os.path.join(self.output_path, "bake_mask"), exist_ok=True)
            save_image(render_mask[0], os.path.join(self.output_path, "bake_mask"))
            torch.save(render_mask[0], os.path.join(self.output_path, "bake_mask", "bake_mask.pt"))

        return render_out, render_mask
    
    def bake_texture_multiview(self, cam_ind, rgb_cond, save=False):
        cond_image_info = {
            "rgb": rgb_cond,
            "mvp_mtx": self.mvp_mtx,
        }
        baked_texture, baked_weights = bake_image_feature_to_uv_multi(self.ctx, self.mesh, cond_image_info, self.position_map.permute(0, 2, 3, 1))
        baked_texture = (2 * baked_texture - 1)
        img = (baked_texture * 0.5 + 0.5)
        masked_img = img * self.mask_map
        #保存texture需要在H维度flip
        # if save:
        #     flip_img = torch.flip(masked_img, dims=[2]).permute(0, 2, 3, 1)
        #     os.makedirs(os.path.join(self.output_path, "texture"), exist_ok=True)
        #     save_image(flip_img, os.path.join(self.output_path, "texture"))


        masked_img = rearrange(masked_img, "B C H W -> B H W C")
        pad_img = uv_padding(masked_img.squeeze(0), self.mask_map.squeeze(0).squeeze(0), iterations=2)

        generated_texture_mask = (pad_img.sum(dim=-1) > 0.3).float()

        # save_image(generated_texture_mask.unsqueeze(-1), os.path.join(self.output_path, "texture_mask"))

        # # 对mask进行高斯模糊以平滑边缘
        # kernel_size = 9  # 可以调整kernel大小来控制平滑程度
        # sigma = 2.0     # 可以调整sigma来控制模糊程度
        # generated_texture_mask = gaussian_blur2d(
        #     generated_texture_mask.unsqueeze(1),
        #     kernel_size=(kernel_size, kernel_size),
        #     sigma=(sigma, sigma)
        # ).squeeze(1)

        
        
        # # 将模糊后的值重新二值化，但保留边缘的平滑过渡
        # generated_texture_mask = (generated_texture_mask > 0.9).float()

        # save_image(generated_texture_mask.unsqueeze(-1), os.path.join(self.output_path, "texture_mask"))
        
        generated_texture_mask = generated_texture_mask.unsqueeze(-1).repeat(1, 1, 1, pad_img.shape[-1])
        pad_img = pad_img*generated_texture_mask+self.uv_map*(1-generated_texture_mask)
        pad_img = self.uv_map

        if save:
            flip_img = torch.flip(pad_img, dims=[1])
            os.makedirs(os.path.join(self.output_path, "texture"), exist_ok=True)
            save_image(flip_img, os.path.join(self.output_path, "texture"))
            flip_mask = torch.flip(generated_texture_mask, dims=[1])
            os.makedirs(os.path.join(self.output_path, "texture_mask"), exist_ok=True)
            save_image(flip_mask, os.path.join(self.output_path, "texture_mask"))
                    
        render_out = render_batched_meshes(self.ctx, self.mesh, pad_img, self.mvp_mtx, self.image_height, self.image_width, self.background_color)
        # 生成mask，将非黑色像素设为1，黑色像素设为0
        render_mask = (render_out.sum(dim=-1) > 0).float()
        
        if save:
            os.makedirs(os.path.join(self.output_path, "render"), exist_ok=True)
            save_image(render_out[0], os.path.join(self.output_path, "render"))
            os.makedirs(os.path.join(self.output_path, "render_mask"), exist_ok=True)
            save_image(render_mask[0], os.path.join(self.output_path, "render_mask"))
            torch.save(render_mask[0], os.path.join(self.output_path, "render_mask", "render_mask.pt"))

        return render_out, render_mask


if __name__ == "__main__":
    output_path = 'data/outputs/dps/owl/render/'
    os.makedirs(output_path, exist_ok=True)
    mesh_file_path = 'data/meshes/owl_pixel_dream_3.obj'
    uv_image_path = 'data/meshes/owl_pixel_dream_3.png'

    azimuth = [0, 90, 180, 270]
    elevation = [0, 0, 0, 0]
    mesh = Mesh(mesh_file_path, uv_image_path, 256, azimuth, elevation, output_path)
    rgb_cond = mesh.render(output_path, save=True)
    mesh.bake_texture(0, rgb_cond, output_path)

# mesh_file_path = 'assets/models/7d/7d63b577c581444b99f8bc4f92d1b8ed/model.obj'
# uv_image_path = 'assets/models/7d/7d63b577c581444b99f8bc4f92d1b8ed/model.png'





# mesh = vertex_transform(mesh)









