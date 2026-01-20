import torch
import kiui
import numpy as np
import argparse
import os
import sys
import random
from pipeline_imagedream_dps_origin import MVDreamPipeline
from retex_origin.retex import Mesh
from regularization_origin import save_image

#设置随机种子
torch.manual_seed(0)
random.seed(0)

pipe = MVDreamPipeline.from_pretrained(
    "/home/dingguanqi/codes/3d/ImageDream/imagedream-diffusers/mvdream_diffusers/imagedream_ckpts", # local weights
    # "ashawkey/imagedream-ipmv-diffusers", # remote weights
    torch_dtype=torch.float16,
    trust_remote_code=True,
)
pipe = pipe.to("cuda")


parser = argparse.ArgumentParser(description="ImageDream")
parser.add_argument("--image", type=str, default='data/meshes/kunkun.png')
# parser.add_argument("--image", type=str, default='/home/dingguanqi/codes/3d/renderer/data/zero123/e83dc29e69e94ca7954c0b25d52ea3b2/rgba/elev_90-azim_0.png')
parser.add_argument("--prompt", type=str, default="")
args = parser.parse_args()

# output_dir = '/home/dingguanqi/codes/3d/ImageDream/imagedream-diffusers/mvdream_diffusers/data/objaverse/outputs/e83dc29e69e94ca7954c0b25d52ea3b2'
output_dir = 'data/outputs/dps/kunkun'
# if not os.path.exists(output_dir):
#     os.makedirs(output_dir)
#     os.makedirs(os.path.join(output_dir, 'x0_hat'))
azims = [270, 0, 90, 180]
elevs = [0, 0, 0, 0]
distance = 2.5
mesh_file_path = 'data/meshes/kunkun.obj'
uv_image_path = 'data/meshes/kunkun.png'
mesh = Mesh(mesh_file_path, uv_image_path, 256, azims, elevs, output_dir, distance)

rgb, mask = mesh.render(save=True)

mask = mask.unsqueeze(-1).repeat(1, 1, 1, rgb.shape[-1])
white = torch.ones_like(rgb)
rgb = torch.where(mask == 0, white, rgb)
save_image(rgb, os.path.join(output_dir, 'rgb'))
save_image(mask, os.path.join(output_dir, 'mask'))


guides = {
    "rgb": rgb,
    "mask": mask,
    "mesh": mesh
}



# for i in range(5):
input_image = kiui.read_image(args.image, mode='float')
image = pipe(args.prompt, input_image, guides=guides, guidance_scale=5, num_inference_steps=50, elevation=0, dps_scale=0.8)[:4]#.detach().cpu().numpy()


if not os.path.exists(f'{output_dir}/predicted'):
    os.makedirs(f'{output_dir}/predicted')
save_image(image.permute(0, 2, 3, 1), os.path.join(output_dir, 'predicted'))


# grid = np.concatenate(
#     [
#         np.concatenate([image[0], image[2]], axis=0),
#         np.concatenate([image[1], image[3]], axis=0),
#     ],
#     axis=1,
# )
# # 创建predicted文件夹

# kiui.vis.plot_image(grid)
# kiui.write_image(f'{output_dir}/predicted/test_imagedream.jpg', grid)



# for i, img in enumerate(image[:4]):
#     kiui.write_image(f'{output_dir}/predicted/{args.image.split("/")[-1].split(".")[0]}_{i}.png', img)