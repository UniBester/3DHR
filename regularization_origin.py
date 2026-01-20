import torch
import cv2
import os
import numpy as np

def save_image(imgs, output_path):
    os.makedirs(output_path, exist_ok=True)
    imgs = imgs.detach().cpu().numpy()
    imgs = (imgs.clip(0., max=1.)* 255).astype(np.uint8)
    for i, img in enumerate(imgs):
        if img.shape[-1] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.imwrite(os.path.join(output_path, f"{i}.jpg"), img)

def homo_reg(latents, latents0_images, guides):
        mesh = guides['mesh']
        generated_images = latents0_images.detach().clone()
        generated_images = generated_images.to(torch.float32).permute(0, 2, 3, 1)
        generated_images = generated_images.clamp(0, 1)
        black_masks = (generated_images.sum(dim=-1)<2.6).float().unsqueeze(-1).repeat(1, 1, 1, generated_images.shape[-1])
        generated_images = generated_images*black_masks
        save_image(generated_images, os.path.join(mesh.output_path, 'homo'))

        #generated_images变成512*512
        guide_images = []
        guide_masks = []
        for i in range(generated_images.shape[0]):
                texture, mask = mesh.bake_texture(i, generated_images.unsqueeze(0), save=True)
                guide_images.append(texture[0][(i+1)%generated_images.shape[0]])
                guide_masks.append(mask[0][(i+1)%generated_images.shape[0]])
        
        guide_images.insert(0, guide_images[-1])
        guide_masks.insert(0, guide_masks[-1])
        guide_images = guide_images[:-1]
        guide_masks = guide_masks[:-1]

        guide_images = torch.stack(guide_images, dim=0).permute(0, 3, 1, 2)
        guide_masks = torch.stack(guide_masks, dim=0).float().unsqueeze(1).repeat(1, guide_images.shape[1], 1, 1)

        # white = torch.ones_like(guide_images)
        # guide_images = torch.where(guide_masks == 0, white, guide_images)

        # render_masks = guides['mask'].permute(0, 3, 1, 2).to(latents.device)
        # #提取guide_images中白色的像素生成mask
        # guide_masks = (guide_images.permute(0, 2, 3, 1).sum(dim=-1)<3).float().unsqueeze(1).repeat(1, guide_images.shape[1], 1, 1)
        
        # # 将guide_masks和render_masks相乘
        # guide_masks = guide_masks*render_masks

        os.makedirs(os.path.join(mesh.output_path, 'homo'), exist_ok=True)
        save_image(guide_images.permute(0, 2, 3, 1), os.path.join(mesh.output_path, 'homo'))
        os.makedirs(os.path.join(mesh.output_path, 'homo_mask'), exist_ok=True)
        save_image(guide_masks.permute(0, 2, 3, 1), os.path.join(mesh.output_path, 'homo_mask'))


        # 如果需要扩展 mask 维度以匹配图像通道数
        difference = guide_images.to(latents0_images.device) - latents0_images
        difference = difference*guide_masks.to(latents0_images.device)
        norm = torch.linalg.norm(difference)
        # norm_grad = torch.autograd.grad(outputs=norm, inputs=latents)[0]
        return norm



def mask_reg(latents, latents0_images, guides):
# 创建guide_images,初始化为latents0_images的值
        # guide_images = latents0_images.detach().clone()
        guide_images = guides['rgb'].permute(0, 3, 1, 2).to(latents.device)
        
        # 将guides转换为tensor并移至正确设备
        masks = guides['mask'] #B H W
        masks = masks.permute(0, 3, 1, 2).to(latents.device)

        # 扩展masks维度以匹配图像通道数
        # masks = masks.unsqueeze(1).repeat(1, guide_images.shape[1], 1, 1)
        
        # 创建全白色图像
        white = torch.ones_like(guide_images)
        
        # 根据mask混合白色和latents0_images
        # mask为0的地方使用白色,为1的地方保持latents0_images
        # guide_images = torch.where(masks == 0, white, guide_images)

        # mask的背景为1
        # 将mask的背景变为1
        masks = torch.where(masks == 0, torch.ones_like(masks), torch.zeros_like(masks))

        os.makedirs(os.path.join(guides['mesh'].output_path, 'mask'), exist_ok=True)
        save_image(masks.to(torch.float32).permute(0, 2, 3, 1), os.path.join(guides['mesh'].output_path, 'mask'))
        # save_image(guide_images.to(torch.float32).permute(0, 2, 3, 1), os.path.join(guides['mesh'].output_path, 'mask_image'))


        # 计算difference
        # difference = guide_images - latents0_images
        difference = (white - latents0_images)*masks

        norm = torch.linalg.norm(difference)
        # norm_grad = torch.autograd.grad(outputs=norm, inputs=latents)[0]

        return norm

def low_freq_reg(latents, latents0_images, guides, threshold=0.1):
        masks = guides['mask'] #B H W
        masks = masks.permute(0, 3, 1, 2).to(latents.device)
        guide_images = guides['rgb']
        guide_images = guide_images.permute(0, 3, 1, 2).to(latents.device)
        latents0_images_lowfreq = low_frequency_filter(latents0_images.to(torch.float32)*255, threshold)

        # save_image(guide_images.to(torch.float32).permute(0, 2, 3, 1), os.path.join(guides['mesh'].output_path, 'low_freq'))

        # save_image(latents0_images.to(torch.float32).permute(0, 2, 3, 1), os.path.join(guides['mesh'].output_path, 'low_freq1'))

        guide_images_lowfreq = low_frequency_filter(guide_images*255, threshold)

        os.makedirs(os.path.join(guides['mesh'].output_path, 'low_freq'), exist_ok=True)
        save_image(guide_images_lowfreq.permute(0, 2, 3, 1)/255, os.path.join(guides['mesh'].output_path, 'low_freq'))

        # save_image(latents0_images_lowfreq.permute(0, 2, 3, 1)/255, os.path.join(guides['mesh'].output_path, 'low_freq'))


        difference = (latents0_images_lowfreq - guide_images_lowfreq)*masks/255
        norm = torch.linalg.norm(difference)
        # norm_grad = torch.autograd.grad(outputs=norm, inputs=latents)[0]

        return norm


def low_frequency_filter(image, cutoff):
    """
    提取图像的低频部分。

    :param image: 输入图像，形状为 (N, C, H, W)，其中 N 是批量大小,C 是通道数,H 和 W 是图像的高宽。
    :param cutoff: 截止频率，范围为 0 到 0.5,决定保留多少低频部分。
    :return: 提取低频部分后的图像，支持反向传播。
    """
    # 确保输入为复数格式
    img_fft = torch.fft.fft2(image, dim=(-2, -1))  # 对最后两个维度（H, W）进行傅里叶变换
    img_fft_shifted = torch.fft.fftshift(img_fft, dim=(-2, -1))  # 将低频移动到中心

    # 构造低频掩码
    N, C, H, W = image.shape
    x = torch.linspace(-0.5, 0.5, steps=W, device=image.device)
    y = torch.linspace(-0.5, 0.5, steps=H, device=image.device)
    X, Y = torch.meshgrid(x, y, indexing="ij")
    radius = torch.sqrt(X**2 + Y**2)
    mask = (radius <= cutoff).float()  # 低频掩码

    # 应用掩码并逆变换
    filtered_fft = img_fft_shifted * mask.unsqueeze(0).unsqueeze(0)
    filtered_fft = torch.fft.ifftshift(filtered_fft, dim=(-2, -1))
    filtered_image = torch.fft.ifft2(filtered_fft, dim=(-2, -1)).real

    return filtered_image