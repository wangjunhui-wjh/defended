import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import os
import sys
import numpy as np

# 导入核心模块
sys.path.append(os.getcwd())
from core.proxy_models import get_heterogeneous_proxy_ensemble
from core.defense import AntiInterferenceDefense
from core.diff_aug import DiffJPEG, DiffBlur

def calculate_psnr(img1, img2):
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return 100
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse))

def run_robustness_experiment():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 1. 初始化代理模型和防御器
    proxies = get_heterogeneous_proxy_ensemble(device)
    defense = AntiInterferenceDefense(proxies, device)

    # 2. 创建模拟输入 (代表 VGGFace2 数据集中的一张图)
    # 在实际运行中，用户可以替换为真实的图片路径
    dummy_input = torch.rand(1, 3, 512, 512).to(device)
    
    # 3. 生成防御图像 (专利方法)
    print("Generating defensive perturbation...")
    adv_image = defense.generate_perturbation(dummy_input, steps=30)
    
    # 4. 模拟真实干扰 (JPEG 质量 50)
    print("Simulating real-world interference (JPEG Q=50, Blur)...")
    jpeg_sim = DiffJPEG(quality=50).to(device)
    blur_sim = DiffBlur(kernel_size=5, sigma=1.5).to(device)
    
    interfered_adv = jpeg_sim(blur_sim(adv_image))
    
    # 5. 评估防御有效性 (ISM 得分模拟)
    # 实际应使用 ArcFace 提取特征并计算余弦相似度
    with torch.no_grad():
        feat_orig = proxies[0](dummy_input)
        feat_adv_interfered = proxies[0](interfered_adv)
        ism_score = F.cosine_similarity(feat_orig.flatten(1), feat_adv_interfered.flatten(1)).mean().item()
    
    # 6. 评估隐蔽性 (PSNR)
    psnr_val = calculate_psnr(dummy_input, adv_image).item()

    print("\n" + "="*30)
    print("Experiment 1 Result (Simulation)")
    print(f"PSNR (Invisibility): {psnr_val:.2f} dB (Target > 30dB)")
    print(f"ISM Score (After Attack/Interference): {ism_score:.4f} (Target < 0.2)")
    print("="*30)

    # 保存结果
    from torchvision.utils import save_image
    save_image(adv_image, 'results/defended_sample.png')
    save_image(interfered_adv, 'results/interfered_sample.png')
    print("Results saved to results/ directory.")

if __name__ == "__main__":
    run_robustness_experiment()
