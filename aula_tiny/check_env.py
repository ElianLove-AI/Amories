import torch

print("PyTorch 版本:", torch.__version__)
print("CUDA 是否可用:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("当前显卡:", torch.cuda.get_device_name(0))
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"可用显存: {vram_gb:.1f} GB")

    # 做一个简单的张量矩阵乘法测试显卡计算
    x = torch.randn((1024, 1024), device="cuda")
    y = torch.matmul(x, x)
    print("RTX 4060 张量计算测试通过，结果维度:", y.shape)
