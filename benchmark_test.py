#!/usr/bin/env python3
"""
CPU 和 GPU 性能测试脚本
"""

import time
import numpy as np
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

def test_cpu():
    """测试 CPU 性能"""
    print("=" * 60)
    print("CPU 性能测试")
    print("=" * 60)
    
    # 获取 CPU 核心数
    cpu_count = multiprocessing.cpu_count()
    print(f"CPU 核心数：{cpu_count}")
    
    # 测试 1: 矩阵乘法 (单线程)
    print("\n[测试 1] 单线程矩阵乘法...")
    size = 2000
    a = np.random.rand(size, size)
    b = np.random.rand(size, size)
    
    start = time.time()
    c = np.dot(a, b)
    end = time.time()
    
    print(f"矩阵大小：{size}x{size}")
    print(f"计算时间：{end - start:.4f} 秒")
    print(f"性能：{(2 * size**3) / (end - start) / 1e9:.2f} GFLOPS")
    
    # 测试 2: 多进程并行计算
    print("\n[测试 2] 多进程并行计算...")
    
    def heavy_computation(x):
        """繁重的计算任务"""
        result = 0
        for i in range(10_000_000):
            result += np.sin(i) * np.cos(i)
        return result
    
    start = time.time()
    with ProcessPoolExecutor(max_workers=cpu_count) as executor:
        results = list(executor.map(heavy_computation, range(cpu_count)))
    end = time.time()
    
    print(f"并行任务数：{cpu_count}")
    print(f"计算时间：{end - start:.4f} 秒")
    print(f"每个任务耗时：{(end - start) / cpu_count:.4f} 秒")
    
    # 测试 3: 素数计算
    print("\n[测试 3] 素数计算测试...")
    
    def is_prime(n):
        if n < 2:
            return False
        for i in range(2, int(np.sqrt(n)) + 1):
            if n % i == 0:
                return False
        return True
    
    start = time.time()
    primes = [n for n in range(2, 100000) if is_prime(n)]
    end = time.time()
    
    print(f"找到 {len(primes)} 个素数 (范围: 2-100000)")
    print(f"计算时间：{end - start:.4f} 秒")


def test_gpu():
    """测试 GPU 性能"""
    print("\n" + "=" * 60)
    print("GPU 性能测试")
    print("=" * 60)
    
    try:
        import torch
        print(f"\nPyTorch 版本：{torch.__version__}")
        
        # 检查 CUDA 是否可用
        if not torch.cuda.is_available():
            print("❌ CUDA 不可用，无法进行 GPU 测试")
            print("请确保已安装:")
            print("  - NVIDIA 显卡驱动")
            print("  - CUDA Toolkit")
            print("  - PyTorch with CUDA support (pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118)")
            return
        
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        
        print(f"✓ GPU 数量：{gpu_count}")
        print(f"✓ GPU 型号：{gpu_name}")
        print(f"✓ CUDA 版本：{torch.version.cuda}")
        
        # 测试 1: GPU 矩阵乘法
        print("\n[测试 1] GPU 矩阵乘法...")
        size = 4000
        a_gpu = torch.rand(size, size, device=device)
        b_gpu = torch.rand(size, size, device=device)
        
        # 预热
        _ = torch.matmul(a_gpu, b_gpu)
        
        start = time.time()
        for _ in range(10):
            c_gpu = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize()
        end = time.time()
        
        avg_time = (end - start) / 10
        print(f"矩阵大小：{size}x{size}")
        print(f"平均计算时间：{avg_time:.4f} 秒")
        print(f"性能：{(2 * size**3) / avg_time / 1e9:.2f} GFLOPS")
        
        # 测试 2: CPU vs GPU 对比
        print("\n[测试 2] CPU vs GPU 性能对比...")
        size = 2000
        a_cpu = torch.rand(size, size)
        b_cpu = torch.rand(size, size)
        a_gpu = torch.rand(size, size, device=device)
        b_gpu = torch.rand(size, size, device=device)
        
        # CPU 测试
        start = time.time()
        for _ in range(10):
            c_cpu = torch.matmul(a_cpu, b_cpu)
        cpu_time = time.time() - start
        
        # GPU 测试
        start = time.time()
        for _ in range(10):
            c_gpu = torch.matmul(a_gpu, b_gpu)
        torch.cuda.synchronize()
        gpu_time = time.time() - start
        
        print(f"矩阵大小：{size}x{size}")
        print(f"CPU 总时间：{cpu_time:.4f} 秒")
        print(f"GPU 总时间：{gpu_time:.4f} 秒")
        print(f"GPU 加速比：{cpu_time / gpu_time:.2f}x")
        
        # 测试 3: 大规模并行计算
        print("\n[测试 3] 大规模并行计算...")
        size = 10_000_000
        data_gpu = torch.rand(size, device=device)
        
        start = time.time()
        result_gpu = torch.sin(data_gpu) * torch.cos(data_gpu) + torch.exp(-data_gpu)
        torch.cuda.synchronize()
        gpu_time = time.time() - start
        
        data_cpu = torch.rand(size)
        start = time.time()
        result_cpu = torch.sin(data_cpu) * torch.cos(data_cpu) + torch.exp(-data_cpu)
        cpu_time = time.time() - start
        
        print(f"数据量：{size:,}")
        print(f"CPU 时间：{cpu_time:.4f} 秒")
        print(f"GPU 时间：{gpu_time:.4f} 秒")
        print(f"GPU 加速比：{cpu_time / gpu_time:.2f}x")
        
        # 显示 GPU 内存使用情况
        print("\n[GPU 内存使用]")
        allocated = torch.cuda.memory_allocated(device) / 1024**2
        reserved = torch.cuda.memory_reserved(device) / 1024**2
        print(f"已分配内存：{allocated:.2f} MB")
        print(f"预留内存：{reserved:.2f} MB")
        
    except ImportError:
        print("❌ 未安装 PyTorch，无法进行 GPU 测试")
        print("安装命令:")
        print("  pip install torch torchvision torchaudio")
        print("\n如需 CUDA 支持:")
        print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")


def main():
    """主函数"""
    print("\n🔍 开始系统性能测试...\n")
    
    # 测试 CPU
    test_cpu()
    
    # 测试 GPU
    test_gpu()
    
    print("\n" + "=" * 60)
    print("测试完成!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
