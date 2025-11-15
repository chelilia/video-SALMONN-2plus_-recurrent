#!/usr/bin/env python3
"""在训练过程中监控 GPU 显存使用情况（后台运行）"""
import subprocess
import time
import sys
from datetime import datetime

def monitor_gpu(interval=2, output_file=None):
    """监控 GPU 显存使用"""
    if output_file:
        f = open(output_file, 'w')
        print(f"监控结果将保存到: {output_file}")
    else:
        f = None
    
    try:
        while True:
            try:
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu', '--format=csv,noheader'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                
                if result.returncode == 0:
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    output = f"[{timestamp}]\n{result.stdout}\n"
                    
                    if f:
                        f.write(output)
                        f.flush()
                    else:
                        print(output, end='')
                else:
                    print(f"错误: {result.stderr}")
                    
            except subprocess.TimeoutExpired:
                print("nvidia-smi 超时")
            except FileNotFoundError:
                print("错误: nvidia-smi 未找到")
                break
            except KeyboardInterrupt:
                print("\n停止监控")
                break
            
            time.sleep(interval)
            
    finally:
        if f:
            f.close()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="监控 GPU 显存使用")
    parser.add_argument("--interval", type=int, default=2, help="监控间隔（秒），默认2秒")
    parser.add_argument("--output", type=str, default=None, help="输出文件路径（可选）")
    
    args = parser.parse_args()
    
    print(f"开始监控 GPU（间隔 {args.interval} 秒）")
    print("按 Ctrl+C 停止")
    print("="*60)
    
    monitor_gpu(args.interval, args.output)

