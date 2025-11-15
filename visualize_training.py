#!/usr/bin/env python3
"""可视化训练结果"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# 设置字体（优先使用英文避免字体问题）
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

# 读取训练状态
trainer_state_path = Path("result/stage1/trainer_state.json")

print("="*60)
print("Training Results Visualization")
print("="*60)

if not trainer_state_path.exists():
    print(f"错误: 文件不存在: {trainer_state_path}")
    exit(1)

print(f"读取文件: {trainer_state_path}")
with open(trainer_state_path, 'r') as f:
    trainer_state = json.load(f)

log_history = trainer_state.get('log_history', [])
if not log_history:
    print("错误: log_history 为空")
    exit(1)

print(f"Training records: {len(log_history)}")
print(f"Total steps: {trainer_state.get('global_step', 'N/A')}")
print(f"Total epochs: {trainer_state.get('epoch', 'N/A')}")

# 提取数据
steps = []
losses = []
learning_rates = []
grad_norms = []
epochs = []

for entry in log_history:
    if 'step' in entry:
        steps.append(entry['step'])
    if 'loss' in entry:
        losses.append(entry['loss'])
    if 'learning_rate' in entry:
        learning_rates.append(entry['learning_rate'])
    if 'grad_norm' in entry:
        grad_norms.append(entry['grad_norm'])
    if 'epoch' in entry:
        epochs.append(entry['epoch'])

print(f"\nData Statistics:")
print(f"  Loss records: {len(losses)}")
print(f"  Learning rate records: {len(learning_rates)}")
print(f"  Gradient norm records: {len(grad_norms)}")

# 创建图表
fig = plt.figure(figsize=(16, 12))

# 1. Loss 曲线
ax1 = plt.subplot(2, 2, 1)
if losses and steps[:len(losses)]:
    ax1.plot(steps[:len(losses)], losses, 'b-', linewidth=0.5, alpha=0.7, label='Loss')
    # 添加移动平均
    if len(losses) > 100:
        window = min(100, len(losses) // 10)
        moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
        moving_steps = steps[window-1:len(losses)]
        ax1.plot(moving_steps, moving_avg, 'r-', linewidth=2, label=f'Moving Avg (window={window})')
    
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Curve')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 标注初始和最终 loss
    if len(losses) > 0:
        ax1.annotate(f'Start: {losses[0]:.4f}', 
                     xy=(steps[0], losses[0]), 
                     xytext=(10, 10), textcoords='offset points',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5),
                     arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        ax1.annotate(f'Final: {losses[-1]:.4f}', 
                     xy=(steps[len(losses)-1], losses[-1]), 
                     xytext=(10, -20), textcoords='offset points',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='green', alpha=0.5),
                     arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

# 2. Learning Rate 曲线
ax2 = plt.subplot(2, 2, 2)
if learning_rates and steps[:len(learning_rates)]:
    ax2.plot(steps[:len(learning_rates)], learning_rates, 'g-', linewidth=0.5, alpha=0.7)
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Learning Rate')
    ax2.set_title('Learning Rate Schedule')
    ax2.set_yscale('log')  # 使用对数刻度
    ax2.grid(True, alpha=0.3)
    
    if len(learning_rates) > 0:
        ax2.annotate(f'Max: {max(learning_rates):.2e}', 
                     xy=(steps[learning_rates.index(max(learning_rates))], max(learning_rates)),
                     xytext=(10, 10), textcoords='offset points',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='cyan', alpha=0.5))

# 3. Gradient Norm 曲线
ax3 = plt.subplot(2, 2, 3)
if grad_norms and steps[:len(grad_norms)]:
    ax3.plot(steps[:len(grad_norms)], grad_norms, 'm-', linewidth=0.5, alpha=0.7, label='Gradient Norm')
    # 添加移动平均
    if len(grad_norms) > 100:
        window = min(100, len(grad_norms) // 10)
        moving_avg = np.convolve(grad_norms, np.ones(window)/window, mode='valid')
        moving_steps = steps[window-1:len(grad_norms)]
        ax3.plot(moving_steps, moving_avg, 'orange', linewidth=2, label=f'Moving Avg (window={window})')
    
    ax3.set_xlabel('Step')
    ax3.set_ylabel('Gradient Norm')
    ax3.set_title('Gradient Norm')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    if len(grad_norms) > 0:
        ax3.annotate(f'Mean: {np.mean(grad_norms):.4f}', 
                     xy=(steps[len(grad_norms)//2], np.mean(grad_norms)),
                     xytext=(10, 10), textcoords='offset points',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

# 4. Loss vs Epoch
ax4 = plt.subplot(2, 2, 4)
if losses and epochs[:len(losses)]:
    ax4.plot(epochs[:len(losses)], losses, 'b-', linewidth=0.5, alpha=0.7)
    # 添加移动平均
    if len(losses) > 100:
        window = min(100, len(losses) // 10)
        moving_avg = np.convolve(losses, np.ones(window)/window, mode='valid')
        moving_epochs = epochs[window-1:len(losses)]
        ax4.plot(moving_epochs, moving_avg, 'r-', linewidth=2, label='Moving Average')
        ax4.legend()
    
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Loss')
    ax4.set_title('Loss vs Epoch')
    ax4.grid(True, alpha=0.3)

plt.tight_layout()

# 保存图片
output_path = Path("result/stage1/training_visualization.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n✓ Chart saved to: {output_path}")

# Print statistics
print("\n" + "="*60)
print("Training Statistics")
print("="*60)
if losses:
    print(f"Loss:")
    print(f"  Initial: {losses[0]:.6f}")
    print(f"  Final: {losses[-1]:.6f}")
    print(f"  Minimum: {min(losses):.6f} (Step {steps[losses.index(min(losses))]})")
    print(f"  Mean: {np.mean(losses):.6f}")
    print(f"  Reduction: {losses[0] - losses[-1]:.6f} ({((losses[0] - losses[-1]) / losses[0] * 100):.2f}%)")

if learning_rates:
    print(f"\nLearning Rate:")
    print(f"  Maximum: {max(learning_rates):.2e}")
    print(f"  Final: {learning_rates[-1]:.2e}")
    print(f"  Mean: {np.mean(learning_rates):.2e}")

if grad_norms:
    print(f"\nGradient Norm:")
    print(f"  Maximum: {max(grad_norms):.4f}")
    print(f"  Minimum: {min(grad_norms):.4f}")
    print(f"  Mean: {np.mean(grad_norms):.4f}")

print(f"\nTraining Progress:")
print(f"  Total steps: {trainer_state.get('global_step', 'N/A')}")
print(f"  Total epochs: {trainer_state.get('epoch', 'N/A')}")
print(f"  Batch size: {trainer_state.get('train_batch_size', 'N/A')}")

# plt.show()  # 注释掉，因为使用非交互式后端
print("\nVisualization complete!")

