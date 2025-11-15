#!/usr/bin/env python3
"""使用代理登录 HuggingFace"""

import os
import socket

def setup_proxy():
    """自动配置代理"""
    proxy_ports = [7897, 7890, 1080, 8080, 10808, 8888]
    
    if os.environ.get('HTTP_PROXY'):
        return
    
    for port in proxy_ports:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(1)
            result = sock.connect_ex(('127.0.0.1', port))
            sock.close()
            if result == 0:
                proxy_url = f"http://127.0.0.1:{port}"
                os.environ['HTTP_PROXY'] = proxy_url
                os.environ['HTTPS_PROXY'] = proxy_url
                os.environ['http_proxy'] = proxy_url
                os.environ['https_proxy'] = proxy_url
                print(f"✓ 已配置代理: {proxy_url}")
                return
        except:
            continue

print("="*60)
print("HuggingFace 登录工具（使用代理）")
print("="*60)

# 设置代理
setup_proxy()

try:
    from huggingface_hub import login, whoami
except ImportError:
    print("错误: 需要安装 huggingface_hub 库")
    print("运行: pip install huggingface_hub")
    exit(1)

# 检查是否已登录
try:
    user_info = whoami()
    print(f"\n✓ 您已经登录为: {user_info.get('name', 'Unknown')}")
    print("Token 位置:", user_info.get('type', 'Unknown'))
    exit(0)
except:
    print("\n未检测到登录信息，开始登录...")

# 登录方式选择
print("\n登录方式:")
print("1. 使用 Token 登录（推荐）")
print("2. 交互式登录（需要浏览器）")
choice = input("请选择 (1/2，默认1): ").strip() or "1"

if choice == "1":
    print("\n获取 Token:")
    print("1. 访问 https://huggingface.co/settings/tokens")
    print("2. 点击 'New token' 创建新 token")
    print("3. 选择 'Read' 权限（下载数据集需要）")
    print("4. 复制生成的 token")
    print()
    token = input("请输入您的 HuggingFace Token: ").strip()
    
    if not token:
        print("错误: Token 不能为空")
        exit(1)
    
    try:
        login(token=token)
        print("\n✓ 登录成功！")
        
        # 验证登录
        user_info = whoami()
        print(f"✓ 用户名: {user_info.get('name', 'Unknown')}")
    except Exception as e:
        print(f"\n✗ 登录失败: {e}")
        print("\n可能的原因:")
        print("1. Token 无效或已过期")
        print("2. 网络连接问题")
        print("3. 代理配置问题")
        exit(1)

else:
    print("\n使用交互式登录...")
    print("注意: 这将在浏览器中打开登录页面")
    try:
        login()
        print("\n✓ 登录成功！")
        
        # 验证登录
        user_info = whoami()
        print(f"✓ 用户名: {user_info.get('name', 'Unknown')}")
    except Exception as e:
        print(f"\n✗ 登录失败: {e}")
        print("\n建议使用 Token 方式登录（选项 1）")
        exit(1)

print("\n" + "="*60)
print("登录完成！现在可以运行下载脚本了:")
print("  python download_finevideo.py")
print("="*60)

