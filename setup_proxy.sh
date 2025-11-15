#!/bin/bash
# 配置代理环境变量（用于当前会话）

echo "配置代理环境变量..."

# Clash 默认端口（根据检测到的端口调整）
PROXY_PORT=7897
PROXY_URL="http://127.0.0.1:${PROXY_PORT}"

# 设置代理环境变量
export HTTP_PROXY="${PROXY_URL}"
export HTTPS_PROXY="${PROXY_URL}"
export http_proxy="${PROXY_URL}"
export https_proxy="${PROXY_URL}"

echo "✓ 已设置代理: ${PROXY_URL}"
echo ""
echo "当前代理设置:"
echo "  HTTP_PROXY=${HTTP_PROXY}"
echo "  HTTPS_PROXY=${HTTPS_PROXY}"
echo ""
echo "测试连接..."
python3 -c "
import os
import requests
proxies = {
    'http': os.environ.get('HTTP_PROXY'),
    'https': os.environ.get('HTTPS_PROXY')
}
try:
    r = requests.get('https://www.google.com', timeout=5, proxies=proxies)
    print('✓ 代理连接正常')
except Exception as e:
    print(f'✗ 代理连接失败: {e}')
" 2>/dev/null || echo "需要安装 requests: pip install requests"

echo ""
echo "提示: 这些设置只在当前终端会话有效"
echo "要永久设置，请将以下内容添加到 ~/.bashrc:"
echo "export HTTP_PROXY=${PROXY_URL}"
echo "export HTTPS_PROXY=${PROXY_URL}"

