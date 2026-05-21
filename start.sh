#!/bin/bash

echo "🔬 光刻机时序数据分析系统"
echo "=========================="

echo ""
echo "📦 检查并安装后端依赖..."
cd backend

if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install -q -r requirements.txt

echo ""
echo "🚀 启动后端服务 (http://localhost:8000)..."
python main.py
