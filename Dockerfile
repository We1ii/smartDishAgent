# 智能菜谱 Agent 容器镜像
# 构建: docker build -t smartdish .
# 运行: docker compose up -d   （推荐，带数据卷和 .env 注入）
FROM python:3.12-slim

WORKDIR /app

# 先装依赖（利用 Docker 层缓存：requirements 不变就不重装）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再拷代码（.dockerignore 排除了 .env / .git / 日志 / 数据库）
COPY . .

# 首次启动需要写 data/ 和 logs/（compose 里挂载宿主目录）
RUN mkdir -p data logs

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)"

# headless：容器里不尝试开浏览器；address 0.0.0.0 允许宿主访问
CMD ["streamlit", "run", "app.py", \
     "--server.headless=true", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--browser.gatherUsageStats=false"]
