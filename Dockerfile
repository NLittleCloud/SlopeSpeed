FROM python:3.14-slim

WORKDIR /app

# Системные библиотеки для scientific/GIS/Qt-зависимостей.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxkbcommon0 \
    libegl1 \
    libfontconfig1 \
    libdbus-1-3 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Проверяем, что основные библиотеки проекта доступны.
CMD ["python", "-c", "import torch, numpy, pandas, pyarrow, scipy, pyproj, rasterio, pyqtgraph, PySide6; print('SlopeSpeedCntrl container OK'); print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"]