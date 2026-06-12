FROM rayproject/ray:2.9.3-py311-gpu

WORKDIR /workspace

# Install PyTorch and dependencies at build time (gets cached)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Copy requirements.txt and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV PYTHONPATH=/workspace
ENV RAY_DISABLE_IMPORT_WARNING=1
ENV PIP_INDEX_URL=https://download.pytorch.org/whl/cu118
