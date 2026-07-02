# Use the official PyTorch CUDA runtime image
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the API script and chroma database
COPY dgx_rag_api.py .
# Note: You will need to map the chroma_db_storage as a volume when running the container
# e.g., -v /SASTRA-NEW-CLUSTER/users/vcproj/ShavrdGPT/127015_new/Collection_C/chroma_db_storage:/app/chroma_db_storage

# Expose API Port
EXPOSE 8010

# Run the FastAPI server
CMD ["python", "dgx_rag_api.py"]
