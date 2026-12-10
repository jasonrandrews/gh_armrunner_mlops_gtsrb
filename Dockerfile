# Use the same Arm PyTorch image as the training and testing workflows
FROM armlimited/pytorch-arm-neoverse:r26.10-torch-2.15.0.dev20261001

# Set the working directory
WORKDIR /app

# Copy the necessary files
COPY models/traffic_sign_net.pth /app/models/traffic_sign_net.pth
COPY scripts/ /app/scripts/
COPY test-img.png /app/

# Install any additional dependencies
RUN python -m pip install --no-cache-dir fastapi uvicorn python-multipart

# Expose the port the app will run on
EXPOSE 8000

# Specify the command to run the model server
CMD ["uvicorn", "scripts.serve_model:app", "--host", "0.0.0.0", "--port", "8000"]
