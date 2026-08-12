# Automated PCB Defect Detection System (YOLOv8)

![CI/CD](https://github.com/Bartek7630/pcb-defect-detection-yolo/actions/workflows/ci.yml/badge.svg)

## Project Overview
This project implements a computer vision pipeline for automated quality control in electronics manufacturing. Utilizing a fine-tuned **YOLOv8** model, the system detects various anomalies on Printed Circuit Boards in real-time, such as short circuits, missing holes, and mouse bites. 

**Live Interactive Demo:** [Click here to test the model](https://huggingface.co/spaces/Bartek7630/pcb_detection)

## Architecture & Deployment Strategy

### Phase 1: AWS Production Infrastructure (Archived)
Initially, the system was designed for enterprise-grade scalability using Amazon Web Services.
* **SageMaker:** The model was deployed as a real-time inference endpoint (`ml.m5.large`).
* **API Gateway & Lambda:** Serverless layers were configured to securely handle external REST HTTP requests, decode Base64 images, and route payloads to the SageMaker endpoint.
* *(Deployment scripts and custom inference code for AWS can be found in the `aws_infrastructure/` directory).*

### Phase 2: FinOps & Serverless Migration (Current)
To optimize costs for continuous portfolio demonstration (avoiding 24/7 SageMaker instance charges), the live architecture was migrated to a zero-cost, serverless environment:
* **Hugging Face Spaces:** Dynamic hardware allocation with Gradio interface.
* **PyTorch Environment Handling:** Implemented dynamic monkey-patching of the `torch.load` mechanism during initialization to bypass restrictive `weights_only` unpickling blockers in strict cloud environments.

### Phase 3: Containerization & CI/CD (Current)
To make the app reproducible outside Hugging Face's managed environment and bring the repo in line with production ML engineering practices:
* **Docker:** The Gradio app is containerized (`pcb-defect-detection/huggingface_app/Dockerfile`). Model weights are deliberately not committed to git - they're fetched from the Hugging Face Space at build time, keeping the repo lean and the image reproducible from a clean checkout.
* **GitHub Actions CI/CD:** Every push/PR runs linting and a unit test suite (`.github/workflows/ci.yml`). On every push to `main` that passes, a Docker image is automatically built and published to GitHub Container Registry (GHCR) - no manual build/push step required.

## Tech Stack
* **Deep Learning:** PyTorch, Ultralytics YOLOv8
* **Cloud (AWS):** SageMaker, S3, API Gateway, AWS Lambda
* **Deployment:** Hugging Face Spaces, Gradio
* **MLOps:** Docker, GitHub Actions (CI/CD), GitHub Container Registry
* **Languages:** Python 3.10+

## How to Run Locally

### Option A: Docker (recommended - matches CI/production exactly)
```bash
cd pcb-defect-detection/huggingface_app
docker build -t pcb-defect-detection .
docker run -p 7860:7860 pcb-defect-detection
```
Then open `http://localhost:7860`.

### Option B: Plain Python
1. Clone the repository: `git clone https://github.com/Bartek7630/pcb-defect-detection-yolo.git`
2. `cd pcb-defect-detection-yolo/pcb-defect-detection/huggingface_app`
3. Install dependencies: `pip install -r requirements.txt`
4. Place a trained `best.pt` in this folder (see Phase 3 above - not committed to git)
5. Run the Gradio interface: `python app.py`

## Running Tests
```bash
cd pcb-defect-detection/huggingface_app
pip install pytest
pytest tests/ -v
```


<img width="632" height="735" alt="Zrzut ekranu 2026-07-11 134544" src="https://github.com/user-attachments/assets/28118bee-6e7e-45e3-85b0-1d46d5726ba0" />
