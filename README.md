# PCB Defect Detection (YOLOv8)

![CI/CD](https://github.com/Bartek7630/pcb-defect-detection-yolo/actions/workflows/ci.yml/badge.svg)

A YOLOv8 detector that finds six types of defects on photos of printed circuit boards, with a public demo, a Docker image and CI/CD.

**[Try the live demo](https://huggingface.co/spaces/Bartek7630/pcb_detection)**

<img width="632" height="735" alt="Demo: detected defects marked on a photo of a circuit board" src="https://github.com/user-attachments/assets/28118bee-6e7e-45e3-85b0-1d46d5726ba0" />

## Results

YOLOv8n, 50 epochs, 640 px, batch 32. Best checkpoint, measured on the validation split:

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.976 | 0.984 | 0.987 | 0.562 |

The gap between mAP50 and mAP50-95 means that the model finds almost every defect, but its boxes are not always tight. Defects are small, so a shift of a few pixels lowers the overlap a lot.

**Classes:** missing hole, mouse bite, open circuit, short, spur, spurious copper.

**Data:** the "PCB Defects" dataset (version 6) exported from Roboflow in YOLOv8 format.

## Architecture

### Current: Hugging Face Spaces, Docker and GitHub Actions

- **Demo:** a Gradio app on Hugging Face Spaces.
- **Docker:** the same app runs in a container (`pcb-defect-detection/huggingface_app/Dockerfile`). The model weights are downloaded from the Space at build time, so they are not stored in this repository.
- **CI/CD:** every push and pull request runs flake8 and a smoke test. A push to `main` that passes also builds the image and publishes it to GitHub Container Registry.

### Archived: AWS

The first version ran on AWS. The code is in `pcb-defect-detection/aws_infrastructure/`.

- **SageMaker** served the model as a real-time endpoint (`ml.m5.large`).
- **API Gateway and Lambda** accepted HTTP requests, decoded Base64 images and passed them to the endpoint.

A SageMaker endpoint is billed around the clock, even without traffic. For a portfolio demo that made no sense, so I moved it to Hugging Face Spaces.

## Run it locally

### Docker

```bash
git clone https://github.com/Bartek7630/pcb-defect-detection-yolo.git
cd pcb-defect-detection-yolo/pcb-defect-detection/huggingface_app
docker build -t pcb-defect-detection .
docker run -p 7860:7860 pcb-defect-detection
```

Then open `http://localhost:7860`.

### Python 3.10

```bash
cd pcb-defect-detection-yolo/pcb-defect-detection/huggingface_app
pip install -r requirements.txt
curl -fL -o best.pt https://huggingface.co/spaces/Bartek7630/pcb_detection/resolve/main/best.pt
python app.py
```

### Tests

```bash
pip install pytest
pytest tests/ -v
```

## Repository structure

```text
pcb-defect-detection/
├── training/train.py          # YOLOv8n training
├── huggingface_app/           # Gradio app, Dockerfile, smoke test
├── aws_infrastructure/        # archived SageMaker deployment and inference code
└── assets/                    # sample image
.github/workflows/ci.yml       # lint, test, build and push the image
```

## Limitations

- The metrics come from the validation split, which was also used to pick the best checkpoint, so they may be slightly optimistic.
- The model has only seen boards from one dataset, so expect lower accuracy on other boards, cameras or lighting.
- The app loads its checkpoint with `weights_only=False`, because Ultralytics checkpoints contain full Python objects. Do this only with files you trust.

## Author

Bartosz Purc, BSc student of Artificial Intelligence at KUL, Lublin. [GitHub](https://github.com/Bartek7630) · [LinkedIn](https://www.linkedin.com/in/bartosz-purc-524752332)
