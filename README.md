AURA
AI Unified Radiology Assistant

Designed as an interpretable clinical decision-support tool that prioritizes transparency through visual explanations and structured diagnostic reporting.

## Features

- Multi-label chest X-ray disease classification
- Automated clinical report generation
- Explainable AI using Grad-CAM visualizations
- Structured JSON prediction export
- Modular PyTorch architecture
- Configurable training and inference pipeline

                 Chest X-ray
                      │
                      ▼
           Image Preprocessing
                      │
                      ▼
          DenseNet121 Classifier
               ┌──────────────┐
               │              │
               ▼              ▼
      Disease Predictions   Grad-CAM
               │              │
               └──────┬───────┘
                      ▼
            Clinical AI Report
                      │
                      ▼
                 JSON Export