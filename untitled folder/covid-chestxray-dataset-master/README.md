# Chest X-Ray AI Analyzer: Explainable Deep Learning for Medical Imaging

## Overview

This project presents an end-to-end AI system for classifying chest X-ray images into three categories:

* Normal
* Viral Pneumonia
* COVID-19

The system combines deep learning with explainability and reasoning:

* A convolutional neural network (ResNet18) for classification
* Class Activation Mapping (CAM) for visual explanation
* LLM-style structured explanations for interpretability
* An interactive GUI built with Gradio

---

## Features

* Image classification using transfer learning (ResNet18)
* Visual explanation using CAM heatmaps
* Text-based reasoning aligned with predictions
* Drag-and-drop interface for user interaction

---

## Project Structure

```
final_project/
│
├── notebook.ipynb        # Main development notebook (training + evaluation)
├── app.py                # Gradio application for interactive demo
├── README.md             # Project documentation
├── requirements.txt      # Dependencies
```

---

## How to Run

### 1. Install Dependencies

```
pip install -r requirements.txt
```

### 2. Run Notebook 

```
jupyter notebook notebook.ipynb
```

### 3. Run Interactive App

```
python app.py
```

---

## Methodology

### 1. Model

* Pretrained ResNet18 (transfer learning)
* Final layer modified for 3-class classification
* Backbone optionally frozen for stability

### 2. Explainability

* Class Activation Mapping (CAM)
* Highlights regions influencing model decisions

### 3. Reasoning Layer

* Rule-based LLM-style explanations
* Connects prediction to medical interpretation

---

## Results & Observations

* The model successfully learns basic distinctions between classes
* Some bias toward the "normal" class was observed
* CAM visualizations highlight relevant lung regions
* Performance varies across classes, indicating challenges in medical imaging tasks

---

## Limitations

* Limited dataset size
* Class imbalance effects
* Not suitable for real medical diagnosis
* Simplified explanation system (no external LLM API)

---

## Disclaimer

⚠️ This project is for educational purposes only and is NOT a medical diagnostic tool.

---

## Notes

* Dataset is not included
* Model weights are not included
* Code is provided for reference and reproducibility

---

## Conclusion

This project demonstrates an end-to-end AI system integrating:

* Deep learning
* Explainable AI
* Human-interpretable reasoning
* Interactive interface

It highlights both the potential and limitations of AI in healthcare applications.
