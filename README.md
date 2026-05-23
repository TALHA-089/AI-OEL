# Multi-Model Agricultural Intelligence System 🌾

**Developer:** Talha Naveed  
**Course:** Artificial Intelligence (BSE-6) | Bahria University  
**Project Type:** Open-Ended Lab (OEL)

## 📌 Abstract
This repository contains a unified Smart Agriculture Decision Support System. It synthesizes heterogeneous agricultural data into actionable intelligence by combining classification, clustering, and regression paradigms into a single, cohesive software architecture.

## 🏗️ System Architecture
The pipeline adheres to a strict separation of concerns:
- **Data Layer:** Preprocesses public dataset telemetry (missing value imputation, standard scaling, categorical encoding).
- **Algorithmic Core:** - `Decision Tree Classifier`: Crop recommendation.
  - `K-Means Clustering`: Soil profile segmentation.
  - `Linear Regression`: Quantitative crop yield prediction.
- **Presentation Layer:** A unified Tkinter Graphical User Interface (GUI) binding the serialized models and embedding `matplotlib` diagnostics.

## ⚙️ Installation & Execution

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/TALHA-089/AI-OEL.git](https://github.com/TALHA-089/AI-OEL.git)
   cd repository