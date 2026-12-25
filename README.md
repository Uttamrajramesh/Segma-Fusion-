\<div align="center">

\<img src="[https://capsule-render.vercel.app/api?type=waving&color=0:090979,45:4B0082,100:00D4FF&height=230&section=header&text=SEGMAFUSION%20LITE&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=AI-Powered%20Satellite%20Image%20Segmentation&descAlignY=60&descSize=18](https://capsule-render.vercel.app/api?type=waving\&color=0:090979,45:4B0082,100:00D4FF\&height=230\&section=header\&text=SEGMAFUSION%20LITE\&fontSize=48\&fontColor=ffffff\&animation=fadeIn\&fontAlignY=38\&desc=AI-Powered%20Satellite%20Image%20Segmentation\&descAlignY=60\&descSize=18)" width="100%"/>

### Intelligent Satellite Image Analysis Using Deep Learning

Transform satellite imagery into meaningful land-cover information using U-Net architecture.

\<br>

\<img src="[https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge\&logo=python\&logoColor=white)"/> \<img src="[https://img.shields.io/badge/Flask-3.1-black?style=for-the-badge&logo=flask](https://img.shields.io/badge/Flask-3.1-black?style=for-the-badge\&logo=flask)"/> \<img src="[https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge\&logo=tensorflow\&logoColor=white)"/> \<img src="[https://img.shields.io/badge/Architecture-U--Net-8A2BE2?style=for-the-badge](https://img.shields.io/badge/Architecture-U--Net-8A2BE2?style=for-the-badge)"/>

\<br>\<br>

\<a href="[https://github.com/Uttamrajramesh/Segma-Fusion-](https://github.com/Uttamrajramesh/Segma-Fusion-)"> \<img src="[https://img.shields.io/badge/VIEW_PROJECT-GitHub-181717?style=for-the-badge&logo=github](https://img.shields.io/badge/VIEW_PROJECT-GitHub-181717?style=for-the-badge\&logo=github)"/> \</a>

\<br>\<br>

\</div>

---

## 🔷 01. Project Overview

**SegmaFusion Lite** is an AI-powered satellite image segmentation platform developed to identify and classify geographical land-cover regions through Deep Learning.

The system uses a trained U-Net model to perform pixel-level segmentation of satellite imagery.

It provides an interactive web application where users upload satellite images, execute AI-based segmentation and visualize the predicted results.

### Project Highlights

\<table> \<tr> \<td align="center" width="33%"> \<h2>🛰️\</h2> \<b>Satellite Intelligence\</b> \<br>Satellite image analysis \</td> \<td align="center" width="33%"> \<h2>🧠\</h2> \<b>Deep Learning\</b> \<br>U-Net segmentation \</td> \<td align="center" width="33%"> \<h2>📊\</h2> \<b>Visual Analytics\</b> \<br>Land-cover distribution \</td> \</tr> \</table>

---

## 🟣 02. Core Features

| Module                  | Description                                  |
| ----------------------- | -------------------------------------------- |
| 🔐 Authentication       | Secure user registration and login           |
| 📊 Dashboard            | Dataset statistics and analysis history      |
| 🗺️ Dataset Explorer    | Explore DeepGlobe satellite images and masks |
| 🛰️ Image Upload        | Upload satellite images for processing       |
| 🧠 AI Segmentation      | U-Net-based pixel-level prediction           |
| 🎨 Result Visualization | Original image, predicted mask and overlay   |
| 📈 Statistical Analysis | Land-cover pixel distribution                |
| 📱 Responsive Interface | Modern interface for different screen sizes  |

---

## 🔵 03. Land-Cover Classification

The trained model identifies seven land-cover categories.

| Class | Land-Cover Category | Display Colour |
| :---: | ------------------- | -------------- |
|   01  | Urban Land          | 🟦 Cyan        |
|   02  | Agriculture Land    | 🟨 Yellow      |
|   03  | Rangeland           | 🟪 Magenta     |
|   04  | Forest Land         | 🟩 Green       |
|   05  | Water               | 🟦 Blue        |
|   06  | Barren Land         | ⬜ White        |
|   07  | Unknown             | ⬛ Black        |

---

## 🧠 04. System Architecture

```mermaid
flowchart TD
    A(["USER"]) --> B["Flask Web Application"]
    B --> C["Authentication"]
    C --> D["Dashboard"]

    D --> E["Dataset Explorer"]
    D --> F["Satellite Image Upload"]

    F --> G["Image Preprocessing"]
    G --> H["Trained U-Net Model"]
    H --> I["Pixel-Level Segmentation"]

    I --> J["Predicted Mask"]
    J --> K["Overlay Generation"]
    K --> L["Class Distribution"]

    L --> M(["Final Results"])

    style A fill:#4B0082,color:#fff
    style B fill:#191970,color:#fff
    style H fill:#8A2BE2,color:#fff
    style I fill:#0077B6,color:#fff
    style M fill:#008B8B,color:#fff
```

---

## ⚡ 05. Technology Stack

\<div align="center">

| Technology               | Application               |
| ------------------------ | ------------------------- |
| 🐍 Python                | Core Programming          |
| 🌐 Flask                 | Backend Development       |
| 🧠 TensorFlow / Keras    | Deep Learning             |
| 🔬 U-Net                 | Segmentation Architecture |
| 🖼️ OpenCV               | Image Processing          |
| 🔢 NumPy                 | Numerical Computing       |
| 🗄️ SQLite               | Database Management       |
| 🎨 HTML, CSS, JavaScript | Frontend Development      |

\</div>

---

## 📁 06. Project Structure

```text
SegmaFusion/
│
├── Dataset/
│   └── DeepGlobe/
│       ├── train/
│       ├── valid/
│       └── test/
│
├── models/
│   └── segmafusion_unet_weighted_final.keras
│
├── src/
│   ├── predict.py
│   ├── unet_model.py
│   └── train_unet.py
│
├── Website/
│   ├── app.py
│   ├── templates/
│   ├── static/
│   └── uploads/
│
├── .gitignore
├── README.md
├── requirements.txt
└── test_environment.py
```

---

## 🛰️ 07. Dataset Information

**Dataset:** DeepGlobe Land Cover Classification Dataset

The project uses satellite images and their corresponding ground-truth segmentation masks.

| Parameter              | Details               |
| ---------------------- | --------------------- |
| Dataset                | DeepGlobe             |
| Matched Training Pairs | 803                   |
| Satellite Images       | JPG                   |
| Segmentation Masks     | PNG                   |
| Task                   | Semantic Segmentation |

Example:

```text
100694_sat.jpg
100694_mask.png
```

Dataset directory:

```text
Dataset/DeepGlobe/train/
```

---

## 🚀 08. Installation Guide

### Step 1. Clone Repository

```bash
git clone https://github.com/Uttamrajramesh/Segma-Fusion-.git
```

### Step 2. Navigate to Project

```bash
cd Segma-Fusion-
```

### Step 3. Create Virtual Environment

```bash
python -m venv .venv
```

### Step 4. Activate Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6. Add Required Files

Place your trained model here:

```text
models/segmafusion_unet_weighted_final.keras
```

Place your DeepGlobe dataset here:

```text
Dataset/DeepGlobe/train/
```

These large files are excluded from the Git repository.

### Step 7. Start Application

```bash
python Website/app.py
```

### Step 8. Access Website

```text
http://127.0.0.1:5000
```

---

## 🔄 09. Application Workflow

```text
       USER LOGIN
           |
           ▼
       DASHBOARD
           |
           ▼
    IMAGE UPLOAD
           |
           ▼
  IMAGE PREPROCESSING
           |
           ▼
     U-NET MODEL
           |
           ▼
   AI SEGMENTATION
           |
           ▼
    MASK GENERATION
           |
           ▼
  RESULT VISUALIZATION
           |
           ▼
    FINAL OUTPUT
```

---

## 📸 10. Application Preview

\<div align="center">

### Dashboard

\<img src="Website/static/images/dashboard.png" width="90%" alt="Dashboard Preview"/>

### Satellite Image Upload

\<img src="Website/static/images/satellite.png" width="90%" alt="Satellite Upload Preview"/>

### Segmentation Results

\<img src="Website/static/images/results.png" width="90%" alt="Segmentation Results"/>

\</div>

---

## 🔮 11. Future Development

| Planned Feature            | Description                                |
| -------------------------- | ------------------------------------------ |
| Hybrid CNN-Transformer     | Advanced segmentation architecture         |
| Medical Image Segmentation | Extension into medical image analysis      |
| Advanced AI Analysis       | Improved image interpretation              |
| Visualization Improvements | Expanded analytical reporting              |
| Geospatial Intelligence    | Additional satellite analysis capabilities |

---

## 👨‍💻 12. Project Development

\<div align="center">

### SEGMAFUSION LITE

**AI-Powered Satellite Image Segmentation**

Developed using:

Python • Flask • TensorFlow • U-Net

\<br>

\<a href="[https://github.com/Uttamrajramesh/Segma-Fusion-](https://github.com/Uttamrajramesh/Segma-Fusion-)">
\<img src="[https://img.shields.io/badge/EXPLORE_ON_GITHUB-181717?style=for-the-badge&logo=github](https://img.shields.io/badge/EXPLORE_ON_GITHUB-181717?style=for-the-badge\&logo=github)"/>
\</a>

\<br>\<br>

**Engineering Mini Project**

\<img src="[https://capsule-render.vercel.app/api?type=waving&color=0:00D4FF,50:4B0082,100:090979&height=120&section=footer](https://capsule-render.vercel.app/api?type=waving\&color=0:00D4FF,50:4B0082,100:090979\&height=120\&section=footer)" width="100%"/>

\</div>
