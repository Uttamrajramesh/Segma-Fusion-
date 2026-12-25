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


## ⚡ 04. Technology Stack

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

## 📁 05. Project Structure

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

## 🛰️ 06. Dataset Information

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


## 🔄 07 Application Workflow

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


## 🔮 08. Future Development

| Planned Feature            | Description                                |
| -------------------------- | ------------------------------------------ |
| Hybrid CNN-Transformer     | Advanced segmentation architecture         |
| Medical Image Segmentation | Extension into medical image analysis      |
| Advanced AI Analysis       | Improved image interpretation              |
| Visualization Improvements | Expanded analytical reporting              |
| Geospatial Intelligence    | Additional satellite analysis capabilities |

---

## 👨‍💻 12. Project Development

### SEGMAFUSION LITE

**AI-Powered Satellite Image Segmentation**

Developed using:

Python • Flask • TensorFlow • U-Net


