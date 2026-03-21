# 🚀 Data & Compute-Efficient Semantic Segmentation for Edge Devices

This repository contains the PyTorch implementation of a 5-branch **BranDeepLabV3** architecture trained with a joint **Active Learning ($U \times D$)** and **EEPrune** strategy. The goal of this research is to minimize both the labeled data requirement and physical inference latency for semantic segmentation on resource-constrained edge devices (e.g., biometrics and robotics).

## 🧠 Architecture Overview
* **Backbone:** Dilated ResNet-50.
* **Multi-Branch Exits:** 5 Early Exits + 1 Final Exit.
* **Lightweight Bottleneck:** Early exits are compressed to 64 channels via a custom `LightweightASPP` module to prevent memory bottlenecks on edge hardware.
* **Training Strategy:** Joint Cross-Entropy and Knowledge Distillation (KD) averaged across all branches.
* **Active Learning Strategy:** Variation of Information (VI) between the deepest early exit and the final exit, combined with Coreset Euclidean distance ($U \times D$).

---

## 📊 1. Hardware Inference Latency
Theoretical GFLOP reduction was validated by measuring physical wall-clock latency (Batch Size = 1) on an NVIDIA GeForce RTX 3090. By halting computation at Exit 1, the model achieves a **530% increase in frame rate** compared to the full network.

| Routing Path | Inference Speed (FPS) | Latency per Image (ms) | Compute Savings |
| :--- | :--- | :--- | :--- |
| **Exit 1** (Lightest) | 479.9 | 2.1 ms | **Maximum** |
| **Exit 5** (Deepest Early) | 175.2 | 5.7 ms | **Moderate** |
| **Final Exit** (Full) | 90.4 | 11.1 ms | **None (Baseline)** |

## 🎯 2. Multi-Branch Accuracy Trade-off
The primary function of Exits 1-5 is high-confidence filtering of redundant background pixels to trigger the EEPrune mechanism, saving compute dynamically. 

| Exit Point | mIoU | Role in Pipeline |
| :--- | :--- | :--- |
| **Exit 1** | 0.0881 | Rapid Background Filter |
| **Exit 2** | 0.1254 | Low-level Feature Extractor |
| **Exit 3** | 0.1023 | Intermediate Extractor |
| **Exit 4** | 0.1754 | High-level Extractor |
| **Exit 5** | 0.1908 | Deepest Filter (Used for VI Scoring) |
| **Final Exit** | **0.6126** | Complex Boundary Segmentation |

## 📈 3. Active Learning Data Efficiency
Using the $U \times D$ scoring mechanism, the model achieved a Final Exit mIoU of **0.6126** using only a small fraction of the total available dataset. The sampling strategy successfully targeted complex foreground classes, maintaining high accuracy on rare objects:
* **Aeroplane:** 0.7762 IoU
* **Cat:** 0.8498 IoU
* **Car:** 0.7797 IoU

![Active Learning Curves](outputs/al_curves.png)

## 👁️ 4. Qualitative Visual Evolution
As the Active Learning cycles progressed, the model successfully learned to suppress chaotic multi-class hallucinations in the background and accurately localize target objects.

*(Left to Right: Original, Ground Truth, Cycle 0 Exit 5, Cycle 4 Exit 5)*

![Segmentation Evolution Grid](outputs/evolution_grid.png)

---

## 🛠️ How to Run
1. **Train the AL Pipeline:** `python main_al_loop.py`
2. **Evaluate Branch Accuracy:** `python evaluate_all_branches.py`
3. **Benchmark Inference FPS:** `python benchmark_fps.py`
4. **Generate Visuals:** `python visualize_evolution.py`