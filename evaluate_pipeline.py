"""
YOLO Phone Detection Model Evaluator
====================================
So sánh trực tiếp model best.pt và best.onnx trên tập dataset có ground truth YOLO.

Outputs:
1. Grouped Bar Chart: Precision, Recall, F1 cho mỗi model.
2. Confusion Matrix (side-by-side)
3. Latency & FPS profiling.

Usage:
    python evaluate_pipeline.py --data phone_manual_label --models best.pt best.onnx
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from inference.phone_detector import PhoneDetector

# ─────────────────────────────────────────────────────
# Utils
# ─────────────────────────────────────────────────────
def compute_iou(boxA, boxB):
    """Tính Intersection over Union (IoU) giữa 2 bounding boxes (x1,y1,x2,y2)."""
    if boxA is None or boxB is None:
        return 0.0
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return 0.0

    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

def load_yolo_labels(txt_path, img_w, img_h):
    """Load YOLO labels (.txt) và convert sang tọa độ pixel (x1, y1, x2, y2)."""
    boxes = []
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # class_id = int(parts[0])
                    x_c, y_c, w, h = map(float, parts[1:5])
                    x1 = int((x_c - w / 2) * img_w)
                    y1 = int((y_c - h / 2) * img_h)
                    x2 = int((x_c + w / 2) * img_w)
                    y2 = int((y_c + h / 2) * img_h)
                    boxes.append((x1, y1, x2, y2))
    return boxes

# ─────────────────────────────────────────────────────
# Evaluator Logic
# ─────────────────────────────────────────────────────
class YoloEvaluator:
    def __init__(self, data_dir: str, iou_threshold: float = 0.5):
        self.data_dir = Path(data_dir)
        self.img_dir = self.data_dir / "images"
        self.lbl_dir = self.data_dir / "labels"
        self.iou_threshold = iou_threshold

        # Load list of images
        self.image_files = sorted([
            f for f in self.img_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])
        if not self.image_files:
            print(f"[ERROR] Không tìm thấy ảnh trong '{self.img_dir}'")
            return

        print(f"[INFO] Load dataset: {len(self.image_files)} ảnh.")

    def evaluate_model(self, model_path: str):
        print(f"\n{'='*50}")
        print(f"[INFO] Đánh giá model: {model_path}")
        print(f"{'='*50}")

        detector = PhoneDetector(model_path=model_path, conf_threshold=0.5)

        tp = 0  # True Positive
        fp = 0  # False Positive
        fn = 0  # False Negative
        tn = 0  # True Negative
        latencies = []

        # Tắt caching batch, chạy frame by frame
        for img_path in self.image_files:
            lbl_path = self.lbl_dir / (img_path.stem + ".txt")

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            gt_boxes = load_yolo_labels(lbl_path, w, h)

            t_start = time.perf_counter()
            pred = detector.detect(img)
            t_ms = (time.perf_counter() - t_start) * 1000
            latencies.append(t_ms)

            pred_box = pred.get("bbox")
            has_gt = len(gt_boxes) > 0

            if pred_box is not None:
                # Model predict YES
                if has_gt:
                    ious = [compute_iou(pred_box, gt) for gt in gt_boxes]
                    max_iou = max(ious) if ious else 0
                    if max_iou >= self.iou_threshold:
                        tp += 1
                        fn += (len(gt_boxes) - 1)  # Missed other phones if multiple gt
                    else:
                        fp += 1
                        fn += len(gt_boxes) # Missed all GTs because bounding box was way off
                else:
                    fp += 1
            else:
                # Model predict NO
                if has_gt:
                    fn += len(gt_boxes)
                else:
                    tn += 1

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            "name": Path(model_path).name,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "latencies": latencies,
            "avg_latency": np.mean(latencies) if latencies else 0.0,
            "avg_fps": 1000.0 / np.mean(latencies) if latencies else 0.0
        }

# ─────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────
class MetricPlotter:
    def __init__(self, output_dir: str):
        self.out_dir = Path(output_dir)
        self.out_dir.mkdir(exist_ok=True)

        plt.rcParams.update({
            "figure.facecolor": "#1a1a2e",
            "axes.facecolor": "#16213e",
            "axes.edgecolor": "#e94560",
            "axes.labelcolor": "#eee",
            "text.color": "#eee",
            "xtick.color": "#ccc",
            "ytick.color": "#ccc",
            "grid.color": "#333",
        })

    def plot_group_bar_metrics(self, results: list):
        names = [r["name"] for r in results]
        p_vals = [r["precision"] for r in results]
        r_vals = [r["recall"] for r in results]
        f1_vals = [r["f1"] for r in results]

        x = np.arange(len(names))
        width = 0.25

        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.bar(x - width, p_vals, width, label='Precision', color='#3498db', edgecolor='#fff')
        bars2 = ax.bar(x, r_vals, width, label='Recall', color='#2ecc71', edgecolor='#fff')
        bars3 = ax.bar(x + width, f1_vals, width, label='F1 Score', color='#e94560', edgecolor='#fff')

        ax.set_title("Performance Comparison (IoU 0.5)", fontsize=14, fontweight='bold')
        ax.set_ylabel("Score")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=12)
        ax.set_ylim(0, 1.15)
        ax.legend(loc='upper right')
        ax.grid(axis='y', alpha=0.3)

        for bars in (bars1, bars2, bars3):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.3f}",
                            ha='center', va='bottom', fontsize=10, color='#fff')

        path = self.out_dir / "chart1_metrics.png"
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[SAVED] {path}")

    def plot_confusion_matrices(self, results: list):
        fig, axes = plt.subplots(1, len(results), figsize=(14, 6))
        if len(results) == 1:
            axes = [axes]

        labels = ["Background", "Phone"]

        for ax, res in zip(axes, results):
            # Matrix: [ [TN, FP], [FN, TP] ]
            cm = np.array([
                [res["tn"], res["fp"]],
                [res["fn"], res["tp"]]
            ])
            sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd", ax=ax,
                        xticklabels=labels, yticklabels=labels,
                        linewidths=0.5, linecolor="#333", cbar=False)
            ax.set_title(f"Confusion Matrix: {res['name']}", fontsize=13, fontweight='bold')
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Ground Truth")

        path = self.out_dir / "chart2_confusion_matrices.png"
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[SAVED] {path}")

    def plot_latency_comparison(self, results: list):
        fig, (ax_box, ax_text) = plt.subplots(1, 2, figsize=(14, 6))

        # Boxplot cho phân bổ latency
        labels = [r["name"] for r in results]
        data = [r["latencies"] for r in results]

        bplot = ax_box.boxplot(data, vert=True, patch_artist=True, labels=labels)
        colors = ['#3498db', '#e94560']
        for patch, color in zip(bplot['boxes'], colors[:len(data)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax_box.set_title("Latency Distribution (ms / frame)", fontsize=13, fontweight='bold')
        ax_box.set_ylabel("Latency (ms)")
        ax_box.grid(alpha=0.3)

        # In summary Text
        stats_lines = [
            f"{'Model':>15} | {'Avg Latency':>12} | {'Avg FPS':>8}"
        ]
        stats_lines.append("-" * 42)
        for r in results:
            stats_lines.append(f"{r['name']:>15} | {r['avg_latency']:>9.2f} ms | {r['avg_fps']:>8.1f}")

        text = "\n".join(stats_lines)

        ax_text.text(0.5, 0.5, text, transform=ax_text.transAxes,
                     fontsize=14, fontfamily="monospace", color="#2ecc71",
                     ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=1", facecolor="#0f3460", edgecolor="#e94560"))
        ax_text.axis("off")
        ax_text.set_title("Performance Summary", fontsize=13, fontweight='bold')

        path = self.out_dir / "chart3_latency_fps.png"
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[SAVED] {path}")

# ─────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO Models on Phone Dataset")
    parser.add_argument("--data", default="phone_manual_label", help="Thư mục dataset (chứa 'images' và 'labels')")
    parser.add_argument("--models", nargs='+', default=["best.pt", "best.onnx"], help="Danh sách model path")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for validation")
    parser.add_argument("--output", default="evaluation_results", help="Thư mục xuất charts")
    args = parser.parse_args()

    evaluator = YoloEvaluator(data_dir=args.data, iou_threshold=args.iou)
    if not evaluator.image_files:
        return

    results = []
    for model_path in args.models:
        if not os.path.exists(model_path):
            print(f"[WARN] Không tìm thấy model '{model_path}', bỏ qua.")
            continue
        res = evaluator.evaluate_model(model_path)
        results.append(res)

    if results:
        print(f"\n{'='*50}")
        print("GENERATING EVALUATION CHARTS")
        print(f"{'='*50}")
        plotter = MetricPlotter(output_dir=args.output)
        plotter.plot_group_bar_metrics(results)
        plotter.plot_confusion_matrices(results)
        plotter.plot_latency_comparison(results)
        print(f"\n[DONE] Đã lưu tất cả biểu đồ vào folder: {args.output}/")

if __name__ == "__main__":
    main()
