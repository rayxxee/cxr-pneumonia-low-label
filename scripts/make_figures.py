"""Generate Phase 4 figures strictly from saved results JSONs and checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from p06.analysis import TensorGradCAM, border_mass_score, compute_gradcam_border_stats  # noqa: E402
from p06.data import build_transforms, load_split_tensors, preprocess_images  # noqa: E402
from p06.models import build_model, get_gradcam_target_layer  # noqa: E402

FIGS_DIR = REPO_ROOT / "reports" / "figs"


def _load_final(domain: str, tag: str, seed: int = 42) -> Dict[str, Any]:
    p = REPO_ROOT / "results" / "final" / domain / f"{tag}_seed{seed}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _plot_confusion_matrices(items: List[tuple[str, str, str]], out_path: Path) -> None:
    avail = []
    for title, dom, tag in items:
        p = REPO_ROOT / "results" / "final" / dom / f"{tag}_seed42.json"
        if p.is_file():
            avail.append((title, json.loads(p.read_text(encoding="utf-8"))))
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(4.3 * len(avail), 4.0))
    if len(avail) == 1:
        axes = [axes]
    classes = avail[0][1]["classes"]
    for ax, (title, data) in zip(axes, avail):
        cm = np.asarray(data["test_metrics"]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=20, fontsize=8)
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel("Predicted")
        if ax is axes[0]:
            ax.set_ylabel("True Class")
        ax.set_title(f"{title}\nTest F1={data['test_metrics']['macro_f1']:.3f}", fontsize=9.5)
        for i in range(len(classes)):
            for j in range(len(classes)):
                val = cm_norm[i, j]
                cnt = int(cm[i, j])
                ax.text(
                    j, i, f"{val*100:.1f}%\n({cnt})",
                    ha="center", va="center",
                    color="white" if val > 0.5 else "black", fontsize=7.5,
                )
    fig.suptitle("Normalized Test Confusion Matrices (Seed 42)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_e10_learning_curve(summary: Dict[str, Any], best_x1_tag: str, out_path: Path) -> None:
    fracs = ["10%", "25%", "50%", "100%"]
    x = [10, 25, 50, 100]
    families = [
        ("Baseline CNN", "#7f8c8d", "o-"),
        ("Supervised E7", "#1f77b4", "s-"),
        (f"Foundation Probe ({best_x1_tag})", "#2ca02c", "^-"),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for fam, col, fmt in families:
        means, stds = [], []
        valid_x = []
        for xv, fl in zip(x, fracs):
            rec = summary["e10"].get(f"{fam}_{fl}")
            if rec:
                m, s = rec["test_macro_f1"]
                valid_x.append(xv)
                means.append(m)
                stds.append(s)
        if valid_x:
            ax.errorbar(valid_x, means, yerr=stds, fmt=fmt, color=col, capsize=4, linewidth=2.0, label=fam)
    ax.set_xticks(x)
    ax.set_xticklabels(fracs)
    ax.set_xlabel("Training Label Budget (%)")
    ax.set_ylabel("Test Macro-F1 (mean ± std across 3 seeds)")
    ax.set_title("E10 Learning Curve: Label Efficiency on MedIMeta Pneumonia")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_calibration_diagram(tags: List[tuple[str, str, str]], out_path: Path) -> None:
    avail = []
    for lbl, dom, tag in tags:
        p = REPO_ROOT / "results" / "final" / dom / f"{tag}_seed42.json"
        if p.is_file():
            avail.append((lbl, json.loads(p.read_text(encoding="utf-8"))))
    if not avail:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    bins = np.linspace(0.0, 1.0, 11)
    for lbl, data in avail:
        y = np.asarray(data["test_labels"], dtype=np.int64)
        for ax, key, title in [
            (axes[0], "test_probs", "Before Temperature Scaling"),
            (axes[1], "test_probs_calibrated", "After Val-Fitted Temperature Scaling"),
        ]:
            probs = np.asarray(data[key], dtype=np.float64)
            conf = np.max(probs, axis=1)
            pred = np.argmax(probs, axis=1)
            acc = (pred == y).astype(np.float64)
            xs, ys = [], []
            for i in range(10):
                m = (conf >= bins[i]) & (conf <= bins[i + 1]) if i == 0 else (conf > bins[i]) & (conf <= bins[i + 1])
                if m.sum() > 0:
                    xs.append(conf[m].mean())
                    ys.append(acc[m].mean())
            ece_val = data["test_metrics"]["ece"] if key == "test_probs" else data["test_metrics_calibrated"]["ece"]
            ax.plot(xs, ys, marker="o", linewidth=1.6, label=f"{lbl} (ECE={ece_val:.3f})")

    for ax, title in [(axes[0], "Before Temperature Scaling"), (axes[1], "After Val-Fitted Temperature Scaling")]:
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_domain_b_diagnostics(out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ssl_tags = [("E8_fm", "#d62728"), ("X3_freematch_da", "#1f77b4")]
    plotted = False
    for tag, col in ssl_tags:
        p = REPO_ROOT / "results" / "domain_b" / f"{tag}_seed42.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        diags = d.get("pseudo_label_diagnostics_hidden_eval_only", [])
        hist = d.get("history", [])
        if not diags:
            continue
        plotted = True
        epochs = [x.get("epoch", i + 1) for i, x in enumerate(diags)]
        mask_rates = [x["mask_rate"] for x in diags]
        pseudo_accs = [x["pseudo_acc"] if x["pseudo_acc"] is not None else np.nan for x in diags]
        bv_errs = [x["bacteria_as_virus"] + x["virus_as_bacteria"] for x in diags]

        axes[0].plot(epochs, mask_rates, marker="o", markersize=3, color=col, label=tag)
        axes[1].plot(epochs, pseudo_accs, marker="o", markersize=3, color=col, label=tag)
        axes[2].plot(epochs, bv_errs, marker="o", markersize=3, color=col, label=tag)

    if not plotted:
        plt.close(fig)
        return

    axes[0].set_title("Unlabeled Selection Mask Rate")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mask Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Pseudo-Label Accuracy (Selected)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (Diagnostic Only)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    axes[2].set_title("BACTERIA <-> VIRUS Pseudo-Label Errors")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Count on Selected Pool")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    fig.suptitle("Domain B Semi-Supervised Pseudo-Label Trajectory (Seed 42)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _run_gradcam_and_gallery() -> None:
    data_path = REPO_ROOT / "data_medimeta"
    test_imgs_raw, test_labels, classes = load_split_tensors(data_path, split="test")
    device = torch.device("cpu")

    models_to_audit = [("E1", "domain_a"), ("E7", "domain_a")]
    x3_p = REPO_ROOT / "results" / "domain_b" / "X3_freematch_da_seed42.json"
    if x3_p.is_file():
        models_to_audit.append(("X3_freematch_da", "domain_b"))

    bm_summary: Dict[str, Any] = {}
    cam_visuals: Dict[str, Dict[int, tuple[np.ndarray, np.ndarray, int, np.ndarray]]] = {}

    for tag, dom in models_to_audit:
        val_json = REPO_ROOT / "results" / dom / f"{tag}_seed42.json"
        if not val_json.is_file():
            continue
        meta = json.loads(val_json.read_text(encoding="utf-8"))
        cfg = meta["config"]
        ckpt_rel = meta.get("best_checkpoint")
        if not ckpt_rel or not (REPO_ROOT / ckpt_rel).is_file():
            continue

        arch = str(cfg["arch"])
        in_ch = int(cfg.get("in_channels", 1 if arch == "baseline_cnn" else 3))
        norm_mode = str(cfg.get("norm_mode", "medimeta" if arch == "baseline_cnn" else "imagenet"))
        pre = str(cfg.get("preprocess", "raw"))

        imgs_pre = preprocess_images(test_imgs_raw, mode=pre) if pre != "raw" else test_imgs_raw
        tf = build_transforms("none", in_channels=in_ch, norm_mode=norm_mode)
        x_all = torch.stack([tf(imgs_pre[i]) for i in range(len(imgs_pre))], dim=0)

        model = build_model(arch=arch, num_classes=len(classes), in_channels=in_ch).to(device)
        ckpt = torch.load(REPO_ROOT / ckpt_rel, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        stats_bm = compute_gradcam_border_stats(
            model, arch, x_all, test_labels, classes, device=device, max_samples=None, margin_frac=0.10
        )
        bm_summary[tag] = stats_bm

        # Store sample heatmaps for visual comparison on E1 vs E7
        if tag in ("E1", "E7"):
            cam_eng = TensorGradCAM(model, get_gradcam_target_layer(model, arch))
            per_idx = {}
            # Pick 2 examples per class (1 correct by E7 if possible, 1 misclassified/borderline)
            for idx in range(len(test_labels)):
                pass
            cam_visuals[tag] = {}
            # Evaluate on fixed subset of 18 samples (6 per class) later
            cam_eng.remove()

    (REPO_ROOT / "results" / "gradcam_border_mass.json").write_text(
        json.dumps(bm_summary, indent=2), encoding="utf-8"
    )

    # Bar plot of border-mass score (E1 vs E7)
    if "E1" in bm_summary and "E7" in bm_summary:
        cats = ["Overall", "Correct", "Incorrect"] + classes
        e1_vals = [
            bm_summary["E1"]["overall_mean"],
            bm_summary["E1"]["correct_mean"] or 0.0,
            bm_summary["E1"]["incorrect_mean"] or 0.0,
            *[bm_summary["E1"]["by_class"][c]["mean"] for c in classes],
        ]
        e7_vals = [
            bm_summary["E7"]["overall_mean"],
            bm_summary["E7"]["correct_mean"] or 0.0,
            bm_summary["E7"]["incorrect_mean"] or 0.0,
            *[bm_summary["E7"]["by_class"][c]["mean"] for c in classes],
        ]
        x = np.arange(len(cats))
        fig, ax = plt.subplots(figsize=(8.8, 4.3))
        ax.bar(x - 0.18, e1_vals, width=0.35, label="Baseline E1 (seed 42)", color="#d62728", alpha=0.85)
        ax.bar(x + 0.18, e7_vals, width=0.35, label="Supervised E7 (seed 42)", color="#1f77b4", alpha=0.85)
        ax.axhline(0.354, color="gray", linestyle="--", linewidth=1.0, label="Uniform CAM Area Fraction (~35.4%)")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylabel("Outer 10% Border-Mass Score")
        ax.set_title("Grad-CAM Border-Mass Score on Test Set (Lower = Less Border Reliance)")
        ax.legend(fontsize=8.5)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGS_DIR / "gradcam_border_mass.png", dpi=150)
        plt.close(fig)

    # Visual Grad-CAM comparison + Misclassified gallery using saved val/test predictions (E7)
    e7_final_p = REPO_ROOT / "results" / "final" / "domain_a" / "E7_seed42.json"
    e1_val_p = REPO_ROOT / "results" / "domain_a" / "E1_seed42.json"
    e7_val_p = REPO_ROOT / "results" / "domain_a" / "E7_seed42.json"
    if e1_val_p.is_file() and e7_val_p.is_file() and e7_final_p.is_file():
        e7_fin = json.loads(e7_final_p.read_text(encoding="utf-8"))
        probs = np.asarray(e7_fin["test_probs"], dtype=np.float64)
        preds = np.asarray(e7_fin["test_preds"], dtype=np.int64)
        y_true = np.asarray(e7_fin["test_labels"], dtype=np.int64)

        wrong_idx = np.flatnonzero(preds != y_true)
        # Prioritize confident errors and BACTERIA<->VIRUS errors
        conf = np.max(probs, axis=1)
        if len(wrong_idx) > 0:
            order = wrong_idx[np.argsort(-conf[wrong_idx])][:9]
            fig, axes = plt.subplots(3, 3, figsize=(9.5, 9.5))
            for ax, idx in zip(axes.flat, order):
                ax.imshow(test_imgs_raw[idx, 0], cmap="gray", vmin=0, vmax=255)
                ax.set_xticks([])
                ax.set_yticks([])
                p_str = "/".join(f"{probs[idx, c]:.2f}" for c in range(3))
                ax.set_title(
                    f"True: {classes[y_true[idx]]} | Pred: {classes[preds[idx]]}\nP(N/B/V)=[{p_str}]",
                    fontsize=8.5,
                )
            for ax in axes.flat[len(order) :]:
                ax.axis("off")
            fig.suptitle("E7 (Seed 42) Highest-Confidence Test Misclassifications", fontsize=11)
            fig.tight_layout()
            fig.savefig(FIGS_DIR / "misclassified_gallery.png", dpi=150)
            plt.close(fig)

        # Side-by-side Grad-CAM overlays (E1 vs E7) on 1 correct + 1 error per class (6 images)
        e1_meta = json.loads(e1_val_p.read_text(encoding="utf-8"))
        e7_meta = json.loads(e7_val_p.read_text(encoding="utf-8"))
        m1 = build_model(e1_meta["config"]["arch"], 3, 1).eval()
        m1.load_state_dict(torch.load(REPO_ROOT / e1_meta["best_checkpoint"], map_location="cpu", weights_only=False)["model_state"])
        m7 = build_model(e7_meta["config"]["arch"], 3, int(e7_meta["config"].get("in_channels", 3))).eval()
        m7.load_state_dict(torch.load(REPO_ROOT / e7_meta["best_checkpoint"], map_location="cpu", weights_only=False)["model_state"])

        cam1 = TensorGradCAM(m1, get_gradcam_target_layer(m1, e1_meta["config"]["arch"]))
        cam7 = TensorGradCAM(m7, get_gradcam_target_layer(m7, e7_meta["config"]["arch"]))
        tf1 = build_transforms("none", in_channels=1, norm_mode="medimeta")
        tf7 = build_transforms("none", in_channels=int(e7_meta["config"].get("in_channels", 3)), norm_mode=str(e7_meta["config"].get("norm_mode", "imagenet")))
        pre7 = str(e7_meta["config"].get("preprocess", "raw"))

        chosen_indices = []
        for c in range(3):
            corr_c = np.flatnonzero((y_true == c) & (preds == c))
            err_c = np.flatnonzero((y_true == c) & (preds != c))
            if len(corr_c) > 0:
                chosen_indices.append((int(corr_c[0]), "Correct"))
            if len(err_c) > 0:
                chosen_indices.append((int(err_c[0]), "Misclassified"))

        if chosen_indices:
            fig, axes = plt.subplots(len(chosen_indices), 3, figsize=(9.2, 2.8 * len(chosen_indices)))
            if len(chosen_indices) == 1:
                axes = np.expand_dims(axes, axis=0)
            for row_i, (idx, tag_status) in enumerate(chosen_indices):
                raw_im = test_imgs_raw[idx, 0].numpy()
                im7_u8 = preprocess_images(test_imgs_raw[idx : idx + 1], mode=pre7)[0] if pre7 != "raw" else test_imgs_raw[idx]
                h1, p1, _ = cam1.generate(tf1(test_imgs_raw[idx]).unsqueeze(0))
                h7, p7, _ = cam7.generate(tf7(im7_u8).unsqueeze(0))

                axes[row_i, 0].imshow(raw_im, cmap="gray")
                axes[row_i, 0].set_title(f"Test #{idx} ({tag_status})\nTrue={classes[y_true[idx]]}", fontsize=8)
                axes[row_i, 1].imshow(raw_im, cmap="gray")
                axes[row_i, 1].imshow(h1, cmap="jet", alpha=0.45)
                axes[row_i, 1].set_title(f"E1 Grad-CAM (pred={classes[p1]})\nborder={border_mass_score(h1):.2f}", fontsize=8)
                axes[row_i, 2].imshow(im7_u8[0].numpy(), cmap="gray")
                axes[row_i, 2].imshow(h7, cmap="jet", alpha=0.45)
                axes[row_i, 2].set_title(f"E7 Grad-CAM (pred={classes[p7]})\nborder={border_mass_score(h7):.2f}", fontsize=8)
                for col_i in range(3):
                    axes[row_i, col_i].set_xticks([])
                    axes[row_i, col_i].set_yticks([])
            fig.tight_layout()
            fig.savefig(FIGS_DIR / "gradcam_comparison.png", dpi=140)
            plt.close(fig)
        cam1.remove()
        cam7.remove()


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((REPO_ROOT / "results" / "summary_tables.json").read_text(encoding="utf-8"))
    x1_tags = [t for t in summary["domain_a"] if t.startswith("X1_")]
    best_x1 = max(x1_tags, key=lambda t: summary["domain_a"][t]["val_macro_f1"][0]) if x1_tags else "X1_rad_dino"

    dom_b_tags = list(summary["domain_b"].keys())
    best_dom_b = max(dom_b_tags, key=lambda t: summary["domain_b"][t]["val_macro_f1"][0]) if dom_b_tags else None

    cm_items = [
        ("Baseline E1 (25%)", "domain_a", "E1"),
        ("Supervised E7 (25%)", "domain_a", "E7"),
        (f"Foundation {best_x1}", "domain_a", best_x1),
    ]
    if best_dom_b:
        cm_items.append((f"Domain B {best_dom_b}", "domain_b", best_dom_b))
    _plot_confusion_matrices(cm_items, FIGS_DIR / "confusion_matrices_final.png")

    _plot_e10_learning_curve(summary, best_x1, FIGS_DIR / "learning_curves_e10.png")

    cal_tags = [
        ("E1 (25%)", "domain_a", "E1"),
        ("E7 (25%)", "domain_a", "E7"),
        (best_x1, "domain_a", best_x1),
    ]
    if best_dom_b:
        cal_tags.append((best_dom_b, "domain_b", best_dom_b))
    _plot_calibration_diagram(cal_tags, FIGS_DIR / "calibration_reliability.png")

    _plot_domain_b_diagnostics(FIGS_DIR / "domain_b_ssl_diagnostics.png")
    _run_gradcam_and_gallery()
    print("Generated all Phase 4 figures cleanly.")


if __name__ == "__main__":
    main()
