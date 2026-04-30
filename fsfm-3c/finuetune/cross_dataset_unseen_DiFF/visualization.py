import os
import sys
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

# ─── 경로 설정 ────────────────────────────────────────────────────────────────
BASE_DIR = '/home/sorin/FSFM/fsfm-3c'
sys.path.insert(0, BASE_DIR)

CHECKPOINT_DIR = os.path.join(BASE_DIR, 'finuetune/cross_dataset_unseen_DiFF/checkpoint/sorin/experiments_finetune/2148877')
TEST_DATA_DIR  = '/media/NAS/DATASET/FSFM/DiFF/DiFF/test_subsets'
OUTPUT_DIR     = '/home/sorin/FSFM/fsfm-3c/finuetune/cross_dataset_unseen_DiFF/visualization_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUBSETS      = ['T2I', 'I2I', 'FS', 'FE']
N_PER_CAT    = 10   # 카테고리당 최대 샘플 수 (없으면 있는 만큼)
SEED         = 42
BATCH_SIZE   = 128
TP_THRESHOLD = 0.85   # fake score ≥ 이 값이면 TP_high_conf
TN_THRESHOLD = 0.15   # fake score ≤ 이 값이면 TN_high_conf

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ─── 전처리 ───────────────────────────────────────────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ─── 모델 로드 ────────────────────────────────────────────────────────────────
import models_vit

def load_model(ckpt_path, device):
    model = models_vit.__dict__['vit_base_patch16'](
        num_classes=2, drop_path_rate=0.1, global_pool=True,
    )
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    msg  = model.load_state_dict(ckpt['model'], strict=False)
    print(f"  Loaded: {os.path.basename(ckpt_path)}  ({msg})")
    model.to(device).eval()
    return model

# ─── 전체 inference → 카테고리 분류 ─────────────────────────────────────────
def run_inference(subset, model, device):
    """
    ImageFolder: fake=0, real=1 (알파벳 순)
    score = prob[1] = fake class score  (공식 기준)
    pred  = argmax → 1이면 fake, 0이면 real
    """
    test_dir = os.path.join(TEST_DATA_DIR, subset, 'test')
    dataset  = ImageFolder(test_dir, transform=TRANSFORM)
    loader   = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=4, pin_memory=True)

    # ImageFolder 클래스 인덱스: {'fake':0, 'real':1}
    # label=0 → fake, label=1 → real
    all_paths  = [s[0] for s in dataset.samples]
    all_labels = [s[1] for s in dataset.samples]   # 0=fake, 1=real

    all_scores = []
    all_preds  = []

    with torch.no_grad():
        for imgs, _ in loader:
            imgs   = imgs.to(device)
            logits = model(imgs)
            prob   = F.softmax(logits, dim=1)
            scores = prob[:, 1].cpu().numpy()   # fake score
            preds  = torch.argmax(logits, dim=1).cpu().numpy()  # 1=fake, 0=real
            all_scores.extend(scores.tolist())
            all_preds.extend(preds.tolist())

    # 카테고리 분류
    cats = {'TP_high_conf': [], 'TN_high_conf': [],
            'FP_false_alarm': [], 'FN_missed': [], 'borderline': []}

    for idx, (path, label, score, pred) in enumerate(
            zip(all_paths, all_labels, all_scores, all_preds)):

        gt_fake = (label == 0)   # ImageFolder: 0=fake
        pd_fake = (pred  == 1)   # argmax: 1=fake

        entry = {'path': path, 'label': label, 'score': score, 'pred': pred}

        if gt_fake and pd_fake and score >= TP_THRESHOLD:
            cats['TP_high_conf'].append(entry)
        elif (not gt_fake) and (not pd_fake) and score <= TN_THRESHOLD:
            cats['TN_high_conf'].append(entry)
        elif (not gt_fake) and pd_fake:
            cats['FP_false_alarm'].append(entry)
        elif gt_fake and (not pd_fake):
            cats['FN_missed'].append(entry)

    # borderline: score가 0.5에 가장 가까운 순
    all_entries = [{'path': p, 'label': l, 'score': s, 'pred': d}
                   for p, l, s, d in zip(all_paths, all_labels, all_scores, all_preds)]
    borderline_sorted = sorted(all_entries, key=lambda x: abs(x['score'] - 0.5))
    cats['borderline'] = borderline_sorted  # 샘플링 시 앞에서 N개

    # 카운트 출력
    print(f"  TP_high_conf : {len(cats['TP_high_conf'])}")
    print(f"  TN_high_conf : {len(cats['TN_high_conf'])}")
    print(f"  FP_false_alarm: {len(cats['FP_false_alarm'])}")
    print(f"  FN_missed    : {len(cats['FN_missed'])}")
    print(f"  borderline   : {len(cats['borderline'])} (all, will sample top {N_PER_CAT})")

    return cats

def sample_cat(entries, n):
    """최대 n개 랜덤 샘플 (borderline은 앞에서 n개)"""
    if len(entries) <= n:
        return entries
    return random.sample(entries, n)

def sample_borderline(entries, n):
    return entries[:n]

# ─── Attention Rollout ────────────────────────────────────────────────────────
class AttentionRollout:
    def __init__(self, model, device, discard_ratio=0.9):
        self.model         = model
        self.device        = device
        self.discard_ratio = discard_ratio

    def __call__(self, img_tensor):
        attentions = []
        hooks = []
        for block in self.model.blocks:
            def make_hook(storage):
                def hook(m, inp, out):
                    with torch.no_grad():
                        B, N, C = inp[0].shape
                        qkv  = m.qkv(inp[0]).reshape(B, N, 3, m.num_heads,
                                                       C // m.num_heads).permute(2, 0, 3, 1, 4)
                        q, k, _ = qkv.unbind(0)
                        attn = (q @ k.transpose(-2, -1)) * m.scale
                        attn = attn.softmax(dim=-1)
                        storage.append(attn.detach().cpu())
                return hook
            h = block.attn.register_forward_hook(make_hook(attentions))
            hooks.append(h)

        with torch.no_grad():
            _ = self.model(img_tensor.to(self.device))
        for h in hooks:
            h.remove()

        result = torch.eye(attentions[0].shape[-1])
        for attn in attentions:
            attn_mean = attn.mean(dim=1)[0]
            flat      = attn_mean.view(-1)
            threshold = torch.quantile(flat, self.discard_ratio)
            attn_mean[attn_mean < threshold] = 0
            I      = torch.eye(attn_mean.shape[-1])
            a      = (attn_mean + I) / 2
            a      = a / a.sum(dim=-1, keepdim=True)
            result = a @ result

        mask = result[0, 1:].reshape(14, 14).numpy()
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        return mask

# ─── GradCAM ─────────────────────────────────────────────────────────────────
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

def reshape_transform(tensor, height=14, width=14):
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def get_gradcam(model, img_tensor, target_class, device):
    cam = GradCAM(model=model, target_layers=[model.blocks[-1].norm1],
                  reshape_transform=reshape_transform)
    grayscale_cam = cam(input_tensor=img_tensor.to(device),
                        targets=[ClassifierOutputTarget(target_class)])
    return grayscale_cam[0]

# ─── 오버레이 ─────────────────────────────────────────────────────────────────
def overlay_heatmap(pil_img, mask, colormap=cv2.COLORMAP_JET, alpha=0.5):
    img_np       = np.array(pil_img.resize((224, 224))).astype(np.float32) / 255.
    mask_resized = cv2.resize(mask, (224, 224))
    heatmap      = cv2.applyColorMap(np.uint8(255 * mask_resized), colormap)
    heatmap      = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
    return np.clip(alpha * heatmap + (1 - alpha) * img_np, 0, 1)

# ─── 카테고리별 figure 저장 ──────────────────────────────────────────────────
CAT_META = {
    'TP_high_conf':  {'title': 'TP High Confidence\n(GT=fake, Pred=fake, Score≥0.85)', 'color': '#e8f5e9'},
    'TN_high_conf':  {'title': 'TN High Confidence\n(GT=real, Pred=real, Score≤0.15)', 'color': '#e3f2fd'},
    'FP_false_alarm':{'title': 'FP False Alarm\n(GT=real, Pred=fake)',                 'color': '#fff3e0'},
    'FN_missed':     {'title': 'FN Missed\n(GT=fake, Pred=real)',                       'color': '#fce4ec'},
    'borderline':    {'title': 'Borderline\n(Score closest to 0.5)',                    'color': '#f3e5f5'},
}

def save_category_figure(subset, cat_name, entries, model, rollout, device):
    if len(entries) == 0:
        print(f"  [{cat_name}] 이미지 없음, 스킵")
        return

    meta    = CAT_META[cat_name]
    n_imgs  = len(entries)
    fig, axes = plt.subplots(n_imgs, 4, figsize=(16, 3.5 * n_imgs))
    if n_imgs == 1:
        axes = axes[np.newaxis, :]

    fig.suptitle(f'[{subset}]  {meta["title"]}',
                 fontsize=13, fontweight='bold', y=1.01)
    for c, t in enumerate(['Original', 'GradCAM', 'Attention Rollout', 'Attn Overlay']):
        axes[0, c].set_title(t, fontsize=11, fontweight='bold')

    for i, entry in enumerate(entries):
        pil_img    = Image.open(entry['path']).convert('RGB')
        label      = entry['label']   # 0=fake, 1=real (ImageFolder)
        score      = entry['score']
        pred       = entry['pred']    # 1=fake, 0=real

        img_t      = TRANSFORM(pil_img).unsqueeze(0)

        gc_mask    = get_gradcam(model, img_t, target_class=pred, device=device)
        attn_mask  = rollout(img_t)
        img_224    = np.array(pil_img.resize((224, 224))).astype(np.float32) / 255.
        gc_ov      = overlay_heatmap(pil_img, gc_mask)
        attn_ov    = overlay_heatmap(pil_img, attn_mask)

        gt_str  = 'FAKE' if label == 0 else 'REAL'
        pd_str  = 'FAKE' if pred  == 1 else 'REAL'
        correct = (label == 0) == (pred == 1)  # gt_fake == pd_fake

        for ax in axes[i]:
            ax.set_facecolor(meta['color'])
            ax.set_xticks([])
            ax.set_yticks([])

        axes[i, 0].imshow(img_224)
        border = 'limegreen' if correct else 'red'
        for sp in axes[i, 0].spines.values():
            sp.set_edgecolor(border)
            sp.set_linewidth(3)
            sp.set_visible(True)
        axes[i, 0].set_xlabel(
            f'GT: {gt_str}  Pred: {pd_str}  Score: {score:.3f}',
            fontsize=8, color='darkgreen' if correct else 'darkred', labelpad=3)
        axes[i, 0].xaxis.set_visible(True)

        axes[i, 1].imshow(gc_ov)
        axes[i, 2].imshow(attn_mask, cmap='jet', vmin=0, vmax=1)
        axes[i, 3].imshow(attn_ov)

    plt.tight_layout(h_pad=0.5, w_pad=0.3)
    fname     = f'{subset}_{cat_name}.png'
    save_path = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}  ({n_imgs} images)")

# ─── 메인 ────────────────────────────────────────────────────────────────────
def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")

    for subset in SUBSETS:
        ckpt_path = os.path.join(CHECKPOINT_DIR, f'checkpoint-min_val_loss_{subset}.pth')
        print(f"\n{'='*60}")
        print(f"Subset: {subset}")

        model   = load_model(ckpt_path, device)
        rollout = AttentionRollout(model, device)

        print("  Running inference on full test set...")
        cats = run_inference(subset, model, device)

        # 샘플링
        sampled = {
            'TP_high_conf':   sample_cat(cats['TP_high_conf'],   N_PER_CAT),
            'TN_high_conf':   sample_cat(cats['TN_high_conf'],   N_PER_CAT),
            'FP_false_alarm': sample_cat(cats['FP_false_alarm'], N_PER_CAT),
            'FN_missed':      sample_cat(cats['FN_missed'],       N_PER_CAT),
            'borderline':     sample_borderline(cats['borderline'], N_PER_CAT),
        }

        for cat_name, entries in sampled.items():
            save_category_figure(subset, cat_name, entries, model, rollout, device)

    print(f"\nAll done! Results in: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()