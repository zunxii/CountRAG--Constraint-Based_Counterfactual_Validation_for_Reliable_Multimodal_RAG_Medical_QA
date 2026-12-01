"""
Fusion Training - FIXED: Uses ONLY question + image (NO LEAKAGE)
"""
import argparse
import csv
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, random_split
from tqdm import tqdm
from PIL import Image
import matplotlib.pyplot as plt
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from core.embeddings.biomedclip import BioMedCLIPEncoder
from core.fusion.adaptive_fusion import AdaptiveFusion
    
# ============================================================================
# CONFIGURATION
# ============================================================================
CSV_PATH = "data/processed/splits/train.csv"
IMAGE_ROOT = "data/images"
OUTPUT_PATH = "outputs/models/trained_fusion/fusion.pt"
PLOTS_DIR = "outputs/plots/fusion"

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-4
TEMPERATURE = 0.07
VAL_SPLIT = 0.1
PATIENCE = 3

# ============================================================================
# DATASET - FIXED TO USE ONLY QUESTION
# ============================================================================
class FusionDataset(Dataset):
    def __init__(self, csv_path, image_root):
        self.samples = []
        self.image_root = Path(image_root)
        
        print(f"Loading training data from {csv_path}...")
        
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_name = row.get("image_path", "").strip()
                question = row.get("Question", "").strip()  # ONLY question!
                
                if not img_name or len(question) < 10:
                    continue
                
                img_path = self.image_root / img_name
                if img_path.exists():
                    self.samples.append((img_path, question))
        
        print(f"✓ Loaded {len(self.samples)} samples (question + image only)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]

def fusion_collate_fn(batch):
    image_paths, texts = zip(*batch)
    return list(image_paths), list(texts)

# ============================================================================
# LOSS
# ============================================================================
def contrastive_loss(a, b, temperature):
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    
    logits = a @ b.T / temperature
    labels = torch.arange(len(a), device=a.device)
    
    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.T, labels)
    
    return (loss_ab + loss_ba) / 2

# ============================================================================
# TRAINING
# ============================================================================
def cache_embeddings(dataset, encoder, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=fusion_collate_fn)
    images, texts = {}, {}
    for paths, questions in tqdm(loader, desc="Encoding frozen inputs"):
        new_paths = list(dict.fromkeys(path for path in paths if path not in images))
        new_questions = list(dict.fromkeys(text for text in questions if text not in texts))
        if new_paths:
            batch = [Image.open(path).convert("RGB") for path in new_paths]
            images.update(zip(new_paths, encoder.encode_image_batch(batch).cpu(), strict=True))
        if new_questions:
            texts.update(zip(new_questions, encoder.encode_text_batch(new_questions).cpu(), strict=True))
    return TensorDataset(
        torch.stack([images[path] for path, _ in dataset]),
        torch.stack([texts[text] for _, text in dataset]),
    )


def run_epoch(fusion, loader, device, optimizer=None):
    fusion.train(optimizer is not None)
    losses = []
    with torch.set_grad_enabled(optimizer is not None):
        for images, texts in loader:
            images, texts = images.to(device), texts.to(device)
            loss = contrastive_loss(fusion(images, texts), texts, TEMPERATURE)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0)
                optimizer.step()
            losses.append(loss.item())
    if not losses:
        raise ValueError("No batches were processed")
    return sum(losses) / len(losses)


def plot_training_curves(history, save_path):
    epochs = [h['epoch'] for h in history]
    train_losses = [h['train_loss'] for h in history]
    val_losses = [h['val_loss'] for h in history]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Fusion Training (Question+Image Only)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# ============================================================================
# MAIN
# ============================================================================
def train(args):
    output_path = Path(args.output_path)
    plots_dir = Path(args.plots_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = args.device
    print("="*70)
    print("FUSION TRAINING - FIXED VERSION")
    print("Uses ONLY: question + image (NO context/description)")
    print("="*70)
    
    # Load encoder
    print("\n[1/4] Loading frozen encoder...")
    encoder = BioMedCLIPEncoder(device=device, lora_path=args.lora_dir)
    encoder.model.eval()
    for p in encoder.model.parameters():
        p.requires_grad = False
    
    # Init fusion
    print("\n[2/4] Initializing fusion...")
    fusion = AdaptiveFusion().to(device)
    print(f"✓ Params: {sum(p.numel() for p in fusion.parameters()):,}")
    
    # Load dataset
    print("\n[3/4] Loading dataset...")
    train_dataset = FusionDataset(args.train_csv, args.image_root)
    if args.dev_csv:
        val_dataset = FusionDataset(args.dev_csv, args.image_root)
    else:
        val_size = int(VAL_SPLIT * len(train_dataset))
        train_dataset, val_dataset = random_split(
            train_dataset, [len(train_dataset) - val_size, val_size],
            generator=torch.Generator().manual_seed(args.seed),
        )
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError("Fusion needs nonempty training and development splits")

    train_features = cache_embeddings(train_dataset, encoder, args.batch_size)
    dev_features = cache_embeddings(val_dataset, encoder, args.batch_size)
    train_loader = DataLoader(train_features, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(dev_features, batch_size=args.batch_size)
    print(f"Train: {len(train_features)}, development: {len(dev_features)}")

    optimizer = torch.optim.AdamW(fusion.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_val_loss = float('inf')
    patience_counter = 0
    history = []
    
    for epoch in range(args.epochs):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*70}")
        
        train_loss = run_epoch(fusion, train_loader, device, optimizer)
        val_loss = run_epoch(fusion, val_loader, device)
        scheduler.step()
        
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train: {train_loss:.4f}")
        print(f"  Val:   {val_loss:.4f}")
        
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  ✓ Best! Saving...")
            torch.save(fusion.state_dict(), output_path)
        else:
            patience_counter += 1
        
        if patience_counter >= PATIENCE:
            print(f"\n⚠ Early stopping")
            break
    
    # Save history
    with open(Path(output_path).parent / "training_history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot
    plot_training_curves(history, plots_dir / "fusion_training_curves.png")
    
    print("\n" + "="*70)
    print("✓ TRAINING COMPLETE")
    print(f"✓ Best val: {best_val_loss:.4f}")
    print(f"✓ Model: {output_path}")
    print("="*70)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", default=CSV_PATH)
    parser.add_argument("--dev-csv")
    parser.add_argument("--image-root", default=IMAGE_ROOT)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plots-dir", default=PLOTS_DIR)
    parser.add_argument("--output-path", default=OUTPUT_PATH)
    parser.add_argument("--lora-dir")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Use at least one epoch and a batch size of at least two")
    train(args)


if __name__ == "__main__":
    main()
