import os
import sys
import time
import pathlib
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from dmpsnn.models import build_model, MODEL_REGISTRY
from dmpsnn.data import get_dataset
from dmpsnn.engine import train_model
from dmpsnn.utils import merge_config, DEFAULTS, set_seed

def main():
    # Use MPS (Mac Apple Silicon GPU) if available, otherwise CPU
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Running smoke test on device: {device}")

    # Setup dataset config for 1/10 epoch (6000 samples) of smnist
    cfg = merge_config(DEFAULTS, {})
    cfg["dataset"] = {
        "name": "smnist",
        "batch_size": 128,
        "num_workers": 0,  # 0 to avoid process spawn overhead in timing test
        "subset_train": 6000,
        "subset_test": 100,
        "data_root": "data"
    }
    cfg["train"] = {
        "epochs": 1,
        "lr": 0.001,
        "optimizer": "adam"
    }
    cfg["model"] = {
        "hidden_sizes": [200, 200],
        "mem_dim": 100,
        "mem_theta": 300.0,
        "tau": 2.0
    }

    # Ensure dataset is downloaded locally
    from torchvision import datasets
    datasets.MNIST('data', download=True)

    set_seed(42)
    train_loader, test_loader, meta = get_dataset(cfg["dataset"])

    models_to_test = list(MODEL_REGISTRY.keys())
    results = {}

    print(f"Models to test: {models_to_test}")

    for model_name in models_to_test:
        print(f"\n--- Smoke Testing {model_name} (1/10 epoch) ---")
        
        mk = {**cfg["model"]}
        mk.update(input_size=meta.input_size, num_classes=meta.num_classes, n_steps=meta.n_steps)
        
        try:
            model = build_model(model_name, **mk).to(device)
        except Exception as e:
            print(f"Skipping {model_name}: Build failed: {e}")
            continue

        t_start = time.time()
        try:
            # Train for 1 epoch of 6000 samples (1/10 of full smnist dataset)
            train_model(
                model, 
                train_loader, 
                test_loader, 
                cfg["train"], 
                device, 
                checkpoint_dir=None, 
                model_name=model_name, 
                dataset_name="smnist", 
                seed=42
            )
            t_end = time.time()
            elapsed = t_end - t_start
            results[model_name] = elapsed
            print(f"Finished {model_name} in {elapsed:.2f} seconds")
        except Exception as e:
            print(f"Failed to train {model_name}: {e}")
            results[model_name] = None

    print("\n=== SMOKE TEST SUMMARY ===")
    total_time = 0.0
    for m, t in results.items():
        if t is not None:
            print(f"{m}: {t:.2f}s")
            total_time += t
        else:
            print(f"{m}: FAILED")
    print(f"\nTotal active training time: {total_time:.2f}s (~{total_time/60:.2f} mins)")

if __name__ == "__main__":
    main()
