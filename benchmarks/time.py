import torch
import torch.nn as nn
from collections import defaultdict
import time
import json
import os
import sys

# Ensure dmpsnn is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from dmpsnn.models import build_model, MODEL_REGISTRY

class ProfilerHooks:
    def __init__(self, device):
        self.device = device
        self.timings_fw = defaultdict(float)
        self.timings_bw = defaultdict(float)
        self.counts_fw = defaultdict(int)
        self.counts_bw = defaultdict(int)
        
        self.events_fw_start = {}
        self.events_fw_end = {}
        self.events_bw_start = {}
        self.events_bw_end = {}

    def fw_pre_hook(self, module, input):
        name = module.__class__.__name__
        if self.device.type == 'cuda':
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self.events_fw_start[module] = start
        else:
            self.events_fw_start[module] = time.perf_counter()

    def fw_post_hook(self, module, input, output):
        name = module.__class__.__name__
        if self.device.type == 'cuda':
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.events_fw_end[module] = end
        else:
            end = time.perf_counter()
            self.timings_fw[name] += (end - self.events_fw_start[module]) * 1000.0  # ms
            self.counts_fw[name] += 1

    def bw_pre_hook(self, module, grad_output):
        name = module.__class__.__name__
        if self.device.type == 'cuda':
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            self.events_bw_start[module] = start
        else:
            self.events_bw_start[module] = time.perf_counter()

    def bw_post_hook(self, module, grad_input, grad_output):
        name = module.__class__.__name__
        if self.device.type == 'cuda':
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.events_bw_end[module] = end
        else:
            end = time.perf_counter()
            self.timings_bw[name] += (end - self.events_bw_start[module]) * 1000.0  # ms
            self.counts_bw[name] += 1

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
            for module in self.events_fw_start:
                name = module.__class__.__name__
                start = self.events_fw_start[module]
                end = self.events_fw_end[module]
                self.timings_fw[name] += start.elapsed_time(end)
                self.counts_fw[name] += 1
                
            for module in self.events_bw_start:
                name = module.__class__.__name__
                start = self.events_bw_start[module]
                end = self.events_bw_end[module]
                self.timings_bw[name] += start.elapsed_time(end)
                self.counts_bw[name] += 1
                
            self.events_fw_start.clear()
            self.events_fw_end.clear()
            self.events_bw_start.clear()
            self.events_bw_end.clear()

    def register(self, model):
        handles = []
        for module in model.modules():
            # Only profile higher-level custom modules
            if module.__class__.__name__ not in ('Linear', 'ReLU', 'Dropout', 'Identity', 'Sequential', 'ModuleList'):
                handles.append(module.register_forward_pre_hook(self.fw_pre_hook))
                handles.append(module.register_forward_hook(self.fw_post_hook))
                handles.append(module.register_full_backward_pre_hook(self.bw_pre_hook))
                handles.append(module.register_full_backward_hook(self.bw_post_hook))
        return handles

    def get_results(self):
        res = {}
        for k in self.timings_fw.keys():
            res[k] = {
                "forward_ms_total": self.timings_fw[k],
                "forward_ms_avg": self.timings_fw[k] / max(1, self.counts_fw[k]),
                "backward_ms_total": self.timings_bw[k],
                "backward_ms_avg": self.timings_bw[k] / max(1, self.counts_bw[k])
            }
        return res

def run_profiling():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Profiling on {device}")
    
    models_to_test = list(MODEL_REGISTRY.keys())
    
    batch_size = 32
    seq_len = 784
    input_size = 1
    num_classes = 10
    
    results = {}
    
    for model_name in models_to_test:
        print(f"\nProfiling {model_name}...")
        try:
            model = build_model(model_name, input_size=input_size, hidden_sizes=[200, 200], num_classes=num_classes, n_steps=seq_len).to(device)
        except Exception as e:
            print(f"Skipping {model_name}: {e}")
            continue
            
        profiler = ProfilerHooks(device)
        handles = profiler.register(model)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        # Warmup
        x = torch.randn(batch_size, seq_len, input_size, device=device)
        y = torch.randint(0, num_classes, (batch_size,), device=device)
        for _ in range(2):
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            
        profiler.timings_fw.clear()
        profiler.timings_bw.clear()
        profiler.counts_fw.clear()
        profiler.counts_bw.clear()
        
        # Profile runs
        iterations = 5
        for _ in range(iterations):
            optimizer.zero_grad()
            x = torch.randn(batch_size, seq_len, input_size, device=device)
            y = torch.randint(0, num_classes, (batch_size,), device=device)
            
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            profiler.synchronize()
            
        for h in handles:
            h.remove()
            
        results[model_name] = profiler.get_results()
        
        # Print summary
        print(f"--- {model_name} Timing Summary (Avg over {iterations} iters) ---")
        for module, stats in results[model_name].items():
            print(f"{module}:")
            print(f"  Forward:  {stats['forward_ms_avg']:.2f} ms")
            print(f"  Backward: {stats['backward_ms_avg']:.2f} ms")
            
    os.makedirs('benchmarks/results', exist_ok=True)
    out_file = 'benchmarks/results/timing_report.json'
    with open(out_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full timing report to {out_file}")

if __name__ == "__main__":
    run_profiling()
