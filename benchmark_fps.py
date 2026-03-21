import torch
import time
from torchvision.models import resnet50
from model import MultiBranchDeepLab

# --- Custom Edge Routing Functions ---
# These physically stop the computation at the specific exit to measure true latency savings.

def forward_exit_1(model, x):
    input_shape = x.shape[-2:]
    x = model.stem(x)
    x = model.layer1(x)
    return model.exit1(x, input_shape)

def forward_exit_5(model, x):
    input_shape = x.shape[-2:]
    x = model.stem(x)
    x = model.layer1(x)
    for block in model.layer2: x = block(x)
    for block in model.layer3: x = block(x)
    return model.exit5(x, input_shape)

def forward_final(model, x):
    _, final_logits, _ = model(x)
    return final_logits

# --- Benchmark Engine ---
def measure_fps(model, device, forward_func, num_iterations=200):
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    
    # GPU Warmup (Crucial for accurate PyTorch timing)
    for _ in range(30):
        _ = forward_func(model, dummy_input)
    
    torch.cuda.synchronize()
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = forward_func(model, dummy_input)
                
    torch.cuda.synchronize()
    end_time = time.time()
    
    total_time = end_time - start_time
    fps = num_iterations / total_time
    latency_ms = (total_time / num_iterations) * 1000
    
    return fps, latency_ms

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 21
    
    print("Loading model for hardware latency benchmarking...")
    backbone = resnet50(weights=None, replace_stride_with_dilation=[False, True, True])
    model = MultiBranchDeepLab(backbone, num_classes).to(device)
    model.load_state_dict(torch.load("outputs/cycle_4/best_model.pth", map_location=device), strict=False)
    model.eval()

    print("Warming up GPU and calculating physical execution speeds...")
    fps_e1, ms_e1 = measure_fps(model, device, forward_exit_1)
    fps_e5, ms_e5 = measure_fps(model, device, forward_exit_5)
    fps_final, ms_final = measure_fps(model, device, forward_final)
    
    print("\n" + "="*45)
    print("⚡ WALL-CLOCK INFERENCE SPEED (Batch Size 1) ⚡")
    print("="*45)
    print(f"Exit 1 (Lightest) : {fps_e1:>6.1f} FPS | {ms_e1:>5.1f} ms")
    print(f"Exit 5 (Deepest)  : {fps_e5:>6.1f} FPS | {ms_e5:>5.1f} ms")
    print(f"Final Exit (Full) : {fps_final:>6.1f} FPS | {ms_final:>5.1f} ms")
    print("="*45)

if __name__ == "__main__":
    main()