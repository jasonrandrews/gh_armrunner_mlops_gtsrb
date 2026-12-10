import argparse
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torchvision
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils.benchmark import Timer

class TrafficSignNet(nn.Module):
    def __init__(self):
        super(TrafficSignNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.fc1 = nn.Linear(64 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, 43) # 43 classes in GTSRB dataset

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

parser = argparse.ArgumentParser()
parser.add_argument('-m', '--model', type=str,
                    help='Model file path')

args = parser.parse_args()

model_path = args.model if args.model else './models/traffic_sign_net.pth'

# Load the model
model = TrafficSignNet()
model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
model.eval()

# Define transformations for the testing data
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load the GTSRB test dataset
test_set = torchvision.datasets.GTSRB(root='./data', split='test', download=True, transform=transform)
test_loader = DataLoader(test_set, batch_size=64, shuffle=False)

correct = 0
total = 0
with torch.inference_mode():
    for images, labels in test_loader:
        outputs = model(images)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

print(f"Accuracy of the model on the test images: {100 * correct / total:.2f}%")
if not torch.backends.mkldnn.is_available():
    raise RuntimeError("The inference comparison requires a PyTorch build with oneDNN support.")

# Reuse one batch and one thread count for both measurements.
images, _ = next(iter(test_loader))
threads = torch.get_num_threads()
for enabled in (False, True):
    torch.backends.mkldnn.enabled = enabled
    label = "enabled" if enabled else "disabled"
    with torch.inference_mode():
        timer = Timer(stmt="model(images)", globals={"model": model, "images": images},
                      num_threads=threads)
        result = timer.blocked_autorange(min_run_time=1)
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            with record_function("model_inference"):
                model(images)

    print(f"oneDNN {label} | batch size {len(images)} | threads {threads}")
    print(f"Median batch inference time: {result.median * 1000:.3f} ms")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
