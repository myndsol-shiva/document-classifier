import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image

checkpoint = torch.load("document_classifier.pth", map_location="cpu")

model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(checkpoint["classes"]))
model.load_state_dict(checkpoint["model"])
model.eval()

classes = checkpoint["classes"]

import sys
img = Image.open(sys.argv[1]).convert("RGB")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

img = transform(img).unsqueeze(0)

# THRESHOLD = 0.85      
# MARGIN = 0.25         

# with torch.no_grad():
#     out = model(img)
#     probs = torch.softmax(out, dim=1)

#     top2 = torch.topk(probs, 2)
#     conf1 = top2.values[0][0].item()
#     conf2 = top2.values[0][1].item()
#     pred = top2.indices[0][0].item()

# if conf1 < THRESHOLD or (conf1 - conf2) < MARGIN:
#     print(f"Invalid Image ({conf1*100:.2f}% confidence)")
# else:
#     print(f"Prediction: {classes[pred]} ({conf1*100:.2f}%)")

with torch.no_grad():
    out = model(img)
    probs = torch.softmax(out, dim=1)
 
    conf, pred = torch.max(probs, 1)

print(f"Prediction: {classes[pred.item()]} ({conf.item()*100:.2f}%)")