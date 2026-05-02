from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn.functional as F
import timm
from torchvision import transforms
from PIL import Image
import io

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH         = "sugarcane_final.pth"
CLASS_NAMES        = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]
CONFIDENCE_THRESHOLD = 0.60
DEVICE             = torch.device("cpu")   # Render free tier has no GPU

TREATMENTS = {
    "Healthy": {
        "status"  : "healthy",
        "message" : "Your crop is healthy. No action needed.",
        "steps"   : ["Continue regular watering and fertilisation.", "Monitor for early signs of disease weekly."]
    },
    "Mosaic": {
        "status"  : "warning",
        "message" : "Mosaic disease detected. Act soon.",
        "steps"   : ["Remove and destroy infected plants immediately.", "Use virus-free seed cane for replanting.", "Control aphid vectors with approved insecticide.", "Avoid sharing cutting tools between plants."]
    },
    "RedRot": {
        "status"  : "danger",
        "message" : "Red Rot detected. Urgent action required.",
        "steps"   : ["Do not use infected cane for seeding.", "Destroy the infected crop by burning.", "Treat soil with fungicide before replanting.", "Use resistant varieties in the next crop cycle."]
    },
    "Rust": {
        "status"  : "warning",
        "message" : "Rust disease detected.",
        "steps"   : ["Apply propiconazole or mancozeb fungicide.", "Improve drainage to reduce field humidity.", "Remove and destroy heavily infected leaves.", "Monitor spread to neighbouring plants."]
    },
    "Yellow": {
        "status"  : "warning",
        "message" : "Yellow disease detected.",
        "steps"   : ["Test soil for nutrient deficiencies.", "Apply balanced NPK fertiliser.", "Check for whitefly infestation and treat if present.", "Remove severely yellowed leaves."]
    }
}

# ── Load model once at startup ────────────────────────────────────────────────
print("Loading model...")
model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=5)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("Model loaded.")

# ── Preprocessing ─────────────────────────────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="Sugarcane Disease Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],      # tighten this once you know your app's domain
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "message": "Sugarcane Disease Detector API is running."}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only JPEG and PNG images are accepted.")

    # Read image
    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the image. Please try again.")

    # Run inference
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1)[0]
        pred   = probs.argmax().item()
        conf   = float(probs[pred])

    # All class probabilities
    all_probs = {CLASS_NAMES[i]: round(float(probs[i]), 4) for i in range(len(CLASS_NAMES))}

    # Low confidence — image is likely not a sugarcane leaf
    if conf < CONFIDENCE_THRESHOLD:
        return {
            "valid"      : False,
            "message"    : "Image does not appear to be a sugarcane leaf. Please upload a clear, close-up photo of a sugarcane leaf.",
            "confidence" : round(conf, 4),
            "all_probs"  : all_probs
        }

    disease = CLASS_NAMES[pred]
    return {
        "valid"      : True,
        "disease"    : disease,
        "confidence" : round(conf, 4),
        "status"     : TREATMENTS[disease]["status"],
        "message"    : TREATMENTS[disease]["message"],
        "steps"      : TREATMENTS[disease]["steps"],
        "all_probs"  : all_probs
    }