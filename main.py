from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
import base64
import os

# ── Config ────────────────────────────────────────────────────────────────────
ROBOFLOW_API_KEY   = os.environ.get("ROBOFLOW_API_KEY", "esH9Drt4AHz9eDqrmoyS")
ROBOFLOW_MODEL     = "sugarcane-aht9u"   # project name
ROBOFLOW_VERSION   = "1"                                  # model version
ROBOFLOW_URL       = f"https://classify.roboflow.com/{ROBOFLOW_MODEL}/{ROBOFLOW_VERSION}"
CONFIDENCE_THRESHOLD = 0.60

TREATMENTS = {
    "Healthy": {
        "status"  : "healthy",
        "message" : "Your crop is healthy. No action needed.",
        "steps"   : [
            "Continue regular watering and fertilisation.",
            "Monitor weekly for early disease signs.",
            "Maintain proper field drainage."
        ]
    },
    "Mosaic": {
        "status"  : "warning",
        "message" : "Mosaic disease detected. Act soon.",
        "steps"   : [
            "Remove and destroy infected plants immediately.",
            "Use virus-free seed cane for replanting.",
            "Control aphid vectors with approved insecticide.",
            "Avoid sharing cutting tools between plants."
        ]
    },
    "RedRot": {
        "status"  : "danger",
        "message" : "Red Rot detected. Urgent action required.",
        "steps"   : [
            "Do not use infected cane for seeding.",
            "Destroy the infected crop by burning.",
            "Treat soil with fungicide before replanting.",
            "Use resistant varieties in the next crop cycle."
        ]
    },
    "Rust": {
        "status"  : "warning",
        "message" : "Rust disease detected.",
        "steps"   : [
            "Apply propiconazole or mancozeb fungicide.",
            "Improve drainage to reduce field humidity.",
            "Remove and destroy heavily infected leaves.",
            "Monitor spread to neighbouring plants."
        ]
    },
    "Yellow": {
        "status"  : "warning",
        "message" : "Yellow disease detected.",
        "steps"   : [
            "Test soil for nutrient deficiencies.",
            "Apply balanced NPK fertiliser.",
            "Check for whitefly infestation and treat if present.",
            "Remove severely yellowed leaves."
        ]
    },
    "Bacterial Blight": {
        "status"  : "danger",
        "message" : "Bacterial Blight detected. Act immediately.",
        "steps"   : [
            "Remove and burn all infected plant material.",
            "Avoid overhead irrigation to reduce spread.",
            "Apply copper-based bactericide to affected areas.",
            "Use certified disease-free seed cane for next planting.",
            "Disinfect all farm tools with bleach solution."
        ]
    }
}

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="CaneCare API — Powered by Roboflow")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"status": "ok", "message": "CaneCare API is running."}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file type
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="Only JPEG and PNG images accepted.")

    # Read and encode image to base64
    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=400, detail="Image too large. Max 10MB.")

    image_b64 = base64.b64encode(contents).decode("utf-8")

    # Call Roboflow API
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(
                ROBOFLOW_URL,
                params={"api_key": ROBOFLOW_API_KEY},
                content=image_b64,
                headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Roboflow API timed out. Please try again.")
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Roboflow API error: {str(e)}")

    data = response.json()

    # Parse Roboflow response
    # Roboflow classification returns: {"predicted_classes": [...], "predictions": {...}}
    if "predictions" not in data:
        raise HTTPException(status_code=502, detail="Unexpected response from model API.")

    predictions = data["predictions"]  # dict: {class_name: {confidence: float}}

    # Get top prediction
    if not predictions:
        return {
            "valid"      : False,
            "message"    : "Could not identify a sugarcane disease. Please upload a clear leaf photo.",
            "confidence" : 0.0,
            "all_probs"  : {}
        }

    # Sort by confidence
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1]["confidence"], reverse=True)
    top_class, top_data = sorted_preds[0]
    confidence = top_data["confidence"]

    # Build all_probs dict
    all_probs = {cls: round(info["confidence"], 4) for cls, info in predictions.items()}

    # Low confidence = not a valid sugarcane leaf
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "valid"      : False,
            "message"    : "Image does not appear to be a sugarcane leaf. Please upload a clear, close-up photo.",
            "confidence" : round(confidence, 4),
            "all_probs"  : all_probs
        }

    # Get treatment info — fallback if class not in our dict
    treatment = TREATMENTS.get(top_class, {
        "status"  : "warning",
        "message" : f"{top_class} detected.",
        "steps"   : ["Consult your local agricultural officer for treatment advice."]
    })

    return {
        "valid"      : True,
        "disease"    : top_class,
        "confidence" : round(confidence, 4),
        "status"     : treatment["status"],
        "message"    : treatment["message"],
        "steps"      : treatment["steps"],
        "all_probs"  : all_probs
    }