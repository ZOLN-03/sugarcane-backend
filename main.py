from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
import base64
import os

# ─────────────────────────────────────────────────────────────
# ROBOFLOW CONFIG
# ─────────────────────────────────────────────────────────────

ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY")
if not ROBOFLOW_API_KEY:
    raise ValueError("ROBOFLOW_API_KEY environment variable is missing.")

ROBOFLOW_MODEL = "sugarcane-aht9u"
ROBOFLOW_VERSION = "1"

ROBOFLOW_URL = f"https://classify.roboflow.com/{ROBOFLOW_MODEL}/{ROBOFLOW_VERSION}"
CONFIDENCE_THRESHOLD = 0.75

# ─────────────────────────────────────────────────────────────
# TREATMENT DATABASE
# ─────────────────────────────────────────────────────────────

TREATMENTS = {

    "Healthy": {
        "status": "healthy",
        "message": "Your crop is healthy. No treatment needed.",
        "steps": [
            "Continue regular watering.",
            "Maintain proper soil nutrients.",
            "Monitor leaves weekly.",
            "Ensure proper drainage."
        ]
    },

    "Mosaic": {
        "status": "warning",
        "message": "Mosaic disease detected.",
        "steps": [
            "Remove infected plants immediately.",
            "Control aphids and insect vectors.",
            "Use virus-free planting material.",
            "Avoid sharing cutting tools."
        ]
    },

    "RedRot": {
        "status": "danger",
        "message": "Red Rot disease detected.",
        "steps": [
            "Destroy infected plants immediately.",
            "Do not use infected cane for seeding.",
            "Apply fungicide treatment.",
            "Use resistant sugarcane varieties."
        ]
    },

    "Rust": {
        "status": "warning",
        "message": "Rust disease detected.",
        "steps": [
            "Apply recommended fungicide.",
            "Improve field ventilation.",
            "Remove heavily infected leaves.",
            "Monitor nearby crops carefully."
        ]
    },

    "Yellow": {
        "status": "warning",
        "message": "Yellow disease detected.",
        "steps": [
            "Check nutrient deficiency.",
            "Apply balanced fertilizer.",
            "Inspect for pest infestation.",
            "Remove severely affected leaves."
        ]
    },

    "Bacterial Blight": {
        "status": "danger",
        "message": "Bacterial Blight detected.",
        "steps": [
            "Remove infected leaves immediately.",
            "Avoid excess irrigation.",
            "Apply copper-based bactericide.",
            "Disinfect agricultural tools."
        ]
    }
}

# ─────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="CaneCare API",
    description="Sugarcane Disease Detection API using Roboflow",
    version="1.0.0"
)

# ─────────────────────────────────────────────────────────────
# CORS
# ─────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────
# ROOT
# ─────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "CaneCare API is running successfully."
    }

# ─────────────────────────────────────────────────────────────
# HEALTH CHECK
# ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "healthy"
    }

# ─────────────────────────────────────────────────────────────
# PREDICTION ENDPOINT
# ─────────────────────────────────────────────────────────────

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    # ─────────────────────────────────────────────────────────
    # VALIDATE FILE TYPE
    # ─────────────────────────────────────────────────────────

    if file.content_type not in [
        "image/jpeg",
        "image/jpg",
        "image/png"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are allowed."
        )

    # ─────────────────────────────────────────────────────────
    # READ IMAGE
    # ─────────────────────────────────────────────────────────

    contents = await file.read()

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Image size too large. Maximum 10MB allowed."
        )

    # ─────────────────────────────────────────────────────────
    # CONVERT TO BASE64
    # ─────────────────────────────────────────────────────────

    image_b64 = base64.b64encode(contents).decode("utf-8")

    # ─────────────────────────────────────────────────────────
    # CALL ROBOFLOW API
    # ─────────────────────────────────────────────────────────

    try:

        async with httpx.AsyncClient(timeout=30.0) as client:

            response = await client.post(
                ROBOFLOW_URL,
                params={
                    "api_key": ROBOFLOW_API_KEY
                },
                content=image_b64,
                headers={
                    "Content-Type": "application/x-www-form-urlencoded"
                }
            )

            response.raise_for_status()

    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Roboflow API timed out."
        )

    except httpx.HTTPError as e:
        raise HTTPException(
            status_code=502,
            detail=f"Roboflow API error: {str(e)}"
        )

    # ─────────────────────────────────────────────────────────
    # PARSE RESPONSE
    # ─────────────────────────────────────────────────────────

    data = response.json()
    print("ROBOFLOW RESPONSE:", data)

    if "top" not in data:
        raise HTTPException(
            status_code=502,
            detail="Unexpected response from Roboflow API."
        )

    top_class = data["top"]
    confidence = float(data["confidence"])

    # ─────────────────────────────────────────────────────────
    # EXTRACT ALL PROBABILITIES
    # ─────────────────────────────────────────────────────────

    all_probs = {}

    if "predictions" in data:

        predictions = data["predictions"]

        # Case 1: predictions = { "Rust": 0.92 }
        if isinstance(predictions, dict):

            for cls, value in predictions.items():

                try:
                    # Sometimes Roboflow returns: {"confidence": 0.9}
                    if isinstance(value, dict):
                        value = value.get("confidence", 0)

                    all_probs[cls] = round(float(value), 4)

                except Exception:
                    pass

    # Fallback if all_probs is still empty
    if not all_probs:
        all_probs[top_class] = round(confidence, 4)

    # ─────────────────────────────────────────────────────────
    # LOW CONFIDENCE CHECK
    # ─────────────────────────────────────────────────────────

    if confidence < CONFIDENCE_THRESHOLD:

        return {
            "valid": False,
            "message": (
                "Image does not appear to be a clear "
                "sugarcane leaf."
            ),
            "confidence": round(confidence, 4),
            "all_probs": all_probs
        }

    # ─────────────────────────────────────────────────────────
    # GET TREATMENT
    # ─────────────────────────────────────────────────────────

    treatment = TREATMENTS.get(
        top_class,
        {
            "status": "warning",
            "message": f"{top_class} detected.",
            "steps": [
                "Consult an agricultural officer."
            ]
        }
    )

    # ─────────────────────────────────────────────────────────
    # FINAL RESPONSE
    # ─────────────────────────────────────────────────────────

    return {
        "valid": True,
        "disease": top_class,
        "confidence": round(confidence, 4),
        "status": treatment["status"],
        "message": treatment["message"],
        "steps": treatment["steps"],
        "all_probs": all_probs
    }
