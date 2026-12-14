
from fastapi import FastAPI, UploadFile, File, HTTPException, Query

import pijplijn
import math
import numpy as np
import base64
import cv2

app = FastAPI()

# ------------------------------------------------------------
# Gezicht herkenning
# ------------------------------------------------------------

def make_json_safe(data):
    if isinstance(data, dict):
        return {key: make_json_safe(value) for key, value in data.items()}

    if isinstance(data, list):
        return [make_json_safe(value) for value in data]

    if isinstance(data, (float, np.floating)):
        return float(data) if math.isfinite(float(data)) else None

    if isinstance(data, np.integer):
        return int(data)

    return data


@app.get("/")
def home():
    return {"bericht": "De API werkt!"}


@app.post("/beoordeel")
async def beoordeel(foto: UploadFile = File(...)):
    inhoud = await foto.read()

    try:
        afbeelding = pijplijn.lees_upload(inhoud)

        # Assess original image and then blur and reassess
        resultaten, vervaagde_afbeelding = pijplijn.beoordeel_met_blur(afbeelding)

        # Encode blurred image as Base64
        if vervaagde_afbeelding is not None:
            success, buffer = cv2.imencode(".jpg", vervaagde_afbeelding)

            if success:
                resultaten["afbeelding_blurred"] = (
                    "data:image/jpeg;base64,"
                    + base64.b64encode(buffer).decode("utf-8")
                )

        return make_json_safe(resultaten)

    except Exception as fout:
        raise HTTPException(status_code=400, detail=str(fout))
    
# ------------------------------------------------------------
# Natuur herkenning
# ------------------------------------------------------------

@app.post("/kleur")
async def kleur(
    foto: UploadFile = File(...),
    verwacht: str = Query(...)
):
    if verwacht not in ["bos", "woestijn", "water"]:
        raise HTTPException(
            status_code=400,
            detail="Ongeldig landschap. Kies bos, woestijn of water."
        )

    inhoud = await foto.read()

    try:
        afbeelding = pijplijn.lees_upload(inhoud)

        resultaat = pijplijn.herken_landschap(afbeelding)

        voorspeld = resultaat["landschap"]

        if voorspeld == verwacht:
            bericht = f"Normaal: het landschap is {voorspeld}."
        else:
            bericht = (
                f"WAARSCHUWING: verwacht {verwacht}, "
                f"maar herkend als {voorspeld}!"
            )

        resultaat["verwacht"] = verwacht
        resultaat["bericht"] = bericht

        return make_json_safe(resultaat)

    except Exception as fout:
        raise HTTPException(status_code=400, detail=str(fout))