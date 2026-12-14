"""
pipeline.py

Gecombineerde inspectiepipeline voor gezichts-/pasfoto-afbeeldingen.

Benodigde bestanden in dezelfde map:
- autoencoder_dense_16.keras
- autoencoder_dense_64.keras
- autoencoder_dense_256.keras
- autoencoder_cnn.keras
- grens.json

De pipeline gebruikt dezelfde basisverwerking als het notebook:
grijswaarden, 64x64 pixels en normalisatie naar [0, 1].

Let op: de vier autoencoders en de kwaliteitscontroles zijn getraind/
afgesteld op de volledige 64x64-afbeelding, niet op een face crop.
"""

from pathlib import Path
import json

import cv2
import numpy as np
import tensorflow as tf


# ------------------------------------------------------------
# Bestanden en instellingen
# ------------------------------------------------------------

MAP = Path(__file__).resolve().parent
IMAGE_SIZE = (64, 64)

MODEL_BESTANDEN = {
    16: MAP / "autoencoder_dense_16.keras",
    64: MAP / "autoencoder_dense_64.keras",
    256: MAP / "autoencoder_dense_256.keras",
    "cnn": MAP / "autoencoder_cnn.keras",
}
GRENS_BESTAND = MAP / "grens.json"


def _vereiste_bestanden_controleren():
    ontbrekend = [
        str(pad) for pad in [*MODEL_BESTANDEN.values(), GRENS_BESTAND]
        if not pad.is_file()
    ]
    if ontbrekend:
        lijst = "\n".join(f"- {naam}" for naam in ontbrekend)
        raise FileNotFoundError(
            "De volgende pipelinebestanden ontbreken:\n"
            f"{lijst}\n\n"
            "Plaats deze bestanden in dezelfde map als pipeline.py."
        )


_vereiste_bestanden_controleren()

with GRENS_BESTAND.open("r", encoding="utf-8") as bestand:
    INSTELLINGEN = json.load(bestand)

# De sleutels komen overeen met de exportcel uit het notebook.
VERWACHTE_SLEUTELS = ["dense_16", "dense_64", "dense_256", "cnn", "kwaliteit"]
ontbrekende_sleutels = [
    sleutel for sleutel in VERWACHTE_SLEUTELS
    if sleutel not in INSTELLINGEN
]
if ontbrekende_sleutels:
    raise ValueError(
        "grens.json heeft niet de verwachte structuur. "
        f"Ontbrekende sleutels: {ontbrekende_sleutels}. "
        "Gebruik de exportcel uit het notebook om grens.json opnieuw op te slaan."
    )

DREMPELS = {
    16: float(INSTELLINGEN["dense_16"]),
    64: float(INSTELLINGEN["dense_64"]),
    256: float(INSTELLINGEN["dense_256"]),
    "cnn": float(INSTELLINGEN["cnn"]),
}
KWALITEITSDREMPELS = {
    naam: float(waarde)
    for naam, waarde in INSTELLINGEN["kwaliteit"].items()
}

VERWACHTE_KWALITEITSSIGNALEN = {
    "black_bars", "grain", "black_spots", "overexposure"
}
ontbrekende_kwaliteit = VERWACHTE_KWALITEITSSIGNALEN - set(KWALITEITSDREMPELS)
if ontbrekende_kwaliteit:
    raise ValueError(
        "De kwaliteitsdrempels in grens.json missen: "
        f"{sorted(ontbrekende_kwaliteit)}"
    )


# ------------------------------------------------------------
# Modellen laden
# ------------------------------------------------------------

MODELLEN = {
    16: tf.keras.models.load_model(MODEL_BESTANDEN[16], compile=False),
    64: tf.keras.models.load_model(MODEL_BESTANDEN[64], compile=False),
    256: tf.keras.models.load_model(MODEL_BESTANDEN[256], compile=False),
    "cnn": tf.keras.models.load_model(MODEL_BESTANDEN["cnn"], compile=False),
}


# ------------------------------------------------------------
# Haar Cascade laden
# ------------------------------------------------------------

cascade_pad = (
    Path(cv2.data.haarcascades)
    / "haarcascade_frontalface_default.xml"
)
FACE_CASCADE = cv2.CascadeClassifier(str(cascade_pad))

if FACE_CASCADE.empty():
    raise RuntimeError(
        "Haar Cascade kon niet worden geladen. Controleer je OpenCV-installatie."
    )


# ------------------------------------------------------------
# Afbeelding inlezen en voorbewerken
# ------------------------------------------------------------

def lees_upload(bestand_bytes):
    """Zet geüploade afbeeldingsbytes om naar een BGR-afbeelding."""
    if not isinstance(bestand_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("bestand_bytes moet bytes bevatten.")

    buffer = np.frombuffer(bestand_bytes, dtype=np.uint8)
    afbeelding = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

    if afbeelding is None:
        raise ValueError("Het bestand kon niet als afbeelding worden gelezen.")

    return afbeelding


def _naar_grijs_64(afbeelding):
    """Maak een grijswaardenafbeelding van 64x64 pixels."""
    if afbeelding is None or not isinstance(afbeelding, np.ndarray):
        raise ValueError("Er is geen geldige afbeelding meegegeven.")
    if afbeelding.size == 0:
        raise ValueError("De afbeelding is leeg.")

    if afbeelding.ndim == 2:
        grijs = afbeelding
    elif afbeelding.ndim == 3 and afbeelding.shape[2] == 4:
        grijs = cv2.cvtColor(afbeelding, cv2.COLOR_BGRA2GRAY)
    elif afbeelding.ndim == 3 and afbeelding.shape[2] == 3:
        grijs = cv2.cvtColor(afbeelding, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(
            "Onbekend afbeeldingsformaat. Verwacht grijswaarden, BGR of BGRA."
        )

    grijs = cv2.resize(grijs, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return grijs


def naar_pasfoto(afbeelding):
    """
    Compatibele voorbewerkingsfunctie.
    Retourneert een 64x64 grijswaardenafbeelding met waarden tussen 0 en 1.
    """
    grijs = _naar_grijs_64(afbeelding)
    return grijs.astype(np.float32) / 255.0


def knip_gezicht(afbeelding):
    """
    Detecteert het grootste gezicht in de 64x64-afbeelding.

    Retourneert (gezicht, bbox). Als geen gezicht is gevonden:
    (None, None). De bbox is (x, y, breedte, hoogte) op 64x64-schaal.
    """
    grijs = _naar_grijs_64(afbeelding)
    gezichten = FACE_CASCADE.detectMultiScale(
        grijs,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(12, 12),
    )

    if len(gezichten) == 0:
        return None, None

    x, y, breedte, hoogte = max(
        gezichten, key=lambda vak: int(vak[2]) * int(vak[3])
    )
    gezicht = grijs[y:y + hoogte, x:x + breedte]
    gezicht = cv2.resize(gezicht, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    gezicht = gezicht.astype(np.float32) / 255.0

    return gezicht[..., np.newaxis], (
        int(x), int(y), int(breedte), int(hoogte)
    )


# ------------------------------------------------------------
# Kwaliteitscontroles uit hoofdstuk 4/7
# ------------------------------------------------------------

def bereken_kwaliteitssignalen(grijs_0_255):
    """
    Berekent dezelfde vier soorten kwaliteitskenmerken als het notebook.
    Input: 64x64 grijswaardenafbeelding met waarden 0..255.
    """
    img = np.asarray(grijs_0_255, dtype=np.uint8)
    hoogte, breedte = img.shape
    rand = max(1, int(round(min(hoogte, breedte) * 0.08)))

    randen = [
        img[:rand, :],
        img[-rand:, :],
        img[:, :rand],
        img[:, -rand:],
    ]
    black_bars = max(float(np.mean(randvlak < 20)) for randvlak in randen)

    img_float = img.astype(np.float32)
    mediaan = cv2.medianBlur(img, 3).astype(np.float32)
    residu = img_float - mediaan
    grain = float(np.std(residu))

    # Donkere verbonden componenten in het binnengebied.
    binnen = img[rand:hoogte-rand, rand:breedte-rand]
    if binnen.size == 0:
        black_spots = 0.0
    else:
        donker = (binnen < 25).astype(np.uint8)
        aantal, labels, stats, _ = cv2.connectedComponentsWithStats(
            donker, connectivity=8
        )
        min_oppervlak = max(5, int(round(0.001 * img.size)))
        max_oppervlak = int(round(0.20 * img.size))
        pixels_in_vlekken = 0

        for label in range(1, aantal):
            oppervlak = int(stats[label, cv2.CC_STAT_AREA])
            if min_oppervlak <= oppervlak <= max_oppervlak:
                pixels_in_vlekken += oppervlak

        black_spots = float(pixels_in_vlekken / img.size)

    overexposure = float(np.mean(img >= 250))

    return {
        "black_bars": black_bars,
        "grain": grain,
        "black_spots": black_spots,
        "overexposure": overexposure,
    }


# ------------------------------------------------------------
# Modelvoorspellingen
# ------------------------------------------------------------

def _voorspel(model, invoer):
    """Voer een modelvoorspelling uit en geef een numpy-array terug."""
    resultaat = model.predict(invoer, verbose=0)
    return np.asarray(resultaat, dtype=np.float32)


def _mse_per_afbeelding(origineel, reconstructie):
    return float(np.mean(np.square(origineel - reconstructie)))


# ------------------------------------------------------------
# Hoofdfunctie
# ------------------------------------------------------------

def beoordeel(afbeelding):
    """
    Beoordeel een afbeelding met:
    - dense autoencoder met bottleneck 16, 64 en 256;
    - CNN-autoencoder;
    - Haar Cascade-gezichtsdetectie;
    - vier kwaliteitscontroles.

    Eén of meer afwijkende signalen betekent 'abnormaal'.

    De functie retourneert onder andere:
    abnormaal, reden, score, grens, gezichtsvak en foutkaart.
    """
    origineel_formaat = afbeelding.shape[:2]  # hoogte, breedte
    grijs = _naar_grijs_64(afbeelding)
    genormaliseerd = grijs.astype(np.float32) / 255.0

    # Dense modellen verwachten (batch, 4096).
    dense_invoer = genormaliseerd.reshape(1, 64 * 64)

    scores = {}
    reconstructies = {}

    for bottleneck in (16, 64, 256):
        model = MODELLEN[bottleneck]
        reconstructie = _voorspel(model, dense_invoer)
        reconstructie = reconstructie.reshape(1, 64, 64)
        fout = _mse_per_afbeelding(
            genormaliseerd[np.newaxis, ...], reconstructie
        )
        scores[f"dense_{bottleneck}"] = fout
        reconstructies[f"dense_{bottleneck}"] = reconstructie[0]

    # CNN verwacht (batch, 64, 64, 1).
    cnn_invoer = genormaliseerd[np.newaxis, ..., np.newaxis]
    cnn_reconstructie = _voorspel(MODELLEN["cnn"], cnn_invoer)

    if cnn_reconstructie.shape != cnn_invoer.shape:
        raise ValueError(
            "De uitvoer van de CNN-autoencoder heeft vorm "
            f"{cnn_reconstructie.shape}; verwacht {cnn_invoer.shape}."
        )

    cnn_reconstructie_2d = cnn_reconstructie[0, :, :, 0]
    cnn_score = _mse_per_afbeelding(cnn_invoer, cnn_reconstructie)
    scores["cnn"] = cnn_score

    # Gezichtsdetectie op dezelfde 64x64-afbeelding als in het notebook.
    gezichten = FACE_CASCADE.detectMultiScale(
        grijs,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(12, 12),
    )
    gezicht_gevonden = len(gezichten) > 0

    bbox_origineel = None
    if gezicht_gevonden:
        x, y, w, h = max(
            gezichten, key=lambda vak: int(vak[2]) * int(vak[3])
        )
        schaal_x = origineel_formaat[1] / 64.0
        schaal_y = origineel_formaat[0] / 64.0
        bbox_origineel = (
            int(round(x * schaal_x)),
            int(round(y * schaal_y)),
            int(round(w * schaal_x)),
            int(round(h * schaal_y)),
        )

    # Kwaliteitskenmerken.
    kwaliteitsscores = bereken_kwaliteitssignalen(grijs)

    # Elk signaal wordt afzonderlijk met zijn eigen drempel vergeleken.
    controles = {
        f"dense_{b}": scores[f"dense_{b}"] > DREMPELS[b]
        for b in (16, 64, 256)
    }
    controles["cnn"] = scores["cnn"] > DREMPELS["cnn"]
    controles["geen_gezicht"] = not gezicht_gevonden

    for naam, waarde in kwaliteitsscores.items():
        controles[naam] = waarde > KWALITEITSDREMPELS[naam]

    abnormaal = any(controles.values())

    redenen = [
        naam for naam, afwijkend in controles.items() if afwijkend
    ]
    if not gezicht_gevonden:
        redenen.insert(0, "geen_gezicht")

    # Een samenvattende score: grootste verhouding tussen meting en drempel.
    # Dit is een dimensieloze afwijkingsfactor; >1 betekent drempel overschreden.
    verhoudingen = {}
    for naam, waarde in scores.items():
        drempel = DREMPELS[
            int(naam.split("_")[1]) if naam.startswith("dense_") else "cnn"
        ]
        verhoudingen[naam] = (
            float(waarde / drempel) if drempel > 0 else
            (float("inf") if waarde > 0 else 0.0)
        )

    for naam, waarde in kwaliteitsscores.items():
        drempel = KWALITEITSDREMPELS[naam]
        verhoudingen[naam] = (
            float(waarde / drempel) if drempel > 0 else
            (float("inf") if waarde > 0 else 0.0)
        )

    score = max(verhoudingen.values()) if verhoudingen else 0.0

    # Pixelgewijze absolute CNN-reconstructiefout, teruggeschaald naar 0..255.
    foutkaart_array = np.abs(genormaliseerd - cnn_reconstructie_2d)
    foutkaart_array = np.clip(foutkaart_array * 255.0, 0, 255).astype(np.uint8)

    # Behoud de foutkaart-structuur van de eerder gebruikte pipeline.
    foutkaart = {
        "foutkaart": foutkaart_array.tolist()
    }

    return {
        "abnormaal": bool(abnormaal),
        "reden": redenen if redenen else ["geen_afwijkingen"],
        "score": float(score),
        # De gecombineerde score is een verhouding; de grens is daarom 1.0.
        "grens": 1.0,
        "gezichtsvak": bbox_origineel,
        "foutkaart": foutkaart,
        "scores": scores,
        "drempels": {
            str(naam): float(waarde)
            for naam, waarde in DREMPELS.items()
        },
        "kwaliteitsscores": kwaliteitsscores,
        "kwaliteitsdrempels": KWALITEITSDREMPELS,
        "controles": controles,
    }


# ------------------------------------------------------------
# Optionele helper om direct een bestand te beoordelen
# ------------------------------------------------------------

def beoordeel_bestand(pad):
    """Lees een afbeeldingsbestand vanaf schijf en beoordeel het."""
    pad = Path(pad)
    if not pad.is_file():
        raise FileNotFoundError(f"Afbeelding niet gevonden: {pad}")

    afbeelding = cv2.imread(str(pad), cv2.IMREAD_COLOR)
    if afbeelding is None:
        raise ValueError(f"Afbeelding kon niet worden geopend: {pad}")

    return beoordeel(afbeelding)

# ------------------------------------------------------------
# Blur functie + detectie na blur
# ------------------------------------------------------------
def beoordeel_met_blur(image):
    # Stage 1: assess the original photo
    origineel_resultaat = beoordeel(image)

    gezichtsvak = origineel_resultaat.get("gezichtsvak")

    # Only blur if the original photo passes and a face was detected
    if origineel_resultaat["abnormaal"] or gezichtsvak is None:
        return {
            "origineel": origineel_resultaat,
            "blur": None,
            "blur_toegepast": False,
            "reden": "Originele foto is afgekeurd of er is geen gezicht gevonden."
        }, None

    # Stage 2: blur the detected face
    x, y, w, h = map(int, gezichtsvak)

    vervaagd = image.copy()
    gezicht = vervaagd[y:y+h, x:x+w]

    if gezicht.size == 0:
        return {
            "origineel": origineel_resultaat,
            "blur": None,
            "blur_toegepast": False,
            "reden": "Gezichtsvlak kon niet worden verwerkt."
        }, None

    # Gaussian blur
    kernel = max(31, (min(w, h) // 3) | 1)

    vervaagd[y:y+h, x:x+w] = cv2.GaussianBlur(
        gezicht,
        (kernel, kernel),
        0
    )

    # Stage 3: assess the blurred photo again
    blur_resultaat = beoordeel(vervaagd)

    return {
        "origineel": origineel_resultaat,
        "blur": blur_resultaat,
        "blur_toegepast": True,
        "reden": "Gezicht herkend, vervaagd en opnieuw beoordeeld."
    }, vervaagd
    
    
# ------------------------------------------------------------
# Natuur herkenning
# ------------------------------------------------------------
def laad_landschap_referenties():
    bestand_pad = Path(__file__).resolve().parent / "landschappen.json"

    with open(bestand_pad, "r") as bestand:
        return json.load(bestand)


def kleurverdeling(foto):
    foto_rgb = cv2.cvtColor(foto, cv2.COLOR_BGR2RGB)

    pixels = foto_rgb.shape[0] * foto_rgb.shape[1]
    rijtjes = []

    for kanaal in range(3):
        telling = cv2.calcHist(
            [foto_rgb],
            [kanaal],
            None,
            [16],
            [0, 256]
        )

        rijtjes.append(telling.ravel() / pixels)

    return np.concatenate(rijtjes)


def herken_landschap(foto):
    referenties = laad_landschap_referenties()
    verdeling = kleurverdeling(foto)

    verschillen = {}

    for landschap, referentie in referenties.items():
        referentie = np.array(referentie)

        verschillen[landschap] = float(
            np.sum(np.abs(verdeling - referentie))
        )

    voorspelling = min(verschillen, key=verschillen.get)

    return {
        "landschap": voorspelling,
        "verschillen": verschillen,
        "kleurverdeling": verdeling.tolist()
    }