from fastapi import FastAPI, File, HTTPException, UploadFile

from extraction import analyser

app = FastAPI(title="Extraction d'informations par OCR")


@app.post("/extraire")
def extraire(fichier: UploadFile = File(...)):
    if not fichier.filename.lower().endswith((".jpg", ".jpeg", ".png", ".pdf")):
        raise HTTPException(400, "Formats acceptés : jpg, png, pdf")
    try:
        return analyser(fichier.file.read(), fichier.filename)
    except ValueError as erreur:
        raise HTTPException(400, str(erreur))