from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pickle
import os
from typing import List

app = FastAPI(title="IA Brain Local API", description="Interface pour le modèle LSTM local")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Résolution flexible du chemin du modèle
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
POSSIBLE_MODEL_PATHS = [
    os.path.join(BASE_DIR, "..", "mon_ia_numpy.pkl"),
    os.path.join(BASE_DIR, "mon_ia_numpy.pkl"),
    "mon_ia_numpy.pkl",
    os.path.join(os.getcwd(), "mon_ia_numpy.pkl")
]

class Message(BaseModel):
    role: str # 'user' or 'ai'
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    temperature: float = 0.5

# Variables globales du modèle
model_data = None

def sigmoid(x): 
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def load_model():
    global model_data
    for path in POSSIBLE_MODEL_PATHS:
        if os.path.exists(path):
            try:
                with open(path, 'rb') as f:
                    model_data = pickle.load(f)
                print(f"[OK] Modèle chargé avec succès depuis: {path}")
                return True
            except Exception as e:
                print(f"[WARN] Erreur lors du chargement de {path}: {e}")
    print("[ERROR] Fichier mon_ia_numpy.pkl introuvable dans les chemins testés.")
    return False

@app.on_event("startup")
async def startup_event():
    load_model()

def generate_response(prompt: str, temp: float = 0.5, max_len: int = 150):
    """Génère une réponse en fonction du prompt formaté"""
    if model_data is None:
        return "Le modèle n'est pas encore initialisé."
        
    Wz, Wi, Wf, Wo = model_data['Wz'], model_data['Wi'], model_data['Wf'], model_data['Wo']
    Why = model_data['Why']
    bz, bi, bf, bo, by = model_data['bz'], model_data['bi'], model_data['bf'], model_data['bo'], model_data['by']
    vocab_size, hidden_size = model_data['vocab_size'], model_data['hidden_size']
    char_to_int, int_to_char = model_data['char_to_int'], model_data['int_to_char']
    
    h = np.zeros((hidden_size, 1))
    c = np.zeros((hidden_size, 1))
    
    # 1. Mettre le modèle dans l'état contextuel du prompt
    for char in prompt.lower():
        if char in char_to_int:
            x = np.zeros((vocab_size, 1))
            x[char_to_int[char]] = 1
            concat = np.vstack((x, h))
            z = np.tanh(np.dot(Wz, concat) + bz)
            i = sigmoid(np.dot(Wi, concat) + bi)
            f = sigmoid(np.dot(Wf, concat) + bf)
            o = sigmoid(np.dot(Wo, concat) + bo)
            c = f * c + i * z
            h = o * np.tanh(c)
    
    # 2. Générer la réponse de l'IA
    generated = ""
    last_char = prompt[-1].lower() if prompt and prompt[-1].lower() in char_to_int else list(char_to_int.keys())[0]
    last_char_ix = char_to_int[last_char]
    x = np.zeros((vocab_size, 1))
    x[last_char_ix] = 1
    
    temp = max(0.1, min(temp, 1.5))
    
    for t in range(max_len):
        concat = np.vstack((x, h))
        z = np.tanh(np.dot(Wz, concat) + bz)
        i = sigmoid(np.dot(Wi, concat) + bi)
        f = sigmoid(np.dot(Wf, concat) + bf)
        o = sigmoid(np.dot(Wo, concat) + bo)
        c = f * c + i * z
        h = o * np.tanh(c)
        
        y = np.dot(Why, h) + by
        p = np.exp((y - np.max(y)) / temp)
        p = p / np.sum(p)
        ix = np.random.choice(range(vocab_size), p=p.ravel())
        
        char = int_to_char[ix]
        if char == '\n' or generated.endswith('utilisateur:'):
            break
        
        generated += char
        x = np.zeros((vocab_size, 1))
        x[ix] = 1
        
    clean_res = generated.replace('utilisateur:', '').strip()
    return clean_res if clean_res else "Je vous écoute, comment puis-je vous aider ?"

# Servir directement le frontend HTML à la racine
FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
if os.path.exists(FRONTEND_DIR):
    @app.get("/")
    async def serve_index():
        index_file = os.path.join(FRONTEND_DIR, "index.html")
        if os.path.exists(index_file):
            return FileResponse(index_file)
        return {"message": "Interface IA active. Rendez-vous sur /docs"}

@app.post("/chat")
async def chat(req: ChatRequest):
    global model_data
    if model_data is None and not load_model():
        raise HTTPException(status_code=503, detail="Modèle local en cours de chargement ou absent.")
    
    context_msgs = req.messages[-3:]
    prompt = ""
    for m in context_msgs:
        prefix = "utilisateur: " if m.role == "user" else "ia: "
        prompt += f"{prefix}{m.content} "
    
    prompt += "ia: "
    response = generate_response(prompt, req.temperature)
    return {"response": response}

@app.get("/history")
async def get_history():
    if model_data is None:
        load_model()
    if model_data and 'loss_history' in model_data:
        return {"history": model_data['loss_history']}
    return {"history": []}

@app.get("/status")
async def get_status():
    if model_data is None:
        load_model()
    return {
        "status": "online", 
        "model": model_data.get('architecture', 'LSTM-Numpy') if model_data else "None",
        "vocab_size": model_data.get('vocab_size', 0) if model_data else 0,
        "hidden_size": model_data.get('hidden_size', 0) if model_data else 0
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
