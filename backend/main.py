from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pickle
import os
from typing import List

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "mon_ia_numpy.pkl"

class Message(BaseModel):
    role: str # 'user' or 'ai'
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    temperature: float = 0.5

# Variables globales du modèle
model_data = None

def sigmoid(x): return 1 / (1 + np.exp(-x))

def load_model():
    global model_data
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
        return True
    return False

@app.on_event("startup")
async def startup_event():
    load_model()

def generate_response(prompt: str, temp: float = 0.5, max_len: int = 150):
    """Génère une réponse en fonction du prompt formaté"""
    Wz, Wi, Wf, Wo = model_data['Wz'], model_data['Wi'], model_data['Wf'], model_data['Wo']
    Why = model_data['Why']
    bz, bi, bf, bo, by = model_data['bz'], model_data['bi'], model_data['bf'], model_data['bo'], model_data['by']
    vocab_size, hidden_size = model_data['vocab_size'], model_data['hidden_size']
    char_to_int, int_to_char = model_data['char_to_int'], model_data['int_to_char']
    
    h = np.zeros((hidden_size, 1))
    c = np.zeros((hidden_size, 1))
    
    # 1. Alimenter le prompt pour mettre le modèle dans l'état contextuel
    for char in prompt.lower():
        if char in char_to_int:
            x = np.zeros((vocab_size, 1))
            x[char_to_int[char]] = 1
            concat = np.vstack((x, h))
            z = np.tanh(np.dot(Wz, concat) + bz)
            i, f, o = sigmoid(np.dot(Wi, concat) + bi), sigmoid(np.dot(Wf, concat) + bf), sigmoid(np.dot(Wo, concat) + bo)
            c = f * c + i * z
            h = o * np.tanh(c)
    
    # 2. Générer la réponse de l'IA
    generated = ""
    last_char_ix = char_to_int[prompt[-1].lower()] if prompt[-1].lower() in char_to_int else 0
    x = np.zeros((vocab_size, 1))
    x[last_char_ix] = 1
    
    for t in range(max_len):
        concat = np.vstack((x, h))
        z = np.tanh(np.dot(Wz, concat) + bz)
        i, f, o = sigmoid(np.dot(Wi, concat) + bi), sigmoid(np.dot(Wf, concat) + bf), sigmoid(np.dot(Wo, concat) + bo)
        c = f * c + i * z
        h = o * np.tanh(c)
        
        y = np.dot(Why, h) + by
        p = np.exp(y / temp) / np.sum(np.exp(y / temp))
        ix = np.random.choice(range(vocab_size), p=p.ravel())
        
        char = int_to_char[ix]
        if char == '\n' or (generated.endswith('utilisateur:')):
            break
        
        generated += char
        x = np.zeros((vocab_size, 1))
        x[ix] = 1
        
    return generated.replace('utilisateur:', '').strip()

@app.post("/chat")
async def chat(req: ChatRequest):
    global model_data
    if model_data is None and not load_model():
        raise HTTPException(status_code=400, detail="Modèle non trouvé.")
    
    # On formatte les derniers messages pour donner du contexte
    # Limité aux 3 derniers messages pour ne pas saturer la petite mémoire de l'IA
    context_msgs = req.messages[-3:]
    prompt = ""
    for m in context_msgs:
        prefix = "utilisateur: " if m.role == "user" else "ia: "
        prompt += f"{prefix}{m.content} "
    
    prompt += "ia: " # L'IA doit répondre après ça
    
    response = generate_response(prompt, req.temperature)
    return {"response": response}

@app.get("/history")
async def get_history():
    if model_data and 'loss_history' in model_data:
        return {"history": model_data['loss_history']}
    return {"history": []}

@app.get("/status")
async def get_status():
    return {"status": "online", "model": model_data.get('architecture', 'Unknown') if model_data else "None"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
