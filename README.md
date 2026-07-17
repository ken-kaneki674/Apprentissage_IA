# 🧠 IA Brain Dashboard

Ce projet est un tableau de bord moderne pour interagir avec une intelligence artificielle entraînée localement. Il s'agit d'un chatbot basé sur un réseau de neurones LSTM (Long Short-Term Memory) implémenté entièrement en NumPy, sans framework de deep learning externe.

## 📖 Description du Projet

**IA Brain Dashboard** est une application web complète qui permet de discuter avec une IA entraînée localement sur votre machine. Le projet se compose de trois parties principales :

- **Module d'entraînement** (`train_ia.py`) : Un réseau LSTM à 256 neurones cachés qui apprent à partir d'un corpus de texte enrichi (dialogues, connaissances générales, culture, science, etc.)
- **Backend API** (`backend/main.py`) : Serveur FastAPI qui charge le modèle entraîné et fournit une API REST pour la génération de texte
- **Interface Frontend** (`frontend/index.html`) : Interface utilisateur moderne avec design glassmorphism, graphiques d'apprentissage et contrôles de température

### Architecture Technique

- **Réseau neuronal** : LSTM (Long Short-Term Memory) avec 256 neurones cachés
- **Niveau de tokenisation** : Character-level (génération caractère par caractère)
- **Optimisation** : RMSprop avec gradient clipping
- **Backend** : FastAPI avec support CORS
- **Frontend** : HTML/CSS/JS vanilla avec Chart.js pour la visualisation
- **Stockage** : Modèle sérialisé en format Pickle (`.pkl`)

### Corpus d'entraînement

L'IA est entraînée sur un corpus de plus de 2000 caractères comprenant :
- Dialogues utilisateur/IA
- Définitions sur l'intelligence artificielle
- Connaissances culturelles (France, Paris)
- Concepts scientifiques (système solaire, deep learning)
- Programmation (Python)
- Humour et blagues

## 🚀 Installation

1. Installe les dépendances nécessaires :
   ```bash
   pip install -r requirements.txt
   ```

2. Assure-toi d'avoir déjà entraîné ton IA en lançant le script principal une fois :
   ```bash
   python train_ia.py
   ```

## 🛠️ Lancement

1. **Lancer le Serveur (Backend) :**
   ```bash
   cd backend
   python main.py
   ```

2. **Ouvrir l'Interface (Frontend) :**
   Ouvre simplement le fichier `frontend/index.html` dans ton navigateur préféré (Chrome, Edge, Firefox).

## ✨ Fonctionnalités

- **Génération en temps réel** : Envoie une phrase de départ et laisse l'IA inventer la suite
- **Réglage de la Créativité** : Utilise le curseur de température pour rendre l'IA plus sage ou plus inventive
- **Design Premium** : Interface en mode sombre avec effets de verre (glassmorphism)
- **Visualisation de l'apprentissage** : Graphique en temps réel de la loss pendant l'entraînement
- **Contexte conversationnel** : L'IA prend en compte les 3 derniers messages pour le contexte
- **Mode ChatGPT** : Interface similaire à ChatGPT pour une expérience utilisateur familière

## 🔧 API Endpoints

Le backend FastAPI expose les endpoints suivants :

- `POST /chat` : Génère une réponse de l'IA
  - Corps : `{"messages": [{"role": "user", "content": "..."}], "temperature": 0.5}`
  - Réponse : `{"response": "..."}`
  
- `GET /history` : Récupère l'historique d'entraînement (loss)
  - Réponse : `{"history": [loss_values]}`
  
- `GET /status` : Vérifie le statut du serveur et du modèle
  - Réponse : `{"status": "online", "model": "LSTM-256-Chat"}`

## 📁 Structure du Projet

```
Apprentissage_IA/
├── train_ia.py          # Script d'entraînement du modèle LSTM
├── mon_ia_numpy.pkl      # Modèle entraîné sérialisé
├── requirements.txt      # Dépendances Python
├── backend/
│   └── main.py          # Serveur FastAPI avec endpoints
└── frontend/
    └── index.html       # Interface utilisateur
```
