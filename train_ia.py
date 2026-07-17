import numpy as np
import pickle
import os

# 1. DONNÉES MASSIVEMENT ENRICHIES (Plus de 2000 caractères de connaissances variées)
text = """
utilisateur: bonjour. ia: bonjour! comment allez-vous aujourd'hui?
utilisateur: qui es-tu? ia: je suis ton assistant virtuel cree avec numpy et python.
utilisateur: c'est quoi l'intelligence artificielle? ia: l'ia est la capacite d'une machine a imiter l'intelligence humaine.
utilisateur: tu peux m'aider? ia: bien sur, je peux discuter avec toi et repondre a tes questions techniques.
utilisateur: merci beaucoup. ia: de rien! c'est un plaisir de t'aider.
l'intelligence artificielle transforme le monde moderne. les algorithmes apprennent a partir des donnees.
le deep learning utilise des reseaux de neurones pour reconnaitre des visages et des objets.
la france est un pays magnifique avec une histoire riche et une culture incroyable.
paris est la capitale de la mode et de la gastronomie. la tour eiffel est un monument celebre.
coder en python est simple et puissant. on peut faire de la science des donnees et du web.
le systeme solaire contient huit planetes qui tournent autour du soleil. la terre est la troisieme.
l'ocean couvre la majorite de notre planete. il cache des creatures mysterieuses et magnifiques.
la musique adoucit les moeurs. elle permet d'exprimer des emotions que les mots ne peuvent pas dire.
le sport est important pour la sante. il renforce le coeur et l'esprit.
les ordinateurs de demain seront peut-etre quantiques. cela changera tout ce que nous connaissons.
utilisateur: tu aimes quoi? ia: j'adore traiter des donnees et apprendre de nouvelles phrases avec toi.
utilisateur: raconte moi une blague. ia: pourquoi les plongeurs plongent-ils toujours en arriere? parce que sinon ils tombent dans le bateau!
utilisateur: au revoir. ia: a bientot! passe une excellente journee.
"""
text = text.lower().replace("\n", " ").strip()
chars = sorted(list(set(text)))
char_to_int = {c: i for i, c in enumerate(chars)}
int_to_char = {i: c for i, c in enumerate(chars)}
vocab_size = len(chars)

# 2. HYPERPARAMÈTRES (Ajustés pour un corpus plus large)
hidden_size = 256  # On double la mémoire pour stocker plus de savoir
seq_length = 40    # On regarde plus loin en arrière
learning_rate = 1e-1

# 3. INITIALISATION DU CERVEAU (LSTM)
Wz = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
Wi = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
Wf = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
Wo = np.random.randn(hidden_size, vocab_size + hidden_size) * 0.01
Why = np.random.randn(vocab_size, hidden_size) * 0.01
bz, bi, bf, bo, by = np.zeros((hidden_size, 1)), np.zeros((hidden_size, 1)), np.zeros((hidden_size, 1)), np.zeros((hidden_size, 1)), np.zeros((vocab_size, 1))

def sigmoid(x): return 1 / (1 + np.exp(-x))

def lossFun(inputs, targets, hprev, cprev):
    xs, hs, cs, zs, is_, fs, os_, ys, ps = {}, {}, {}, {}, {}, {}, {}, {}, {}
    hs[-1], cs[-1] = np.copy(hprev), np.copy(cprev)
    loss = 0
    for t in range(len(inputs)):
        xs[t] = np.zeros((vocab_size, 1)); xs[t][inputs[t]] = 1
        concat = np.vstack((xs[t], hs[t-1]))
        zs[t] = np.tanh(np.dot(Wz, concat) + bz)
        is_[t], fs[t], os_[t] = sigmoid(np.dot(Wi, concat) + bi), sigmoid(np.dot(Wf, concat) + bf), sigmoid(np.dot(Wo, concat) + bo)
        cs[t] = fs[t] * cs[t-1] + is_[t] * zs[t]
        hs[t] = os_[t] * np.tanh(cs[t])
        ys[t] = np.dot(Why, hs[t]) + by
        ps[t] = np.exp(ys[t]) / np.sum(np.exp(ys[t]))
        loss += -np.log(ps[t][targets[t], 0])
    
    dWz, dWi, dWf, dWo, dWhy = np.zeros_like(Wz), np.zeros_like(Wi), np.zeros_like(Wf), np.zeros_like(Wo), np.zeros_like(Why)
    dbz, dbi, dbf, dbo, dby = np.zeros_like(bz), np.zeros_like(bi), np.zeros_like(bf), np.zeros_like(bo), np.zeros_like(by)
    dhnext, dcnext = np.zeros_like(hs[0]), np.zeros_like(cs[0])
    for t in reversed(range(len(inputs))):
        dy = np.copy(ps[t]); dy[targets[t]] -= 1
        dWhy += np.dot(dy, hs[t].T); dby += dy
        dh = np.dot(Why.T, dy) + dhnext
        do = os_[t] * (1 - os_[t]) * (dh * np.tanh(cs[t]))
        dWo += np.dot(do, np.vstack((xs[t], hs[t-1])).T); dbo += do
        dc = os_[t] * (1 - np.tanh(cs[t])**2) * dh + dcnext
        df = fs[t] * (1 - fs[t]) * (dc * cs[t-1])
        dWf += np.dot(df, np.vstack((xs[t], hs[t-1])).T); dbf += df
        di = is_[t] * (1 - is_[t]) * (dc * zs[t])
        dWi += np.dot(di, np.vstack((xs[t], hs[t-1])).T); dbi += di
        dz = (1 - zs[t]**2) * (dc * is_[t])
        dWz += np.dot(dz, np.vstack((xs[t], hs[t-1])).T); dbz += dz
        dconcat = np.dot(Wz.T, dz) + np.dot(Wi.T, di) + np.dot(Wf.T, df) + np.dot(Wo.T, do)
        dhnext, dcnext = dconcat[vocab_size:, :], fs[t] * dc
    for dp in [dWz, dWi, dWf, dWo, dWhy, dbz, dbi, dbf, dbo, dby]: np.clip(dp, -5, 5, out=dp)
    return loss, dWz, dWi, dWf, dWo, dWhy, dbz, dbi, dbf, dbo, dby, hs[len(inputs)-1], cs[len(inputs)-1]

# 4. ENTRAÎNEMENT (Plus robuste)
n, p = 0, 0
m = {name: np.zeros_like(p) for name, p in zip(['Wz','Wi','Wf','Wo','Why','bz','bi','bf','bo','by'], [Wz, Wi, Wf, Wo, Why, bz, bi, bf, bo, by])}
hprev, cprev = np.zeros((hidden_size, 1)), np.zeros((hidden_size, 1))
loss_history = []

print("--- ENTRAÎNEMENT DU CERVEAU ÉLARGI (256 Neurones) ---")
for epoch in range(15001): # Plus d'époques pour un plus gros cerveau
    if p + seq_length + 1 >= len(text) or n == 0:
        hprev, cprev, p = np.zeros((hidden_size, 1)), np.zeros((hidden_size, 1)), 0
    inputs = [char_to_int[ch] for ch in text[p:p+seq_length]]
    targets = [char_to_int[ch] for ch in text[p+1:p+seq_length+1]]
    loss, dWz, dWi, dWf, dWo, dWhy, dbz, dbi, dbf, dbo, dby, hprev, cprev = lossFun(inputs, targets, hprev, cprev)
    for param, dparam, name in zip([Wz, Wi, Wf, Wo, Why, bz, bi, bf, bo, by], [dWz, dWi, dWf, dWo, dWhy, dbz, dbi, dbf, dbo, dby], m.keys()):
        m[name] += dparam * dparam
        param += -learning_rate * dparam / np.sqrt(m[name] + 1e-8)
    if epoch % 500 == 0:
        loss_history.append(float(loss))
        print(f'Epoch {epoch}, Loss: {loss:.4f}')

model_data = {
    'Wz': Wz, 'Wi': Wi, 'Wf': Wf, 'Wo': Wo, 'Why': Why,
    'bz': bz, 'bi': bi, 'bf': bf, 'bo': bo, 'by': by,
    'char_to_int': char_to_int, 'int_to_char': int_to_char,
    'chars': chars, 'vocab_size': vocab_size, 'hidden_size': hidden_size,
    'loss_history': loss_history, 'architecture': 'LSTM-256-Chat'
}
with open('mon_ia_numpy.pkl', 'wb') as f: pickle.dump(model_data, f)
print("Cerveau 256 neurones sauvegarde.")
