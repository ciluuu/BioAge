"""FT-Transformer ecrit en PyTorch, avec trois representations des biomarqueurs manquants.

Chaque variable devient un token, un vecteur de DIM_TOKEN nombres :
    - age et biomarqueurs (valeurs centrees-reduites) : x_j * W_j + b_j ;
    - sexe : un vecteur appris pour homme, un pour femme.
Un token CLS est ajoute ; la prediction se fait a partir de sa sortie.

Trois facons de representer un biomarqueur manquant (MODES) :
    "moyenne"            : la valeur vaut 0 (la moyenne du train), sans autre signal.
                           Son token vaut alors b_j, comme une valeur egale a la moyenne ;
    "moyenne_indicateur" : la valeur vaut 0, et 9 tokens en plus disent, pour chaque
                           biomarqueur, s'il est present ou manquant (comme l'ancien FT) ;
    "token_appris"       : le token du biomarqueur est remplace par un vecteur appris,
                           propre a ce biomarqueur.
Tout le reste (architecture, entrainement) est identique entre les trois modes.

Convention des colonnes de X : 0 = age, 1 = est_femme, 2..10 = les 9 biomarqueurs.
"""
import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

NB_FEATURES = 11
NB_BIOMARQUEURS = 9
MODES = ("moyenne", "moyenne_indicateur", "token_appris")
# Les premiers modeles enregistres disaient "jeton" au lieu de "token" : on traduit
# leurs noms au chargement, pour ne pas devoir les reentrainer.
ANCIENS_NOMS_MODES = {"jeton_appris": "token_appris"}
DIM_TOKEN = 32
NB_TETES = 8
NB_BLOCS = 3
DROPOUT = 0.1


class FTTransformer(nn.Module):
    """FT-Transformer pour nos 11 entrees. Classe imposee par PyTorch."""

    def __init__(self, mode, dim=DIM_TOKEN, nb_tetes=NB_TETES, nb_blocs=NB_BLOCS,
                 dropout=DROPOUT):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode inconnu : {mode} (attendu : {MODES})")
        self.mode = mode
        self.reglages = {"dim": dim, "nb_tetes": nb_tetes, "nb_blocs": nb_blocs, "dropout": dropout}
        borne = 1 / np.sqrt(dim)

        # age + 9 biomarqueurs : un vecteur poids W_j et un vecteur biais b_j par variable
        self.poids_num = nn.Parameter(torch.empty(1 + NB_BIOMARQUEURS, dim).uniform_(-borne, borne))
        self.biais_num = nn.Parameter(torch.empty(1 + NB_BIOMARQUEURS, dim).uniform_(-borne, borne))
        self.token_sexe = nn.Embedding(2, dim)
        self.token_cls = nn.Parameter(torch.empty(1, 1, dim).uniform_(-borne, borne))

        if mode == "moyenne_indicateur":
            # pour chaque biomarqueur : un vecteur "present" (indice 0) et un "manquant" (indice 1)
            self.tokens_indicateur = nn.Parameter(
                torch.empty(NB_BIOMARQUEURS, 2, dim).uniform_(-borne, borne))
        if mode == "token_appris":
            self.tokens_manquant = nn.Parameter(
                torch.empty(NB_BIOMARQUEURS, dim).uniform_(-borne, borne))

        couche = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nb_tetes, dim_feedforward=4 * dim, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.encodeur = nn.TransformerEncoder(couche, num_layers=nb_blocs,
                                              enable_nested_tensor=False)
        self.tete = nn.Sequential(nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, 1))

    def forward(self, x_num, sexe, masque_bio):
        """Renvoie un logit par personne.

        Parameters
        ----------
        x_num : torch.Tensor (n, 10)
            Age puis 9 biomarqueurs, centres-reduits, 0 si manquant.
        sexe : torch.Tensor (n,)
            0 homme, 1 femme (entiers).
        masque_bio : torch.Tensor (n, 9)
            1 si le biomarqueur est present, 0 s'il manque.
        """
        tokens_num = x_num.unsqueeze(-1) * self.poids_num + self.biais_num   # (n, 10, dim)
        tokens_age = tokens_num[:, :1]
        tokens_bio = tokens_num[:, 1:]

        if self.mode == "token_appris":
            present = masque_bio.unsqueeze(-1)
            tokens_bio = present * tokens_bio + (1 - present) * self.tokens_manquant

        tokens = [
            self.token_cls.expand(len(x_num), -1, -1),
            tokens_age,
            self.token_sexe(sexe).unsqueeze(1),
            tokens_bio,
        ]
        if self.mode == "moyenne_indicateur":
            indices = (1 - masque_bio).long()                                 # 0 present, 1 manquant
            tokens.append(self.tokens_indicateur[torch.arange(NB_BIOMARQUEURS), indices])

        sortie = self.encodeur(torch.cat(tokens, dim=1))
        return self.tete(sortie[:, 0])


def construire_modele(mode, graine=42, **reglages):
    """Fabrique un FT-Transformer neuf, avec graine fixee pour la reproductibilite.

    reglages : dim, nb_tetes, nb_blocs, dropout (valeurs par defaut sinon).
    """
    torch.manual_seed(graine)
    return FTTransformer(mode, **reglages)


def compter_parametres(modele):
    """Nombre de parametres appris."""
    return int(sum(p.numel() for p in modele.parameters()))


def standardiser(X_reference):
    """Moyennes et ecarts-types des 11 colonnes ; le sexe (colonne 1) reste en 0/1.

    Parameters
    ----------
    X_reference : np.ndarray (n, 11)
        Donnees de reference (partie apprentissage seulement).

    Returns
    -------
    moyennes, ecarts_types : np.ndarray (11,)
    """
    moyennes = X_reference.mean(axis=0)
    ecarts_types = X_reference.std(axis=0) + 1e-8
    moyennes[1], ecarts_types[1] = 0.0, 1.0
    return moyennes.astype(np.float32), ecarts_types.astype(np.float32)


def preparer_entrees(X, masque, moyennes, ecarts_types):
    """Centre-reduit X, met 0 (la moyenne) aux biomarqueurs manquants.

    Parameters
    ----------
    X : np.ndarray (n, 11)
        Valeurs brutes (CRP deja en log1p) ; les valeurs manquantes sont ignorees.
    masque : np.ndarray (n, 11)
        1 present, 0 manquant (age et sexe toujours a 1).
    moyennes, ecarts_types : np.ndarray (11,)
        Renvoyes par `standardiser`.

    Returns
    -------
    tuple de torch.Tensor
        x_num (n, 10), sexe (n,), masque_bio (n, 9).
    """
    X_std = ((X - moyennes) / ecarts_types).astype(np.float32) * masque
    x_num = np.concatenate([X_std[:, :1], X_std[:, 2:]], axis=1)
    sexe = X[:, 1].astype(np.int64)
    masque_bio = masque[:, 2:].astype(np.float32)
    return torch.from_numpy(x_num), torch.from_numpy(sexe), torch.from_numpy(masque_bio)


def predire_probas(modele, x_num, sexe, masque_bio, taille_lot=2048):
    """Probabilites de deces a 10 ans, par lots pour limiter la memoire."""
    modele.eval()
    probas = []
    with torch.no_grad():
        for debut in range(0, len(x_num), taille_lot):
            fin = debut + taille_lot
            logits = modele(x_num[debut:fin], sexe[debut:fin], masque_bio[debut:fin])
            probas.append(torch.sigmoid(logits.squeeze(-1)).numpy())
    return np.concatenate(probas)


def entrainer_avec_early_stopping(mode, entrees_app, y_app, entrees_arret, y_arret,
                                  nb_epochs=100, patience=10, batch_size=128,
                                  lr=1e-3, weight_decay=1e-5, graine=42, afficher=True,
                                  **reglages):
    """Entraine un FT-Transformer avec early stopping sur la perte de validation.

    La perte de validation est la log loss (entropie croisee), la meme perte que
    l'entrainement : elle tient compte du classement ET de la calibration.
    Memes reglages que le MLP (src/mlp/mlp.py) : Adam, lr 1e-3, weight decay 1e-5,
    lots de 128, 100 epochs au plus, patience 10.

    Parameters
    ----------
    mode : str
        Une des valeurs de MODES.
    reglages : dim, nb_tetes, nb_blocs, dropout (valeurs par defaut sinon).
    entrees_app, entrees_arret : tuple de torch.Tensor
        Renvoyes par `preparer_entrees` (apprentissage et validation). La validation
        doit contenir la version complete + des copies masquees, comme le MLP.
    y_app, y_arret : np.ndarray
        Cibles 0/1.

    Returns
    -------
    modele : FTTransformer
        Modele avec les meilleurs poids restaures.
    meilleure_epoch : int
        Epoch (a partir de 1) ou la perte de validation etait la plus basse.
    """
    modele = construire_modele(mode, graine, **reglages)
    optimiseur = torch.optim.Adam(modele.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    cible = torch.from_numpy(y_app.astype(np.float32)).unsqueeze(1)
    loader = DataLoader(TensorDataset(*entrees_app, cible), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(graine))

    meilleure_perte, meilleur_etat, meilleure_epoch = np.inf, None, 0
    patience_restante = patience
    for epoch in range(1, nb_epochs + 1):
        modele.train()
        for x_num, sexe, masque_bio, y_lot in loader:
            optimiseur.zero_grad()
            perte = loss_fn(modele(x_num, sexe, masque_bio), y_lot)
            perte.backward()
            optimiseur.step()

        probas_arret = predire_probas(modele, *entrees_arret)
        perte_val = log_loss(y_arret, probas_arret, labels=[0, 1])
        if afficher:
            print(f"    epoch {epoch:3d} : perte validation {perte_val:.4f}"
                  f"  (AUC {roc_auc_score(y_arret, probas_arret):.4f})")
        if perte_val < meilleure_perte:
            meilleure_perte, meilleure_epoch = perte_val, epoch
            meilleur_etat = {cle: v.clone() for cle, v in modele.state_dict().items()}
            patience_restante = patience
        else:
            patience_restante -= 1
            if patience_restante == 0:
                break

    modele.load_state_dict(meilleur_etat)
    return modele, meilleure_epoch


def sauvegarder_modele(modele, moyennes, ecarts_types, chemin):
    """Enregistre le mode, les reglages, les poids et les statistiques de centrage-reduction."""
    chemin.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mode": modele.mode, "reglages": modele.reglages, "poids": modele.state_dict(),
                "moyennes": moyennes, "ecarts_types": ecarts_types}, chemin)


def charger_modele(chemin):
    """Charge un modele enregistre ; renvoie un dict {modele, moyennes, ecarts_types}."""
    contenu = torch.load(chemin, map_location="cpu", weights_only=False)
    mode = ANCIENS_NOMS_MODES.get(contenu["mode"], contenu["mode"])
    poids = {cle.replace("jetons_", "tokens_").replace("jeton_", "token_"): valeur
             for cle, valeur in contenu["poids"].items()}
    modele = construire_modele(mode, **contenu.get("reglages", {}))
    modele.load_state_dict(poids)
    modele.eval()
    return {"modele": modele, "moyennes": contenu["moyennes"],
            "ecarts_types": contenu["ecarts_types"]}