# Comment ça marche ? (Guide Simplifié)

C'est simple ! Le système apprend des **historiques** pour deviner les **goûts futurs**.

## 1. Le Donnée (L'entrée)
Le système a besoin d'un fichier (comme un fichier Excel ou CSV) avec 3 colonnes :
- **Utilisateur** : Qui est-ce ? (Ex: User 123)
- **Film** : Qu'est-ce qu'il a vu ? (Ex: Titanic)
- **Note** : A-t-il aimé ? (Ex: 5/5)

Actuellement, le projet télécharge automatiquement le dataset **MovieLens** (100k notes), mais vous pourriez lui donner n'importe quel fichier similaire.

## 2. L'Apprentissage (La "Magie")
Une fois les données chargées, le programme utilise des mathématiques pour trouver des modèles. Nous avons codé 3 approches :

1.  **Baseline (Le Basique)** :
    - Si un film a une moyenne de 4/5, on prédit 4.
    - Si l'utilisateur est gentil (met souvent 5), on augmente un peu la note.
    - *C'est la méthode "naïve".*

2.  **KNN (Le Bouche-à-Oreille)** :
    - Le système cherche des utilisateurs qui vous ressemblent (qui ont aimé les mêmes films que vous).
    - Il regarde ce que ces "jumeaux" ont aimé d'autre.
    - *C'est comme demander conseil à un ami qui a les mêmes goûts.*

3.  **SVD (L'Expert - Factorisation Matricielle)** :
    - C'est la technique utilisée par Netflix.
    - Elle décompose les goûts en "facteurs cachés" (ex: action, romance, acteur spécifique) même si ces catégories ne sont pas écrites explicitement.
    - Elle remplit les cases vides du tableau géant (Utilisateurs x Films).

## 3. La Recommandation (La Sortie)
Pour recommander un film à l'Utilisateur X :
1.  On prend tous les films qu'il n'a **pas encore vus**.
2.  L'algorithme prédit la note qu'il mettrait (ex: "Je pense qu'il mettra 4.8 à Matrix").
3.  On trie les films par la meilleure note prédite.
4.  On affiche le Top 10.

## En résumé
Oui, "l'utilisateur donne un dataset et ça marche".
Le code `python main.py` fait tout ça automatiquement.
