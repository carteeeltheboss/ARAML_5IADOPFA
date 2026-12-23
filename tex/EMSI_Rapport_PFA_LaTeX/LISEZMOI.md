# Rapport de PFA EMSI : modèle LaTeX

## Démarrer
- **Overleaf** : New Project > Upload Project > déposer le fichier .zip. Compilateur : pdfLaTeX, document principal : `main.tex`.
- **En local** : `latexmk -pdf main.tex` (TeX Live ou MiKTeX, avec Biber).

## Remplir le rapport
1. Compléter `config.tex` (titre, étudiants, encadrants, dates).
2. Rédiger dans `chapitres/`, un fichier par chapitre. Remplacer chaque `\champ{...}` et chaque `\guide{...}`.
3. Ajouter les sources dans `references.bib` et les citer avec `\cite{cle}`.

## Insérer une image
Chaque cadre en pointillés indique le nom du fichier attendu. Déposer l'image dans `figures/` sous ce nom (.png, .jpg, .jpeg ou .pdf) : elle remplace le cadre à la compilation suivante.

Pour ajouter un nouvel emplacement :

```latex
\emplacementfigure{nom-du-fichier}
  {Légende de la figure}{fig:mon-label}
  {Consigne affichée tant que l'image est absente}
```

Citer la figure avec `\ref{fig:mon-label}`. La numérotation, la table des matières et les listes des figures et des tableaux sont automatiques.

## Version finale
Dans `config.tex`, décommenter `\surlignagefalse` (retire le jaune) et `\consignesfalse` (masque les consignes).
