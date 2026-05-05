# Base de données RRUFF (version moins réduite)

### Référence complète
Lafuente, B., Downs, R. T., Yang, H., & Stone, N. (2015). The power of databases: the RRUFF project. *Highlights in Mineralogical Crystallography, T Armbruster and R M Danisi, Eds., Berlin, Germany, W. De Gruyter*, 1–30.

### Site Web
https://www.rruff.net/

## About RRUFF

The RRUFF project provides empirical analysis of minerals, including cell parameters, chemistry, Raman and IR spectroscopy, as well as photos and a large set of references and open access pdfs from supporting mineralogical societies and other journals.

## Version réduite utilisée dans ce projet

Les fichiers CSV proviennent d'une **version réduite et convertie** de la base de données Raman de RRUFF (version complète `.txt`).

Contrairement à l'ancienne version qui se limitait aux 10 minéraux les plus représentés, cette version inclut **tous les minéraux disposant d'au moins 10 spectres** dans la base complète.

La base contient au total **2 276 spectres** répartis sur **143 classes minérales**.

Les données brutes sont au format propriétaire RRUFF (fichiers `.txt` avec headers `##`) et ont été converties en fichiers CSV standardisés, un fichier par spectre.

## Format des fichiers CSV

Chaque fichier correspond à **un seul spectre** et contient 4 colonnes :

| Colonne | Description |
|---|---|
| `wavenumber` | Position sur l'axe Raman (cm⁻¹) |
| `intensity` | Intensité du signal (u.a.) |
| `sample_name` | Nom du minéral (ex. `Andradite`) |
| `rruff_id` | Identifiant unique RRUFF (ex. `R040001`) |

Exemple :

```
wavenumber,intensity,sample_name,rruff_id
126.5457,619.7499,Andradite,R040001
128.4463,681.905,Andradite,R040001
...
```

## Nommage des fichiers

Les fichiers sont nommés selon le schéma suivant :

```
{index}_{NomMinéral}__{RRUFFID}__{type}__{laser}__{orientation}__...csv
```

Le préfixe numérique à 4 chiffres (ex. `0000_`, `0001_`) permet de trier les fichiers dans un ordre reproductible et de les référencer facilement par index.

## Procédure de sélection et de conversion

Les données ont été sélectionnées et converties selon la procédure suivante :

1. **Scan** de la base RRUFF complète (fichiers `.txt`) et extraction du nom de minéral depuis le header `##NAMES=`.
2. **Filtrage** : seules les classes minérales comptant **≥ 10 spectres** sont conservées.
3. **Conversion** : chaque fichier `.txt` est parsé pour extraire les paires `(wavenumber, intensity)` et les métadonnées (`##NAMES=`, `##RRUFFID=`), puis écrit en CSV dans le dossier de destination.
4. Les fichiers ne contenant **aucune donnée numérique** valide sont ignorés.

Aucune normalisation, troncature ou rééchantillonnage n'est appliqué à ce stade — les spectres sont en données brutes telles que fournies par RRUFF. Le preprocessing est délégué au pipeline du projet (`preprocess_dataframe_to_df`).
