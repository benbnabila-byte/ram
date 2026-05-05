# Base de données SSHADE

### Référence complète
Schmitt, Bernard; Bollard, Philippe; Albert, Damien; Garenne, Alexandre; Gorbacheva, Maria; Bonal, Lydie; Furrer, Manon; Volcke, Pierre; and, the SSHADE Partner's Consortium (2018). SSHADE/SSHADE: "Solid Spectroscopy Hosting Architecture of Databases and Expertise". SSHADE (OSUG Data Center). Service/Database. doi:[10.26302/SSHADE](https://doi.org/10.26302/SSHADE)

### Site Web
https://www.sshade.eu/

## About SSHADE

SSHADE is the database infrastructure and interface that contains and provides access to the experimental and field spectroscopic data of solids of all partner's databases. It is also the central database containing all the common data on the fundamental species (atoms, molecules, chemical functions, chemical bonds), the fondamental phases (minerals, solids, liquids), the objects (meteorites, micrometeorites, IDPs), the planetary bodies, the international matters, and the publications. It also contains a bandlist database of molecular solids and minerals. SSHADE is a labeled database service (SO5) of INSU/Astronomie Astrophysique - CNRS. SSHADE is a Data Center of INIST for the delivery of DOI.

## Version utilisée dans ce projet

SSHADE contient des données hétérogènes organisées par expériences et incluant plusieurs types de spectroscopie.

Les données utilisées correspondent à une extraction des spectres Raman d’éléments chimiques ou de minéraux purs, à partir de la base de données SSHADE.

## Format des fichiers CSV

Chaque fichier correspond à un seul spectre Raman et contient :

| Colonne        | Description                                         |
|----------------|-----------------------------------------------------|
| wavenumber     | Position Raman (cm⁻¹)                               |
| intensity      | Intensité (u.a.)                                    |
| sample_name    | Classe (minéral ou espèce chimique)                 |
| experiment_id  | Identifiant de l’expérience                         |
| details        | Information spécifique au spectre (optionnelle)     |

## Nommage des fichiers

Les fichiers sont nommés selon le schéma suivant :

`<XXXX>_<class>_<experiment_id>_<details>.csv`

- `XXXX` : index numérique (ordre reproductible)
- `class` : nom du minéral ou espèce chimique
- `experiment_id` : identifiant SSHADE
- `details` : information spécifique au spectre (optionnelle)

Les colonnes contenus dans chaque fichier sont: `wavenumber`, `intensity`, `sample_name`, `experiment_id`, `details`.

## Remarques importantes

- Certains spectres peuvent déjà avoir été normalisés (min-max) à la source.
