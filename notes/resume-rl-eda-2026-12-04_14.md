# Résumé — RL-EDA, branche `launcher-hydra` (4–14 déc. 2026)

Sources : session Claude Code locale « Clone RL-EDA et checkout branche launcher hydra » (suite de la note du 2–3 déc., `notes/resume-rl-eda-2026-12-02_03.md`). Les résultats viennent des répertoires `$WORK/rl_eda/xp/<nom>/` de Jean Zay. Chacun contient `launch_command.txt` (date, commit, config hydra, grille, commande exacte) et `param_grid_used.sh` (copie de la grille), sauf `fig2_orig`, qui a été lancé sans le launcher. Chaque section de résultats commence par un encadré « Ce qui est lancé » qui donne tous les réglages : il ne faut pas les deviner à partir d'un nom de config.

## 0. Cadre commun

### 0.1 Réglages communs à toutes les expériences de cette note

Sauf mention contraire dans l'encadré d'une section :

- **Problème** : NK, $n = 256$ variables binaires, $K = 4$ (`type_problem=NK dim=256 type_instance=4`).
- **Runs** : 10 instances × 10 redémarrages = 100 runs indépendants par job, une seed (`seed=0`), budget de 10 000 évaluations par run.
- **RL-EDA** :
  - $\lambda = 10$ individus par génération ;
  - $E = 50$ époques par mise à jour, chacune un pas d'optimiseur sur toute la population ;
  - lr $= 10^{-3}$ ;
  - clipping des probabilités à $[\varepsilon, 1-\varepsilon]$, $\varepsilon = 10^{-3}$.
- **Optimiseur** : Adam, **recréé à chaque mise à jour** (moments remis à zéro), comme dans le code du papier (`optimizer=adam`, défaut).
- **Avantage** : `adv=ties` (consigne : toujours `ties` à partir du 5 déc.).
- **Surrogate** : `ratio_train` $= \pi_\theta(x_k\mid c_T)/\pi_{\text{old}}(x_k\mid c_T)$, sauf dans les grilles de reproduction de la fig. 2 (§2), qui balaient aussi `ratio_gen` et `log`.
- **KL** : un seul terme, β = 1 fixe, KL exacte par variable sur la population (`full_cross` dans l'ancienne syntaxe, {pop, exact, cross} dans la nouvelle, §6), sauf mention contraire.
- **GPU** : V100 (`--gputype v100`). Une erreur standard du score moyen d'un job vaut ≈ 0,002 : des écarts de l'ordre de 0,01 ne sont pas significatifs.

### 0.2 Mesures rapportées

- **Score** (colonne `mean` de `curve.csv`) : moyenne sur les 100 runs du **meilleur** $f$ trouvé jusque-là. Ce n'est pas le score moyen de la population.
- **Hamming** (colonne `dist_mean`) : distance de Hamming moyenne entre la population courante et la meilleure solution trouvée, comme dans la fig. 2b du papier. Une population uniforme donne ≈ 128 ; une population figée donne ≈ 1–2.
- **$H$** (`H_cond`) : entropie conditionnelle moyenne par variable, en nats.
  - Maximum : $\ln 2 \approx 0{,}693$.
  - Plancher : ≈ 0,008. C'est l'entropie d'une Bernoulli clippée à $1-\varepsilon$ ; le modèle est alors déterministe.
- Les tableaux donnent le score à 10 000 évaluations, puis la Hamming entre parenthèses quand elle est utile.

### 0.3 Architectures

Le générateur est autorégressif : pour générer $x_k$, il reçoit les variables déjà fixées (le contexte), les autres étant masquées. Deux architectures sont utilisées.

| nom dans cette note | clés | couches | activation | paramètres entraînés (`train_hidden=true`) |
|---|---|---|---|---|
| **réseau partagé** (défaut de `config_base`) | `share_params=true`, `numberHiddenLayersG=-1`, `nh=null`, `activation=null` | un seul MLP pour toutes les variables : entrée $2n = 512$ → 100 → 100 → 100 → sortie $2n$ (2 logits par variable, on lit la tête de la variable générée) | ReLU | toutes les couches |
| **réseau par variable** (« version standard » du papier) | `share_params=false`, `numberHiddenLayersG=1`, `nh=20`, `activation=Tanh` | un MLP indépendant par variable : entrée 512 → 20 → 20 → sortie (2 logits) | Tanh | toutes les couches |

- **Réseau partagé** : la profondeur est calculée par `int(max(0, log2(n) + max_card - 8)) = 2` couches 100 → 100 en plus de la couche d'entrée, soit **3 couches cachées de 100**. C'est l'architecture de toute la note du 2–3 déc. (grilles `fig2` et `distill`).
- **Réseau par variable** : 2 couches cachées de 20. `numberHiddenLayersG` compte les couches 20 → 20 **en plus** de la couche d'entrée. Toutes les grilles « par variable » de cette note utilisent `numberHiddenLayersG=1`, sauf `fig2_paper_badinit` (0, donc une seule couche cachée).
- **Initialisation** : uniforme en fan-in $U(-1/\sqrt{\text{in}}, 1/\sqrt{\text{in}})$ depuis 77dbcc5 (§2.1).

**Ce qui est entraîné** (`train_hidden`) :

| `train_hidden` | couche d'entrée | couches cachées $nh \to nh$ | couche de sortie |
|---|---|---|---|
| `true` (défaut) | entraînée | entraînées | entraînée |
| `input` (ajouté le 6 déc., f6973ad) | entraînée | **gelées** à l'init | entraînée |
| `false` (code d'origine de ce dépôt) | **gelée** à l'init | **gelées** à l'init | entraînée |

Avec `input`, le réseau par variable reproduit la structure du code du papier : couche 512 → 20 entraînée, couche 20 → 20 aléatoire et gelée, sortie entraînée.

**Encodage des entrées et sortie** (variables binaires, ajoutés le 7 déc., b242a55) :

| option | `onehot` / `softmax` (défaut) | `paper` / `sigmoid` (code du papier) |
|---|---|---|
| `input_encoding` | 2 entrées par variable : $(+1,-1)$ si $x_j=0$, $(-1,+1)$ si $x_j=1$, $(0,0)$ si inconnue | 1 entrée par variable, $x\cdot\text{mask}\cdot 2-1$ : $-1$ si $x_j=0$, $+1$ si $x_j=1$, **$-1$ si inconnue** |
| `binary_output` | 2 logits, softmax | 1 logit, $P(x=1)=\text{sigmoïde}(z)$ |

Sauf mention contraire, tout est en `onehot` / `softmax`. `configs/config_paper_code.yaml` correspond à : réseau par variable + `train_hidden=input` + `input_encoding=paper` + `binary_output=sigmoid`.

**Code du papier** (`GoudetOlivier/RL-EDA`, commit eabe599, défauts de `main_rl_eda.py`) : un réseau par variable de $n$ entrées → 20 → 20 → 1 en tanh, avec la couche 20 → 20 gelée parce qu'elle est rangée dans une `list` Python. L'encodage est « inconnu = −1 » et la sortie est sigmoïde.

### 0.4 Ordres et termes de KL

- **Ordres** :
  - $(\text{gen}, \text{train})$ avec `gen_order` ∈ {σ : nouvel ordre aléatoire par individu à chaque génération ; δ : ordre identité gauche → droite} ;
  - `train_order` ∈ {σ : nouvel ordre aléatoire par individu à chaque époque ; δ : l'ordre de génération de chaque individu}.
  - Avec train = δ, le contexte d'entraînement est celui de la génération. Tous les contextes de KL coïncident alors, et `ratio_train` = `ratio_gen`. Il n'y a donc qu'un job par architecture pour (σ,δ) et (δ,δ). Ces correspondances ont été vérifiées dans les deux codes (fork et papier : `fixSamplingOrder` ↔ gen δ, `fixUpdateOrder` / `sameDagTraining` ↔ train δ).
- **Contextes de KL** : $\pi_\text{old}$ est toujours évalué dans le contexte de génération $G$. $\pi_\theta$ est évalué selon le contexte choisi :
  - `cross` = $(G, T)$ ;
  - `gen` = $(G, G)$ ;
  - `train` = $(T, T)$, ancien et nouveau modèle tous deux dans le contexte d'entraînement.
- **Anciens noms** (jusqu'au 8 déc.) et **nouveaux** (§6) :
  - `kl=full_cross` ≡ {pop, exact, cross} ;
  - `full_gen` ≡ {pop, exact, gen} ;
  - `full_train` ≡ {pop, exact, train} ;
  - `distill_gamma=γ` ≈ second terme {fresh, k1, cross} de coefficient γ.

## 1. Infrastructure et code

### 1.1 Infrastructure

- **`launcher.sh`** écrit `launch_command.txt` et `param_grid_used.sh` dans le répertoire de chaque xp (27b03aa).
- **Synchronisation** : push local sur GitHub (`slamprier/RL-EDA_simplified`, branche `launcher-hydra`), puis `git pull` sur Jean Zay.
  - Depuis le 7 déc. au soir, les connexions SSH non interactives de Claude n'atteignent plus github.com depuis Jean Zay (`curl` expire). Le pull est donc fait à la main dans une session interactive.
  - `ssh`, `sbatch` et `squeue` fonctionnent.
- **`.bashrc` de Jean Zay** : il imprime « Chargement d'alias… » même en non interactif, ce qui casse `scp`. Contournement : `ssh … 'cat > fichier'` et sortie en base64.
- **Lancer Python sur le nœud de login** bloque parfois. Les tests passent alors dans un job GPU de la file dev.
- **Mémoire** : avec le réseau par variable, une V100 de 16 Go ne suffit pas pour un terme KL sur échantillons frais. 60 jobs de `fresh_k1` sont tombés en OOM (§7).

### 1.2 Changements de code (branche `launcher-hydra`)

| commit | changement |
|---|---|
| 27b03aa | `launch_command.txt` / `param_grid_used.sh` ; grille `param_grid_fig2_paper.sh` |
| 77dbcc5 | **correction de l'init de `LinearPerVariable`** : $1/\sqrt{\text{in}}$ au lieu de $1/\sqrt{\text{out}}$ (§2.1) |
| f6973ad | `train_hidden=input` ; `config_paper_standard` passe à `numberHiddenLayersG=1` (2 couches cachées de 20) |
| b242a55 | options `input_encoding` (onehot / paper) et `binary_output` (softmax / sigmoid) ; `config_paper_code` |
| 664383f, fb5dd3d, 4565da7 | grilles `diag`, `diag_frozen` |
| f215707, e1d0a63, 7faecfd, 2a5c906 | diagnostics du modèle et de la mise à jour (§3.3) ; KL inversés (abandonnés ensuite) ; grille `diag2` |
| b835c99 | README : diagnostics, grilles |
| b735d36 | β adaptatif (règle PPO-KL par run) ; grille `beta_adapt` |
| ed42aaf | grille `distill_pervar` |
| 0415ef1 | **termes de KL génériques** `kl<j>_*` (§6) ; suppression de `kl`, `beta`, `beta_mode`, `kl_target`, `distill_*` et des KL inversés ; grilles et configs converties |
| 4cc0f94 | grille `fresh_k1` |
| 8d7cb78 | option `optimizer` (adam / adam_keep / sgd) et `momentum` ; grille `optim` |

`scripts/make_grid.py` contient `upgrade_conf`, qui traduit les anciens `setter_conf.yaml` (clés `kl`, `beta`, `distill_gamma`…) dans la nouvelle syntaxe. Les scripts de figures peuvent ainsi mélanger anciens et nouveaux runs. Les répertoires de résultats ne sont pas modifiés : chacun garde une copie du code de son lancement.

## 2. Reproduction de la fig. 2 du papier

Constat de départ (4–5 déc.) : la grille `fig2` de la note précédente a tourné avec le **réseau partagé** (3 × 100 ReLU), et non avec l'architecture du papier (réseau par variable, tanh). Le bloc `resolved` de `setter_conf.yaml` le confirme : `nh: 100`, `activation: relu`, `numberHiddenLayersG: 2`, `share_params: true`.

### 2.1 `fig2_paper_badinit` — invalide (bug d'init)

> **Ce qui est lancé** — job 1335875, commit 27b03aa, `--config config_paper_standard`, grille `param_grid_fig2_paper.sh`, 44 jobs.
> - **Architecture** : réseau par variable, **une seule** couche cachée de 20 tanh (`numberHiddenLayersG=0`), onehot / softmax.
> - **Couches entraînées** : `train_hidden` ∈ {true, false}.
> - **Variantes** : (σ,σ) et (δ,σ) × surrogate {ratio_gen, ratio_train, log} × KL {full_cross, full_gen, full_train} ; (σ,δ) et (δ,δ) × {ratio_gen, log} avec full_cross.
> - **Autres réglages** : β = 1, `adv=ties`.

**Résultat** : la variante du papier, (σ,σ) + ratio_gen + full_cross, finit à 0,584 (true) et 0,640 (false), avec une Hamming de 124 et 90, alors que le papier annonce 0,753.

**Cause : un bug d'init.** `LinearPerVariable` initialisait en $U(\pm 1/\sqrt{\text{out}})$, une convention reprise du cas partagé, où les poids ont une autre forme. Pour la couche d'entrée 512 → 20, les poids étaient 5 fois trop grands, ce qui saturait la tanh.

Conséquences, mesurées juste après l'init :
- 28 % des conditionnelles sont < 0,1 ou > 0,9 ;
- la KL entre deux contextes aléatoires vaut 0,34 nat par variable, contre 0,010 avec l'init en fan-in.

Le répertoire est conservé avec un `INVALID.txt`.

### 2.2 `fig2_paper` — fork corrigé, architecture du papier

> **Ce qui est lancé** — job 1376806, commit f6973ad, `--config config_paper_standard`, même grille, 66 jobs.
> - **Architecture** : réseau par variable, 512 → 20 → 20 → 2 en tanh (`numberHiddenLayersG=1`), init en fan-in, **onehot / softmax**.
> - **Couches entraînées** : `train_hidden` ∈ {false, input, true}.
> - **Variantes** : les 22 variantes de §2.1.
> - **Autres réglages** : β = 1, `adv=ties`.

Score à 10 000 évaluations (Hamming) :

| ordre | surrogate + KL | false | input | true |
|---|---|---|---|---|
| (σ,σ) | ratio_gen + full_cross (**variante du papier**) | **0,751** (2) | 0,595 (115) | 0,588 (121) |
| (σ,σ) | ratio_train + full_cross | 0,751 (2) | 0,601 (108) | 0,588 (121) |
| (σ,σ) | ratio_train + full_gen | 0,746 (3) | 0,701 (41) | 0,677 (44) |
| (σ,σ) | ratio_train + full_train | 0,745 (3) | 0,603 (113) | 0,586 (124) |
| (σ,σ) | log + full_cross | 0,743 (2) | 0,718 (1) | 0,686 (2) |
| (δ,σ) | ratio_gen + full_cross | 0,696 (8) | 0,672 (2) | 0,683 (3) |
| (δ,σ) | ratio_train + full_train | 0,745 (2) | 0,686 (20) | 0,672 (2) |
| (σ,δ) | ratio_gen + full_cross | 0,735 (25) | 0,583 (126) | 0,577 (126) |
| (δ,δ) | ratio_gen + full_cross | 0,720 (33) | 0,681 (70) | 0,704 (6) |

- **Avec `false`** (sortie seule entraînée), on retrouve le chiffre du papier : 0,751 contre 0,753. Toutes les variantes finissent entre 0,69 et 0,75, et l'ordre compte peu.
- **Dès que la couche d'entrée est entraînée (`input`, `true`)**, ratio + full_cross (ou full_train) reste près de l'uniforme : Hamming 108–126, score ≈ 0,59. Le phénomène persiste avec l'init corrigée.

### 2.3 `fig2_orig` — code du papier

> **Ce qui est lancé** — `$WORK/rl_eda/xp/fig2_orig`, code `GoudetOlivier/RL-EDA` (eabe599) avec **tous ses défauts**, `sbatch submit.slurm`, 5 tâches.
> - **Architecture** : réseau par variable $n$ → 20 → 20 → 1 tanh, couche 20 → 20 gelée, entrée « inconnu = −1 », sortie sigmoïde.
> - **Autres réglages** : avantage `linspace(-1,1)` (≡ `old`), ratio_gen + KL croisée, β = 1.
> - **Ordres** : options `--fixSamplingOrder` (gen δ), `--fixUpdateOrder` (train δ), `--learnOrder` (Learned-σ).
> - **Instances** : celles du fork (md5 identiques).
> - **Relances** : jobs 1376762 → 1395448 → 1411538 (dossier de sortie manquant, puis course `mkdir` entre tâches). Learned-σ a été relancé avec `python -O` (job 1412293), parce que la validation de distribution de torch 2.5 plante sur `PL(tau=1)`.

| ordre | code du papier | fork `config_paper_code` (§2.4) | publié |
|---|---|---|---|
| (σ,σ) | **0,7534** | 0,751 | 0,7534 |
| (δ,σ) | 0,717 | 0,718 | |
| (σ,δ) | 0,581 | 0,587 | |
| (δ,δ) | 0,556 | **0,679** | |
| Learned-σ | 0,662 | — | |

Le code du papier redonne exactement le chiffre publié en (σ,σ).

**Bug de parenthésage dans le code du papier** (`source_code/utils/rl_eda_utils.py`, l. 400 en génération et l. 439 en entraînement, branche binaire, donc NK et QUBO) :
- le code écrit `data * mask_input * 2 - 1` avec `data` ∈ {0,1}, ce qui donne −1 pour une variable inconnue, comme pour $x = 0$ ;
- l'intention était sans doute `(data*2 - 1) * mask_input`, qui donne 0 pour une variable inconnue, comme dans la branche catégorielle (NK3).

### 2.4 `paper_code` — isoler l'encodage et la sortie

> **Ce qui est lancé** — job 1412265, commit b242a55, `--config config_paper_standard`, grille `param_grid_paper_code.sh`, 48 jobs.
> - **Architecture** : réseau par variable 512 (ou 256) → 20 → 20 → 2 (ou 1) en tanh.
> - **Couches entraînées** : `train_hidden` ∈ {false, input, true}.
> - **Encodage et sortie** : `input_encoding` ∈ {onehot, paper} × `binary_output` ∈ {softmax, sigmoid}.
> - **Variante** : celle du papier, ratio_gen + full_cross.
> - **Autres réglages** : β = 1, `adv=ties`, 4 ordres.

| train_hidden | encodage | sortie | (σ,σ) | (δ,σ) | (σ,δ) | (δ,δ) |
|---|---|---|---|---|---|---|
| false | onehot | softmax | 0,751 | 0,696 | 0,735 | 0,720 |
| false | paper | sigmoid | 0,748 | 0,684 | 0,736 | 0,736 |
| input | onehot | softmax | 0,595 (115) | 0,672 | 0,583 (126) | 0,681 |
| input | onehot | sigmoid | 0,625 (85) | 0,672 | 0,592 | 0,669 |
| input | paper | softmax | 0,749 (2) | 0,712 | 0,585 | 0,691 |
| **input** | **paper** | **sigmoid** (= code du papier) | **0,751** (2) | **0,718** | **0,587** | **0,679** |
| true | onehot | softmax | 0,588 (121) | 0,683 | 0,577 | 0,704 |
| true | paper | sigmoid | 0,745 | 0,710 | 0,581 | 0,690 |

- **L'encodage « inconnu = −1 » fait toute la différence** dès que la couche d'entrée est entraînée : en (σ,σ) `input`, on passe de 0,60 à 0,75, et la Hamming de 115 à 2. La sortie sigmoïde ne joue qu'un rôle secondaire.
- **Conséquence pour le papier** : le bon (σ,σ) publié dépend en partie de ce bug. Avec l'encodage voulu (inconnu = 0) et la couche d'entrée entraînée, la variante du papier s'effondre vers l'uniforme (≈ 0,60).
- **(σ,δ) reste uniforme** (Hamming 123–126) dès que la couche d'entrée apprend, quel que soit l'encodage. C'est cohérent avec le code du papier (0,581).
- **Point non expliqué : (δ,δ)**, à 0,679 pour le fork contre 0,556 pour le code du papier, alors que les deux génèrent et s'entraînent sur l'identité. Pistes non vérifiées : clipping, KL sur sorties seuillées, variance entre seeds (effondrement très précoce).

Vérifications annexes :
- `torch.optim.Adam` n'a pas de weight decay par défaut (c'est 0,01 pour `AdamW`), dans le fork comme dans le code du papier ;
- d'après les annexes du papier, λ = 10, E = 50, lr = 10⁻³ (Adam), β = 1.

## 3. Diagnostics : pourquoi certaines variantes n'apprennent pas

### 3.1 `diag` — réseau partagé, toutes couches entraînées

> **Ce qui est lancé** — job 1418230, commit fb5dd3d, `config_base`, grille `param_grid_diag.sh`, 6 jobs.
> - **Architecture** : **réseau partagé** 3 × 100 ReLU, onehot / softmax, `train_hidden=true`.
> - **Variantes** : (σ,σ) et (δ,σ) × KL {full_cross, full_train} avec ratio_train ; (σ,δ) et (δ,δ) avec ratio_gen + full_cross, ce qui équivaut à ratio_train quand train = δ.
> - **Autres réglages** : β = 1, `adv=ties`.
> - **Diagnostics** :
>   - `order_kl` : KL k1 en nats par séquence entre $\pi_\theta(\cdot\mid\sigma_1)$ et $\pi_\theta(\cdot\mid\sigma_2)$ pour deux ordres aléatoires ;
>   - `ctx_tv` : variation totale moyenne entre conditionnelles de deux contextes.

| ordre | KL | 1 000 évals | 3 000 | 10 000 (Hamming) | `order_kl` / `ctx_tv` à 10k |
|---|---|---|---|---|---|
| (σ,σ) | full_cross | 0,576 | 0,614 | **0,745** (20) | 0,11 / 0,003 |
| (σ,σ) | full_train | 0,577 | 0,615 | 0,738 (13) | 20,4 / 0,021 |
| (δ,σ) | full_cross | 0,614 | 0,640 | 0,681 (5) | 0,005 / 0,0002 |
| (δ,σ) | full_train | 0,633 | 0,681 | **0,727** (14) | 14,4 / 0,023 |
| (σ,δ) | — | 0,574 | 0,585 | 0,603 (103) | 274 / 0,32 |
| (δ,δ) | — | 0,628 | 0,634 | 0,643 (2) | 92 / 0,18 |

- **(σ,σ)** : full_cross et full_train donnent le même score et la même diversité. full_cross rend en plus le modèle cohérent entre ordres (`order_kl` ≈ 0,1), ce que full_train ne fait pas (≈ 20 nats par séquence, soit ≈ 0,08 par variable).
- **(δ,σ) full_cross** converge trop tôt : le KL tire tous les contextes vers la distribution de l'ordre identité, qui se concentre, et la boucle se renforce. full_train n'a pas ce problème.
- **(σ,δ)** reste quasi aléatoire, et `order_kl` monte de 94 à 274 : rien ne contraint les conditionnelles hors du contexte de génération.
- **(δ,δ)** s'effondre dès ≈ 500 évaluations.

Figure : `notes/figures_2026-12-04_14/fig2_diag_shared.png`.

### 3.2 `diag_frozen` — réseau partagé, sortie seule entraînée

> **Ce qui est lancé** — job 1427582, commit 4565da7, `config_base`, grille `param_grid_diag_frozen.sh`, 6 jobs.
> - **Architecture** : **réseau partagé** 3 × 100 ReLU, onehot / softmax, **`train_hidden=false`** (couches d'entrée et cachées gelées à l'init).
> - **Variantes** : celles de §3.1, avec ratio_train partout.

| ordre | KL | `train_hidden=false` (Hamming) | rappel `true` (§3.1) |
|---|---|---|---|
| (σ,σ) | full_cross | **0,753** (1,5) | 0,745 (20) |
| (σ,σ) | full_train | 0,743 (1,5) | 0,738 (13) |
| (δ,σ) | full_cross | 0,672 (2,4) | 0,681 (5) |
| (δ,σ) | full_train | **0,738** (1,4) | 0,727 (14) |
| (σ,δ) | — | **0,654** (76) | 0,603 (103) |
| (δ,δ) | — | 0,655 (69) | 0,643 (2,3) |

- **Convergence beaucoup plus rapide** : ≈ 0,73 dès 3 000 évaluations en (σ,σ) et (δ,σ) full_train. Ensuite, la diversité s'effondre (Hamming 1–2) et le score stagne.
- **(δ,δ)** s'inverse par rapport à `true` : il reste divers (Hamming 69) au lieu de s'effondrer.

Figure : `notes/figures_2026-12-04_14/fig2_diag_shared_frozen.png`.

### 3.3 `diag2` — diagnostics complets, 2 architectures × 3 modes d'entraînement

> **Ce qui est lancé** — job 1440761 (le job partagé / false / (δ,δ) a été relancé : 1451871, puis 1459939), commit 2a5c906, `config_base`, grille `param_grid_diag2.sh` (version du 7 déc.), 60 jobs.
> - **Architectures** : **réseau partagé** 3 × 100 ReLU (`share_params=true`) | **réseau par variable** 512 → 20 → 20 → 2 tanh (`share_params=false`, `numberHiddenLayersG=1`), onehot / softmax.
> - **Couches entraînées** : `train_hidden` ∈ {true, input, false}.
> - **Variantes** : ratio_train partout ; (σ,σ) et (δ,σ) × KL {full_cross, full_train, full_cross_rev, full_train_rev} ; (σ,δ) ; (δ,δ). Les KL inversés ont ensuite été abandonnés et retirés du code. La grille actuelle n'en garde que 36 jobs.
> - **Autres réglages** : β = 1, `adv=ties`, `diagnostics=true`.
> - **Diagnostics** (colonnes de `curve.csv`, détail dans le README) :
>   - structure du modèle : `H_cond`, `H_marg`, `TC = H_marg − H_cond`, `ctx_use`, `frac_decided`, `H_pos0..7`, `ll_best` ;
>   - effet de chaque mise à jour : `dLL_gen_elite/rest` et `dLL_fresh_elite/rest`, la variation de $\log\pi(x_k)$ des élites et du reste dans le contexte de génération et dans un ordre neuf ;
>   - KL entre l'ancien et le nouveau modèle.

Score à 10 000 évaluations (Hamming), KL directs seulement :

| architecture | train_hidden | (σ,σ) full_cross | (σ,σ) full_train | (δ,σ) full_cross | (δ,σ) full_train | (σ,δ) | (δ,δ) |
|---|---|---|---|---|---|---|---|
| partagé | true | 0,745 (20) | 0,738 (13) | 0,681 (5) | 0,727 (14) | 0,603 (103) | 0,643 (2) |
| partagé | input | **0,761** (5) | 0,725 (15) | 0,626 (2) | 0,727 (4) | 0,655 (58) | 0,705 (4) |
| partagé | false | 0,753 (1) | 0,743 (1) | 0,672 (2) | 0,738 (1) | 0,654 (76) | 0,655 (69) |
| par variable | true | 0,588 (121) | 0,586 (124) | 0,676 (6) | 0,672 (2) | 0,577 (126) | 0,704 (6) |
| par variable | input | 0,601 (108) | 0,603 (113) | 0,667 (2) | 0,686 (20) | 0,583 (126) | 0,681 (70) |
| par variable | false | 0,751 (2) | 0,745 (3) | 0,693 (8) | 0,745 (2) | **0,735** (25) | 0,720 (33) |

Les configurations déjà testées redonnent exactement les mêmes scores : les diagnostics ne modifient pas les runs.

**1. Les variantes qui échouent font des mises à jour énormes.** Taille moyenne d'une mise à jour, entre 100 et 1 000 évaluations :

| variante | ΔLL élites (nat/var) | ΔLL reste | KL de la mise à jour | score final |
|---|---|---|---|---|
| partagé, false, (σ,σ) full_cross | +0,03 | −0,04 | ≈ 0,01 | 0,753 |
| par variable, false, (σ,δ) | +0,04 | −0,05 | | 0,735 |
| par variable, true, (σ,σ) full_cross | **+0,23** | **−0,36** | ≈ 0,1 | 0,588 |
| partagé, true, (σ,δ) | +0,21 | −0,33 | | 0,603 |

Pour une variable laissée libre dans chaque contexte, l'optimum de l'objectif pénalisé est $\pi_\text{new} \propto \pi_\text{old}\,e^{A_i/\beta}$. Avec β = 1, des Bernoulli à 0,5 et des avantages `ties` moyens de ±0,55, cela donne +0,24 / −0,31 nat par variable. **Les variantes qui échouent atteignent donc cet optimum à chaque génération** : elles mémorisent les 10 individus. Rien ne s'accumule d'une génération à l'autre, et l'entropie reste maximale. Les variantes qui marchent n'en font que 10 à 15 %.

**2. Qui peut mémoriser ?**
- **Mémorisation facile** :
  - le réseau par variable avec la couche d'entrée entraînée ($\approx 10^4$ poids par variable pour 10 individus) ;
  - tout réseau entraînable quand train = δ, puisque les contextes sont alors fixes pendant les 50 époques.
- **Mémorisation difficile** :
  - le réseau partagé entraîné en σ, où les poids sont communs aux 256 variables et les contextes changent à chaque époque ;
  - les couches gelées (`false`), qui marchent partout, (σ,δ) et (δ,δ) compris avec le réseau par variable.
- **Effet possible d'Adam** : recréé à chaque génération, il fait des pas ≈ lr quelle que soit l'échelle du gradient.

**3. La prédiction « aucun transfert en (σ,δ) » est fausse.** Ce qui est appris dans le contexte de génération se transfère à un ordre neuf à 35–60 % (`dLL_fresh` / `dLL_gen`). Le problème vient de la capacité à surapprendre, pas de l'ordre en soi.

**4. La « cloche » de la corrélation totale TC** (dépendances apprises puis désapprises) existe, mais elle est minuscule et précoce. Dans les meilleurs runs, TC culmine à 0,006–0,02 nat par variable avant 1 000 évaluations, puis retombe à 0. Ces modèles se comportent presque comme un EDA univarié qui concentre ses marginales. Les runs qui échouent gardent au contraire une TC élevée (0,2–0,4) : ce sont des dépendances mémorisées.

**5. KL inversés** (abandonnés) :
- réseau partagé : ils cherchent le mode et concentrent trop vite, par exemple (σ,σ) `full_cross_rev` = 0,618 en `true` ;
- réseau par variable `true` / `input` : ils sauvent au contraire (σ,σ), à 0,69–0,72.

Figures : `notes/figures_2026-12-04_14/diag2/` (heatmap des scores, une figure à 9 panneaux par architecture × `train_hidden`).

## 4. β adaptatif (`beta_adapt`)

> **Ce qui est lancé** — job 1457294, commit b735d36, `config_base`, grille `param_grid_beta_adapt.sh` (ancienne syntaxe `beta_mode=adaptive`, `kl_target`), 72 jobs.
> - **Architecture** : **réseau par variable** 512 → 20 → 20 → 2 tanh (`numberHiddenLayersG=1`), onehot / softmax.
> - **Couches entraînées** : `train_hidden` ∈ {true, input, false}. `false` sert de témoin, puisqu'il marche déjà avec β = 1.
> - **Variantes** : ratio_train ; (σ,σ) et (δ,σ) × KL {full_cross, full_train} ; (σ,δ) ; (δ,δ). KL exacte sur la population.
> - **β adaptatif** (règle PPO-KL, un β par run) :
>   - initialisé à 1 ;
>   - doublé si la KL mesurée après la mise à jour dépasse 1,5 × cible, divisé par 2 si elle passe sous cible / 1,5 ;
>   - borné à [0,01 ; 1000] ;
>   - la KL est mesurée sur la population, dans le contexte du terme ;
>   - cible ∈ {0,001 ; 0,003 ; 0,01 ; 0,03}.
> - **Autres réglages** : `adv=ties`, diagnostics. Référence β = 1 fixe : `diag2` (§3.3).

| train_hidden | variante | β = 1 | cible 0,001 | 0,003 | 0,01 | 0,03 |
|---|---|---|---|---|---|---|
| true | (σ,σ) full_cross | 0,588 | 0,642 | 0,636 | 0,600 | 0,587 |
| true | (σ,σ) full_train | 0,586 | 0,615 | 0,623 | 0,598 | 0,583 |
| true | (δ,σ) full_train | 0,672 | 0,621 | 0,623 | 0,602 | 0,584 |
| true | (δ,δ) | 0,704 | 0,614 | 0,592 | 0,583 | 0,588 |
| input | (σ,σ) full_cross | 0,601 | 0,659 | 0,661 | 0,625 | 0,609 |
| input | (δ,σ) full_cross | 0,667 | 0,637 | 0,679 | 0,712 | 0,692 |
| false | (σ,σ) full_cross | 0,751 | 0,754 | 0,755 | 0,753 | 0,743 |
| false | (δ,σ) full_cross | 0,693 | 0,697 | 0,697 | 0,717 | **0,738** |
| false | (σ,δ) | 0,735 | 0,729 | 0,733 | 0,734 | 0,734 |
| false | (δ,δ) | 0,720 | **0,738** | 0,718 | 0,694 | 0,694 |

- **Réseau par variable `true` / `input`** : β monte (de 4 à 100 selon la cible), et la KL se cale bien sur la cible. On gagne au mieux +0,05 en (σ,σ), et la population reste diverse (Hamming 70–95). C'est **nettement pire** que β = 1 en (δ,σ) full_train et (δ,δ). Brider la taille des pas ne corrige pas leur direction (la mémorisation).
- **Témoin `false`** : surtout neutre. Une exception : en (δ,σ) full_cross, les cibles hautes font tomber β au plancher (KL quasiment supprimée), et le score passe de 0,693 à 0,738. La KL croisée gênait donc (δ,σ).

## 5. Distillation sur réseau par variable (`distill_pervar`)

> **Ce qui est lancé** — job 1458989, commit ed42aaf (avant la refonte des KL), `config_base`, grille `param_grid_distill_pervar.sh`, 54 jobs.
> - **Architecture** : **réseau par variable** 512 → 20 → 20 → 2 tanh (`numberHiddenLayersG=1`), onehot / softmax.
> - **Couches entraînées** : `train_hidden` ∈ {true, input, false}.
> - **Variantes** : ratio_train ; (σ,σ) et (δ,σ) × KL sur la population {full_cross, full_train} ; (σ,δ) ; (δ,δ). KL sur la population avec β = 1 fixe, **conservée**.
> - **Second terme, la distillation** (`distill_gamma=γ` ∈ {0,3 ; 1 ; 3}, `distill_M=100`) :
>   - à chaque génération, on tire 100 échantillons neufs de $\pi_\text{old}$, **toujours en ordres aléatoires σ** (même quand gen = δ ; c'était le comportement de l'ancien code) ;
>   - ils sont utilisés par paquets de λ = 10, un paquet par époque, en cycle ;
>   - le terme ajouté est $\gamma \cdot \frac{1}{\lambda n}\sum \log \pi_\theta(x' \mid \sigma_T)$ dans un nouvel ordre aléatoire. C'est une estimation k1 de $-\gamma\,\mathrm{KL}(\pi_\text{old}\,\|\,\pi_\theta)$, au niveau de la séquence et en contexte croisé, à une constante près. Nouvelle syntaxe : kl2 = {β = γ, fresh, k1, cross}, à l'ordre du pool près.
> - **Autres réglages** : `adv=ties`, diagnostics. Référence γ = 0 : `diag2`.

| train_hidden | variante | γ = 0 | γ = 0,3 | γ = 1 | γ = 3 |
|---|---|---|---|---|---|
| true | (σ,σ) full_cross | 0,588 (121) | 0,591 (114) | **0,729** (15) | 0,714 (1) |
| true | (σ,σ) full_train | 0,586 (124) | 0,583 (125) | 0,588 (116) | **0,716** (1) |
| true | (δ,σ) full_train | 0,672 | 0,582 | 0,588 | **0,715** |
| true | (σ,δ) | 0,577 (126) | 0,575 | 0,576 | 0,600 (88) |
| true | (δ,δ) | 0,704 (6) | 0,580 | 0,578 | 0,615 (88) |
| input | (σ,σ) full_cross | 0,601 (108) | 0,642 (68) | **0,741** (1) | 0,717 (1) |
| input | (σ,σ) full_train | 0,603 (113) | 0,592 | 0,624 | **0,716** |
| input | (σ,δ) | 0,583 | 0,581 | 0,581 | 0,583 |
| false | (σ,σ) full_cross | 0,751 | 0,743 | 0,739 | 0,716 |
| false | (σ,δ) | 0,735 | **0,744** | 0,740 | 0,718 |
| false | (δ,δ) | 0,720 | **0,742** | 0,741 | 0,720 |

- **La distillation débloque (σ,σ) sur le réseau par variable entraînable**, ce que le β adaptatif ne fait pas : avec γ = 1 en full_cross, 0,729 (true) et 0,741 (input), contre 0,59–0,60. Ça soutient l'idée d'une **KL mesurée sur des échantillons neufs** plutôt que sur la population entraînée, qui ne voit pas ce que la mémorisation casse ailleurs.
- **Avec γ = 3, presque tout finit à 0,715 ± 0,003**, avec une Hamming de 1–2 : la distillation domine et fige le modèle tôt.
- **(σ,δ) et (δ,δ) restent bloqués** avec true / input. Hypothèse non vérifiée : dans cette grille, le pool de distillation était toujours généré en ordres aléatoires et évalué dans un autre ordre aléatoire. En train_order = δ, il contraint donc le modèle sur des contextes que ni la génération ni la surrogate n'utilisent.

Figure (β adaptatif et distillation) : `notes/figures_2026-12-04_14/pervar_beta_adapt_distill.png`.

## 6. Refonte : termes de KL génériques (0415ef1)

L'objectif maximisé devient $\text{surrogate} - \sum_j \beta_j\,\mathrm{KL}_j$. Chaque terme $j$ est configuré par des clés plates `kl<j>_<clé>`, à plat parce que les grilles du launcher utilisent `:` et `;` comme séparateurs. Les numéros doivent être contigus. Les défauts de `config_base` sont kl1 = {β 1, fixed, pop, exact, cross} et kl2 = {β 0, fresh}, donc kl2 est désactivé.

| clé | valeurs | sens |
|---|---|---|
| `beta` | ≥ 0 | coefficient (valeur initiale si adaptatif) ; 0 = terme désactivé |
| `mode` | fixed / adaptive | adaptive : règle PPO-KL par run et par terme (×2 si la KL mesurée > 1,5 cible, ÷2 si < cible / 1,5), bornée à [`beta_min`, `beta_max`] |
| `target`, `beta_min`, `beta_max` | défauts 0,01 / 0,01 / 1000 | paramètres du mode adaptatif |
| `data` | pop / fresh | pop : la population entraînée ; fresh : `M` échantillons neufs de $\pi_\text{old}$ **tirés avec `gen_order`**, par paquets de λ, un paquet par époque, en cycle |
| `M` | entier (défaut 100) | nombre d'échantillons neufs |
| `est` | exact / k1 | exact : KL exacte par variable ; k1 : $\log\pi_\text{old}(x_k\mid G) - \log\pi_\theta(x_k\mid\text{ctx})$ sur la valeur tirée. `k1` + `train` est interdit |
| `ctx` | cross / gen / train | voir §0.4 ; tous identiques quand train = δ |

- **KL mesurée pour le mode adaptatif** (et colonnes `kl<j>`) : toujours exacte, sur les données du terme (premier paquet pour `fresh`), dans son contexte.
- **Moyenne** : les KL sont moyennées sur (runs, individus, variables), comme dans le code d'origine, pour garder l'échelle de β.
- **Vérifications** :
  - un seul terme {pop, exact, cross} redonne bit à bit l'ancienne mise à jour ;
  - avec train = δ, les trois contextes coïncident ;
  - le smoke test couvre 720 combinaisons ;
  - les tests passent en local et sur Jean Zay (`tests/test_variants.py`).
- **Ménage** : les anciennes options ont été supprimées, et grilles et configs converties.

## 7. KL uniquement sur échantillons frais (`fresh_k1`)

> **Ce qui est lancé** — job 1480073, commit 0415ef1, `config_base`, grille `param_grid_fresh_k1.sh`, 180 jobs.
> - **Architectures** : **réseau partagé** 3 × 100 ReLU (`share_params=true`, `numberHiddenLayersG=-1`) | **réseau par variable** 512 → 20 → 20 → 2 tanh (`share_params=false`, `numberHiddenLayersG=1`), onehot / softmax.
> - **Couches entraînées** : `train_hidden` ∈ {true, input, false}.
> - **Un seul terme de KL, sans aucun terme sur la population** : kl1 = {**fresh**, **k1**, M = 100}, avec `kl1_ctx` ∈ {cross, gen}. Les 100 échantillons neufs sont tirés avec `gen_order` ; le terme est évalué en contexte croisé (nouvel ordre si train = σ) ou de génération.
> - **Ordres × contexte** : (σ,σ) cross et gen ; (δ,σ) cross et gen ; (σ,δ) ; (δ,δ). Avec train = δ, cross = gen, d'où un job chacun.
> - **β** : fixe à 1 | adaptatif (initialisé à 1) avec cible ∈ {0,001 ; 0,003 ; 0,01 ; 0,03}. La KL mesurée est exacte, sur le premier paquet d'échantillons frais, dans le contexte du terme.
> - **Autres réglages** : ratio_train, `adv=ties`, diagnostics.
> - **Échecs** : 60 jobs, tous avec le réseau par variable, sont tombés en **OOM** (V100 16 Go). Ce sont surtout `train_hidden` true / input, plus le mode adaptatif avec `false`. Il n'y a pas eu de relance (décision du 8 déc.). 120 jobs sont terminés.
> - Références (KL exacte sur la population, β = 1) : `diag2`.

**β = 1 fixe** — score à 10 000 évaluations (Hamming) :

| architecture | train_hidden | (σ,σ) cross | (σ,σ) gen | (δ,σ) cross | (δ,σ) gen | (σ,δ) | (δ,δ) |
|---|---|---|---|---|---|---|---|
| partagé | true | 0,725 (1,4) | **0,739** (4,5) | 0,588 (3,8) | 0,575 (29) | 0,631 (34) | 0,613 (2,1) |
| *diag2* | | *0,745* | | *0,681* | | *0,603* | *0,643* |
| partagé | input | 0,724 (1,4) | 0,708 (1,4) | 0,622 (2,2) | 0,605 (25) | **0,688** (3,2) | 0,660 (1,8) |
| *diag2* | | *0,761* | | *0,626* | | *0,655* | *0,705* |
| partagé | false | 0,733 (1,4) | 0,710 (1,5) | 0,674 (2,0) | **0,707** (1,5) | **0,712** (1,5) | **0,712** (1,5) |
| *diag2* | | *0,753* | | *0,672* | | *0,654* | *0,655* |
| par variable | input | OOM | OOM | OOM | OOM | 0,586 (65) | 0,605 (2,7) |
| *diag2* | | *0,601* | | *0,667* | | *0,583* | *0,681* |
| par variable | false | 0,736 (1,4) | 0,728 (1,5) | 0,704 (3,3) | **0,720** (1,4) | 0,728 (1,5) | 0,726 (1,4) |
| *diag2* | | *0,751* | | *0,693* | | *0,735* | *0,720* |

Avec le réseau par variable `true`, tous les jobs à β fixe sont tombés en OOM.

- **Convergence rapide puis plafond** : la montée est plus rapide qu'avec diag2, puis le score plafonne vers 4 000 évaluations, autour de 0,72–0,74. La population est alors figée (Hamming ≈ 1,5, entropie au plancher).
- **En (σ,σ)**, la KL exacte sur la population finit au-dessus (0,745–0,761).
- **Gain net quand train = δ avec le réseau partagé** :
  - `false` : (σ,δ) et (δ,δ) à 0,712, contre 0,654 et 0,655 ;
  - `input` : (σ,δ) à 0,688 contre 0,655, mais (δ,δ) baisse (0,660 contre 0,705).
  
  Avec le réseau par variable `false`, train = δ ne change rien (0,728 / 0,726 contre 0,735 / 0,720). Le contexte `gen` aide en (δ,σ) avec `false` (0,707 et 0,720, contre 0,672 et 0,693).
- **Le réseau par variable entraînable n'est pas débloqué** par ce seul terme sur échantillons frais : les rares jobs terminés restent à 0,59–0,63.

**β adaptatif** : le comportement est bimodal.
- β part au plafond (1000) : le modèle reste près de l'uniforme (≈ 0,56, Hamming 40–120).
- Ou β tombe au plancher (0,01) : il n'y a plus de contrainte, et la convergence est rapide.

Avec k1 sur données fraîches et β grand, le terme devient du maximum de vraisemblance sur 100 échantillons fixes. Il les surapprend, la KL exacte mesurée ne baisse pas, et β continue de monter. Meilleurs cas :

| architecture | train_hidden | variante | β = 1 | 0,001 | 0,003 | 0,01 | 0,03 |
|---|---|---|---|---|---|---|---|
| par variable | false | (σ,σ) gen | 0,728 | 0,730 | **0,744** | 0,743 | 0,743 |
| par variable | false | (σ,δ) | 0,728 | 0,732 | **0,738** | 0,735 | 0,735 |
| partagé | false | (σ,σ) gen | 0,710 | 0,611 | 0,710 | 0,730 | **0,735** |
| partagé | false | (δ,σ) gen | 0,707 | 0,623 | 0,709 | 0,728 | **0,734** |
| partagé | true | (σ,σ) cross | 0,725 | 0,574 | 0,631 | 0,699 | 0,720 |
| partagé | input | (δ,σ) cross | 0,622 | 0,555 | 0,557 | 0,610 | 0,624 |

La cible 0,001 est mauvaise presque partout. Le mode adaptatif n'a sans doute d'intérêt qu'avec l'estimateur exact.

Figures (score, Hamming, entropie, β1 en fonction des évaluations, une case par architecture × ordre, référence diag2 en pointillés) : `notes/figures_2026-12-04_14/fresh_k1_*.png`. Elles ont été tracées le 8 déc. sur les 89 premiers jobs terminés.

## 8. Optimiseur (`optim`)

> **Ce qui est lancé** — job 1481524, commit 8d7cb78, `config_base`, grille `param_grid_optim.sh`, 32 jobs.
> - **Architecture** : **réseau par variable** 512 → 20 → 20 → 2 tanh (`numberHiddenLayersG=1`), onehot / softmax.
> - **Couches entraînées** : `train_hidden` ∈ {true, input}, les deux cas qui échouent.
> - **KL** : kl1 par défaut, {pop, exact, cross}, β = 1 fixe. ratio_train, `adv=ties`, diagnostics, 4 ordres.
> - **Optimiseur** : `optimizer:learning_rate` ∈
>   - `adam_keep:0.001` : un Adam par run, **conservé** d'une mise à jour à l'autre ;
>   - `sgd:10`, `sgd:100`, `sgd:1000` : SGD sans momentum, loss multipliée par le nombre de runs pour que le gradient d'un run n'en dépende pas.
> - **Échelle du lr SGD** : le gradient médian par paramètre en $\theta_\text{old}$ vaut ≈ 10⁻⁵, donc lr = 100 donne des premiers pas ≈ 10⁻³, comparables à ceux d'Adam.
> - Référence (Adam recréé à chaque mise à jour, lr 10⁻³) : `diag2`.

| train_hidden | ordre | Adam (diag2) | adam_keep | sgd 10 | sgd 100 | sgd 1000 |
|---|---|---|---|---|---|---|
| true | (σ,σ) | 0,588 (121) | 0,585 (122) | 0,581 (126) | **0,629** (6) | 0,545 |
| true | (δ,σ) | 0,676 | **0,693** | 0,648 | 0,625 | 0,536 |
| true | (σ,δ) | 0,577 (126) | 0,575 | **0,608** (114) | 0,578 | 0,565 |
| true | (δ,δ) | **0,704** | 0,629 | 0,625 | 0,645 | 0,547 |
| input | (σ,σ) | 0,601 (108) | 0,591 | 0,580 | **0,624** (10) | 0,558 |
| input | (δ,σ) | 0,667 | **0,707** | 0,649 | 0,641 | 0,564 |
| input | (σ,δ) | 0,583 | 0,577 | **0,619** (103) | 0,582 | 0,586 |
| input | (δ,δ) | **0,681** | 0,595 | 0,634 | 0,601 | 0,559 |

- **Quelques gains locaux** : `adam_keep` en (δ,σ), sgd 100 en (σ,σ) (au prix d'un effondrement de l'entropie), sgd 10 en (σ,δ).
- **Rien n'approche 0,72–0,75**, le niveau de `train_hidden=false` dans la même architecture.
- `adam_keep` en (σ,σ) fait encore des mises à jour de 0,07–0,1 nat par variable sans progrès.
- **Conclusion** : l'échec ne vient pas de la normalisation d'Adam ni de sa remise à zéro, mais de ce que la mise à jour apprend (mémorisation).

## 9. Synthèse provisoire

1. **Fig. 2 du papier** : elle est reproduite avec le code d'origine (0,7534) et avec le fork en `config_paper_code` (0,751). Son bon (σ,σ) dépend du bug d'encodage « inconnu = −1 ». Avec l'encodage voulu et la couche d'entrée entraînée, la méthode du papier s'effondre vers l'uniforme.
2. **Mécanisme d'échec commun** : avec λ = 10 et 50 pas par génération, un modèle capable de distinguer les 10 individus atteint à chaque mise à jour l'optimum pénalisé $\pi_\text{old}e^{A/\beta}$ individu par individu, c'est-à-dire de la mémorisation qui ne se transfère pas. Ce qui l'empêche est une régularisation implicite : poids partagés, ordres d'entraînement aléatoires, couches gelées, ou encodage « inconnu = −1 ».
3. **Ce qui n'aide pas** : réduire la taille des pas, que ce soit par un β adaptatif sur la population ou par l'optimiseur.
4. **Ce qui aide** : une contrainte de KL **hors de la population entraînée**. La distillation γ = 1 débloque (σ,σ) sur le réseau par variable entraînable. Une KL k1 seule sur échantillons frais aide les ordres d'entraînement δ, mais fait plafonner (σ,σ) plus bas.
5. **Couches gelées (`false`)** : c'est la configuration la plus robuste partout (0,69–0,75), mais la population se fige tôt.

## 10. À faire / pistes ouvertes

- Expliquer l'écart en (δ,δ) entre le fork `config_paper_code` (0,679) et le code du papier (0,556).
- Tester le terme {fresh, **exact**, cross / gen / train}, éventuellement en adaptatif, en remplacement ou en complément du terme sur la population. Ni `fresh_k1` ni la distillation ne l'ont testé.
- Relancer les jobs `fresh_k1` en OOM sur des GPU 32 Go si besoin (décidé de ne pas le faire pour l'instant).
- Moins d'époques (`nb_train` ∈ {5, 10}), arrêt anticipé sur seuil de KL, λ plus grand à budget constant : pistes discutées, non lancées.
- Plusieurs seeds pour les résultats retenus (distillation γ ≈ 1, `fresh` en train = δ).
- Porter le dropout de contexte du papier (annexe M.1, `dropoutGen` / `dropoutTrain`) si l'on veut tester δ + dropout dans le fork.
- Pistes de la note précédente toujours ouvertes : autres $(n, K)$ et QUBO.
