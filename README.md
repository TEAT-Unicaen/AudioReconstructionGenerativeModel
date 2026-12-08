# 🎵 Restauration Audio de Disques 78 Tours (Années 1930) — Super-Résolution & Extension de Bande Passante

[![GitLab](https://img.shields.io/badge/GitLab-git.unicaen.fr-FC6D26?logo=gitlab&logoColor=white)](https://git.unicaen.fr)
[![PyTorch](https://img.shields.io/badge/PyTorch-bf16%20%2F%20fp32-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hardware](https://img.shields.io/badge/GPU-16Go%20VRAM%20(Blackwell%202.0)-76B900?logo=nvidia&logoColor=white)]()
[![Sample Rate](https://img.shields.io/badge/Target-48%20kHz%20AudioSR-blue)]()

Ce projet porte sur la **restauration générative d'enregistrements historiques sur disques 78 tours en gomme-laque (shellac)** des années 1930. L'objectif est de passer d'un signal d'archive fortement limité spectralement (coupure nette autour de $3,5\text{ kHz}$ à $8\text{ kHz}$) vers un standard numérique moderne en **48 kHz** (bande passante utile jusqu'à $24\text{ kHz}$), en **synthétisant les harmoniques détruites** tout en préservant l'authenticité musicale.

---

## 📋 Table des Matières
1. [Problématique & Physique du Support 78T](#-1-problématique--physique-du-support-78t)
2. [Stratégie d'Apprentissage Hybride (Semi-Supervisé)](#-2-stratégie-dapprentissage-hybride-semi-supervisé)
3. [Architectures Retenues](#-3-architectures-retenues)
4. [Datasets & Contraintes Matérielles (16 Go VRAM)](#-4-datasets--contraintes-matérielles-16-go-vram)
5. [Protocoles d'Évaluation](#-5-protocoles-dévaluation)
6. [Feuille de Route (Prochaines Étapes)](#-6-feuille-de-route-prochaines-étapes)
7. [Références Bibliographiques](#-7-références-bibliographiques)

---

## 🔬 1. Problématique & Physique du Support 78T

Contrairement à une simple égalisation, les hautes fréquences d'un disque 78 tours ne sont pas seulement atténuées : **elles sont physiquement absentes ou détruites**.

### Évolution des chaînes d'acquisition
* **Période acoustique (≤ 1925) :** Captation purement mécanique (pavillon $\rightarrow$ membrane mica $\rightarrow$ stylet). Bande passante limitée à **$150\text{ Hz} – 3\,500\text{ Hz}$** avec fortes résonances et chute abrupte ($-40\text{ dB/octave}$).
* **Période électrique (1925 – 1950) :** Introduction des microphones à condensateur et tubes triodes. Bande passante élargie à **$100\text{ Hz} – 7\,000 / 8\,000\text{ Hz}$**, mais marquée par un creux dans les médiums ($2\text{–}4\text{ kHz}$), des saturations non linéaires et de la distorsion harmonique.
* **Standard numérique cible :** **$0\text{ Hz} – 24\,000\text{ Hz}$** ($F_s = 48\text{ kHz}$).

### Contraintes physiques du Shellac et décodage spectral
L'amplitude mécanique du burin obéit à la loi $A(f) = \frac{v}{2\pi f}$ (vitesse constante) :
* **Graves ($f \to 0$) :** Excursion excessive risquant de percer la paroi du sillon (*cross-talk*), imposant une atténuation préalable (*Turnover frequency*).
* **Aigus ($f$ élevé) :** Amplitude microscopique ($< 1\ \mu\text{m}$), noyée sous la granularité minérale de la gomme-laque (*surface noise* rose/brun).
* **Inner-Groove Distortion :** La vitesse linéaire chute de $1,18\text{ m/s}$ (extérieur) à $0,45\text{ m/s}$ (centre), provoquant une perte progressive des aigus en fin de face.
* **Absence de norme RIAA (pré-1954) :** Chaque label utilisait ses propres courbes d'égalisation (RCA Victor, Columbia, HMV/EMI, Decca).

| Bande Fréquentielle | Caractéristique sur un 78T des années 1930 | Action Requise |
| :--- | :--- | :--- |
| **$0\text{ Hz} – 80\text{ Hz}$** | Bruit moteur (*rumble*), ronflement secteur ($50/60\text{ Hz}$) | Filtrage / Nettoyage |
| **$80\text{ Hz} – 3\,500\text{ Hz}$** | Zone utile principale (voix et fondamentales) | Débruitage & Dé-cliquage |
| **$3\,500\text{ Hz} – 7\,000\text{ Hz}$** | Atténuation sévère ($-12$ à $-36\text{ dB/oct}$), signal noyé | Restauration / Égalisation aveugle |
| **$> 7\,000\text{ Hz}$** | **Zone morte** (bruit de surface pur, aucune information) | **Génération / Synthèse d'harmoniques** |

> **⚠️ Vigilance terminologique sur la Phase :** Dans ce projet, on distingue strictement la **phase spectrale intra-canal** (alignement temporel des composantes sinusoïdales garantissant la netteté des transitoires et l'absence de son métallique) de la **phase inter-canaux** (spatialisation stéréo, non pertinente sur des sources monophoniques d'origine).

---

## 🔄 2. Stratégie d'Apprentissage Hybride (Semi-Supervisé)

L'entraînement repose sur une approche **semi-supervisée** combinant deux sources de données afin d'éviter le biais de domaine entre le synthétique et le réel :

1. **Paires synthétiques $(x_{\text{sim}}, y_{\text{clean}})$ :** À partir de pistes modernes non compressées (48 kHz), on applique un pipeline réaliste de dégradation physique (filtrage passe-bas, simulation des courbes pré-RIAA, distorsion harmonique de tubes, *inner-groove distortion*, clics/pops et **ajout indispensable de *surface noise* résiduel**).
2. **Archives réelles non appariées $(x_{\text{real}})$ :** Intégration directe de véritables numérisations 78T issues de *The Great 78 Project* (sans vérité terrain $y$) pour forcer le modèle à généraliser sur la texture réelle du shellac.

**Pipeline de traitement :**
```text
[Archive 78T Brute] ──► (1) Débruitage & Dé-cliquage ──► (2) Extension de Bande Passante (BWE) ──► [Audio Restauré 48 kHz]
```
*Note : Le débruitage préalable est obligatoire pour éviter que les craquements impulsifs ne soient interprétés comme des transitoires musicales et amplifiés dans les aigus.*

---

## 🧠 3. Architectures Retenues

Les **LLM audio** (basés sur des codecs discrets type EnCodec/DAC) ont été **écartés** en raison de la destruction des correspondances harmoniques fines (hallucinations) et de leur coût prohibitif en VRAM.

Deux familles d'architectures convolutives et spectrales sont explorées :

### A. Diffusion Inconditionnelle en Domaine CQT (`CQTdiff` / `BABE-2`)
* **Principe :** U-Net convolutif opérant sur une Transformée à Q Constant (*CQT*), dont l'échelle logarithmique aligne naturellement les harmoniques musicales.
* **Avantage :** Résolution inverse aveugle (*Blind Bandwidth Extension*) estimant conjointement la réponse du filtre historique et les hautes fréquences manquantes, sans texture métallique.

### B. Prédiction Spectrale Directe Double-Branche (`AP-BWE` / `Vocos` / `LavaSR`)
* **Principe :** Deux branches **ConvNeXt** prédisent en parallèle le spectre d'amplitude et le spectre de phase haute fréquence dans l'espace STFT, couplées à des discriminateurs GAN multi-résolution et reconstruites via une **iSTFT analytique** (sans convolutions transposées 1D coûteuses).
* **Avantage :** Vitesse d'inférence extrêmement élevée et très faible empreinte mémoire ($\approx 500\text{ Mo}$ VRAM pour *LavaSR*), idéal pour l'intégration dans une boucle semi-supervisée.

---

## 💻 4. Datasets & Contraintes Matérielles (16 Go VRAM)

### Corpus de données
* **[The Great 78 Project](https://great78.archive.org/) :** ~180 000 disques 78 tours numérisés (archives brutes et restaurations d'ingénieurs).
* **[MUSDB18-HQ](https://zenodo.org/records/3338373) :** Pistes musicales modernes non compressées ($44,1 / 48\text{ kHz}$) servant de base propre pour la génération de paires synthétiques.

### Optimisations VRAM (GPU Blackwell 2.0 — 16 Go)
Pour maintenir l'entraînement dans l'enveloppe des 16 Go de VRAM sans dégradation numérique :
* **Optimiseur 8-bit :** Utilisation systématique de `bnb.optim.AdamW8bit` ($-75\%$ de mémoire d'état par rapport à `AdamW` standard).
* **Précision mixte `bf16` :** Exploitation des Tensor Cores de l'architecture Blackwell pour les couches convolutives.
* **Protection `fp32` critique :** Encapsulation stricte des opérations `torch.stft`, `torch.istft`, `CQT` et des fonctions de perte dans `torch.amp.autocast(enabled=False)` afin d'éviter les erreurs d'arrondi de mantisse du `bf16` sur la phase.

---

## 📊 5. Protocoles d'Évaluation

### 1. Évaluation Supervisée (avec vérité terrain sur données dégradées synthétiquement)
* **LSD ($\text{LSD}_{\text{HF}}$ et $\text{LSD}_{\text{FULL}}$) :** *Log-Spectral Distance* (en dB) mesurant l'erreur quadratique moyenne sur les fréquences générées ($> f_c$) et sur l'ensemble du spectre ($0\text{–}24\text{ kHz}$).
* **Convergence Spectrale & Erreur de Phase :** Pertes STFT multi-résolution et distance de phase instantanée.
* **Métriques Psychoacoustiques (`ViSQOL`, `CDPAM`) :** Évaluation perceptuelle sur échelles Bark/Mel pour détecter tout timbre sourd ou métallique.

### 2. Évaluation Sans Vérité Terrain (sur véritables disques 78T des années 1930)
* **FAD (`CLAP` / `OpenL3` à 48 kHz) :** *Fréchet Audio Distance* mesurant la distance de Wasserstein-2 entre la distribution des embeddings d'archives restaurées et celle d'un corpus moderne haute résolution (remplace VGGish limité à 16 kHz).
* **Continuité de la pente spectrale :** Vérification de l'absence de décrochage énergétique (« marche d'escalier ») à la frontière de coupure ($3,5\text{ kHz}$ ou $7\text{–}8\text{ kHz}$).
* **Platitude Spectrale Haute Fréquence (`SFM`) :** Rapport entre moyenne géométrique et arithmétique du spectre généré pour contrôler le caractère tonal versus bruit blanc/artefacts métalliques.

---

## 🚀 6. Feuille de Route (Prochaines Étapes)

- [ ] **Pipeline de Synthétisation Réaliste :** Implémenter le générateur de dégradations 78T sur `MUSDB18-HQ` (filtres pré-RIAA variables, saturation triodes, pleurage/scintillement, clics et **injection calibrée de *surface noise* résiduel** post-débruitage).
- [ ] **Architecture Semi-Supervisée :** Concevoir et entraîner un modèle hybride exploitant conjointement les paires supervisées $(x_{\text{sim}}, y_{\text{clean}})$ et les archives réelles non appariées $(x_{\text{real}})$ (via discriminateurs spectraux multi-échelle / apprentissage adversarial ou diffusion conditionnelle).
- [ ] **Intégration Débruitage Amont :** Coupler le U-Net de débruitage historique (`denoising-historical-recordings`) en pré-traitement du pipeline d'inférence.
- [ ] **Benchmark & Évaluation :** Comparer les rendus sur un panel de disques 78T via FAD-48kHz (`CLAP`), continuité spectrale et tests d'écoute.

---

## 📚 7. Références Bibliographiques

### Modèles & Architectures Audio
* **CQTdiff (2023) :** Moliner et al., *Solving Audio Inverse Problems with a Diffusion Model* — [arXiv:2210.15228](https://arxiv.org/abs/2210.15228) | [GitHub](https://github.com/eloimoliner/CQTdiff)
* **BABE-2 (2024) :** Moliner et al., *A Diffusion-Based Generative Equalizer for Music Restoration* — [arXiv:2403.18636](https://arxiv.org/abs/2403.18636) | [GitHub](https://github.com/eloimoliner/BABE2-music-restoration)
* **Denoising Historical Recordings (2022) :** Moliner & Välimäki, *A Two-Stage U-Net for High-Fidelity Denoising of Historical Recordings* — [arXiv:2202.08702](https://arxiv.org/abs/2202.08702) | [GitHub](https://github.com/eloimoliner/denoising-historical-recordings)
* **CQT PyTorch :** Implémentation GPU inversible — [GitHub](https://github.com/eloimoliner/CQT_pytorch)
* **AP-BWE (2024) :** Lu et al., *Towards High-Quality and Efficient Speech Bandwidth Extension with Parallel Amplitude and Phase Prediction* — [arXiv:2401.06387](https://arxiv.org/abs/2401.06387) | [GitHub](https://github.com/yxlu-0102/AP-BWE)
* **Vocos (2023) :** Siuzdak, *Closing the gap between time-domain and Fourier-based neural vocoders* — [arXiv:2306.00814](https://arxiv.org/abs/2306.00814) | [GitHub](https://github.com/gemelo-ai/vocos)
* **LavaSR / Fast Vocos BWE :** [arXiv:2603.07285](https://arxiv.org/pdf/2603.07285) | [GitHub](https://github.com/ysharma3501/LavaSR)
* **CDPAM (2021) :** Manocha et al., *Contrastive learning for perceptual audio similarity* — [arXiv:2102.05109](https://arxiv.org/abs/2102.05109) | [GitHub](https://github.com/pranaymanocha/PerceptualAudio)

### Physique du Support & Traitement Historique
* Godfrey, A. (1982). *Gramophone Records: Disc Recording and Reproduction*. Focal Press.
* Read, O., & Welch, W. L. (1976). *From Tin Foil to Stereo: Evolution of the Phonograph*. Howard W. Sams & Co.
* Roys, H. E. (1953). *Determining the Tracking Capabilities of Phonograph Pickups*. JAES, 1(1), 11–15.
* Godsill, S. J., & Rayner, P. J. W. (1998). *Digital Audio Restoration: State of the Art and Future Trends*. Springer.
* Välimäki, V., & González, A. (2016). *Discrete-Time Modeling of Historical Audio Equalization*. IEEE/ACM TASLP, 24(3), 553–565.
* Tchobanoff, M., Esqueda, F., & Välimäki, V. (2019). *Preamplifier Modeling for Historical Audio Restoration*. JAES, 67(7/8), 536–547.