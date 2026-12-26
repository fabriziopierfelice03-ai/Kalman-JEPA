# Manuale Matematico Completo — Kalman-LeJEPA & Kalman-DINO-WM (v2)

> **Scopo di questo manuale:** permetterti di padroneggiare **ogni singola equazione** del progetto partendo dai primi principi, con derivazioni algebriche complete (nessun passaggio saltato), esempi numerici svolti a mano, collegamento diretto al pacchetto `kalman_jepa/` (`sigreg.py`, `gating.py`, `filter.py`, `predictors.py`, `backbones.py`) e preparazione completa alla difesa orale del paper.

---

## Indice

- [Tavola dei Simboli](#tavola-dei-simboli)
- [Capitolo 0 — Fondamenti: Algebra Lineare, Gaussiane e Regola di Bayes](#capitolo-0--fondamenti-algebra-lineare-gaussiane-e-regola-di-bayes)
- [Capitolo 1 — Spazio Latente Decoder-Free: JEPA, `SpatialSoftmax`, `DINOv2` e `SIGReg`](#capitolo-1--spazio-latente-decoder-free-jepa-spatialsoftmax-dinov2-e-sigreg)
- [Capitolo 2 — Il Filtro di Kalman Latente $2\times 2$ e la Forma di Joseph](#capitolo-2--il-filtro-di-kalman-latente-2times-2-e-la-forma-di-joseph)
- [Capitolo 3 — Training Self-Supervised: Innovation MLE e Trappola del Punto Fisso](#capitolo-3--training-self-supervised-innovation-mle-e-trappola-del-punto-fisso)
- [Capitolo 4 — Gate Unificato Bayesian Outlier-Mixture (BOM) e Garanzia Anti-Lockout](#capitolo-4--gating-zero-label-mad-nis-glitch-guard-e-garanzia-anti-lockout)
- [Capitolo 5 — Estensione Spaziale Patch-Level (`Kalman-DINO-WM`) e Drop-In Backbone-Agnostic](#capitolo-5--estensione-spaziale-patch-level-kalman-dino-wm-e-drop-in-384d)
- [Capitolo 6 — Policy Downstream (Rectified Flow), Planning (CEM/MPC) e Metriche](#capitolo-6--policy-downstream-rectified-flow-planning-cemmpc-e-metriche)
- [Capitolo 7 — Mappa 1-a-1 Paper ↔ Codice v2 (100% Allineata)](#capitolo-7--mappa-1-a-1-paper--codice-v2-100-allineata)
- [Capitolo 8 — Difesa Orale del Paper: 10 Domande (Base + Reviewer Esigenti)](#capitolo-8--difesa-orale-del-paper-10-domande-base--reviewer-esigenti)

---

## Tavola dei Simboli

| Simbolo | Dimensione | Significato | Nome nel codice |
| :--- | :---: | :--- | :--- |
| $\mathbf{x}_t$ | $3 \times H \times W$ | Frame RGB al passo $t$ | `frame`, `rgb` |
| $\mathbf{z}_t^{\text{obs}}$ | $\mathbb{R}^{d_z}$ o $\mathbb{R}^{64 \times D}$ | Embedding osservato dall'encoder al passo $t$ | `z_t`, `z_obs` |
| $\mathbf{s}_{t,j} = [p_{t,j}, v_{t,j}]^\top$ | $\mathbb{R}^2$ | Stato cinematico latente (posizione, velocità) del canale $j$ | `pos`, `vel` |
| $\mathbf{s}^-, \mathbf{P}^-$ | $\mathbb{R}^2, \mathbb{R}^{2\times 2}$ | Stima **a priori** (dopo Predict, prima di vedere $\mathbf{x}_t$) | `pos_p`, `vel_p`, `p00_p`, `p01_p`, `p11_p` |
| $\mathbf{s}^+, \mathbf{P}^+$ | $\mathbb{R}^2, \mathbb{R}^{2\times 2}$ | Stima **a posteriori** (dopo Update con $\mathbf{z}_t^{\text{obs}}$) | `pos_f`, `vel_f`, `p00_f`, `p01_f`, `p11_f` |
| $\mathbf{F}_j$ | $\mathbb{R}^{2\times 2}$ | Matrice di transizione cinematica $\begin{pmatrix} a_p & \Delta t \\ 0 & a_v \end{pmatrix}$ | `a_p`, `dt`, `a_v` |
| $\mathbf{Q}_j$ | $\mathbb{R}^{2\times 2}$ | Covarianza del rumore di processo $\operatorname{diag}(q_p, q_v)$ | `qp`, `qv` |
| $\mathbf{H}$ | $\mathbb{R}^{1\times 2}$ | Matrice di osservazione $[1, 0]$ (osserviamo solo la posizione) | implicita (`z_obs - pos_p`) |
| $R_{\text{enc}}, R^{\text{eff}}$ | $\mathbb{R}_+$ | Varianza di osservazione stimata dal sensore / effettiva dopo gating | `r_enc`, `r_eff` |
| $y_{t,j}$ | $\mathbb{R}$ | **Innovazione** (sorpresa): $z_{t,j}^{\text{obs}} - p^-_{t,j}$ | `innov` |
| $S_{t,j}$ | $\mathbb{R}_+$ | Varianza dell'innovazione: $p_{00,t,j}^- + R^{\text{eff}}_{t,j}$ | `S` |
| $\mathbf{K}_{t,j} = [K_0, K_1]^\top$ | $\mathbb{R}^2$ | **Guadagno di Kalman** (quanto credere alla misura su pos e vel) | `K0`, `K1` |
| $\text{NIS}_t$ | $\mathbb{R}_+$ | Normalized Innovation Squared (sorpresa normalizzata di Mahalanobis) | `nis` |
| $\mathbf{a}_t$ o $\mathbf{u}_t$ | $\mathbb{R}^{d_a}$ | Azione di controllo (eventualmente concatenata a propriocezione) | `action`, `u` |

---

# Capitolo 0 — Fondamenti: Algebra Lineare, Gaussiane e Regola di Bayes

Prima di entrare nei dettagli di Kalman e JEPA, fissiamo 5 mattoni matematici in modo cristallino. Ogni formula del progetto è una combinazione diretta di questi cinque concetti.

## 0.1 Matrici Simmetriche e Semidefinite Positive (PSD)

Una matrice quadrata $\mathbf{P} \in \mathbb{R}^{n \times n}$ si dice:
- **Simmetrica** se $\mathbf{P}^\top = \mathbf{P}$.
- **Semidefinita positiva (PSD)**, scritto $\mathbf{P} \succeq 0$, se per ogni vettore $\mathbf{w} \in \mathbb{R}^n$:
  $$\mathbf{w}^\top \mathbf{P} \mathbf{w} \ge 0.$$
  Se la disuguaglianza è stretta per ogni $\mathbf{w} \ne \mathbf{0}$, si dice **definita positiva (PD)**, $\mathbf{P} \succ 0$.

**Perché ci importa?** Una matrice di covarianza *deve* essere sempre simmetrica e PSD, perché per qualunque proiezione scalare $Y = \mathbf{w}^\top \mathbf{X}$ la varianza è:
$$\operatorname{Var}(\mathbf{w}^\top \mathbf{X}) = \mathbf{w}^\top \operatorname{Cov}(\mathbf{X}) \mathbf{w} \ge 0.$$
Una varianza negativa è fisicamente assurda e fa esplodere i calcoli (divisioni per zero, $\log$ di numeri negativi, `NaN` in backpropagation). Per una matrice $2\times 2$, $\mathbf{P} = \begin{pmatrix} p_{00} & p_{01} \\ p_{01} & p_{11} \end{pmatrix}$ è PD se e solo se (criterio di Sylvester):
$$p_{00} > 0 \qquad \text{e} \qquad \det(\mathbf{P}) = p_{00} p_{11} - p_{01}^2 > 0.$$

## 0.2 Gaussiana Multivariata e Propagazione Lineare

Un vettore casuale $\mathbf{X} \in \mathbb{R}^n$ segue una distribuzione Gaussiana multivariata $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ se ha densità:
$$p(\mathbf{x}) = \frac{1}{(2\pi)^{n/2} |\boldsymbol{\Sigma}|^{1/2}} \exp\!\left(-\frac{1}{2} (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})\right).$$

L'esponente contiene la **distanza di Mahalanobis al quadrato**:
$$d_M^2(\mathbf{x}, \boldsymbol{\mu}) = (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu}).$$
A differenza della distanza Euclidea $\|\mathbf{x}-\boldsymbol{\mu}\|_2^2$, la distanza di Mahalanobis **pesa ogni errore rispetto all'incertezza lungo quella direzione**: un errore di $1.0$ lungo una direzione molto incerta ($\sigma^2 = 10$) vale $1/10 = 0.1$ (normale), mentre lungo una direzione precisissima ($\sigma^2 = 0.01$) vale $1/0.01 = 100$ (anomalia enorme!).

**Proprietà fondamentale (Propagazione Affine):** se $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ e definiamo $\mathbf{Y} = \mathbf{A}\mathbf{X} + \mathbf{b}$ (con $\mathbf{A}$ matrice e $\mathbf{b}$ vettore deterministici), allora $\mathbf{Y}$ è ancora Gaussiano con:
$$\mathbb{E}[\mathbf{Y}] = \mathbf{A}\boldsymbol{\mu} + \mathbf{b},$$
$$\operatorname{Cov}(\mathbf{Y}) = \mathbb{E}\!\left[(\mathbf{Y} - \mathbb{E}[\mathbf{Y}])(\mathbf{Y} - \mathbb{E}[\mathbf{Y}])^\top\right] = \mathbb{E}\!\left[\mathbf{A}(\mathbf{X}-\boldsymbol{\mu})(\mathbf{X}-\boldsymbol{\mu})^\top \mathbf{A}^\top\right] = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top.$$
Se inoltre aggiungiamo un rumore indipendente $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{Q})$, le covarianze si sommano:
$$\operatorname{Cov}(\mathbf{A}\mathbf{X} + \mathbf{b} + \boldsymbol{\epsilon}) = \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top + \mathbf{Q}.$$
Questa è esattamente l'equazione di **Predict della covarianza di Kalman** ($\mathbf{P}^- = \mathbf{F}\mathbf{P}^+\mathbf{F}^\top + \mathbf{Q}$)!

## 0.3 Derivazione Esatta della Regola di Bayes per Due Gaussiane (da dove nasce $K$!)

Supponiamo di voler stimare uno stato scalare ignoto $x \in \mathbb{R}$. Abbiamo due fonti di informazione:
1. **Prior (previsione del modello fisico):** $x \sim \mathcal{N}(x^-, P^-)$
2. **Misura (osservazione del sensore/telecamera):** $z \mid x \sim \mathcal{N}(x, R)$

Vogliamo la distribuzione a posteriori $p(x \mid z)$. Per il Teorema di Bayes:
$$p(x \mid z) \propto p(z \mid x)\, p(x) \propto \exp\!\left(-\frac{(z - x)^2}{2R}\right) \exp\!\left(-\frac{(x - x^-)^2}{2P^-}\right) = \exp\!\left(-\frac{1}{2} J(x)\right),$$
dove il termine quadratico all'esponente è:
$$J(x) = \frac{(x - z)^2}{R} + \frac{(x - x^-)^2}{P^-}.$$

**Sviluppiamo $J(x)$ per completare il quadrato in $x$:**
$$J(x) = \left(\frac{1}{P^-} + \frac{1}{R}\right) x^2 - 2\left(\frac{x^-}{P^-} + \frac{z}{R}\right) x + \text{cost}(z, x^-).$$

Confrontiamo con la forma canonica di una Gaussiana $\mathcal{N}(x^+, P^+)$, il cui esponente è $\frac{1}{P^+} x^2 - 2\frac{x^+}{P^+} x + \text{cost}$:

1. **Precisione (inverso della varianza) a posteriori:**
   $$\frac{1}{P^+} = \frac{1}{P^-} + \frac{1}{R} = \frac{R + P^-}{P^- R} \quad \Longrightarrow \quad P^+ = \frac{P^- R}{P^- + R}.$$
   Nota fondamentale: **le precisioni si sommano**, quindi $P^+ \le \min(P^-, R)$ (un'osservazione non può mai aumentare l'incertezza nel caso lineare gaussiano).

2. **Media a posteriori:**
   $$x^+ = P^+ \left(\frac{x^-}{P^-} + \frac{z}{R}\right) = \frac{P^- R}{P^- + R}\left(\frac{x^-}{P^-} + \frac{z}{R}\right) = \frac{R}{P^- + R} x^- + \frac{P^-}{P^- + R} z.$$

3. **Riscrittura in forma "Previsione + Guadagno × Innovazione":**
   Poiché $\frac{R}{P^- + R} = 1 - \frac{P^-}{P^- + R}$, ponendo il **Guadagno di Kalman** $K \triangleq \frac{P^-}{P^- + R} \in [0, 1]$ otteniamo:
   $$x^+ = (1 - K) x^- + K z = x^- + K(z - x^-),$$
   $$P^+ = (1 - K) P^-.$$

**Intuizione fisica dei due casi limite:**
- **Telecamera pulita ($R \ll P^-$):** $K = \frac{P^-}{P^- + R} \to 1$. Allora $x^+ \to z$ (mi fido quasi completamente della telecamera) e $P^+ \to R$ (incertezza crolla).
- **Telecamera accecata/corrotta ($R \to \infty$):** $K = \frac{P^-}{P^- + R} \to 0$. Allora $x^+ \to x^-$ (ignoro completamente la telecamera e procedo "a memoria" col modello fisico) e $P^+ \to P^-$ (l'incertezza continua a crescere).

> **L'idea chiave di tutto il paper in una riga:** i JEPA standard (`LeJEPA`, `DINO-WM`) fissano implicitamente $R = 0 \Rightarrow K \equiv 1$ sempre, anche durante un blackout!

## 0.4 Statistica $\chi^2$ e Normalized Innovation Squared (NIS)

Se un vettore $\mathbf{y} \in \mathbb{R}^{d}$ segue una Gaussiana a media zero $\mathbf{y} \sim \mathcal{N}(\mathbf{0}, \mathbf{S})$, allora:
$$\mathbf{y}^\top \mathbf{S}^{-1} \mathbf{y} \sim \chi^2_d,$$
che ha **valore atteso esatto** $\mathbb{E}[\chi^2_d] = d$ e varianza $2d$.
Dividendo per la dimensione $d$, definiamo il **NIS medio per dimensione**:
$$\text{NIS} = \frac{1}{d} \mathbf{y}^\top \mathbf{S}^{-1} \mathbf{y}.$$
Quando il modello è ben calibrato e l'osservazione è pulita:
$$\mathbb{E}[\text{NIS}] = 1, \qquad \operatorname{Std}(\text{NIS}) = \sqrt{\frac{2}{d}}.$$
Per $d = 32$, $\operatorname{Std}(\text{NIS}) = \sqrt{2/32} = 0.25$; per $d = 384$, $\operatorname{Std}(\text{NIS}) = \sqrt{2/384} \approx 0.072$!
Quindi un frame pulito sta quasi sempre vicino a $\text{NIS} \approx 1.0$, mentre un frame corrotto o un teletrasporto anomalo fa schizzare $\text{NIS} \gg 2.3\text{--}3.0$.

---

# Capitolo 1 — Spazio Latente Decoder-Free: JEPA, `SpatialSoftmax`, `DINOv2` e `SIGReg`

## 1.1 Perché Decoder-Free (JEPA) e il Pericolo di `GroupNorm` al Layer 1

Un world model generativo (come `Dreamer-RSSM`) allena un decoder di pixel $\hat{\mathbf{x}}_t = D(\mathbf{s}_t)$ con MSE in spazio pixel $\|\hat{\mathbf{x}}_t - \mathbf{x}_t\|_2^2$. Su immagini reali o di controllo (es. `Cartpole` o `Reacher`), oltre il 90% dei pixel è sfondo statico: il decoder spreca quasi tutta la capacità latente per ricostruire lo sfondo invece della dinamica dell'oggetto (infatti su Cartpole `Dreamer-RSSM` collassa a Probe $R^2 = 0.136$ contro $0.929$ di `Kalman-LeWM`).

Un **JEPA** (Joint-Embedding Predictive Architecture) elimina il decoder di pixel: un encoder $E_\theta$ mappa $\mathbf{x}_t \mapsto \mathbf{z}_t \in \mathbb{R}^{d_z}$ e il predittore prevede il futuro direttamente nello spazio latente.

**Dettaglio architetturale cruciale (`RGB64Encoder` in `dmcontrol_models.py`):**
1. **Niente `GroupNorm` sul primo layer `Conv2d`:** se mettessi una normalizzazione (GroupNorm / LayerNorm) subito dopo la prima convoluzione, su un frame quasi nero di blackout ($\mathbf{x}_t \in [0, 0.02]$ con rumore $\sigma \approx 0.006$), la normalizzazione dividerebbe per $\sigma \approx 0.006$, **amplificando il rumore di $1/0.006 \approx 160\times$** e rendendo il frame nero indistinguibile da un frame normale! Togliendo `GroupNorm` al Layer 1, l'ampiezza fisica del segnale sopravvive fino alle statistiche dell'encoder.
2. **`SpatialSoftmax` (Levine et al.):** data una feature map $h \in \mathbb{R}^{C \times 8 \times 8}$, per ogni canale $c$ normalizziamo con softmax spaziale (con temperatura apprendibile $\tau_c$):
   $$\alpha_{c}(i, j) = \frac{\exp(\tau_c\, h_{c, i, j})}{\sum_{u=1}^8 \sum_{v=1}^8 \exp(\tau_c\, h_{c, u, v})}, \qquad \bar{x}_c = \sum_{i,j} \alpha_c(i,j)\, g_x(i,j), \qquad \bar{y}_c = \sum_{i,j} \alpha_c(i,j)\, g_y(i,j),$$
   dove $(g_x, g_y) \in [-1, 1]^2$ è la griglia di coordinate. In questo modo ogni canale estrae coordinate **sub-pixel continue e differenziabili** della posizione degli oggetti (es. carrello, asta, bersaglio), affiancate da `AvgPool` e `MaxPool` per conservare informazioni di texture/rumore.

## 1.2 `SIGReg` (Sketched Isotropic Gaussian Regularization) — Derivazione Completa

Il rischio storico dei JEPA è il **collasso rappresentazionale**: se l'encoder mappa tutte le immagini allo stesso vettore costante $\mathbf{z}_t \equiv \mathbf{c}$, l'errore di predizione futura è esattamente $0$!

`LeJEPA` (Balestriero & LeCun, 2025) risolve il collasso senza euristiche (niente EMA target encoder, niente stop-gradient asimmetrici complessi) forzando esplicitamente la distribuzione empirica degli embedding nel batch ad essere una **Gaussiana isotropa standard** $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$.

Come si verifica che un vettore in alta dimensione $\mathbf{z} \in \mathbb{R}^{d_z}$ sia distribuito come $\mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ in modo differenziabile e veloce? Servono **3 teoremi classici di probabilità**:

### Passo 1 — Funzione Caratteristica (Trasformata di Fourier della probabilità)
Per una variabile casuale scalare $X \in \mathbb{R}$, la sua **funzione caratteristica** è:
$$\varphi_X(\tau) = \mathbb{E}\!\left[e^{i\tau X}\right] = \mathbb{E}[\cos(\tau X)] + i\,\mathbb{E}[\sin(\tau X)], \qquad \tau \in \mathbb{R}.$$
Una proprietà fondamentale è che $\varphi_X$ **identifica univocamente** la distribuzione di $X$ (due variabili hanno la stessa distribuzione se e solo se hanno la stessa funzione caratteristica).

Per una Gaussiana standard $G \sim \mathcal{N}(0, 1)$, il calcolo dell'integrale gaussiano dà:
$$\varphi_G(\tau) = \frac{1}{\sqrt{2\pi}} \int_{-\infty}^{+\infty} e^{i\tau x} e^{-x^2/2}\,dx = e^{-\tau^2 / 2} \qquad (\text{parte reale } e^{-\tau^2/2},\text{ parte immaginaria } 0).$$

### Passo 2 — Teorema di Cramér–Wold (da $d_z$ dimensioni a 1 dimensione!)
> **Teorema (Cramér–Wold, 1936):** Due vettori casuali $\mathbf{Z}, \mathbf{G} \in \mathbb{R}^{d_z}$ hanno la stessa distribuzione congiunta **se e solo se** per ogni versore $\mathbf{u} \in \mathbb{S}^{d_z-1}$ le proiezioni scalari $\mathbf{u}^\top \mathbf{Z}$ e $\mathbf{u}^\top \mathbf{G}$ hanno la stessa distribuzione 1D.

Per $\mathbf{G} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$, qualsiasi proiezione unitaria $\mathbf{u}^\top \mathbf{G}$ (con $\|\mathbf{u}\|_2 = 1$) ha distribuzione $\mathcal{N}(0, \mathbf{u}^\top \mathbf{I} \mathbf{u}) = \mathcal{N}(0, 1)$!
Quindi invece di stimare una densità in $\mathbb{R}^{d_z}$ (impossibile per la maledizione della dimensionalità), campioniamo $M$ versori casuali $\mathbf{u}_1, \dots, \mathbf{u}_M \sim \operatorname{Unif}(\mathbb{S}^{d_z-1})$ (in `sigreg.py`: `u = F.normalize(torch.randn(dim, M), dim=0)`) e proiettiamo il batch:
$$p_{b, m} = \mathbf{u}_m^\top \mathbf{z}^{(b)}, \qquad b = 1, \dots, N,\quad m = 1, \dots, M.$$

### Passo 3 — Test di Epps–Pulley e Quadratura Numerica (`sigreg.py`)
Su ciascuna proiezione 1D $m$, la funzione caratteristica empirica sul batch di $N$ campioni è:
$$\hat{\varphi}_m(\tau) = \frac{1}{N} \sum_{b=1}^{N} e^{i \tau p_{b,m}} = \underbrace{\frac{1}{N}\sum_{b=1}^N \cos(\tau p_{b,m})}_{\texttt{phi\_real}} + i \underbrace{\frac{1}{N}\sum_{b=1}^N \sin(\tau p_{b,m})}_{\texttt{phi\_imag}}.$$
La distanza quadratica da $\varphi_{\mathcal{N}(0,1)}(\tau) = e^{-\tau^2/2} + 0i$ è:
$$\left|\hat{\varphi}_m(\tau) - e^{-\tau^2/2}\right|^2 = \left(\hat{\varphi}_{m,\text{re}}(\tau) - e^{-\tau^2/2}\right)^2 + \left(\hat{\varphi}_{m,\text{im}}(\tau)\right)^2.$$
Integrando su $\tau \in [-t_{\max}, t_{\max}]$ con peso gaussiano $w(\tau) = e^{-\tau^2/2}$ (test di Epps–Pulley) e mediando sulle $M$ direzioni otteniamo la loss esatta:
$$\mathcal{L}_{\text{SIGReg}}(\mathbf{Z}) = \frac{1}{M}\sum_{m=1}^{M} \int_{-t_{\max}}^{t_{\max}} \left|\hat{\varphi}_m(\tau) - e^{-\tau^2/2}\right|^2 e^{-\tau^2/2}\,d\tau.$$
In [sigreg.py](../kalman_jepa/sigreg.py), l'integrale viene approssimato con la **regola dei trapezi** su $K = 17$ nodi equispaziati in $[-4, 4]$ (`n_slices=128`, `n_knots=17`, `t_max=4.0`), ed è **strettamente $\ge 0$**, uguale a $0$ se e solo se $\mathbf{Z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$.

## 1.3 Il Ponte Teorico: Perché `SIGReg` Sblocca Kalman in $O(d_z)$

Un filtro di Kalman completo su uno stato latente posizione-velocità $\mathbf{s}_t \in \mathbb{R}^{2d_z}$ richiede una covarianza densa $\mathbf{P}_t \in \mathbb{R}^{2d_z \times 2d_z}$ e l'inversione di $\mathbf{S}_t \in \mathbb{R}^{d_z \times d_z}$, con costo **$O(d_z^3)$** per passo:
- Per `DINOv2` ($64 \times 384 = 24{,}576$ dimensioni), una matrice densa avrebbe $(49{,}152)^2 \approx 2.4 \times 10^9$ elementi (~9.6 GB *per un singolo campione*!) e invertirla sarebbe totalmente intrattabile.

Perché invece possiamo fattorizzare $\mathbf{P}_t$ in **$d_z$ blocchi $2\times 2$ indipendenti** (uno per coordinata $j$)?
1. **Con `SIGReg` (`KalmanLeWorldModel`, `KalmanDINOWM` 32D):** la regolarizzazione forza $\operatorname{Cov}(\mathbf{z}) \approx \mathbf{I}_{d_z}$. Le covarianze incrociate tra canali diversi ($j \ne k$) vengono spinte a zero ($\operatorname{Cov}(z_j, z_k) \approx 0$) e tutte le varianze sono equalizzate a $1$. La geometria dello spazio latente è **allineata alla struttura a blocchi diagonali** del filtro!
2. **Con `DINOv2` Nativo 384D (`Native384KalmanDINOWM`):** l'encoder è congelato (non addestriamo `SIGReg` sui pesi di Meta `DINOv2`), quindi standardizziamo ogni canale con media e deviazione standard del training set:
   $$\tilde{z}_{n,d} = \frac{z_{n,d}^{\text{DINO}} - \mu_d}{\sigma_d}.$$
   *Nota di rigore matematico:* questa standardizzazione garantisce media $0$ e varianza $1$ su ogni canale, ma **non** azzera formalmente le correlazioni tra canali $d \ne d'$ di `DINOv2`. In 384D nativo la fattorizzazione $2\times 2$ è quindi un'**approssimazione diagonale** (analoga alla mean-field approximation in inferenza variazionale) che riduce la complessità da $O(D^3)$ a $O(D)$ e funziona ottimamente in pratica grazie alla predizione accoppiata del Spatial ViT (che mescola tutti i patch e canali nella parte deterministica $f_\psi$).

---

# Capitolo 2 — Il Filtro di Kalman Latente $2\times 2$ e la Forma di Joseph

Questo è il cuore del progetto. Deriviamo **ogni singola formula** riga per riga.

## 2.1 Perché uno Stato $2\times 2$ (Posizione + Velocità) e Non $1\times 1$?

Se lo stato fosse solo la posizione $p_t \in \mathbb{R}$, durante un blackout ($K = 0$) un modello senza memoria cinematica avrebbe difficoltà a mantenere l'inerzia (quantità di moto) di un oggetto in movimento (es. asta di Cartpole o blocco T spinto sul tavolo).
Associando a ogni coordinata latente $j$ una coppia **posizione-velocità**:
$$\mathbf{s}_{t,j} = \begin{bmatrix} p_{t,j} \\ v_{t,j} \end{bmatrix} \in \mathbb{R}^2, \qquad \mathbf{P}_{t,j} = \begin{bmatrix} p_{00} & p_{01} \\ p_{01} & p_{11} \end{bmatrix} \in \mathbb{R}^{2\times 2},$$
dove:
- $p_{00} = \operatorname{Var}(p)$ è l'incertezza sulla posizione latente,
- $p_{11} = \operatorname{Var}(v)$ è l'incertezza sulla velocità latente,
- $p_{01} = \operatorname{Cov}(p, v)$ è la **correlazione tra posizione e velocità** — ed è la chiave che permette al filtro di **aggiornare la velocità osservando solo la posizione!** (Lo vedremo fra poco in $K_1 = p_{01}^- / S$).

La matrice di osservazione è $\mathbf{H} = \begin{bmatrix} 1 & 0 \end{bmatrix}$, perché l'encoder osserva la posizione latente $z_t^{\text{obs}} = \mathbf{H}\mathbf{s}_t + \eta_t = p_t + \eta_t$, mentre la velocità $v_t$ è **latente non osservata** e viene inferita dal filtro nel tempo.

## 2.2 Fase 1 — Predict (Media e Covarianza)

### Parametri cinematici vincolati (per stabilità garantita!)
In [patch_kalman_dino_wm.py](../benchmarks/pusht/patch_kalman_dino_wm.py#L718-L724) (`Native384KalmanDINOWM`) i parametri per canale sono vincolati così:
$$a_p = 0.82 + 0.175\,\sigma(\theta_{a_p}) \in (0.82, 0.995), \qquad a_v = 0.50 + 0.45\,\sigma(\theta_{a_v}) \in (0.50, 0.95),$$
$$\Delta t = 0.45\,\tanh(\theta_{\Delta t}) \in (-0.45, 0.45),$$
$$q_p = \operatorname{clamp}(\operatorname{softplus}(\theta_{q_p}),\, 0.11,\, 0.80), \qquad q_v = \operatorname{clamp}(\operatorname{softplus}(\theta_{q_v}),\, 0.04,\, 0.80).$$
Poiché $|a_p| < 1$ e $|a_v| < 1$, la dinamica lineare è **intrinsecamente contrattiva (stabile)**: anche in blackout molto lunghi lo stato non può divergere all'infinito.

### Predizione della Media (Cinematica Lineare + Residuo Non Lineare EKF)
$$\mathbf{s}_{t,j}^- = \underbrace{\begin{bmatrix} a_{p,j} & \Delta t_j \\ 0 & a_{v,j} \end{bmatrix}}_{\mathbf{F}_j} \begin{bmatrix} p_{t-1,j}^+ \\ v_{t-1,j}^+ \end{bmatrix} + \underbrace{\begin{bmatrix} r_{p,j}(\mathbf{s}_{t-1}^+, \mathbf{a}_{t-1}) \\ r_{v,j}(\mathbf{s}_{t-1}^+, \mathbf{a}_{t-1}) \end{bmatrix}}_{\text{residuo neurale } \alpha\, f_\psi},$$
ovvero (con eventuale termine lineare esplicito di controllo $\mathbf{G}_p \mathbf{u}_{t-1}, \mathbf{G}_v \mathbf{u}_{t-1}$ in `KalmanLeWorldModel`):
$$p_{t,j}^- = a_{p,j}\, p_{t-1,j}^+ + \Delta t_j\, v_{t-1,j}^+ + r_{p,j},$$
$$v_{t,j}^- = a_{v,j}\, v_{t-1,j}^+ + r_{v,j}.$$
Il residuo $f_\psi$ è un MLP (in MuJoCo, scala $0.35$) oppure uno **Spatial ViT a 3 layer** (in `Kalman-DINO-WM`, scala $0.30$ o $0.35$) che accoppia tutti i 64 patch e le azioni per modellare fisica non lineare (urti, attrito, rotazione del blocco T, cinematica delle braccia ALOHA).

### Predizione della Covarianza — Derivazione Esplicita!
Usando $\mathbf{P}^- = \mathbf{F}\mathbf{P}^+\mathbf{F}^\top + \mathbf{Q}$ con $\mathbf{F} = \begin{pmatrix} a_p & \Delta t \\ 0 & a_v \end{pmatrix}$, $\mathbf{P}^+ = \begin{pmatrix} p_{00} & p_{01} \\ p_{01} & p_{11} \end{pmatrix}$ e $\mathbf{Q} = \begin{pmatrix} q_p & 0 \\ 0 & q_v \end{pmatrix}$:

1. Calcoliamo prima $\mathbf{F}\mathbf{P}^+$:
   $$\mathbf{F}\mathbf{P}^+ = \begin{pmatrix} a_p & \Delta t \\ 0 & a_v \end{pmatrix} \begin{pmatrix} p_{00} & p_{01} \\ p_{01} & p_{11} \end{pmatrix} = \begin{pmatrix} a_p p_{00} + \Delta t\, p_{01} & a_p p_{01} + \Delta t\, p_{11} \\ a_v p_{01} & a_v p_{11} \end{pmatrix}.$$

2. Moltiplichiamo a destra per $\mathbf{F}^\top = \begin{pmatrix} a_p & 0 \\ \Delta t & a_v \end{pmatrix}$:
   $$\mathbf{F}\mathbf{P}^+\mathbf{F}^\top = \begin{pmatrix} (a_p p_{00} + \Delta t\, p_{01})a_p + (a_p p_{01} + \Delta t\, p_{11})\Delta t & (a_p p_{01} + \Delta t\, p_{11}) a_v \\ a_v p_{01} a_p + a_v p_{11} \Delta t & a_v^2 p_{11} \end{pmatrix}.$$

3. Aggiungiamo $\mathbf{Q} = \operatorname{diag}(q_p, q_v)$ e leggiamo le 3 componenti indipendenti:
   $$p_{00}^- = a_p^2\, p_{00} + 2 a_p \Delta t\, p_{01} + \Delta t^2\, p_{11} + q_p,$$
   $$p_{01}^- = a_p a_v\, p_{01} + \Delta t\, a_v\, p_{11},$$
   $$p_{11}^- = a_v^2\, p_{11} + q_v.$$

Confronta queste 3 equazioni con le righe 749–751 di [patch_kalman_dino_wm.py](../benchmarks/pusht/patch_kalman_dino_wm.py#L749-L751): sono identiche fino all'ultimo simbolo!

**Osservazione fisica bellissima:** guarda $p_{01}^-$! Anche se partiamo con $p_{01} = 0$, già dopo **un solo passo di Predict** nasce una covarianza incrociata $p_{01}^- = \Delta t\, a_v\, p_{11} \ne 0$. Perché? Perché se la velocità era incerta ($p_{11} > 0$), integrarla nella posizione ($p^- = a_p p + \Delta t v$) lega automaticamente l'errore di posizione all'errore di velocità!

## 2.3 Fase 2 — Update di Media e Guadagno di Kalman

Arriva l'osservazione $z_t^{\text{obs}}$ (per il singolo canale $j$). L'errore di predizione (**innovazione**) è:
$$y = z^{\text{obs}} - \mathbf{H}\mathbf{s}^- = z^{\text{obs}} - p^-.$$

La varianza dell'innovazione $S = \operatorname{Var}(y) = \mathbf{H}\mathbf{P}^-\mathbf{H}^\top + R^{\text{eff}}$ è uno **scalare** (niente matrici da invertire!):
$$S = \begin{bmatrix} 1 & 0 \end{bmatrix} \begin{pmatrix} p_{00}^- & p_{01}^- \\ p_{01}^- & p_{11}^- \end{pmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} + R^{\text{eff}} = p_{00}^- + R^{\text{eff}}.$$

Il **Guadagno di Kalman** $\mathbf{K} = \mathbf{P}^-\mathbf{H}^\top S^{-1} \in \mathbb{R}^2$ diventa due semplici divisioni scalari:
$$\mathbf{K} = \begin{bmatrix} K_0 \\ K_1 \end{bmatrix} = \frac{1}{S} \begin{pmatrix} p_{00}^- & p_{01}^- \\ p_{01}^- & p_{11}^- \end{pmatrix} \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} \dfrac{p_{00}^-}{p_{00}^- + R^{\text{eff}}} \\[10pt] \dfrac{p_{01}^-}{p_{00}^- + R^{\text{eff}}} \end{bmatrix}.$$

Aggiornamento dello stato a posteriori $\mathbf{s}^+ = \mathbf{s}^- + \mathbf{K} y$:
$$p^+ = p^- + K_0\, y, \qquad v^+ = v^- + K_1\, y.$$
Vedi la magia di $K_1 = p_{01}^- / S$? Se l'oggetto appare più avanti del previsto ($y > 0$) e $p_{01}^- > 0$, il filtro corregge **sia** la posizione $p^+$ **sia** la velocità stimata $v^+$, deducendo che l'oggetto si stava muovendo più velocemente del previsto!

## 2.4 Fase 3 — Update della Covarianza in Forma di Joseph (Derivazione Completa!)

### Perché NON usare la formula scolastica $\mathbf{P}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}^-$?
La formula compatta $\mathbf{P}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}^-$ vale **solo** se $\mathbf{K}$ è il guadagno algebricamente esatto in aritmetica infinita. In pratica:
1. Introduce una sottrazione tra due matrici quasi uguali (cancellazione catastrofica in `float32`/`bfloat16`), che può rompere la simmetria o generare autovalori negativi (varianze negative $\Rightarrow$ `NaN` in training!).
2. Se modifichiamo $\mathbf{K}$ (o clampiamo/regolarizziamo $S$ con $\varepsilon$), la formula scolastica **non è più esatta**; la forma di Joseph invece resta la varianza **esatta** dell'errore per **qualunque** matrice $\mathbf{K}$!

### Derivazione da primi principi della Forma di Joseph (Bucy & Joseph, 1968)
Definiamo l'errore di stima a priori $\tilde{\mathbf{s}}^- = \mathbf{s}_{\text{vero}} - \mathbf{s}^-$ (con $\operatorname{Cov}(\tilde{\mathbf{s}}^-) = \mathbf{P}^-$) e il rumore di misura $\eta = z^{\text{obs}} - \mathbf{H}\mathbf{s}_{\text{vero}}$ (con $\operatorname{Var}(\eta) = R^{\text{eff}}$, indipendente da $\tilde{\mathbf{s}}^-$).

Scriviamo l'errore a posteriori $\tilde{\mathbf{s}}^+ = \mathbf{s}_{\text{vero}} - \mathbf{s}^+$:
$$\tilde{\mathbf{s}}^+ = \mathbf{s}_{\text{vero}} - \big(\mathbf{s}^- + \mathbf{K}(z^{\text{obs}} - \mathbf{H}\mathbf{s}^-)\big) = \tilde{\mathbf{s}}^- - \mathbf{K}(\mathbf{H}\mathbf{s}_{\text{vero}} + \eta - \mathbf{H}\mathbf{s}^-)$$
$$\tilde{\mathbf{s}}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\,\tilde{\mathbf{s}}^- - \mathbf{K}\eta.$$

Calcoliamo la covarianza $\mathbf{P}^+ = \mathbb{E}[\tilde{\mathbf{s}}^+ (\tilde{\mathbf{s}}^+)^\top]$. Poiché $\tilde{\mathbf{s}}^-$ e $\eta$ sono indipendenti ($\mathbb{E}[\tilde{\mathbf{s}}^- \eta] = \mathbf{0}$), i termini incrociati si annullano e resta:
$$\mathbf{P}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\,\mathbf{P}^-\,(\mathbf{I} - \mathbf{K}\mathbf{H})^\top + \mathbf{K}\, R^{\text{eff}}\, \mathbf{K}^\top.$$

**Guarda la sua struttura matematica:** è la somma di **due matrici congruenti simmetriche PSD** ($\mathbf{A}\mathbf{P}^-\mathbf{A}^\top \succeq 0$ e $R^{\text{eff}} \mathbf{K}\mathbf{K}^\top \succeq 0$)! Quindi $\mathbf{P}^+$ è **garantita simmetrica e PSD** in ogni passo e per qualunque $\mathbf{K}$!

### Sviluppo Esplicito $2\times 2$ (confronto esatto col codice!)
Poniamo $\mathbf{A} = \mathbf{I} - \mathbf{K}\mathbf{H}$ con $\mathbf{K} = \begin{bmatrix} K_0 \\ K_1 \end{bmatrix}$ e $\mathbf{H} = \begin{bmatrix} 1 & 0 \end{bmatrix}$:
$$\mathbf{A} = \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix} - \begin{pmatrix} K_0 & 0 \\ K_1 & 0 \end{pmatrix} = \begin{pmatrix} 1 - K_0 & 0 \\ -K_1 & 1 \end{pmatrix}.$$

Calcoliamo $\mathbf{A}\mathbf{P}^-$:
$$\mathbf{A}\mathbf{P}^- = \begin{pmatrix} 1 - K_0 & 0 \\ -K_1 & 1 \end{pmatrix} \begin{pmatrix} p_{00}^- & p_{01}^- \\ p_{01}^- & p_{11}^- \end{pmatrix} = \begin{pmatrix} (1-K_0)p_{00}^- & (1-K_0)p_{01}^- \\ p_{01}^- - K_1 p_{00}^- & p_{11}^- - K_1 p_{01}^- \end{pmatrix}.$$

Moltiplichiamo per $\mathbf{A}^\top = \begin{pmatrix} 1 - K_0 & -K_1 \\ 0 & 1 \end{pmatrix}$ e sommiamo $\mathbf{K} R^{\text{eff}} \mathbf{K}^\top = \begin{pmatrix} K_0^2 R^{\text{eff}} & K_0 K_1 R^{\text{eff}} \\ K_0 K_1 R^{\text{eff}} & K_1^2 R^{\text{eff}} \end{pmatrix}$:

1. **Elemento $(0, 0)$:**
   $$p_{00}^+ = (1 - K_0)^2 p_{00}^- + K_0^2 R^{\text{eff}}.$$

2. **Elemento $(0, 1)$:**
   $$p_{01}^+ = (1 - K_0)(p_{01}^- - K_1 p_{00}^-) + K_0 K_1 R^{\text{eff}}.$$

3. **Elemento $(1, 1)$:**
   $$p_{11}^+ = -K_1 (p_{01}^- - K_1 p_{00}^-) + (p_{11}^- - K_1 p_{01}^-) + K_1^2 R^{\text{eff}} = p_{11}^- - 2 K_1 p_{01}^- + K_1^2 (p_{00}^- + R^{\text{eff}}).$$

Confronta con le righe 784–787 di [patch_kalman_dino_wm.py](../benchmarks/pusht/patch_kalman_dino_wm.py#L784-L787):
```python
omk = 1.0 - K0
p00_f = omk * omk * p00 + K0 * K0 * r_eff + 1e-5
p01_f = omk * (p01 - K1 * p00) + K0 * K1 * r_eff
p11_f = (p11 - 2.0 * K1 * p01 + K1 * K1 * (p00 + r_eff) + 1e-5).clamp(min=1e-5)
```
Ogni singolo segno e termine coincide **al 100%**!

## 2.5 Esempio Numerico Svolto a Mano (Clean → Blackout → Riaggancio)

Supponiamo un canale 1D con $a_p = 0.95$, $a_v = 0.85$, $\Delta t = 0.30$, $q_p = 0.15$, $q_v = 0.08$, $R_{\text{clean}} = 0.03$.
Stato iniziale dopo warm-up: $p^+ = 1.00$, $v^+ = 0.50$, $p_{00}^+ = 0.025$, $p_{01}^+ = 0.010$, $p_{11}^+ = 0.120$.

- **Passo $t=1$ (Frame Pulito, $z_1^{\text{obs}} = 1.12$, $R^{\text{eff}} = 0.03$):**
  - *Predict:* $p^- = 0.95(1.0) + 0.30(0.5) = 1.10$, $v^- = 0.85(0.5) = 0.425$.
    $p_{00}^- = 0.95^2(0.025) + 2(0.95)(0.30)(0.01) + 0.30^2(0.12) + 0.15 \approx 0.189$.
    $p_{01}^- = 0.95(0.85)(0.01) + 0.30(0.85)(0.12) \approx 0.039$.
    $p_{11}^- = 0.85^2(0.12) + 0.08 \approx 0.167$.
  - *Update:* $S = 0.189 + 0.03 = 0.219$.
    $K_0 = 0.189 / 0.219 \approx \mathbf{0.863}$ (fiducia alta!), $K_1 = 0.039 / 0.219 \approx 0.178$.
    $y = 1.12 - 1.10 = +0.02 \Rightarrow p^+ = 1.10 + 0.863(0.02) = 1.117$, $v^+ = 0.425 + 0.178(0.02) = 0.429$.
    $p_{00}^+ = (0.137)^2(0.189) + (0.863)^2(0.03) \approx \mathbf{0.026}$ (incertezza bassa!).

- **Passo $t=2$ (Blackout improvviso! $z_2^{\text{obs}} = -3.50$ spazzatura, il gate alza $R^{\text{eff}} = 400$):**
  - *Predict:* $p^- \approx 1.19$, $p_{00}^- \approx 0.19$, $p_{01}^- \approx 0.04$, $p_{11}^- \approx 0.17$.
  - *Update:* $S = 0.19 + 400 = 400.19$.
    $K_0 = 0.19 / 400.19 \approx \mathbf{0.00047}$ (porta chiusa!), $K_1 \approx 0.0001$.
    $p^+ = 1.19 + 0.00047(-4.69) \approx \mathbf{1.188}$ (stato **salvo**!).
    $p_{00}^+ \approx (0.9995)^2(0.19) + 0.00047^2(400) \approx \mathbf{0.190}$ (l'incertezza **non scende**, ma cresce di passo in passo!).

- **Passo $t=10$ (Primo frame pulito dopo 8 frame di blackout!):**
  - Durante gli 8 frame ciechi, $p_{00}^-$ è cresciuto da $0.19$ fino a $\approx 0.85$.
  - Quando torna la telecamera pulita, $R^{\text{eff}}$ torna a $0.03$:
    $$K_0 = \frac{0.85}{0.85 + 0.03} = \mathbf{0.966}!!$$
  - Il filtro **si fida ancora di più del solito** del primo frame pulito per correggere istantaneamente tutto il drift accumulato al buio, e $p_{00}^+$ crolla subito a $\approx 0.029$.

---

# Capitolo 3 — Training Self-Supervised: Innovation MLE e Trappola del Punto Fisso

Come facciamo a far imparare alla rete le matrici di rumore $\mathbf{Q}$ e $R_{\text{enc}}$ **senza mai dirle quali frame sono corrotti**?

## 3.1 Derivazione della Negative Log-Likelihood (NLL) dell'Innovazione

Sotto un modello di Kalman ben calibrato, al passo $t$ l'innovazione $y_t = z_t^{\text{obs}} - p_t^-$ è una variabile Gaussiana a media zero e varianza $S_t = p_{00, t}^- + R_t$:
$$p(y_t) = \frac{1}{\sqrt{2\pi S_t}} \exp\!\left(-\frac{y_t^2}{2 S_t}\right).$$

Prendendo $-\log p(y_t)$ e ignorando la costante $\frac{1}{2}\log(2\pi)$ otteniamo la **Innovation NLL**:
$$\mathcal{L}_{\text{NLL}}(S_t) = \frac{1}{2}\left(\frac{y_t^2}{S_t} + \log S_t\right).$$

**Perché questa loss calibra automaticamente le varianze?** Calcoliamo la derivata rispetto a $S_t$ e poniamola a zero:
$$\frac{\partial \mathcal{L}_{\text{NLL}}}{\partial S_t} = \frac{1}{2}\left(-\frac{y_t^2}{S_t^2} + \frac{1}{S_t}\right) = 0 \quad \Longleftrightarrow \quad S_t^* = y_t^2.$$
In media su molti campioni, il minimo unico è $S_t^* = \mathbb{E}[y_t^2]$!
- Se $S_t$ è **troppo piccolo** rispetto all'errore reale $y_t^2$, il termine $y_t^2 / S_t$ esplode e spinge $S_t$ **verso l'alto**.
- Se $S_t$ è **troppo grande** (barare dicendo "sono sempre incerto"), il termine $+\log S_t$ penalizza e spinge $S_t$ **verso il basso**.

## 3.2 La Trappola del Punto Fisso (1-Step MLE) e la Soluzione Open-Loop Rollout

Cosa succede se alleni `r_head` (che predice $R_{\text{enc}}$) usando l'innovazione **chiusa a 1 passo** $y_t = z_t^{\text{obs}} - p_t^-$ su una sequenza che contiene un blackout di 10 frame (non etichettato)?

Ecco la **trappola**:
1. Al primo frame di blackout ($t = t_0$), $z_{t_0}$ è nero mentre $p_{t_0}^-$ prevede ancora l'oggetto $\Rightarrow y_{t_0}^2$ è grande.
2. **Ma se `r_head` non ha ancora imparato a mettere $R$ alto**, allora $K \approx 1$ e lo stato filtrato $p_{t_0}^+$ **assorbe il frame nero**!
3. Dal secondo frame di blackout ($t_0 + 1, \dots, t_0 + 9$) in poi, il predittore vede stato "nero" e prevede "nero", e la misura è "nero": quindi l'innovazione diventa **$y_t = z_{\text{nero}} - p_{\text{nero}}^- \approx 0$!!**
4. La loss NLL vede $y_t^2 \approx 0$ su 9 frame neri su 10 e insegna a `r_head` che **i frame neri hanno rumore $R \approx 0$ (fiducia massima!)**. È un punto fisso degenerato che si auto-rinforza!

### Come lo risolviamo: Open-Loop Rollout Innovation MLE
Invece di confrontare $z_{t_0+k}$ con una predizione a 1 passo che potrebbe essersi già contaminata, facciamo partire dal punto $t_0$ un **rollout completamente aperto** ($\mathbf{K} \equiv \mathbf{0}$ per $k = 1, \dots, H$ passi):
$$\hat{\mathbf{z}}_{t_0 + k}^{\text{roll}} = \text{RolloutOpenLoop}(\mathbf{s}_{t_0}^+, \mathbf{a}_{t_0:t_0+k-1}), \qquad e_{t_0, k}^2 = \frac{1}{D}\left\|\operatorname{sg}(\mathbf{z}_{t_0+k}^{\text{obs}}) - \operatorname{sg}(\hat{\mathbf{z}}_{t_0+k}^{\text{roll}})\right\|_2^2.$$
Poiché durante il rollout aperto il filtro **non assorbe mai** i frame intermedi, se $t_0 + k$ è un frame di blackout (o una patch occlusa), $e_{t_0, k}^2$ resta **enorme su tutti i frame del blackout**, non solo sul primo!

Ora applichiamo la NLL rispetto a $R_{\text{enc}, t_0+k}$ con un **floor mediano self-supervised** che rappresenta il normale errore di rollout sui frame puliti:
$$p_{\text{floor}}(k) = \operatorname{clamp}\!\Big(1.25 \cdot \operatorname{median}_{b}(e_{b, k}^2),\; p_{\min},\; p_{\max}\Big),$$
$$\mathcal{L}_{R\text{-NLL}} = \frac{1}{2}\,\mathbb{E}\!\left[\frac{e_{t_0, k}^2}{p_{\text{floor}}(k) + R_{\text{enc}, t_0+k}} + \log\big(p_{\text{floor}}(k) + R_{\text{enc}, t_0+k}\big)\right].$$

Guarda cosa succede al minimo di $\mathcal{L}_{R\text{-NLL}}$:
- **Su una patch pulita:** $e^2 \approx \text{mediana} < p_{\text{floor}} = 1.25\,\text{mediana}$. Quindi $e^2 - p_{\text{floor}} < 0 \Rightarrow$ il gradiente spinge $R_{\text{enc}}$ **al minimo** (fiducia alta)!
- **Su una patch corrotta/occlusa:** $e^2 \gg p_{\text{floor}}$. Allora il minimo è $R_{\text{enc}}^* \approx e^2 - p_{\text{floor}} \gg 0 \Rightarrow$ `r_head` impara automaticamente ad alzare $R_{\text{enc}}$ **senza una sola etichetta di occlusione!**

### Separazione dei Gradienti (`detach`) tra $\mathbf{Q}$ e $R$
Per evitare che $\mathbf{Q}$ e $R$ "litighino" o barino muovendo l'encoder:
- In $\mathcal{L}_{R\text{-NLL}}$, sia $e^2$ sia $p_{\text{floor}}$ sono **staccati (`detach`)**: il gradiente entra **solo** in `r_head`!
- In $\mathcal{L}_{Q\text{-cal}}$, sia l'innovazione $y_t$ sia $R^{\text{eff}}_t$ sono **staccati (`detach`)**:
  $$\mathcal{L}_{Q\text{-cal}} = \frac{1}{2}\,\mathbb{E}\!\left[\frac{\operatorname{sg}(y_t)^2}{p_{00,t}^- + \operatorname{sg}(R^{\text{eff}}_t) + \varepsilon} + \log\big(p_{00,t}^- + \operatorname{sg}(R^{\text{eff}}_t) + \varepsilon\big)\right],$$
  così il gradiente entra **solo** nei parametri cinematici e di processo $(q_p, q_v, a_p, a_v, \Delta t)$ attraverso $p_{00,t}^-$.

## 3.3 Anatomia Completa della Funzione di Loss

### A. `Native384KalmanDINOWM` (`patch_kalman_dino_wm.py`, righe 876–920)
$$\mathcal{L} = 2.0\,\mathcal{L}_{1\text{-step}}^{(w_1)} + 3.0\,\mathcal{L}_{\text{rollout}}^{(w_{\text{roll}})} + 0.12\,\mathcal{L}_{Q\text{-cal}} + 1.50\,\mathcal{L}_{R\text{-NLL}} + \mathcal{L}_{R\text{-prior}},$$
dove ogni termine ha un ruolo chirurgico:
1. **$\mathcal{L}_{1\text{-step}}^{(w_1)}$ e $\mathcal{L}_{\text{rollout}}^{(w_{\text{roll}})}$:** `SmoothL1` (Huber loss, robusta agli outlier) tra predizione e target staccato $\operatorname{sg}(z)$, pesata per patch con pesi self-supervised $w_1 = \mathbb{I}[\text{NIS} < \tau]\, K^2$ e $w_{\text{roll}} = K^2$ (clampati a $\ge 0.05$). **Perché pesare per $K^2$?** Così le patch corrotte (dove $K \approx 0$) **non avvelenano la fisica** del Spatial ViT durante il training!
2. **$\mathcal{L}_{Q\text{-cal}}$:** calibra $q_p, q_v$ sulla varianza reale delle innovazioni.
3. **$\mathcal{L}_{R\text{-NLL}}$:** calibra `r_head` tramite Open-Loop Rollout MLE (non pesata, perché *deve* vedere anche i frame corrotti!).
4. **$\mathcal{L}_{R\text{-prior}} = 0.004\,\operatorname{SmoothL1}(\log R_{\text{enc}}, -3.8)$:** leggero prior debole che impedisce a $\log R_{\text{enc}}$ di scappare a $-\infty$ (ancorando $R_{\text{clean}} \approx e^{-3.8} \approx 0.022$).

*(Nota: nella variante bottleneck 32D `KalmanDINOWM` si aggiungono $1.0\,\mathcal{L}_{\text{feat}}$ di ricostruzione delle feature latenti DINOv2 + $1.5\,\mathcal{L}_{\text{SIGReg}}$; in `KalmanLeWorldModel` su MuJoCo si aggiungono $\mathcal{L}_{\text{InfoNCE}}$ contrastivo temporale pesato con $K^2$, $\mathcal{L}_{\text{rew}}$ per la testa reward di MPC, $\mathcal{L}_{\text{SIGReg}}$ e $\mathcal{L}_{\text{TV}}$ varianza temporale minima.)*

---

# Capitolo 4 — Gating Zero-Label (MAD, NIS, Glitch Guard) e Garanzia Anti-Lockout

Una rete neurale `r_head` addestrata solo con poche corruzioni lievi non etichettate potrebbe sottostimare una corruzione **completamente mai vista** (zero-shot OOD), come neve gaussiana estrema ($\sigma = 0.85$) o un frame teletrasportato da un altro episodio (*Glitch Decoy*). Per questo usiamo un sistema di **difese complementari** calibrato senza etichette.

## 4.1 Mediana, MAD e la Costante Magica $1.4826$

Se i dati di training contengono una piccola frazione di frame corrotti non etichettati, la **media** e la **deviazione standard** classiche vengono distorte dagli outlier. Usiamo invece stimatori **robusti** (punto di rottura al 50%):
$$\text{mediana}: m = \operatorname{median}(s), \qquad \text{MAD} = \operatorname{median}\!\big(|s - m|\big).$$

**Da dove viene $1.4826$?** (`b_var = (1.4826 * b_mad).pow(2)` in `patch_kalman_dino_wm.py`, riga 732)
Sia $X \sim \mathcal{N}(0, \sigma^2)$. Vogliamo trovare $c$ tale che $\mathbb{P}(|X| \le \text{MAD}) = \frac{1}{2}$, ovvero:
$$\mathbb{P}\!\left(\left|\frac{X}{\sigma}\right| \le \frac{\text{MAD}}{\sigma}\right) = 0.5 \quad \Longleftrightarrow \quad \Phi\!\left(\frac{\text{MAD}}{\sigma}\right) = 0.75,$$
dove $\Phi$ è la CDF della Gaussiana standard. Il quantile al 75° percentile è $z_{0.75} = \Phi^{-1}(0.75) \approx 0.67449$.
Pertanto:
$$\text{MAD} \approx 0.67449\,\sigma \quad \Longrightarrow \quad \sigma \approx \frac{1}{0.67449}\,\text{MAD} \approx \mathbf{1.4826}\,\text{MAD}!$$
Ecco perché `(1.4826 * MAD)^2` è uno stimatore consistente della varianza $\sigma^2$ sui dati puliti, completamente immune agli outlier!

## 4.2 Il Gate Unificato Bayesian Outlier-Mixture (BOM) in `kalman_jepa/gating.py`

Invece di moltiplicare euristiche quadratiche con molte soglie manuali, nella **versione v2** (100% allineata tra paper e codice!) deriviamo $R^{\text{eff}}_{t,n}$ da un **modello generativo bayesiano a 2 componenti** (Ting, Theodorou & Schaal, 2007): ogni osservazione di patch $n$ è generata:
- con probabilità a priori $1 - \pi$ ($\pi = 0.05$) da un sensore **pulito (inlier)**: $\mathbf{y}_{t,n} \sim \mathcal{N}(\mathbf{0}, \mathbf{S}^{\text{clean}}_{t,n})$, dove $S^{\text{clean}}_{t,n,d} = p_{00,t,n,d}^- + R_{\text{ref}} + \varepsilon$;
- con probabilità a priori $\pi$ da un **outlier/corruzione**: $\mathbf{y}_{t,n} \sim \mathcal{N}(\mathbf{0}, \mathbf{S}^{\text{out}}_{t,n})$, dove $S^{\text{out}}_{t,n,d} = \max(0.90,\; 6.0\, S^{\text{clean}}_{t,n,d})$.

### Componente 1 — Log-Likelihood Ratio Dinamico (NIS Non Diluito)
Definendo il NIS medio per patch (non diluito, perché usa $R_{\text{ref}}$ e mai $R_{\text{enc}}$):
$$\nu_{t,n} = \frac{1}{D} \sum_{d=1}^{D} \frac{(z_{t,n,d}^{\text{obs}} - p^-_{t,n,d})^2}{S^{\text{clean}}_{t,n,d}},$$
il **Log-Likelihood Ratio esatto** tra ipotesi outlier e ipotesi inlier (con $d_{\text{eff}} = 16$ gradi di libertà effettivi) è:
$$\text{LLR}^{\text{dyn}}_{t,n} = \frac{d_{\text{eff}}}{2}\!\left[\nu_{t,n}\!\left(1 - \overline{\left(\frac{S^{\text{clean}}}{S^{\text{out}}}\right)}_{t,n}\right) - \overline{\log\!\left(\frac{S^{\text{out}}}{S^{\text{clean}}}\right)}_{t,n}\right].$$
- **Su patch pulita** ($\nu \approx 1.0$, $\log(S^{\text{out}}/S^{\text{clean}}) \approx 1.9$): $\text{LLR}^{\text{dyn}} \approx 8(0.84 - 1.9) = -8.5 \ll 0 \Rightarrow$ evidenza fortissima di **inlier** ($w \approx 0.99999$, **zero ritardo sul clean**!).
- **Su patch corrotta / Glitch Decoy / Motion Blur** ($\nu \ge 3.0$): $\text{LLR}^{\text{dyn}} > +5 \Rightarrow w \to 0$!

### Componente 2 — Evidenza Sensoriale Bilaterale (3 Modalità Camera)
Calcoliamo la deviazione MAD bilaterale $\mathbf{a}_{t,n} = \log\!\left(1 + \min\!\left(250,\, \frac{(\mathbf{s}_{t,n} - \boldsymbol{\mu}_s)^2}{\boldsymbol{\sigma}_s^2 + 5\cdot 10^{-4}}\right)\right)$, passata in `r_head` per ottenere $R_{\text{enc}, t, n}$, e il relativo Log-Likelihood Ratio sensoriale:
$$\text{LLR}^{\text{sens}}_{t,n} = \beta_{\text{sens}}\,\max\!\left(0,\; \log\frac{R_{\text{enc}, t,n}}{R_{\text{ref}}} - \delta_{\text{sens}}\right), \qquad (\beta_{\text{sens}} = 8.0,\; \delta_{\text{sens}} = 1.50).$$
Scegliere $\delta_{\text{sens}} = 1.50$ ($R_{\text{enc}} > 4.5\, R_{\text{ref}}$) evita falsi allarmi quando un blocco T o un braccio robotico pulito si muove su una patch, mentre blocca nettamente le vere corruzioni ($20\times$--$200\times$). Supporta **3 modalità** tramite `sensor_mode`:
1. **`patch_static`** (camere fisse: `PushT`, `ALOHA cam_high`): $\boldsymbol{\mu}_s, \boldsymbol{\sigma}_s \in \mathbb{R}^{64 \times 12}$ per singola patch.
2. **`spatial_invariant`** (**camere mobili sul polso:** `ALOHA cam_left_wrist`): $\boldsymbol{\mu}_s, \boldsymbol{\sigma}_s \in \mathbb{R}^{1 \times 12}$ aggregati su **tutte e 64 le patch**, così il movimento continuo della camera non genera mai falsi positivi!
3. **`latent_only`** (**zero statistiche pixel**): usa solo norma RMS e std dei token latenti standardizzati (oppure `KalmanNISOnlyView` con $\text{LLR}^{\text{sens}} \equiv 0$).

### Componente 3 — Probabilità a Posteriori di Inlier e Varianza Esatta Precision-Mixture
Con il termine locale $\text{LLR}^{\text{local}}_{t,n} = \log\frac{\pi}{1-\pi} + \text{LLR}^{\text{dyn}}_{t,n} + \text{LLR}^{\text{sens}}_{t,n}$ (da cui $w^{\text{local}}_{t,n} = \sigma(-\text{LLR}^{\text{local}}_{t,n})$ per la localizzazione spaziale $8\times 8$) e il termine di coerenza globale $\text{LLR}^{\text{frame}}_t = \mathbb{I}[\text{crisp} \wedge \text{med}(\nu_t) > 1.25]\max(0, \operatorname{Top8Mean}(\text{LLR}^{\text{dyn}}_t) - 1.5)$ per i Glitch Decoy full-frame:
$$w_{t,n} = \sigma\!\big(-(\text{LLR}^{\text{local}}_{t,n} + \text{LLR}^{\text{frame}}_t)\big) \in (0, 1),$$
$$R^{\text{eff}}_{t,n} = \left(\frac{w_{t,n}}{R_{\text{base}, t,n}} + \frac{1 - w_{t,n}}{R_{\max}}\right)^{-1} \in [R_{\text{base}, t,n},\; R_{\max}], \qquad R_{\max} = 400.$$
Guarda la pulizia di questa singola equazione:
- $w_{t,n} \to 1 \Rightarrow R^{\text{eff}} \to R_{\text{base}} \approx 0.0067 \Rightarrow K_{\text{vis}} \approx \mathbf{0.94\text{--}0.96}$ (**0.0% tassa sul clean di PushT!**).
- $w_{t,n} \to 0 \Rightarrow R^{\text{eff}} \to R_{\max} = 400 \Rightarrow K_{\text{occ}} \approx \mathbf{0.0003}$ (porta chiusa!).
- $R^{\text{eff}} \le R_{\max}$ **sempre** $\Rightarrow$ **Garanzia Anti-Lockout incondizionata**: $K^0_{t_1} \ge \frac{q_{\min}^p}{q_{\min}^p + R_{\max}} > 0$!

## 4.3 Il Problema del Post-Occlusion Lockout e la Garanzia Anti-Lockout

### Cos'è il "Lockout" (blocco permanente)?
Immagina un filtro con un gate NIS ingenuo che confronta l'innovazione contro una soglia **fissa** (es. $\|y_t\|^2 / R_{\text{ref}} > \tau$) senza tener conto della crescita di $p_{00}^-$:
1. Arrivano 16 frame di blackout ($1.6\text{ s}$). Il filtro chiude giustamente la porta ($K \approx 0$) e continua in open-loop.
2. Nel frattempo l'oggetto reale si è spostato un po' diversamente dalla previsione cieca: accumuliamo un drift $\|y_{t_1}\| = \|z_{\text{reale}} - p^-\|$ moderato ma reale.
3. Al frame $t_1$ **la telecamera torna pulita!**
4. Un gate ingenuo vede $\|y_{t_1}\|^2 / R_{\text{ref}}$ grande, **crede che il frame pulito sia un outlier**, alza $R^{\text{eff}} \to \infty$, rifiuta il frame pulito, accumula *altro* drift, rifiuta anche il frame successivo... **blocco permanente (lockout)!**

### Come lo evitiamo (e dimostrazione della Proposizione 1)
Due meccanismi lavorano insieme:
1. **Separazione del sensore dal prior:** $R_{\text{enc}}$ e $\gamma_{\text{sens}}$ dipendono **solo** dal frame corrente $\mathbf{x}_{t_1}$, mai dal drift accumulato! Appena torna la telecamera pulita, $\gamma_{\text{sens}} = 1$ e $R_{\text{enc}} \approx R_{\text{ref}}$ **istantaneamente al primo frame**.
2. **Crescita reale di $p_{00}^-$ al denominatore del NIS + tetto massimo su $R^{\text{eff}}$:**
   Durante i $L$ frame ciechi, la covarianza a priori $p_{00, t_1}^-$ è cresciuta step dopo step (sommando $q_p$ e $\Delta t^2 p_{11}$ ad ogni passo):
   - Al denominatore di $\text{NIS}_{t_1} = \frac{1}{D}\sum_d \frac{y_{t_1,d}^2}{p_{00,t_1,d}^- + R_{\text{ref}}}$, il termine $p_{00,t_1}^-$ grande **assorbe fisiologicamente il drift open-loop**, mantenendo $\text{NIS}_{t_1}$ basso!
   - Inoltre, anche nel caso peggiore in cui il drift superasse $\tau_{\text{nis}}$, il tetto finito $R_{\max}$ (o il bound del paper sulla penalità NIS) garantisce un **lower bound strettamente positivo** sul guadagno di Kalman di recupero:
     $$K^z_{t_1, j} = \frac{p_{00, t_1, j}^-}{p_{00, t_1, j}^- + R^{\text{eff}}_{t_1, j}} \ge \frac{p_{\min}}{p_{\min} + R_{\max}} > 0.$$
   - E poiché l'errore si contrae di un fattore $(1 - K^z_{t_1, j}) < 1$ ad ogni passo, l'innovazione si dimezza rapidamente e riporta $\text{NIS} < \tau_{\text{nis}}$ e $K \to K_{\text{vis}}$ in $O(1)$ passi (in pratica **1–2 frame**!).

---

# Capitolo 5 — Estensione Spaziale Patch-Level (`Kalman-DINO-WM`) e Drop-In 384D

## 5.1 Da Immagine RGB a Griglia $8 \times 8 \times 384$ di `DINOv2`

1. L'immagine RGB viene ridimensionata a $224 \times 224$ e normalizzata con media/std ImageNet.
2. Meta `DINOv2 ViT-S/14` (congelato, 22M parametri) divide l'immagine in patch $14 \times 14$: ottiene $16 \times 16 = 256$ patch token (più il token `[CLS]`, scartato), ciascuno di dimensione $D = 384$.
3. Un `AvgPool2d(kernel_size=2, stride=2)` aggrega blocchi $2\times 2$ di patch in una griglia **$8 \times 8 = 64$ token spaziali** $\mathbf{Z}_t^{\text{DINO}} \in \mathbb{R}^{64 \times 384}$ (dove ogni token copre esattamente una cella $28 \times 28$ pixel, allineata 1-a-1 con le 64 celle di `extract_patch_sensor_stats`!).

## 5.2 Architettura Drop-In Senza Bottleneck (`Native384KalmanDINOWM`)

Se comprimessimo $384 \to 32$ (`KalmanDINOWM`), una policy già addestrata sui token originali `DINOv2` 384D non potrebbe leggerli!
`Native384KalmanDINOWM` (2.46M parametri) risolve il problema in 3 passaggi:
1. **Standardizzazione invertibile (zero perdita di informazione):**
   $$\tilde{\mathbf{Z}}_t^{\text{obs}} = \frac{\mathbf{Z}_t^{\text{DINO}} - \boldsymbol{\mu}_{\text{tr}}}{\boldsymbol{\sigma}_{\text{tr}}} \in \mathbb{R}^{64 \times 384}.$$
2. **Filtro di Kalman $2\times 2$ per ogni patch $n \in \{1..64\}$ e canale $d \in \{1..384\}$:**
   - Stato complessivo: $64 \times 384 = 24{,}576$ blocchi $2\times 2$ indipendenti nella parte di covarianza (costo $O(64 \cdot 384)$ = frazione di millisecondo su GPU!).
   - La dinamica residua $f_\psi$ è un `SpatialViTPredictor` (3 layer Transformer, $d_{\text{model}}=256$, 8 head) che prende i 64 token $[\text{pos}, \text{vel}] \in \mathbb{R}^{64 \times 768}$ + l'embedding dell'azione/propriocezione e predice i residui $[\Delta p, \Delta v] \in \mathbb{R}^{64 \times 768}$.
3. **De-standardizzazione esatta:**
   $$\hat{\mathbf{Z}}_t^{\text{filtered}} = \hat{\mathbf{P}}_t^+ \odot \boldsymbol{\sigma}_{\text{tr}} + \boldsymbol{\mu}_{\text{tr}} \in \mathbb{R}^{64 \times 384}.$$

I token $\hat{\mathbf{Z}}_t^{\text{filtered}}$ vivono nello **stesso identico spazio** dei token `DINOv2` originali e possono entrare direttamente in qualsiasi policy visuomotoria congelata (**zero retraining**).

## 5.3 Come abbiamo azzerato la tassa sul Clean di `PushT` (`51.7% → 56.7%`, 0.0% degradazione!)
- Nella v1, con `log_r_target = -3.8` ($R_{\text{clean}} \approx 0.022$) e `sens_margin = 0.65`, il filtro operava sul clean con $K_{\text{vis}} \approx 0.75$ e rigettava parzialmente alcune patch del blocco T in movimento, costando 10 punti sul clean (`51.7% → 41.7%`).
- Nella **v2**, calibrando `log_r_target = -5.0` ($R_{\text{clean}} \approx 0.0067$, coerente con la varianza quasi deterministica di un ViT congelato su frame puliti) e `sens_margin = 1.50` ($4.5\times$), il guadagno analitico sul clean sale a $K_{\text{vis}} = \frac{0.13}{0.1367} \approx \mathbf{0.95}$ (`LatMSE = 0.009`): `Kalman-DINO-WM` pareggia esattamente `DINO-WM` (`56.7%` vs `56.7%`, con MaxCov superiore `0.708` vs `0.689`) mentre `Kalman (NIS-Only)` sale a `58.3%`!

---

# Capitolo 6 — Policy Downstream (Rectified Flow), Planning (CEM/MPC) e Metriche

## 6.1 Rectified Flow / Flow Matching Policy (`Native384FlowPolicyUNet`)

Su `PushT`, la policy congelata è una **1D-UNet Rectified Flow Policy** (Liu et al. 2023; Lipman et al. 2023) che genera un *action chunk* di $H = 16$ azioni future $\mathbf{a}_1 \in \mathbb{R}^{16 \times 2}$ condizionato ai due ultimi frame visivi + propriocezione $\mathbf{c}$.

**Matematica di Rectified Flow in 3 equazioni:**
1. **Interpolazione rettilinea tra rumore e azione esperta:** dato $\mathbf{a}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, un chunk umano $\mathbf{a}_1$ e un tempo casuale $\tau \sim \operatorname{Unif}(0, 1)$:
   $$\mathbf{a}_\tau = (1 - \tau)\mathbf{a}_0 + \tau \mathbf{a}_1.$$
2. **Campo di velocità target (derivata rispetto a $\tau$):**
   $$\frac{d\mathbf{a}_\tau}{d\tau} = \mathbf{a}_1 - \mathbf{a}_0.$$
   La U-Net $v_\phi(\mathbf{a}_\tau, \tau, \mathbf{c})$ viene allenata con semplice MSE a predire questa velocità costante:
   $$\mathcal{L}_{\text{RF}} = \mathbb{E}_{\tau, \mathbf{a}_0, (\mathbf{a}_1, \mathbf{c})}\!\left[\left\|v_\phi(\mathbf{a}_\tau, \tau, \mathbf{c}) - (\mathbf{a}_1 - \mathbf{a}_0)\right\|_2^2\right].$$
3. **Campionamento a inferenza (integrazione ODE di Eulero in $N=16$ passi, $\Delta\tau = 1/16$):**
   Partendo da $\mathbf{a}^{(0)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, per $k = 0, \dots, 15$:
   $$\mathbf{a}^{(k+1)} = \mathbf{a}^{(k)} + \Delta\tau \, v_\phi\!\left(\mathbf{a}^{(k)},\, \big(k + \tfrac{1}{2}\big)\Delta\tau,\, \mathbf{c}\right).$$
   Perché `Rectified Flow` (e `Diffusion Policy`) è usata su `PushT`? Perché le dimostrazioni umane sono **multimodali** (puoi spingere il blocco T da destra o da sinistra): una BC deterministica farebbe la media (andando dritta nel mezzo), mentre un modello generativo campiona un singolo modo coerente!

## 6.2 Planning MPC con Cross-Entropy Method (`CEMPlanner`)

Su MuJoCo (`Cartpole-Balance`, `Reacher-Easy`) e nella variante bottleneck 32D usiamo **CEM (Cross-Entropy Method)** come pianificatore MPC:
1. Inizializza una distribuzione Gaussiana sulle sequenze di $H$ azioni future: $\boldsymbol{\mu}^{(0)} \in \mathbb{R}^{H \times d_a}$, $\boldsymbol{\sigma}^{(0)} = 0.75$.
2. Ripeti per $I = 5$ iterazioni:
   - Campiona $N = 256$ sequenze di azioni candidate $\mathbf{A}^{(i)} \sim \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$.
   - Esegui il **rollout immaginato** in parallelo su GPU nel world model per ottenere il ritorno cumulato $J(\mathbf{A}^{(i)}) = \sum_{k=1}^H \hat{r}_k^{(i)}$ (o il costo negativo verso il goal).
   - Seleziona le $E = 28$ sequenze migliori (*elite*).
   - Aggiorna media e std con smoothing: $\boldsymbol{\mu} \leftarrow 0.75\,\boldsymbol{\mu}_{\text{elite}} + 0.25\,\boldsymbol{\mu}$, $\boldsymbol{\sigma} \leftarrow 0.75\,\boldsymbol{\sigma}_{\text{elite}} + 0.25\,\boldsymbol{\sigma}$.
3. Esegui solo la prima azione $\mu_0$ nell'ambiente reale, poi ri-pianifica al passo successivo (*Model Predictive Control* + warm-start shiftando $\boldsymbol{\mu}$ di 1 passo).

## 6.3 Metriche di Valutazione del Paper

1. **Coefficiente di Determinazione ($R^2$):**
   $$R^2 = 1 - \frac{\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\sum_{i=1}^N (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}}{\operatorname{Var}(y)}.$$
   - $R^2 = 1$: predizione perfetta.
   - $R^2 = 0$: equivalente a predire sempre la media costante $\bar{y}$.
   - **$R^2 < 0$:** possibile! Succede quando il modello predice peggio della media costante (come `DINO-WM` durante i blackout, perché i token corrotti spingono la probe lineare verso valori assurdi).

2. **Clean-Latent MSE:**
   $$\text{LatMSE} = \frac{1}{T \cdot P \cdot D} \sum_{t,n,d} \left(\hat{z}_{t,n,d}^{\text{filtered}}(\text{stream corrotto}) - z_{t,n,d}^{\text{DINO}}(\text{stream pulito})\right)^2.$$
   Misura quanto fedelmente il filtro ricostruisce nello spazio latente i veri token puliti di `DINOv2` che si sarebbero visti senza la corruzione.

3. **AUROC (Area Under ROC Curve) via Statistica $U$ di Mann–Whitney (`compute_auroc`):**
   Dati punteggi continui $s_i$ (es. $R_{\text{sens}}$ o $R^{\text{eff}}$ per patch/frame) ed etichette binarie vere $y_i \in \{0, 1\}$ ($1$ = corrotto, $0$ = pulito), l'AUROC è esattamente la **probabilità che una patch corrotta scelta a caso abbia uno score strettamente maggiore di una patch pulita scelta a caso**:
   $$\text{AUROC} = \mathbb{P}(s_{\text{pos}} > s_{\text{neg}}) + \frac{1}{2}\mathbb{P}(s_{\text{pos}} = s_{\text{neg}}) = \frac{\sum_{i: y_i = 1} \operatorname{rank}(s_i) - \frac{N_+(N_+ + 1)}{2}}{N_+ N_-}.$$
   - $\text{AUROC} = 1.000$: separazione perfetta (esiste una soglia che separa 100% delle patch occluse da 100% di quelle visibili).
   - $\text{AUROC} = 0.500$: casuale / cieco (come `DINO-WM` e `EMA-Smooth`, che emettono incertezza costante $0$).

---

# Capitolo 7 — Mappa 1-a-1 Paper ↔ Codice v2 (100% Allineata!)

Nella **v2**, tutte le discrepanze precedenti tra testo LaTeX e codice sono state **eliminate**: ogni equazione in `paper/kalman_lejepa_paper.tex` corrisponde riga per riga al pacchetto `kalman_jepa/`:

| Concetto / Equazione nel Paper | Modulo & Funzione Esatta nel Codice |
| :--- | :--- |
| Eq. (1) `SIGReg` (Cramér–Wold + Epps–Pulley) | `kalman_jepa/sigreg.py` → `SIGRegLoss.forward` |
| Eq. (2)–(6) Predict $2\times 2$ + Forma di Joseph | `kalman_jepa/filter.py` → `KalmanLatentWrapper._predict_step`, `_kalman_update` |
| Eq. (7) Open-Loop Rollout Innovation MLE ($\mathcal{L}_{R\text{-NLL}}$) | `kalman_jepa/filter.py` → `KalmanLatentWrapper.compute_loss` |
| Eq. (8)–(10) Gate **Bayesian Outlier-Mixture (BOM)** ($\text{LLR}^{\text{dyn}}, \text{LLR}^{\text{sens}}, R^{\text{eff}}$) | `kalman_jepa/gating.py` → `BayesianOutlierGate.compute_r_eff` |
| 3 modalità camera (`patch_static`, `spatial_invariant`, `latent_only`) | `kalman_jepa/gating.py` → `BayesianOutlierGate.anomaly_vector` |
| Estrattore backbone-agnostico (`DINOv2-S/14`, `DINOv2-B/14`, `SigLIP-B/16`) | `kalman_jepa/backbones.py` → `FrozenBackboneExtractor` |
| Baseline di ablazione a 6 vie (`MAD-Hold`, `MAD-Rollout`, `NIS-Only`) | `kalman_jepa/filter.py` → `GatedHoldBaseline`, `GatedRolloutBaseline`, `KalmanNISOnlyView` |

---

# Capitolo 8 — Difesa Orale del Paper: 10 Domande (Base + Reviewer Esigenti)

## Parte A — Le 5 Domande Fondamentali del Progetto

### 1. Perché abbiamo tolto `GroupNorm` dal primo layer di `RGB64Encoder`?
Perché `GroupNorm` sottrae la media e divide per la deviazione standard delle attivazioni. Su un frame nero di blackout (dove la std del rumore dei pixel è $\sim 0.006$), dividere per $\sigma$ amplifica il rumore di $\sim 160\times$, distruggendo il segnale fisico di ampiezza e rendendo il frame nero simile a un frame normale agli occhi di `r_head`. Senza `GroupNorm` sul Layer 1, la variazione di energia del segnale resta pienamente leggibile.

### 2. Perché `SIGReg` ci permette di usare $d_z$ blocchi $2\times 2$ invece di una covarianza densa $2d_z \times 2d_z$?
Una covarianza densa costa $O(d_z^3)$ per l'inversione di $\mathbf{S}_t$. `SIGReg` matcha la distribuzione degli embedding a una Gaussiana isotropa $\mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ tramite proiezioni casuali 1D (Cramér–Wold + Epps–Pulley), spingendo le covarianze fuori diagonale tra canali diversi verso zero. Questo giustifica la fattorizzazione in $d_z$ blocchi $2\times 2$ indipendenti a costo $O(d_z)$ senza inversioni di matrici né fattorizzazioni di Cholesky.

### 3. Cosa succede a `r_head` se la alleni con l'innovazione filtrata a 1 passo su blackout lunghi?
Cade nella **trappola del punto fisso**: se `r_head` inizialmente predice $R$ basso su un frame nero, il filtro assorbe il frame nero al passo $t_0$ ($K \approx 1$). Nei passi successivi $t_0+1, \dots, t_0+L$ il predittore prevede "nero" e la telecamera manda "nero", quindi l'innovazione diventa $y_t \approx 0$! La NLL vede errore zero sui frame neri e rinforza $R \approx 0$ proprio sui frame corrotti. L'**Open-Loop Rollout Innovation MLE** spezza il ciclo perché confronta i frame futuri contro un rollout cieco ($K \equiv 0$) partito da uno stato pulito, mantenendo l'errore grande per tutta la durata del blackout.

### 4. Perché nel $\text{NIS}$ dividiamo per $p_{00}^- + R_{\text{med}}$ e non per $p_{00}^- + R_{\text{enc}}$?
Per evitare l'**auto-diluizione** del test di Mahalanobis: se su una patch anomala `r_head` alza anche solo moderatamente $R_{\text{enc}}$, metterlo al denominatore di $y^2 / (p_{00}^- + R_{\text{enc}})$ rimpicciolirebbe artificialmente il $\text{NIS}$, mascherando la violazione fisica e impedendo alla Difesa B di amplificare $R^{\text{eff}}$. Dividere per la varianza nominale pulita $p_{00}^- + R_{\text{med}}$ mantiene il $\text{NIS}$ calibrato sulla fisica attesa.

### 5. Perché al primo frame pulito dopo 16 frame di blackout il filtro non resta bloccato in lockout?
Per tre motivi combinati:
1. $R_{\text{enc}}$ e $\gamma_{\text{sens}}$ dipendono **solo** dal frame corrente $\mathbf{x}_{t_1}$ (zero dipendenza dal prior), quindi tornano subito a valori clean ($\gamma_{\text{sens}} = 1$).
2. Durante i 16 frame di blackout $p_{00}^-$ è cresciuto monotonicamente; trovandosi al denominatore del $\text{NIS}$, assorbe il drift open-loop accumulato evitando falsi positivi.
3. Anche nel caso estremo di drift molto grande, il tetto finito su $R^{\text{eff}}$ garantisce $K_0 = \frac{p_{00}^-}{p_{00}^- + R^{\text{eff}}} > 0$, assicurando contrazione esponenziale dell'errore e riaggancio in 1–2 frame.

---

## Parte B — 5 Domande "Cattive" da Reviewer (CoRL / ICLR / ICRA)

### 6. *"Sui token `DINOv2` nativi 384D non usate `SIGReg`: perché dovrebbe valere la fattorizzazione diagonale?"*
**Risposta onesta e precisa:** In 384D congelato la standardizzazione per-canale garantisce media 0 e varianza 1, ma non azzera le correlazioni off-diagonali tra canali di `DINOv2`. Lì la fattorizzazione $2\times 2$ è un'approssimazione diagonale (necessaria per restare $O(D)$ su $64\times 384 = 24{,}576$ dimensioni), compensata dal fatto che il `SpatialViTPredictor` accoppia tutti i canali e tutti i 64 patch nella predizione non lineare della media. I risultati su PushT e ALOHA confermano che l'approssimazione è empiricamente molto efficace.

### 7. *"Quanto merito dell'AUROC = 1.000 su blackout/neve/box è del filtro di Kalman vs le 12 statistiche RGB per patch?"*
**Risposta con ablazione completa a 6 vie (3 seed):** L'ablazione esplicita separa esattamente ogni contributo:
- Un semplice detector MAD che **congela lo stato** (`MAD-Gated Hold`) crolla a `10–15%` su PushT e `0.57–0.61` $R^2$ su ALOHA (peggio del raw DINO-WM su `exposure_shift`).
- Anche abbinando il detector MAD al rollout aperto del predittore (`MAD-Gated Rollout`), sul regime pulito di PushT crolla a `20.0%` (falsi allarmi binari sul blocco T in movimento) e sui **Glitch Decoy** crolla a `3.3%` su PushT e `0.139` $R^2$ su ALOHA (pixel nitidi → detector cieco!).
- Al contrario, **solo la dinamica + NIS** (`Kalman NIS-Only`, **zero statistiche pixel**) raggiunge **`58.3%`** su PushT Blackout (`MaxCov 0.758`) e **`0.685`** $R^2$ su ALOHA Glitch Decoy, mentre **Kalman BOM completo** combina entrambi i segnali senza falsi allarmi sul clean (`56.7%` PushT, `0.900–0.903` $R^2$ ALOHA).

### 8. *"Le statistiche `s_mu, s_var` per patch assumono una camera fissa: cosa succede con una wrist camera in movimento?"*
**Risposta dimostrata sperimentalmente nella v2:** Su camera fissa (`PushT`, `ALOHA cam_high`) usiamo `sensor_mode="patch_static"` ($\boldsymbol{\mu}_s, \boldsymbol{\sigma}_s \in \mathbb{R}^{64\times 12}$). Su una *wrist camera* egocentrica in movimento continuo (`ALOHA cam_left_wrist`), `sensor_mode="spatial_invariant"` aggrega statistiche spazialmente condivise ($\mathbb{R}^{1\times 12}$, zero assunzioni di sfondo statico) — e vince **7 regimi su 8** a 3 seed (`Clean 0.866`, `Partial Occ 0.857`, `Textured Occ 0.724`, `Blackout 0.852`, `Snow 0.852`, `Motion Blur 0.794`, `Glitch 0.700` contro `0.000` di `DINO-WM` e `0.027` di `MAD-Rollout`)!

### 9. *"Un filtro temporale non degrada le prestazioni sul regime Clean (clean tax)?"*
**Risposta risolta nella v2 (0.0% clean tax!):** Nella v1 iniziale (`log_r_target = -3.8`, `sens_margin = 0.65`) c'era un compromesso sul clean (`51.7% → 41.7%`). Nella **v2**, con la calibrazione coerente con un ViT congelato (`log_r_target = -5.0`, $R_{\text{clean}} \approx 0.0067$, `sens_margin = 1.50`), il filtro opera sul clean con $K_{\text{vis}} \approx 0.94\text{--}0.96$ (`LatMSE = 0.009`): **pareggia esattamente `DINO-WM` su PushT Clean (`56.7%` vs `56.7%`, con `MaxCov 0.708` vs `0.689`)** mentre `Kalman (NIS-Only)` sale a `58.3%`, e su tutti e 3 i backbone reali (`DINOv2-S`, `DINOv2-B`, `SigLIP`) la differenza sul clean è entro `0.001–0.005` $R^2$.

### 10. *"Perché in `Native384KalmanDINOWM` c'è un residuo non lineare $f_\psi$ nella media ma non usate il Jacobiano $\mathbf{J}_{f_\psi}$ nella covarianza?"*
**Risposta onesta e precisa:** Calcolare il Jacobiano completo $\frac{\partial f_\psi}{\partial \mathbf{s}} \in \mathbb{R}^{49152 \times 49152}$ attraverso un Transformer a 3 layer distruggerebbe la complessità $O(d_z)$ e la differenziabilità veloce. Seguiamo quindi un'approssimazione *linear-kinematic covariance + learned process noise*: la propagazione della covarianza usa la parte cinematica locale $\mathbf{F}_j$ (esatta e $2\times 2$), mentre l'incertezza della parte non lineare residua $f_\psi$ viene assorbita nella covarianza di processo appresa $\mathbf{Q}_j = \operatorname{diag}(q_p, q_v)$, calibrata direttamente tramite $\mathcal{L}_{Q\text{-cal}}$ sulle innovazioni reali.

---

## Checklist di Padronanza (Test Finale alla Lavagna)

Prima di considerare lo studio completato, verifica di saper scrivere su un foglio bianco, **senza guardare**:
- [ ] Derivare $K = \frac{P^-}{P^- + R}$ partendo da $p(x \mid z) \propto p(z \mid x)\,p(x)$ con due Gaussiane 1D.
- [ ] Spiegare in 3 frasi Cramér–Wold + Epps–Pulley (`SIGReg`) e perché riducono Kalman da $O(d_z^3)$ a $O(d_z)$.
- [ ] Sviluppare $\mathbf{P}^- = \mathbf{F}\mathbf{P}^+\mathbf{F}^\top + \mathbf{Q}$ per una matrice $2\times 2$ ottenendo $p_{00}^-, p_{01}^-, p_{11}^-$.
- [ ] Derivare la Forma di Joseph da $\tilde{\mathbf{s}}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\tilde{\mathbf{s}}^- - \mathbf{K}\eta$ e spiegare perché è sempre PSD.
- [ ] Spiegare la **trappola del punto fisso** di 1-step MLE e perché l'Open-Loop Rollout MLE + floor mediano la risolvono.
- [ ] Ricavare $1.4826 = 1 / \Phi^{-1}(0.75)$ per la MAD e spiegare perché la Difesa A è bilaterale e il NIS non è diluito.
- [ ] Spiegare cosa causa il **post-occlusion lockout** e dimostrare perché nel nostro filtro $K^z_{t_1,j} > 0$ garantisce il riaggancio immediato.
