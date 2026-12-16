# Simplified and faster version of RL-EDA algorithm 



To launch the algorithm enter the source_code repo.

The algorithm is in Python 3.11.5. 
All the library required to launch the multivariate RL EDAs are in the file requirement.txt.

Other libraries are required such as Nevergrad (see https://facebookresearch.github.io/nevergrad/) to run the competing algorithms.


An example of python command to run the (sigma,sigma)-RL-EDA version (reference version of the paper) with default hyperparameters for 10 QUBO instances  with n=128 and K=0 and 10 restarts for each instance (100 runs) on GPU device is :

python main_rl_eda.py QUBO 128 0 --verbose 


## Variants of RL-EDA

The following options of `main_rl_eda.py` select the variant. Defaults reproduce the original code, except `--train_hidden`, which is `true` by default (use `--train_hidden false` to recover the original behaviour).

Notation: $`\sigma_G`$ (resp. $`\sigma_T`$) is the generation (resp. training) order of an individual, and $`c^G_k`$ (resp. $`c^T_k`$) the context of $`x_k`$ in this order, i.e. the variables generated before $`x_k`$; $`\pi_{\text{old}}`$ is the policy that generated the population and $`\pi_\theta`$ the policy being trained; $`A_i`$ is the advantage of individual $`i`$.

| Option | Values | Meaning |
|---|---|---|
| `--gen_order` | `sigma` (default), `delta` | random order per individual at each generation, or fixed (identity) order |
| `--train_order` | `sigma` (default), `delta` | new random order per individual at each training epoch, or the generation order |
| `--adv` | `old` (default), `ties`, `ties_pos` | utilities $`U`$ linearly spaced in $`[-1,1]`$ over the sorted population, ties broken arbitrarily; same utility averaged over tied individuals; positive part $`\max(U,0)`$ averaged over ties |
| `--surrogate` | `ratio_gen` (default), `ratio_train`, `log` | term weighted by $`A_i`$, for each variable $`k`$: $`\pi_\theta(x_k \mid c^T_k) / \pi_{\text{old}}(x_k \mid c^G_k)`$; $`\pi_\theta(x_k \mid c^T_k) / \pi_{\text{old}}(x_k \mid c^T_k)`$; $`\log \pi_\theta(x_k \mid c^T_k)`$ (IGO-ML) |
| `--kl<j>_<key>` | see *KL terms* below | KL penalties $`\beta_j\,\mathrm{KL}_j`$ subtracted from the surrogate (default: one term, exact KL on the population in the cross context, $`\beta_1 = 1`$, as the original code) |
| `--optimizer` | `adam` (default), `adam_keep`, `sgd` | optimizer of the $`E`$ steps of each update: a new Adam at each update, moments reset (paper); one Adam kept across the updates (the moments normalize the steps by the long-term gradient scale, so a small gradient gives a small step); plain SGD (`--momentum`, default 0), whose step is proportional to the gradient, so that $`\beta`$ sets the step size; the loss is then multiplied by the number of parallel runs so that the gradient of a run does not depend on it (at $`\theta_{\text{old}}`$, NK $`n = 256`$, the median gradient is $`\approx 10^{-5}`$ per parameter for both architectures: `learning_rate` $`\approx 100`$ gives first steps of the size of Adam's, $`10^{-3}`$; SGD diverges when `learning_rate` x $`\beta`$ x the KL curvature exceeds 2) |
| `--train_hidden` | `true` (default), `false`, `input` | train all the layers of the generator; only its output layer (original code of this repository); the input and output layers, the hidden `nh`→`nh` layers staying at their random initialization (paper's code, GoudetOlivier/RL-EDA) |
| `--input_encoding` | `onehot` (default), `paper` | binary variables: 2 inputs per variable, `one_hot(x)*2-1` for a known variable and `(0, 0)` for an unknown one; or 1 input `x*mask*2-1`, i.e. an unknown variable is encoded `-1`, like a known `x = 0` (paper's code) |
| `--binary_output` | `softmax` (default), `sigmoid` | binary variables: softmax over 2 logits, or one logit $`z`$ with $`P(x=1) = \sigma(z)`$ (paper's code) |
| `--share_params` / `--no-share_params` | on by default | one network shared by all variables (input and hidden layers shared, one output head per variable), or one independent network per variable (standard version of the paper; then by default 1 hidden layer of 20 `Tanh` neurons, i.e. `--numberHiddenLayersG 0 --nh 20 --activation Tanh`; `config_paper_standard` uses 2, see below) |

The order configurations of the paper are:
- `(delta,delta)`: `--gen_order delta --train_order delta`
- `(sigma,delta)`: `--gen_order sigma --train_order delta`
- `(delta,sigma)`: `--gen_order delta --train_order sigma`
- `(sigma,sigma)`: default

### KL terms

The maximized objective of each Adam step is $`\text{surrogate} - \sum_j \beta_j\,\mathrm{KL}_j`$. Each term $`j = 1, 2, \dots`$ is set by flat keys `kl<j>_<key>` (hydra: `kl1_beta=...`; argparse: `--kl1_beta ...`; `config_base` defines `kl1_*` and `kl2_*`, add more with `+kl3_beta=... +kl3_data=...`, missing keys taking the defaults of the table):

| Key | Values (default) | Meaning |
|---|---|---|
| `beta` | $`\beta_j \ge 0`$ (term 1: `1`, term 2: `0`) | coefficient (initial value in adaptive mode); `0` disables the term |
| `mode` | `fixed` (default), `adaptive` | adaptive: PPO-KL rule, one coefficient per run, doubled after an update whose measured $`\mathrm{KL}_j`$ exceeds 1.5 `target`, halved when it is below `target` / 1.5, clamped to [`beta_min`, `beta_max`] |
| `target`, `beta_min`, `beta_max` | `0.01`, `0.01`, `1000` | parameters of the adaptive mode (KL per variable, nats) |
| `data` | `pop` (term 1), `fresh` (term 2) | samples on which the KL is computed: the trained population, or `M` fresh samples of $`\pi_{\text{old}}`$ drawn at each update with the generation orders of the variant (`gen_order`: random $`\sigma`$ or identity $`\delta`$), not evaluated by the objective function |
| `M` | `100` | number of fresh samples (`data=fresh`) |
| `or_norm`, `or_eps` | `abs` (default), `rel`; `0.01` | `est=pair`, log odds ratio part: `abs` = $`(\rho_{a\mid b} - \rho_{b\mid a})^2`$; `rel` = the same gap divided by $`\rho_{a\mid b}^2 + \rho_{b\mid a}^2 + `$ `or_eps`, invariant to a common scaling of the two interactions (shrinking both toward 0, the product model, no longer lowers it) |
| `sched`, `beta0`, `ramp` | `const` (default), `lin`, `geom`; `0`; `10000` | schedule of a fixed coefficient: from `beta0` to `beta` over the first `ramp` evaluations (linear or geometric, `geom` needs `beta0` > 0), then `beta` |
| `ctx` | `cross` (default), `gen`, `train` | contexts of the two models: $`\pi_{\text{old}}`$ is evaluated in the generation context $`c^G_k`$ of each sample and $`\pi_\theta`$ in `cross`: the training context $`c^T_k`$ ($`\sigma_T = \sigma_G`$ if `train_order=delta`, a new random order if `sigma`); `gen`: $`c^G_k`$; `train`: $`c^T_k`$, with $`\pi_{\text{old}}`$ also in $`c^T_k`$ |
| `est` | `exact` (default), `k1` | `exact`: $`\mathrm{KL}\big(\pi_{\text{old}}(\cdot \mid c_k) \,\Vert\, \pi_\theta(\cdot \mid c'_k)\big)`$ per variable; `k1`: $`\log \pi_{\text{old}}(x_k \mid c^G_k) - \log \pi_\theta(x_k \mid c'_k)`$ (sample estimate of the sequence-level KL; `ctx` cross or gen only) |

All terms are means over (runs, individuals or samples, variables), so that $`\beta`$ keeps the scale of the original code. With `train_order=delta`, the three contexts coincide. Correspondence with the previous options (removed): `kl=full_cross` = `{pop, exact, cross}` (default), `full_gen` = `{pop, exact, gen}`, `full_train` = `{pop, exact, train}`, `k1_cross` = `{pop, k1, cross}` (`config_corrected`), `k1_gen` = `{pop, k1, gen}`, `beta`, `beta_mode`, `kl_target` = `kl1_beta`, `kl1_mode`, `kl1_target`; order distillation `distill_gamma` $`= \gamma`$, `distill_M` = a second term `kl2_beta=`$`\gamma`$ `kl2_data=fresh kl2_est=k1 kl2_ctx=cross kl2_M=...` (gradient identical, except that the pool now follows `gen_order` and, with `train_order=delta`, the context of $`\pi_\theta`$ is the generation order). `k1_train` and the reverse KLs were dropped. A single term `{pop, exact, cross}` reproduces the previous `full_cross` scores exactly (test `test_single_term_reproduces_original`).

**Fresh samples** (`data=fresh`). Notation: $`\lambda`$ the population size (`lambda_`), $`n`$ the number of variables, $`E`$ the number of epochs (Adam steps) per update (`nb_train`), $`\pi_{\text{old}}`$ the model at the start of the update. At each update (one generation), and independently for each of the parallel runs:

1. **Pool of samples, drawn once.** $`B = \lceil M/\lambda \rceil`$ chunks $`\mathcal{B}_1, \dots, \mathcal{B}_B`$ of $`\lambda`$ sequences each are generated by the old model, $`x^{(m)} \sim \pi_{\text{old}}(\cdot \mid \sigma^{(m)}_G)`$, with the generation orders of the variant. They are not evaluated and stay fixed during the update.
2. **Epochs $`e = 0, \dots, E-1`$.** Epoch $`e`$ uses only the chunk $`\mathcal{B}_{(e \bmod B) + 1}`$ (cycling), with new random training orders for `ctx` cross / train when `train_order=sigma`. For the order distillation (`{fresh, k1, cross}`), the term of step $`e`$ is, up to a constant,

```math
-\beta_j\,\mathrm{KL}_j \;=\; \beta_j\,\frac{1}{\lambda n}\sum_{m \in \mathcal{B}_e}\,\sum_{k=1}^{n} \log \pi_\theta\big(x^{(m)}_k \mid c^{T,e}_{mk}\big) \;+\; \text{const}
```

| Quantity | Role |
|---|---|
| $`\beta_j`$ | weight of the term relative to the surrogate and to the other terms |
| $`M`$ | number of distinct samples per update. It does **not** change the weight of the term (each epoch averages over one chunk of $`\lambda`$ sequences, whatever $`M`$). It sets how often a sample is reused: $`E\lambda/M`$ times. Default $`M = 100`$ with $`E = 50`$, $`\lambda = 10`$: 10 chunks, each used 5 times |

In expectation, the distillation term `{fresh, k1, cross}` with `gen_order=train_order=sigma` is maximal when, for every order $`\sigma_T`$, $`\pi_\theta(\cdot \mid \sigma_T) = \mathbb{E}_{\sigma_G}\big[\pi_{\text{old}}(\cdot \mid \sigma_G)\big]`$: it pushes the generator towards an order-invariant model that reproduces what $`\pi_{\text{old}}`$ generates on average over the orders. Unlike a term on the population, it does not shift the advantages $`A_i`$. Cost per update: generating the pool ($`B \times n`$ sequential steps) and one more forward/backward pass per epoch and per fresh term (a run takes about twice as long on a V100 with NK $`n = 256`$, `M = 100`).

### Model diagnostics (optional, off by default)

**Diagnostics** (`diagnostics: true`, hydra `main.py` only). Extra columns in `curve.csv` (list `DIAG_COLS` of `utils/result_logger.py`), computed at each log point (every `log_every` evaluations, i.e. every `log_every / lambda_` generations) and averaged over the runs. The random generator state is saved and restored, so the runs are unchanged (same scores with or without diagnostics). Cost: about $`11 \times n`$ extra sequential generation steps per log point.

*Order (in)consistency*, on $`\lambda`$ sequences $`x \sim \pi_\theta(\cdot \mid \sigma_1)`$ per run, with $`\sigma_1, \sigma_2`$ two independent random orders and $`c^1_k, c^2_k`$ the contexts of $`x_k`$ in these orders:

| Column | Definition | 0 for |
|---|---|---|
| `order_kl` | k1 estimate of $`\mathrm{KL}\big(\pi_\theta(\cdot \mid \sigma_1) \,\Vert\, \pi_\theta(\cdot \mid \sigma_2)\big)`$, i.e. the mean of $`\sum_k \big[\log \pi_\theta(x_k \mid c^1_k) - \log \pi_\theta(x_k \mid c^2_k)\big]`$, in nats per sequence | an order-invariant model |
| `ctx_tv` | total variation $`\frac{1}{2}\sum_v \big\lvert \pi_\theta(v \mid c^1_k) - \pi_\theta(v \mid c^2_k) \big\rvert`$, averaged over the variables $`k`$ and the samples | a model with independent variables |

*Structure of the generation distribution*, on $`10 \lambda`$ sequences per run generated with the generation orders of the variant (random for `gen_order=sigma`, identity for `delta`), $`c^G_k`$ = context of $`x_k`$ in its generation order, in nats per variable:

| Column | Definition |
|---|---|
| `H_cond` | mean conditional entropy $`H\big(\pi_\theta(\cdot \mid c^G_k)\big)`$ $`= H(X \mid \sigma_G) / n`$ (chain rule) |
| `H_marg` | mean entropy of the marginals $`m_k = \mathbb{E}\big[\pi_\theta(\cdot \mid c^G_k)\big]`$ (Rao-Blackwellized estimate) |
| `TC` | `H_marg - H_cond` $`\geq 0`$: total correlation of the generated solutions per variable (plus $`I(X; \sigma_G)/n`$ for random orders); 0 for independent variables and for a deterministic model, so it is expected to rise while dependencies are learned and to fall when the model concentrates |
| `ctx_use` | mean $`\mathrm{KL}\big(\pi_\theta(\cdot \mid c^G_k) \,\Vert\, \pi_\theta(\cdot \mid \emptyset)\big)`$: how much the conditionals use their context |
| `frac_decided` | fraction of the variables whose marginal $`m_k`$ puts more than 0.99 on one value |
| `H_pos0` ... `H_pos7` | mean conditional entropy of the variables of ranks $`[b\,n/8, (b+1)\,n/8)`$ in the generation order |
| `ll_best` | mean over the variables of $`\log \pi_\theta(x^*_k \mid c^G_k)`$, $`x^*`$ = best solution found so far |

*Effect of the update* that follows the log point (population sorted by score, elites = best half), with $`\pi_{\text{old}}`$ / $`\pi_\theta`$ the model before / after the $`E`$ epochs, and $`\sigma_F`$ a new random order never used in training:

| Column | Definition |
|---|---|
| `dLL_gen_elite`, `dLL_gen_rest` | mean change of $`\log \pi(x_k \mid c^G_k)`$ over the variables and the elites / the other individuals |
| `dLL_fresh_elite`, `dLL_fresh_rest` | same in the contexts of $`\sigma_F`$ (transfer of the update to an unseen order) |
| `kl_cross`, `kl_gen`, `kl_train` | exact KLs between $`\pi_{\text{old}}`$ and the updated $`\pi_\theta`$ on the population (mean per variable), with training contexts $`\sigma_T = \sigma_F`$ (`train_order=sigma`) or $`\sigma_G`$ (`delta`): $`\mathrm{KL}(\pi_{\text{old}}^G \Vert \pi_\theta^T)`$, $`\mathrm{KL}(\pi_{\text{old}}^G \Vert \pi_\theta^G)`$, $`\mathrm{KL}(\pi_{\text{old}}^T \Vert \pi_\theta^T)`$ |
| `beta1`, `kl1`, `beta2`, `kl2`, `beta3`, `kl3` | for each active KL term $`j`$ (up to 3 logged): its coefficient after the update (mean over the runs) and the exact KL of the update on its data (first chunk for `fresh`) and in its context (the quantity compared with `target` in adaptive mode, exact even for a `k1` term) |

```
python main.py adv=ties surrogate=ratio_train kl1_ctx=train kl2_beta=1.0 kl2_est=k1 kl2_M=100 diagnostics=true
python main.py adv=ties surrogate=ratio_train kl1_mode=adaptive kl1_target=0.003 diagnostics=true   # adaptive beta
```

Command lines of the comparison experiments are generated by `scripts/make_grid.py` (see its docstring), e.g.

```
python scripts/make_grid.py --stage core --problems "NK 256 4" --out runs_core.sh
```

Quick CPU checks of all variants: `python -m tests.test_variants`.


## Running grids of experiments (launcher, hydra, summaries)

Same workflow as `launcher.sh` in rl_adaptive_adversary (branch sylvain). Extra requirements: `hydra-core pandas matplotlib scipy pyyaml`.

**One run.** `main.py` is the hydra entry point. The defaults are in `configs/config_base.yaml`; every key can be overridden on the command line:

```
python main.py type_problem=QUBO dim=128 type_instance=0 adv=ties surrogate=ratio_train kl1_est=k1 seed=3
python main.py --config-name=config_paper_standard          # variant yaml: defaults: [config_base, _self_]
```

Variant yamls: `config_corrected` (ties, ratio_train, `kl1_est=k1`), `config_paper_standard` (one network per variable, 2 x 20 Tanh, `numberHiddenLayersG: 1`, as the default of the paper's code; combine with `train_hidden=input` to freeze the 20→20 layer as that code does), `config_paper_code` (closest to the paper's code for binary problems: `config_paper_standard` + `train_hidden=input`, `input_encoding=paper`, `binary_output=sigmoid`), `config_paper_share` (share-params variant of the paper: one shared MLP, 2 x 100 Tanh, whatever N; `config_base` uses instead the code's adaptive depth `int(max(0, log2(N) + max_card - 8))` + 1 hidden layers and relu), `config_debug` (2 instances x 2 restarts, 500 evaluations, CPU). `device: auto` uses `cuda:0` if available, else the CPU.

Each run writes in `savedir = results/<job>/`:

| File | Content |
|---|---|
| `setter_conf.yaml` | full resolved config (+ launch command, hostname, architecture actually used) |
| `curve.csv` | every `log_every` evaluations: `evals, time_s, mean, std, median, min, max, q10, q25, q75, q90, dist_mean, dist_std, order_kl ... H_pos7, inst_0..inst_{I-1}`: statistics over the I x R runs (I instances, R restarts) of the best-so-far score; `dist_mean` / `dist_std` = mean / std over the current population of the Hamming distance to the best solution found so far, averaged over the runs (Fig. 2b); `inst_i` = mean over the restarts of instance i; `order_kl` ... `H_pos7`: diagnostics (empty unless `diagnostics: true`, see above) |
| `final_scores.csv` | best score of each run: `instance, restart, score` |
| `summary.yaml` | final statistics, runtime, direction (`max` for NK/NK3 fitness, `min` for QUBO energy) |

KL terms `kl<j>_*`: see *KL terms* above; `diagnostics`: see *Diagnostics* above.

Scores are in the natural scale of the problem: NK fitness (higher is better), QUBO energy x^T Q x (lower is better). `main_rl_eda.py` still works as before (same txt files).

**A grid.** Param grid files (`grids/param_grid*.sh`) list the values to test:

```
parametres[seed]="0;1;2"                                   # ';' -> cartesian product over the keys
parametres[type_problem:dim:type_instance]="NK:256:4;QUBO:128:0"   # ':' -> coupled keys
```

In `grids/`: `param_grid.sh` (default, small example), `param_grid_debug.sh` (pipeline test), and `param_grid_orders.sh`, `param_grid_core.sh` (26 variants x 2 problems x 3 seeds), `param_grid_full.sh` (114 variants x 2 x 3), `param_grid_fig2.sh` (114 variants on NK n=256 K=4, one seed: Fig. 2 of the paper, to run with `--config config_paper_standard`) generated by `python scripts/make_grid.py --stage <stage> --problems ... --seeds ... --param_grid <file>`, and `param_grid_fig2_paper.sh` (written by hand: Fig. 2 with the paper architecture, `--config config_paper_standard`, `adv=ties`, exact KL `kl1_est=exact` in the 3 contexts only, `train_hidden` in true / false / input: 66 jobs), `param_grid_paper_code.sh` (written by hand: paper variant `ratio_gen` + exact KL in the cross context, `adv=ties`, 4 orders x `train_hidden` x `input_encoding` x `binary_output`, `--config config_paper_standard`: 48 jobs), `param_grid_diag.sh` (written by hand: `kl1_ctx` cross vs train with `diagnostics=true`, `ratio_train`, `adv=ties`, every order, shared network of `config_base`: 6 jobs), `param_grid_diag_frozen.sh` (same as `param_grid_diag.sh` with `train_hidden=false`: 6 jobs), `param_grid_diag2.sh` (written by hand: all the diagnostics, `ratio_train`, `adv=ties`, shared network / one network per variable (paper's standard version, 2 x 20 Tanh) x `train_hidden` true / false / input x (sigma,sigma) and (delta,sigma) with `kl1_ctx` cross / train + (sigma,delta) and (delta,delta): 36 jobs; the runs of Dec. 2026 also had the removed reverse KLs), `param_grid_distill.sh` (written by hand: order distillation, term `kl2` = `{fresh, k1, cross}` with `kl2_beta` in 0 / 0.3 / 1 / 3 and diagnostics, 3 (surrogate, `kl1_ctx`) pairs, (sigma,sigma), `adv=ties`, NK n=256 K=4: 12 jobs), `param_grid_beta_adapt.sh` (written by hand: one network per variable, `train_hidden` true / input / false x 6 order / `kl1_ctx` configurations x adaptive `kl1_target` in 0.001 / 0.003 / 0.01 / 0.03: 72 jobs), `param_grid_distill_pervar.sh` (same architectures and configurations with the distillation term `kl2` = `{fresh, k1, cross}`, `kl2_beta` in 0.3 / 1 / 3: 54 jobs), `param_grid_fresh_k1.sh` (written by hand: KL on fresh samples only, a single term `kl1` = `{fresh, k1}` in the cross / gen context, no term on the population, shared network / one network per variable x `train_hidden` true / input / false x 4 orders x beta fixed 1 or adaptive with `kl1_target` in 0.001 / 0.003 / 0.01 / 0.03: 180 jobs), `param_grid_optim.sh` (written by hand: optimizer of the updates on one network per variable, `train_hidden` true / input x 4 orders x `adam_keep` or `sgd` with `learning_rate` 10 / 100 / 1000, exact KL on the population, cross, beta 1: 32 jobs), `param_grid_or_rel_ramp.sh` (written by hand: relative log odds ratio penalty `kl2_or_norm=rel` with OR weight 1 / 10 / 100, increasing OR weight `kl2_sched` lin 0 -> 10, geom 0.1 -> 10 and 1 -> 100, rel + geom 0.1 -> 10, full_train, NK n=256 K 4 / 8 x seeds 0-2: 42 jobs).

```
bash launcher.sh <nom_xps> [--local [--nb_parallel 4]] [--dev] [--gputype v100|a100|h100] [--cpu] [--hacienda]
                           [--config config_xxx] [--param_grid core|grids/param_grid_xxx.sh] [--overrides "budget=20000"]
                           [--timeout 10:00:00] [--account kni] [--racine DIR] [--dry]
```

The launcher copies the code (without `.git`, `instances`, `results`, `xp`) into `<racine>/xp/<nom_xps>/` (`racine` = `$WORK/rl_eda` on clusters, `..` with `--local`; the xp dir must not exist), writes `configs.csv` (one line per configuration), then runs `srun_job.sh <config idx>` for each configuration: background processes with `--local`, a SLURM job array otherwise (`submit.slurm` and `logs/` in the xp dir). Instances are read from the original repository (`instances_dir: ${ref_dir}/instances`). Job `i` writes in `results/<array id>_<i>/` (`results/local_<i>/` in local mode).

On Jean Zay: `python -m venv $WORK/envs/rl_eda` with the requirements (the job loads `python/3.12.7`), account `kni@<gputype>` (`kni@cpu` with `--cpu`), qos `-t3` (or `-dev` with `--dev`), 90 simultaneous tasks, 20 h by default. Edit `nom_projet` / `account` at the top of `launcher.sh` if needed.

**Summaries.**

```
python summarize_allres.py <racine>/xp/<nom_xps>
python summarize_res.py --dir <xp dir> --resfile curve --col-names "mean;q90" --group-stats "config;seed" \
       --divide-stats "type_problem;dim;type_instance" --legend-based-on "adv;surrogate;kl1_est;kl1_ctx"
```

One summary per problem (`--divide-stats`); jobs that differ only by the keys of `--group-stats` are grouped (mean, var, min, max over the jobs at each step). Outputs in `<xp dir>/summaries/curve/...`: per-group csv, `all_groups.csv`, `final_table.csv` (last step of each group, sorted according to the score direction), and pdf curves (copies in `summaries/recent_curves/`).

**Figure 2 of the paper** (score and Hamming distance to the best solution, one curve per order configuration, one figure per combination of `adv`, `surrogate`, `kl1_est`, `kl1_ctx`; configurations merged when sigma_T = sigma_G are read from their canonical job; seeds pooled):

```
python scripts/plot_fig2.py <xp dir>                                              # -> <xp dir>/summaries/fig2/
python scripts/plot_fig2.py <xp dir> --fix adv=ties surrogate=ratio_train kl1_est=k1 kl1_ctx=cross
python scripts/plot_fig2.py <xp dir> --vary adv --fix gen_order=sigma train_order=sigma   # other comparisons
```

**Order distillation** (one row per (`surrogate`, `kl1_ctx`), one curve per `kl2_beta`; columns: score, Hamming distance to the best solution, `order_kl`, `ctx_tv`; jobs with the same values, e.g. several seeds, averaged):

```
python scripts/plot_distill.py <xp dir>                                           # -> <xp dir>/summaries/distill/
python scripts/plot_distill.py <xp dir> --vary kl2_M --fix kl2_beta=1
python scripts/plot_distill.py <xp dir> --vary kl1_ctx --rows adv --fix surrogate=ratio_gen   # any key of the config
```

**Cancel jobs** whose configuration matches given values:

```
python cancel_jobs_as.py --dir <xp dir> --job <array id> --key_vals '[adv=old;kl1_est=exact],[seed=2]'
python cancel_jobs_as.py --dir <xp dir> --job <array id> --id 12 --features "seed"   # same config as task 12, any seed
```

Local test of the whole pipeline (~2 min on 2 CPU cores):

```
bash launcher.sh test_pipeline --local --nb_parallel 2 --config config_debug --param_grid debug
python summarize_allres.py ../xp/test_pipeline
```


## Nevergrad competing algorithms

To run a nervergrad algorithm such as DiscreteDE the command line is :

python main_nevergrad.py DiscreteDE QUBO 128 0


## Other EDAs

To run the PBIL algorithm on the same instance the command line is

python main_baseline_edas.py PBIL QUBO 128 0

To run the MIMIC algorithm on the same instance the command line is

python main_baseline_edas.py MIMIC QUBO 128 0


