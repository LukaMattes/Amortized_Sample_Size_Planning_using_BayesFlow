# Simulation-Based Bayesian Sample Size Planning with BayesFlow

### High-Level Pipeline

Before diving into the implementation details, it helps to understand the overall architecture of simulation-based sample size planning (SSP). The process follows a structured pipeline:

| Step | Description |
| :--- | :--- |
| 1. Define generative model | Formulate the likelihood mapping parameters to synthetic data |
| 2. Specify priors | Define a fitting prior $p^{(f)}(\theta)$ for training and sampling priors $p^{(s)}(\theta)$ for power evaluation |
| 3. Simulate training data | Generate synthetic datasets on the fly across randomized sample sizes $N$ |
| 4. Train amortized posterior estimator | Train a summary and inference network jointly to learn the inverse mapping |
| 5. Validate posterior calibration | Check Simulation-Based Calibration (SBC), parameter recovery, and contraction |
| 6. Draw amortized posterior samples | Simulate prospective datasets under $p^{(s)}(\theta)$ and sample posteriors in seconds |
| 7. Evaluate Bayesian decision rule | Compute empirical power $\hat{\pi}(N)$ and uncertainty bounds across candidate $N$ |
| 8. Select and verify target $N^*$ | Identify the smallest viable $N$ via grid search, optionally cross-checking with MCMC |

## Part I: Simulation-Based Power Analysis

### Introduction

When designing an empirical study, you need to determine how many participants or trials ($N$) are required to reliably detect an effect without wasting resources. For complex Bayesian models, closed-form analytical power formulas rarely exist. Instead, we use *simulation-based sample size planning*: we repeatedly simulate datasets under plausible ground-truth parameters, fit our Bayesian model, and calculate the proportion of simulated studies that satisfy a chosen decision criterion.

Running standard Markov chain Monte Carlo (MCMC) across $K$ candidate sample sizes and $M$ simulated studies per candidate requires $O(K \times M \times I)$ iterative likelihood evaluations, which quickly becomes a computational bottleneck. In this tutorial, we replace repeated MCMC fits with *Amortized Bayesian Inference (ABI)* via `BayesFlow`. ABI shifts the computational cost into a one-time upfront neural network training phase ($O(M_{\text{train}}) + O(K \times M)$), after which posterior inference for any candidate sample size takes seconds.

To systematically evaluate how statistical power scales with sample size, we define a sequence of candidate sample sizes:

```python
# Define prospective sample sizes for design evaluation
POTENTIAL_SS = [100, 250, 500, 750, 1000]
```

### The Linear Data-Generating Mechanism

We consider a Gaussian linear regression model with an intercept ($\beta_0$), a slope parameter of interest ($\beta_1$), and residual standard deviation ($\sigma > 0$):

$$y_i \sim \mathcal{N}(\beta_0 + \beta_1 x_i, \sigma^2)$$

When preparing predictors for neural posterior estimation, it is good practice to zero-center covariates (e.g., sampling $x_i \sim \mathcal{U}(-0.5, 0.5)$ rather than $[0, 1]$) so the network does not learn an artificial negative correlation between $\beta_0$ and $\beta_1$:

```python
import numpy as np

def likelihood(beta, sigma, N):
    # Sample zero-centered covariate x uniformly in [-0.5, 0.5]
    x = np.random.uniform(-0.5, 0.5, size=N)
    # Generate linear targets with Gaussian noise
    y = np.random.normal(beta[0] + beta[1] * x, sigma, size=N)
    return dict(y=y, x=x)
```

In Bayesian SSP, two distinct priors govern the workflow:

* **Fitting Prior $p^{(f)}(\theta)$**: The prior distribution used during model training and inference. In an amortized workflow, $p^{(f)}(\theta)$ also defines the region of parameter space the neural network is trained to represent. If the true effect lies outside the support of $p^{(f)}(\theta)$, the network cannot extrapolate the way MCMC re-conditions on data. Using a moderately broad fitting prior lets a single trained network generalize across multiple effect sizes and design scenarios without retraining.
* **Sampling Prior $p^{(s)}(\theta)$**: Fixed ground-truth parameter values (or narrow target distributions) used in Part III to generate prospective validation studies for power estimation.

We define our fitting prior $p^{(f)}(\theta)$ using normal distributions for the regression coefficients and a half-normal distribution for the noise scale:

$$\beta_0 \sim \mathcal{N}(0, 0.25), \qquad \beta_1 \sim \mathcal{N}(0.1, 0.4), \qquad \sigma \sim |\mathcal{N}(0, 0.125)|$$

Because our network must generalize across variable sample sizes, we also define a `meta` context function that draws $N$ uniformly during training. To prevent poor boundary extrapolation at the smallest and largest candidates in `POTENTIAL_SS`, we expand the training range to $[0.6 \times \min(N),\, 1.2 \times \max(N)]$:

```python
import bayesflow as bf

# Fitting prior parameters
BETA0_mean, BETA0_sd = 0.0, 0.25
BETA1_mean, BETA1_sd = 0.1, 0.4
SIGMA_sigma = 0.125

def prior():
    beta = np.random.normal([BETA0_mean, BETA1_mean], [BETA0_sd, BETA1_sd])
    sigma = np.abs(np.random.normal(loc=0.0, scale=SIGMA_sigma))
    return dict(beta=beta, sigma=sigma)

# Expand training sample size bounds beyond POTENTIAL_SS to avoid edge extrapolation
N_MIN_TRAIN = int(0.6 * min(POTENTIAL_SS))
N_MAX_TRAIN = int(1.2 * max(POTENTIAL_SS))

def meta():
    N = np.random.randint(N_MIN_TRAIN, N_MAX_TRAIN)
    return dict(N=N)

# Build unified amortized simulator
simulator = bf.simulators.make_simulator([prior, likelihood], meta_fn=meta)
```

This completes the forward simulation pipeline:

```text
Fitting Prior p^(f) + Context N → Parameters → Likelihood → Simulated Dataset
```

---

## Part II: Amortized Bayesian Inference

### Constructing the BayesFlow Architecture

Instead of learning the posterior distribution from scratch for every simulated dataset, `BayesFlow` trains a joint neural architecture to approximate the posterior $q_\phi(\theta \mid h_\psi(x, y, N)) \approx p(\theta \mid x, y, N)$ directly:

1. **Adapter**: Standardizes formats, applies $\sqrt{N}$ scaling for numerical stability across sample sizes, and maps positive parameters onto the unconstrained real line. Applying another transformation than the default softplus constraint (e.g., `.log("sigma")`) can help with density distortion near zero or prevent systematic underestimation of parameters.
2. **Summary Network (`DeepSet`)**: Compresses variable-length datasets of size $N$ into a fixed-dimensional summary vector. For independent observations like linear regression, a permutation-invariant `DeepSet` scales linearly ($O(N)$) and avoids the quadratic ($O(N^2)$) cost of a `SetTransformer`.
3. **Inference Network (`CouplingFlow`)**: Uses conditionally invertible normalizing flows (affine coupling layers) to transform a standard Gaussian base distribution into the joint target posterior.

```python
import os
os.environ["KERAS_BACKEND"] = "torch"

import logging
import time
from pathlib import Path
from contextlib import redirect_stderr

import numpy as np
import pandas as pd
import keras
import bayesflow as bf

# Cleaner training logs
logging.disable(logging.WARNING)
np.set_printoptions(suppress=True)

# 1. Prepare data formatting adapter
adapter = (
    bf.Adapter()
    .broadcast("N", to="x")                                  # Associate N with each observation
    .as_set(["x", "y"])                                      # Enable permutation-invariant processing
    .convert_dtype("float64", "float32")
    .constrain("sigma", lower=0)                             # No negative variance
    #.log("sigma")                                           # Map sigma > 0 to unconstrained real scale
    .sqrt("N")                                               # Stabilize scaling across sample sizes
    .concatenate(["beta", "sigma"], into="inference_variables")
    .concatenate(["x", "y"], into="summary_variables")
    .rename("N", "inference_conditions")
)

# 2. Summary network for i.i.d. observations
summary_network = bf.networks.DeepSet(summary_dim=16)

# 3. Normalizing flow inference network
inference_network = bf.networks.CouplingFlow(transform="affine")

# 4. Bind components into a BayesFlow workflow

workflow = bf.BasicWorkflow(
    simulator=simulator,
    adapter=adapter,
    inference_network=inference_network,
    summary_network=summary_network,
    # optimizer=optimizer,                                  # By default, BayesFlow uses Adam with learning rate 10^-3 and an exponential decay rate of 0.95
    standardize=["inference_variables", "summary_variables"],
    save_weights_only=False,
    checkpoint_name="Linear_SSP_Model",
    checkpoint_filepath="../Models/"
)
```

### Online Network Training

We train the network *online*, simulating fresh batches on the fly so the model never overfits to a finite training set. Pairing online training with early stopping automatically halts training once the joint loss plateaus:

```python
MODEL = "Linear_SSP_Model.keras"
Path("../Models").mkdir(parents=True, exist_ok=True)

early_stopping = keras.callbacks.EarlyStopping(
    monitor="loss",
    patience=20,
    mode="min",
    restore_best_weights=True
)

start = time.time()

history = workflow.fit_online(
    epochs=300,
    batch_size=64,
    num_batches_per_epoch=100,
    callbacks=[early_stopping],
    keep_optimizer=True
)

filepath = Path("../Models") / MODEL
workflow.approximator.save(filepath=filepath)

print(f"Finished training in {time.time() - start:.1f} s")
```

To reload a previously trained estimator without retraining:

```python
workflow.approximator = keras.saving.load_model(f"../Models/{MODEL}")
```

### BayesFlow Model Validation & Calibration

Unlike MCMC, neural posterior approximators lack asymptotic convergence guarantees and can produce overconfident or biased posteriors if undertrained or poorly parameterized. Before using the network for sample size planning, verify its statistical fidelity across three diagnostics:

* **Simulation-Based Calibration (SBC) & ECDF Difference Plots**: Evaluates whether distance rank statistics are uniformly distributed without binning artifacts, checking that curves remain inside the 95% simultaneous confidence bands.
* **Parameter Recovery**: Checks whether posterior means closely track true simulated parameters along the diagonal ($r$ / $R^2$).
* **Posterior Contraction & Z-Scores**: Measures how much posterior variance shrinks relative to the prior ($c_k = 1 - \text{Var}_{\text{post}} / \text{Var}_{\text{prior}}$) plotted against standardized bias ($z_k$).

```python
import matplotlib.pyplot as plt

par_names = ["beta_0", "beta_1", "sigma"]
num_samples = 1000

# Draw posterior samples for validation simulations
val_sims = simulator.sample(200)
post_draws = workflow.sample(conditions=val_sims, num_samples=num_samples)

# A. Bivariate Posterior Pairs Plot (single validation dataset)
bf.diagnostics.plots.pairs_posterior(
    estimates=post_draws,
    targets=val_sims,
    dataset_id=0,
    variable_names=par_names
)
plt.show()

# B. Parameter Recovery Plot
bf.diagnostics.plots.recovery(
    estimates=post_draws,
    targets=val_sims,
    variable_names=par_names
)
plt.show()

# C. SBC ECDF Difference Plot (95% simultaneous confidence bands)
bf.diagnostics.plots.calibration_ecdf(
    estimates=post_draws,
    targets=val_sims,
    variable_names=par_names,
    difference=True,
    rank_type="distance"
)
plt.show()

# D. Posterior Contraction vs. Z-Score
bf.diagnostics.plots.z_score_contraction(
    estimates=post_draws,
    targets=val_sims,
    variable_names=par_names
)
plt.show()
```

#### Interpreting Validation Outcomes

* **Calibration & Recovery**: Look for tight clustering along the identity line in recovery plots, z-scores concentrated within $[-3, 3]$, and ECDF difference curves staying inside the 95% simultaneous confidence bands.
* **Decision-Rule Alignment**: Always confirm that every parameter entering your downstream decision rule is well-calibrated.
* **Interpreting Low Contraction**: Low posterior contraction ($c_k \approx 0$) does not always indicate undertraining—if you specify a very narrow, informative prior, the data naturally contributes less additional variance reduction. Conversely, low contraction paired with a broad prior indicates that the network needs more training epochs or higher capacity.

---

## Part III: Power Calculation and Evaluation

### Quantifying Empirical Power

With a validated estimator, we evaluate empirical Bayesian power across candidate sample sizes $N$ and hypothetical true effect sizes $\beta_1$ drawn from our sampling prior $p^{(s)}(\theta)$.

For a directional hypothesis ($\beta_1 > \delta_{BP}$ with $\delta_{BP} = 0$), we define a binary decision indicator $I^{(m)}$ using the lower bound of the $(1-\alpha)$ Equal-Tailed Interval (ETI):

$$I^{(m)} = \mathbb{I}\!\left(\text{ETI}_{\text{lower}}\!\left(\beta_1 \mid x^{(m)}, y^{(m)}, N\right) > 0\right)$$

Using a 95% ETI ($\alpha = 0.05$) requires at least $97.5\%$ posterior probability that $\beta_1 > 0$. Across $M$ simulated studies, empirical power $\hat{\pi}(N)$ and its **Monte Carlo Standard Error (MCSE)** are:

$$\hat{\pi}(N) = \frac{1}{M}\sum_{m=1}^{M} I^{(m)}, \qquad \text{MCSE}(\hat{\pi}(N)) = \sqrt{\frac{\hat{\pi}(N)(1 - \hat{\pi}(N))}{M}}$$

Setting $M = 500$ bounds sampling uncertainty to $\text{MCSE} \le 0.0224$ ($\pm 2.24\%$). Because `BayesFlow` generates posterior draws via vectorized forward/inverse passes, increasing $M$ (e.g., to $1000$) adds negligible runtime—unlike MCMC, where runtime grows linearly with $M$. (You can also substitute alternative rules in the same loop, such as the Average Length Criterion requiring expected credible interval width $\le \epsilon$.)

The script below evaluates empirical power across `POTENTIAL_SS` and multiple true slope values:

```python
TRUE_PAR = [0.1]
BETA0 = 0.0
SIGMA = 0.1
NUMBER_OF_SIMS = 500
NUM_SAMPLES = 1000

Path("../Results").mkdir(parents=True, exist_ok=True)

for ss in POTENTIAL_SS:
    powers, durations = [], [] 
    
    for tp in TRUE_PAR:
        start = time.time()
        
        # Sampling prior p^(s) anchored to fixed ground-truth parameters
        def true_prior():
            return dict(
                beta=np.array([BETA0, tp]),
                sigma=np.float64(SIGMA)
            )
            
        val_simulator = bf.simulators.make_simulator(
            [true_prior, likelihood],
            meta_fn=lambda: dict(N=ss)
        )
        
        # Simulate M datasets and sample posteriors in a single vectorized pass
        true_sims = val_simulator.sample(NUMBER_OF_SIMS)
        with open(os.devnull, "w") as f, redirect_stderr(f):
            post_draws = workflow.sample(conditions=true_sims, num_samples=NUM_SAMPLES)
        
        beta1_draws = post_draws["beta"][:, :, 1]
        
        # 95% Equal-Tailed Credible Interval lower bound for each simulated study
        beta1_eti_lower = np.percentile(beta1_draws, 2.5, axis=1)
        count_positive_effect = int(np.sum(beta1_eti_lower > 0))
        
        est_power = count_positive_effect / NUMBER_OF_SIMS

        durations.append(time.time() - start)
        powers.append(est_power)
        

        print(
            f"N={ss:4d} | true beta_1={tp:.2f} | "
            f"Power={est_power:.3f} | Time={elapsed:.2f}s"
        )

    output = pd.DataFrame({
        "NameOfModel": [MODEL] * len(TRUE_PAR),
        "SampleSize": [ss] * len(TRUE_PAR),
        "Slope_POI": TRUE_PAR,
        "Intercept": [BETA0] * len(TRUE_PAR),
        "EstimatedPower": powers,
        "NumSamples": [NUM_SAMPLES] * len(TRUE_PAR),
        "NumberOfSims": [NUMBER_OF_SIMS] * len(TRUE_PAR),
        "SamplingTime": durations
    })

    output.to_excel(f"../Results/output_{MODEL.replace('.keras', '')}_{ss}.xlsx", index=False)
```

### Analyzing the Results

Comparing empirical power across candidate sample sizes illustrates the core precision-cost trade-off:

* **Low Sample Sizes ($N = 25$ to $50$)**: High sampling noise yields wide posterior credible intervals whose lower bounds frequently fall below zero, resulting in low power.
* **High Sample Sizes ($N \ge 100$)**: Larger datasets contract posterior uncertainty around the true slope, pulling the 95% ETI above zero and driving power toward $1.0$.

#### Locating Your Target Sample Size (Grid Search & Hybrid Validation)

To select an optimal sample size $N^*$ against a target power threshold (typically $1 - \beta = 0.80$):

1. **Scan the Grid**: Filter the output tables to isolate candidate sample sizes where `EstimatedPower` reaches or exceeds $0.80$, choosing the smallest viable $N$.
2. **Refine Dynamically**: If your initial grid has wide spacing, run a finer grid search or bisection search over intermediate values using the exact same trained network at virtually zero extra compute cost.
3. **Verify or Deploy End-to-End**: While amortized power curves closely track MCMC curves at a fraction of the inference time, neural posterior approximations can exhibit slight pointwise offsets at individual sample sizes. If you plan to analyze your final empirical study with MCMC, run a targeted MCMC check at your narrowed candidate $N^*$ (a two-stage hybrid workflow) to confirm the exact threshold—or reuse the same validated `BayesFlow` network end-to-end for both sample size planning and final data inference.