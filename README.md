# CauseWay

A company emails its best customers and sees them spend more. Did the email cause that, or would they have bought anyway? That comparison alone can’t tell you. CauseWay starts with a randomized email experiment, then deliberately creates biased samples to test how well causal methods recover the experimental estimate.

The study uses the Hillstrom experiment, with 64,000 customers. It first estimates the effect of assigning customers to each email campaign. It then selects biased subsets using a known sampling rule and checks how closely different methods recover the experimental estimate.

Python 3.12, pandas, scikit-learn, EconML, DoubleML. Also NumPy, SciPy, statsmodels, and Matplotlib.

## Main findings

- Assignment to the Mens email increased two-week spending by about $0.77 per customer; the Womens email increased it by about $0.42.
- When the variables responsible for selection are available, weighting and AIPW—a method combining outcome and treatment models—recover the benchmark within the uncertainty from repeated sampling. This is a favorable case: their propensity model contains the true selection rule. Matching misses the benchmark in every case and linear outcome regression in nearly every case; DML misses it in isolated cases.
- When one of those variables is hidden, every feasible method remains biased, while the refutation tests and the balance of the visible variables look much as they did before.
- The effect varies detectably between customers only for visits under the Womens email. Choosing each customer's email with a model does not detectably beat sending everyone the Mens email.

![Experimental effects with 95% intervals](docs/figures/itt_effects.png)

A separately versioned [validation extension](docs/extension.md) applies new selection rules to a second randomized dataset (Criteo Uplift v2.1), which pools several advertising tests. Results and caveats: [Validation extension results in GUIDE](GUIDE.md#validation-extension-results).

The [findings report](docs/findings.md) contains intervals, estimator comparisons, sensitivity checks, and qualifications. These findings concern this experiment and the constructed selection scenarios, not a general ranking of causal methods.

## Reproduce

To check the published results, from the repository root, with Python 3.12 installed:

```bash
make setup
make verify
make test
```

To rerun the analysis from the raw data:

```bash
make data
make analysis
make docs
```

The published results are stamped with commit `0fe84ed`, a hash from before the public history was rewritten. Its files are identical to those at `73e57c8`, so the results come from the code there.

The full analysis took about 75 minutes on eight cores in the documented run.

Rerunning, the extension, what `make verify` covers, provenance and the estimators: [Reproduction notes in GUIDE](GUIDE.md#reproduction-notes).

## Limitations

- The effects are of being assigned an email. Receiving or opening it was not recorded.
- The biased samples use selection rules chosen in advance. Recovering the estimate there does not show that a method identifies effects in other observational data.
- The experimental estimate used as the benchmark has its own sampling uncertainty.

Full list: [Short limitations list](GUIDE.md#short-limitations-list) · [Limitations](GUIDE.md#limitations)

## Data and licenses

The code is released under the [MIT License](LICENSE), which does not cover either dataset. No raw data is stored or redistributed here.

- **Hillstrom e-mail experiment** ([Hillstrom, 2008](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)): neither the publisher's post nor the file states a license or terms of use. `make data` downloads it from the publisher, or from a public mirror if that is unavailable.
- **Criteo Uplift v2.1** ([Criteo AI Lab](https://huggingface.co/datasets/criteo/criteo-uplift)), used only by the extension: CC BY-NC-SA 4.0, which requires attribution, allows non-commercial use only, and applies the same license to adaptations. It has to be downloaded separately.

[Research design](docs/design.md) · [Results](docs/findings.md) · [Setup and technical details](GUIDE.md)
