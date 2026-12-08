# Hypernym readout of unseen leaves in a toy taxonomy

A toy built only on the Python standard library. It maps when a parent unit, trained to be active whenever one of its bound hyponyms is, also reads out leaves it never saw, as the shared sibling signal and the number of bound siblings change.

Inspired by Guo et al., TaxoSAE: Rethinking Sparse Autoencoders through Taxonomic Logic (arXiv:2610.31894). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/hypernym-readout-unseen-leaves-1894/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Shared parent signal (alpha) values swept | 0.0 to 1.0 by 0.1 |
| Number of random seeds | 5 |
| Random guess accuracy for parent readout | 0.25 |
| Unseen leaf to parent accuracy, 2 bound, alpha 0.0 | 0.258 |
| Unseen leaf to parent accuracy, 2 bound, alpha 0.5 | 0.904 |
| Unseen leaf to parent accuracy, 2 bound, alpha 0.9 | 0.993 |
| Bound leaf accuracy, 2 bound, alpha 0.0 | 0.996 |
| Bound leaf accuracy, 2 bound, alpha 0.5 | 0.989 |
| Bound leaf accuracy, 2 bound, alpha 0.9 | 0.81 |
| Taxonomic consistency, 2 bound, alpha 0.5 | 0.993 |
| Unseen leaf to parent accuracy, 1 bound, alpha 0.5 | 0.794 |
| Unseen leaf to parent accuracy, 3 bound, alpha 0.5 | 0.93 |

- In this toy run, a parent unit read out never-bound leaves at about chance when siblings shared no signal (0.26 with two bound leaves per parent, against a random guess of 0.25).
- As the shared parent signal grew, parent readout on never-bound leaves rose steadily. With two bound leaves per parent it reached 0.90 at alpha 0.5 and 0.99 at alpha 0.9.
- Binding more siblings helped the parent readout. At alpha 0.5, accuracy on never-bound leaves was 0.79 with one bound leaf, 0.90 with two and 0.93 with three.
- There was a cost at high sharing. Leaf readout on bound leaves stayed at 1.00 with one bound leaf per parent, but fell to 0.51 with two and 0.32 with three at alpha 1.0.
- The top leaf and the top parent unit mostly agreed. Taxonomic consistency stayed between 0.97 and 1.00 across the sweep.

## Limits

- This is a toy illustration on a small synthetic taxonomy the code generates (4 parents with 4 leaves each), not the paper's data or any real model's representations.
- Results are averaged over only 5 seeds, and the readout is a simple closed form ridge fit, so it is not a test of the paper's method or a check of its numbers.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
