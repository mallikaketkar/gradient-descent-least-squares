# Gradient Descent for Linear Least Squares

Numerical Methods final project. We fit the monthly Mauna Loa CO₂ record with a linear least squares model, solve it with **gradient descent**, and compare it with the direct **QR** solution.

## The problem

We minimize

$$f(x) = \tfrac{1}{2}\|Ax - b\|_2^2$$

with fixed-step gradient descent,

$$x^{(k+1)} = x^{(k)} - t\,\nabla f(x^{(k)}), \qquad \nabla f(x) = A^T(Ax - b),$$

and compare it with the direct solution $A = QR \Rightarrow x^\star = R^{-1}Q^Tb$.

The model is a quadratic trend plus a yearly cycle:

$$\mathrm{CO_2} \approx x_0 + x_1\tau + x_2\tau^2 + x_3\sin(2\pi s) + x_4\cos(2\pi s)$$

where $s$ is time in years (the decimal date) and $\tau$ is $s$ centered and scaled to run from $-1$ to $1$. The trend terms use $\tau$ so the numbers stay small; the sine and cosine use $s$ so their period is exactly one year. Row $i$ of $A$ is $[1,\ \tau_i,\ \tau_i^2,\ \sin 2\pi s_i,\ \cos 2\pi s_i]$ and $b_i$ is that month's CO₂. With 824 months of data, $A$ is $824 \times 5$.

## Results

| | Iterations | Flops | Time |
|---|---|---|---|
| QR | direct | ≈ 41,000 | ≈ 0.04 ms |
| Normal equations | direct | ≈ 21,000 | matches QR to ~1e-15 |
| Gradient descent, $t = 1/\sigma_{\max}^2$ | 171 (6 correct digits) | ≈ 2.8 million | ≈ 0.7 ms |

Step size: $t = 0.5/\sigma_{\max}^2$ is still converging after 300 iterations, $1/\sigma_{\max}^2$ takes 171 iterations, $1.9/\sigma_{\max}^2$ takes 131 (with oscillation), and $2.1/\sigma_{\max}^2$ diverges, as the $2/\sigma_{\max}^2$ limit predicts.

The fit has an rms error of about 1 ppm and a yearly cycle of about ±2.8 ppm. The fitted trend rises from about 0.75 ppm per year in 1958 to about 2.6 ppm per year in 2026.

Times are rough and depend on the machine. With only 5 unknowns, gradient descent would need fewer than $n/2 = 2.5$ iterations to beat QR, so QR wins here. Gradient descent pays off for very large or sparse problems, or for objectives that are not least squares.

## Repository layout

```
src/gd_lsq.py                      gradient descent, QR and normal-equations solvers, model setup
run_experiments.py                 runs every experiment, prints a summary, saves figures/ and results.json
gradient_descent_mauna_loa.ipynb   the same analysis as a notebook, with outputs
data/co2_mlo_monthly.csv           NOAA monthly mean CO2 (decimal date, ppm)
tests/test_gd_lsq.py               checks GD matches QR, f decreases, a too-large step diverges, and the stopping rules
```

## Running it

```bash
pip install -r requirements.txt
python run_experiments.py      # summary + figures
pytest                         # tests
jupyter notebook gradient_descent_mauna_loa.ipynb
```

## Data

Monthly mean CO₂ at Mauna Loa Observatory, Hawaii, from the NOAA Global Monitoring Laboratory: <https://gml.noaa.gov/ccgg/trends/data.html> (file `co2_mm_mlo.csv`), downloaded December 3, 2026, covering March 1958 to October 2026. We keep only the decimal date and the monthly average. From December 2022 to early July 2023, after the Mauna Loa eruption, NOAA's measurements come from Maunakea Observatories, about 21 miles north.

Per the file header, data from March 1958 through April 1974 were obtained by C. David Keeling of the Scripps Institution of Oceanography, and a few missing months have been interpolated by NOAA. Credit: NOAA Global Monitoring Laboratory and Scripps Institution of Oceanography; see <https://gml.noaa.gov/ccgg/trends/> for details.
