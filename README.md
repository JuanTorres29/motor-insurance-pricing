# What should each driver pay?

A car insurance tariff built on 668,626 French policies. It gives a price for any driver, shows what each factor adds and was tested on policies it had not seen. The result is one HTML page that opens anywhere.

**[Open the page and price a driver](https://juantorres29.github.io/motor-insurance-pricing/dashboard/)**

![The page](page.png)

## What was wrong with the file

The data is a classic: it appears in actuarial courses and in scikit-learn's own examples. It still has problems that move the price.

| Problem | Size | Euros | What was done |
|---|---:|---:|---|
| A block at the start where every driver has a claim, and 97% of those claims have no amount | 9,387 policies | €648,739 | Set aside, drivers included |
| Claims of drivers who are not in the file | 195 claims | €788,714 | Set aside |
| Claims above €20,000: 210 of them, one of €4,075,401 | 29% of all the money | €17,430,703 | The part above €20,000 is shared by everyone |
| Four amounts that repeat in 41% of the claims | 10,669 claims | | Kept |
| More than a year of cover in a one-year file | 1,224 policies | | Counted as one year |
| Other claims without an amount | 22 policies | | Counted as no cost |
| **Used in the tariff** | **668,626 policies** | **€59,260,478** | 26,137 claims |

Multiply claims per year by the average claim without looking, and every driver pays 37% too much.

The first is the most telling. In the rest of the file, 1 policy in 27 has a claim. In the first 9,387, all of them do. A group chosen because it crashed can't set a price.

## The best predictor is the one to leave out

In France the bonus goes down 5% after a year without claims and up 25% after a claim. So a driver at 62 is a driver at 50 who has just had one. In this file they claim 5.5 times as often, far more than one past claim explains. And among drivers with a claim, the share whose bonus had just gone up grows from 6% to 14% the longer the policy was watched. Among the rest it falls from 4% to 2%.

It looks as if the bonus was written down after the claim. A model that uses it scores far better in the test, but on the day of a real quote nobody has crashed yet. This tariff leaves it out.

## Does the price hold?

Every policy was priced by a model that had not seen it, nor any policy identical to it. In ten groups from the cheapest price to the dearest, the price stays within 5% of what the claims cost.

| Model | Gini | Cheapest tenth really costs | Dearest tenth |
|---|---:|---:|---:|
| **This tariff** | **0.20** | **€91** | **€326** |
| Gradient boosting | 0.21 | €86 | €350 |
| This tariff, with the bonus | 0.34 | €64 | €500 |
| Gradient boosting, with the bonus | 0.36 | €49 | €515 |

One price for everyone would be €168, with a Gini of 0. Boosting wins by a little, and the difference is real (0.007 to 0.020). The tariff stays because an actuary, a regulator or a customer can read every number in it.

## Checked in R

`r/check.R` builds the whole tariff again in R. It shares no code with the Python program: it reads the two original tables, cleans them and fits the models with `glm`. Then it compares the 57 levels and their intervals, 228 figures in all. The largest difference is 0.0005, which is the rounding of the file.

## Run it

```bash
pip install -r requirements.txt
python pricing.py
```

It downloads the two public tables, builds the tariff and the page in about two minutes, and stops with an error if policies, claims or euros don't add up to the original.

```bash
Rscript -e 'install.packages(c("nanoparquet", "sandwich"))'
Rscript r/check.R
```

The check in R takes under a minute.

| File | What it is |
|---|---|
| `pricing.py` | Clean, fit, test and write the results |
| `tariff.csv` | Every factor with its 95% interval, ready to load elsewhere |
| `r/check.R` | The same tariff in R, compared figure by figure |
| `dashboard/template.html` | The page: plain HTML, CSS and JavaScript, no libraries |
| `dashboard/index.html` | The result, with data and fonts inside |

## Choices worth knowing

- **Two models, multiplied.** Claims per year with a Poisson GLM, cost per claim with a gamma GLM. Only the driver's age and the car's age help to predict the cost, so only they are in the second one.
- **Regions by credibility (Bühlmann-Straub).** Limousin has 196 claims and comes out 33% above average on its own. The tariff gives it 19%, because so few claims don't deserve full weight.
- **The €20,000 cap.** With €10,000 or €50,000, the typical driver's price changes by less than 1%.
- **Intervals from the real residuals.** Claims vary more than Poisson says, so the usual formula would be too sure of itself.
- **Two versions of each factor.** If the legal bonus is applied on top of the price, use the last column of `tariff.csv`. New drivers start at 100, twice the best bonus, so the main column would charge them twice for being new: ×5.88 at 18 becomes ×3.42.
- **What the price leaves out.** Expenses, taxes, profit and inflation. The file doesn't say which year it covers, so this shows a method. It isn't a real quote.

## Data

C. Dutang and A. Charpentier, [CASdatasets](https://github.com/dutangc/CASdatasets): `freMTPL2freq` and `freMTPL2sev`, from OpenML ([policies](https://www.openml.org/d/41214), [claims](https://www.openml.org/d/41215)), public domain. The bonus rule comes from the French insurance code ([article A121-1](https://www.legifrance.gouv.fr/codes/id/LEGIARTI000036754143/2018-04-01/)).

Font: IBM Plex Sans, SIL Open Font License 1.1.

[Juan Torres](https://github.com/JuanTorres29)
