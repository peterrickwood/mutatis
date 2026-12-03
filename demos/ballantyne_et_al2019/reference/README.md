# Reference values for MARTIN

Typed by hand from the online appendix of RBA Research Discussion Paper 2019-07 (Ballantyne and others 2019, "MARTIN Has Its
Place: A Macroeconometric Model of the Australian Economy"), with the numbers exactly as printed.

`coefficients.csv`: each estimated coefficient the appendix prints, with its printed standard error, under the name the
specification (`../model.yaml`) gives it. The test requires our peak under flat priors to equal `printed` when rounded to
the same number of decimals, except in the rows marked in `exception`, which it requires to differ (so that the list of
exceptions stays true); each is described below. The printed standard errors are not compared: the estimates stored in the
public workfile report robust (Newey-West) standard errors.

`identities.csv`: the identities that do not hold exactly at the workfile's data, with the largest gap allowed and why. Every
other identity of the specification must hold to rounding error (1e-12 of the size of its output).

`statistics.csv`: the regression statistics the appendix prints under each estimated equation, and what our own are computed
from: `regressand` is the equation's left-hand side as an expression in the data series, and `coefficients` the number of
estimated coefficients (for the degrees of freedom). The test prints ours beside these and asserts nothing (decision 88).

What reading the appendix against the public workfile found, equation by equation:

- (8), household consumption. The appendix prints the dummy as "t < 2008Q2". The workfile's dummy series (`dum_rc`), which
  the specification feeds from the data, is one up to 2007Q4 and zero from 2008Q1. With the dummy as printed, four of the
  seven coefficients differ from the printed ones in the printed digits; with the workfile's, none does.
- (9), household non-labour income. Three differences. The appendix prints the change in the cash rate; the workfile's model
  has the change in the mortgage rate (`nmr`). The appendix prints expected inflation lagged a quarter; the workfile's model
  has the current quarter's. The appendix prints the sample as starting in 1985Q2; the estimation output stored in the
  workfile says 1985Q1, the first quarter the data allow. The specification follows the workfile in all three. Our peak is
  then -0.278, -1.942 and -0.2550 against the printed -0.28, -1.94 and -0.26: the third falls on the other side of the
  rounding (the exception `last digit`), 0.0004 from the workfile's stored value. With the equation and sample exactly as
  printed the three are -0.29, -1.06 and -0.27.
- (13), nominal household saving. The identity misses by exactly 1 in 48 of 157 quarters and holds exactly in the rest: its
  four series are whole numbers of millions of dollars, each rounded separately.
- (14), the household saving ratio. The appendix prints a ratio; the workfile's series and model are in per cent (100 times
  it), and so is the specification. The series has one decimal place, so the identity misses by up to 0.05.
- (128), the cash rate. The appendix prints inflation in the rule as PTM(t)/PTM(t-1) x 100 - 100, a quarterly rate, beside
  an annual target. The rule in the public workfile's model uses the rate over the year, PTM(t)/PTM(t-4) x 100 - 100, and so
  does the specification. Nothing in the rule is estimated.
