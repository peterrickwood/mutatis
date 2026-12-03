# Reference values for MARTIN

Typed by hand from the online appendix of RBA Research Discussion Paper 2019-07 (Ballantyne and others 2019, "MARTIN Has Its
Place: A Macroeconometric Model of the Australian Economy"), with the numbers exactly as printed.

`coefficients.csv`: each estimated coefficient the appendix prints, with its printed standard error, under the name the
specification (`../model.yaml`) gives it. The test requires our peak under flat priors to equal `printed` when rounded to
the same number of decimals, except in the rows marked in `exception`, which it requires to differ (so that the list of
exceptions stays true). The marks: `last digit` (one unit in the last printed digit), `sign` (the same size with the other
sign), `sample` (the estimation sample has gaps, which a block's sample cannot yet express), `differs` (anything else).
Each is described below. The printed standard errors are not compared: the estimates stored in the
public workfile report robust (Newey-West) standard errors.

`identities.csv`: the identities that do not hold exactly at the workfile's data, with the largest gap allowed and why. Every
other identity of the specification must hold to rounding error (1e-12 of the size of its output).

`statistics.csv`: the regression statistics the appendix prints under each estimated equation, and what our own are computed
from: `regressand` is the equation's left-hand side as an expression in the data series, and `coefficients` the number of
estimated coefficients (for the degrees of freedom). The test prints ours beside these and asserts nothing (decision 88).

What reading the appendix against the public workfile found. The specification follows the workfile's model wherever the two
differ (decision 93); "the workfile" below means the model and the estimation output stored in it.

## Which equations are re-estimated

Of the appendix's 152 numbered equations, 48 have estimated coefficients. 28 are re-estimated here and compared with the
printed coefficients. The other 20 take their printed coefficients, to the two decimals printed, because they cannot be
re-estimated from the public workfile: 18 use a series the public version replaces with simulated data (directly, or through
the oil price in Australian dollars, which is built from the simulated world oil price), one (employment, 119) was estimated
by two-stage least squares, and one (the unemployment rate, 120) with a Kalman filter. Two decimals lose a good deal: the
effect of the mortgage rate on household credit in (19) is printed as -0.00.

Of 122 printed coefficients in the 28 re-estimated equations, 109 are reproduced to the printed digits and 13 are listed
exceptions. Every re-estimated equation that uses none of the three trend growth series (productivity, population, hours)
reproduces the coefficients stored in the workfile to six digits. Those that use them differ from the stored coefficients
in about the third digit. That is consistent with the trend series in the public workfile having been re-estimated after the
equations were (the stored trend estimates run to 2019Q1, the equations to 2018Q2), which has not been checked further. It
accounts for the `last digit` and `differs` exceptions: (9), (33), (34), (88) and (89) all use those series.

## Differences between the appendix and the workfile, by equation

Trends
- (2), (6). The appendix does not print the long-run growth rates. The workfile's constants are a quarter of the logarithm of
  1.015 and of 1.0125: 1.5 and 1.25 per cent a year.
- (6). The appendix prints 0.95 and 0.05; the workfile has 0.975 and 0.025.

Households
- (8). The appendix prints the dummy as "t < 2008Q2". The workfile's dummy series (`dum_rc`), which the specification feeds
  from the data, is one up to 2007Q4 and zero from 2008Q1. With the dummy as printed, four of the seven coefficients differ
  from the printed ones in the printed digits; with the workfile's, none does.
- (9). The appendix prints the change in the cash rate; the workfile has the change in the mortgage rate. The appendix prints
  expected inflation lagged a quarter; the workfile has the current quarter's. The appendix prints the sample as starting in
  1985Q2; the workfile's starts in 1985Q1. Our peak is then -0.278, -1.942 and -0.2550 against the printed -0.28, -1.94 and
  -0.26. With the equation and sample exactly as printed the three are -0.29, -1.06 and -0.27.
- (13). The identity misses by exactly 1 in 48 of 157 quarters and holds exactly in the rest: its four series are whole
  numbers of millions of dollars, each rounded separately.
- (14). The appendix prints a ratio; the workfile's series and model are in per cent. The series has one decimal place, so
  the identity misses by up to 0.05.
- (16). Expected inflation is the current quarter's (the appendix prints it lagged). The workfile's sample starts in 1993Q1
  (the appendix prints 1992Q1); from 1992Q1 the second coefficient is 0.20 against the printed 0.22.
- (19). Expected inflation is the current quarter's (the appendix prints it lagged).
- (25). The workfile adds expected inflation to the trend growth term; the appendix prints trend growth alone.

Housing
- (26). In the long-run term the workfile has the mortgage rate less expected inflation where the appendix prints the real
  mortgage rate. The appendix dates the four dummies 2000Q4, 2001Q1, 2001Q2 and 2001Q3; the workfile's four dummy series, in
  the same order of coefficients, are one in 2000Q4, 2000Q3, 2000Q2 and 2000Q1.
- (32), (42), (44). The depreciation rates are in per cent, so the workfile divides them by 100; the appendix does not.

Business investment
- (33), (34). In the long-run term the workfile takes the logarithm of trend growth plus the depreciation rate; the appendix
  prints the sum without the logarithm.
- (35), (50), (61), (90), (92), (101). The appendix prints a shock; at the data the equation holds exactly, and the workfile
  has it as an identity. Written without a shock.
- (36). The trend growth terms are the current quarter's (the appendix prints them lagged).
- (37), (38). The workfile has no series for the price-to-earnings ratio, so the two are one block: equity prices are
  expected earnings times 100 over the earnings yield.
- (39). Written as the workfile has it: rates in per cent divided by 100, and the depreciation rate summed over four quarters
  (a variable of its own) where the appendix prints the quarterly rate. The workfile has no shock.
- (46). The trend growth terms are the current quarter's (the appendix prints them lagged).

Public sector
- (48), (49). The appendix prints the term in the unemployment gap, ln(1 - 2 x gap / 100), with a minus sign inside the
  long-run bracket; in the workfile it enters with a plus. The trend growth terms are the current quarter's.

Trade
- (52). The appendix prints a sum of four terms, one of them public demand. The workfile has a product of five (consumption,
  business investment, public investment, public consumption, exports), each to the power of a weight, and the weights are
  series that follow random walks (five blocks the appendix does not number).
- (53). The time-varying constant is the current quarter's and enters multiplied by minus the adjustment coefficient.
- (55). The dummy the appendix dates 2000Q3 is, in the workfile, one in 2000Q3 and minus one in 2000Q4.
- (59). The time-varying constant enters inside the long-run term, lagged. The dummy's coefficient is printed as -0.22;
  estimated, it is +0.22 (the exception `sign`).

National accounts
- (63). Asset transfers are subtracted; the appendix prints them added.
- (64). Three versions. The appendix prints the sum with ownership transfer costs and asset transfers added; the workfile's
  model has consumption, investment, public demand and exports only; the workfile's data equal domestic final demand plus
  exports (to within 1.2 since 2017Q4). The specification has the last. Nothing else in the model uses this variable.
- (68). Misses by up to 129: the consumption deflator has one decimal place.
- (84). Misses by up to 1,487 (0.3 per cent), by less than 100 from 2013. Nominal public demand and nominal asset
  transfers in the workfile are not whole numbers as the other nominal series are, so they look derived, not source data;
  the cause has not been established.
- (85). Misses by 1 in 47 quarters: whole millions of dollars.
- (87). Misses by less than 50 up to 2017 and by 770 to 1,003 from 2018Q1. The cause has not been established.

Prices and wages
- (88). Expected inflation is the current quarter's (the appendix prints it lagged).
- (89). Inside the bracket expected inflation is subtracted and is the current quarter's; the appendix prints it added and
  lagged. The workfile uses the wage equation's own estimate where the appendix prints 0.43 as calibrated; 0.43 is used.
- (97). The dummy series is one up to and including 2000Q1; the appendix prints "t < 2000Q1".
- (98). The workfile's long-run term has one more piece: a dummy that is one only in 2019Q1 times a constant the appendix
  does not print. Left out.
- (103). The workfile has expected inflation where the appendix prints the change in consumption prices. Its sample starts
  in 1985Q1 (the appendix prints 1982Q1). The trend's coefficient is printed as -0.35; in the appendix's own notation it is
  +0.35 (the exception `sign`).
- (104), (114), (117). The trends are divided by 100; the appendix does not print that.
- (106). The appendix prints the sample 1986Q1 to 2018Q2. The workfile's leaves out four quarters inside it (1998Q1, 1998Q2,
  1999Q4, 2000Q1). A block's sample here is one span, so two coefficients differ (-0.28 and -0.07 against the printed -0.32
  and -0.06, the exception `sample`); least squares on the workfile's sample gives -0.318 and -0.063.
- (110), (111). Miss by up to 0.05: the deflators have one decimal place.
- (112). The change in the exchange rate is the current quarter's (the appendix prints it lagged) and expected inflation is
  lagged (the appendix prints the current quarter's).
- (113). The long-run term has import prices and a trend only; the appendix prints consumption prices as well, and the
  coefficient it prints for them, -0.27, is the trend's. The change in import prices is the current quarter's and expected
  inflation lagged, the reverse of what is printed. The sample starts in 1990Q1 (the appendix prints 1986Q1).
- (114). Consumption prices in the long-run term are the current quarter's. The sample starts in 1985Q1 (printed: 1986Q1).
- (116). The exchange rate in the long-run term is the current quarter's, and expected inflation is added (the appendix
  prints a minus sign).
- (117). The sample starts in 1992Q1 (printed: 1990Q1). Both trend coefficients are printed negative; in the appendix's
  own notation they are positive (the exceptions `sign`).

Labour market
- (120). The workfile has one more term, switched by a series that is zero throughout the data. Left out.
- (122). Inside the bracket all three trend growth rates are subtracted; the appendix prints two of them added.
- (125). Misses by up to 1 part in 100 billion: the labour force series is stored less precisely than a computed one.
- (126). In per cent.
- Average hours worked equal their trend plus a shock: in the workfile, not numbered in the appendix.

Interest and exchange rates
- (128). The appendix prints inflation in the rule as the quarterly rate beside an annual target; the workfile has the rate
  over the year.
- (133). Misses by up to 0.42: the lending rate was built with a cash rate series (`ncr_hist`) that differs from the
  model's cash rate in 97 quarters, the last 2015Q2. With that series the identity holds exactly.
- (135). Inflation is over the year to the previous quarter, and the tax rate multiplies the lending rate; the appendix
  prints inflation over the year to the current quarter.
- (136). The appendix prints the standard error of regression as "0041"; recorded as 0.041.
- (139), (140), (148), (150), (152). Each has a long-run value the appendix names but does not print. Each is a parameter
  with a flat prior, so it takes the value at which the equation's residuals average zero on the public (partly simulated)
  data.
- (140). In the workfile the constant is a series (constant throughout the data), and the interest spread is the 2-year one.
- (152). The policy rate inside the bracket is lagged.

World
- (146). The workfile has an error-correction equation with two trends and a dummy, whose coefficients the appendix does not
  print. The appendix's equation is used as printed.
- The world real 2-year rate's spread to the Australian real 2-year yield is an identity in the workfile, not numbered in
  the appendix.

Identities among simulated series. (30), (38), (39), (131), (141), (151) and the 2-year spread do not hold in the public
workfile because at least one side is a simulated series, simulated on its own.

Not written: the workfile's 52 identities for growth rates over the quarter and the year, and nine other variables nothing
else in the model uses (among them private final demand and its deflator, the wage share, and the price of import-adjusted
demand).
