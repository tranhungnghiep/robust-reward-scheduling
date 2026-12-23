# Shifted reward schedules and finite-horizon guarantees

From the replication package root, with the Python 3.10 environment in requirements.txt already installed, run

    python3.10 -B extension/run.py

The command uses only NumPy, SciPy, Python's standard library and the included modules in src/. It works offline. It regenerates the sixteen CSVs in extension/results without reading prior outcomes, runs all assertions and prints the summary and “All checks passed.” Leave assertions enabled. Last digits and local optimization diagnostics can vary by platform.

## 1. Implementation and checks

The stock law is (p_i + q_i X)(1-X), with participation r^gamma. The opening reward is one. Shift in run.py replaces the exact backward recursion with a common terminal parameter v. At zero-based date i the shifted reward is max(1, v^(-gamma) - lambda (n-1-i))^(-1/gamma), with lambda = b gamma/(1+gamma). At v = 0 all rewards vanish. At b = 0 each block is constant. Both algorithms use the same pooling stack and lower interim targets.

For every feasible design the tests compare the shifted stack with an endpoint scan, check robust inequalities, terminal volume, cumulative path order, common tight endpoints and both lower bounds. Independently, enumerate_blocks.py enumerates subsets of tight deadlines, inverts each block locally and updates surviving stock. The maximum deposit discrepancy over the two methods must be below 1e-10. This check also covers the constructed splits and heterogeneous cases. Both independent solvers must reject all infeasible strict calendars.

In cap.csv each distance d has sharp excess E and retention 1/(1+max E) over distances 1 through d. A separate 72-digit calculation checks 108 values. The script sharp.py replays 54 fixed-target constructions at distances 1, 2 and 6 with epsilon = 1e-25 and compares retention to the cap limit within relative error 1e-17. It also checks 2,596 matched pairs from 5,000 trials (seed 2146), 30 small-step approximations and nine horizon scalings at 10,000 and 100,000 steps. The scaling comparisons are numerical diagnostics.

## 2. Designs

- dense.csv has 1,215 terminal designs. Use n = 48, p = .05, gamma = 1, q in {0, .10, .15}, b in {.10, 1/6, .20, .50, 1} and Y = .10 through .90 in steps of .01. The original column gives retention for a feasible immediate hyperbola. Delayed fits search full-prefix lengths for b = 1/6 at Y in {.25, .50, .75}. Blank comparator entries mean infeasible or outside the specified comparison.
- multi.csv has 864 designs. Cross n in {12,24,48,96}, q0 in {0,.10,.15}, b0 in {1/6,.5}, gamma in {.5,1,2}, Y in {.25,.50,.75} and calendar in {0,.65,1,1.5}. Set p = 1-.95^(48/n), q = 48 q0/n, b = 48 b0/n. Positive calendar c imposes Y(j/4)^c at quarters j = 1,2,3. Zero uses only the opening and terminal requirements.
- stress.csv uses the same 216 parameter tuples before choosing the calendar. Each early calendar imposes Y times level^(4-j) at quarter j, with level .75 or .90. Of 432 designs, 408 are feasible. The remaining 24 have blank outcomes. A separate 216 split cases use the midpoint of the two unconstrained intermediate path values as the middle target. These targets depend on both solutions and are excluded from the strict group.
- heterogeneous.csv uses Python Random(271828) with 200 draws for each n in {8,32,80}. Draw gamma and b independently on base-10 log intervals [-.6,.6] and [-1.3,.05]. For each date draw p_i = min(.45, 2.6 U(.1,1.9)/n), then q_i uniformly from zero to min(.98-p_i, b+p_i, 6/n). Draw all p values before all q values. The target lies a uniform fraction from .05 to .95 of the way from opening to physical full recovery. These are synthetic sensitivity tests.

## 3. Reading the outputs

The columns opt and shift give deposits. Retention ret is shift/opt. The loss gapY equals (opt-shift)/Y and cost_premium equals (opt-shift)/(Y-opt). The sharp lower bound uses max_free, the longest shifted block excluding the required opening, and rho = max_i(p_i + q_i Y) on the reachable interval. The same law can be continued linearly from Y to zero at one. The per-stock bound stock_bound uses K = (1-p_1)/(1-Y). The summary.csv groups report linearly interpolated percentiles among feasible designs. The need_piece count records misses by the terminal-only shifted fit. The different_marks count compares tight target dates to tolerance 1e-9.

The baseline.csv comparison holds n = 48, p = .05, q = 0 and gamma = 1 fixed. It compares b = 1/6 with relaxed b = 0. It also checks the robust optimum against local SLSQP runs initialized at flat rewards for each viable opening prefix. A capacity recursion checks failed fits. The best score must agree within 1e-8. This numerical exercise cannot establish global optimality. In frozen.csv, schedules fitted at p = .05 are replayed at .04, .05 and .06.

The illustrative phone.csv exercise has eight fresh cohorts of 125, a ten-euro cap, a full opening offer and response s r^gamma with gamma = log2(s/.57). The planning and replay values of s each range over {.80,.90,.95}. The single_X4 column uses a terminal-only fit under the planning law. Piecewise schedules fit 350 returns by week four and 570 by week eight. Columns r1 through r8 give fixed rewards as shares of the cap. The fields planning_radius and replay_radius check adjacent free rewards using the planned and replay response respectively. Only the latter changes when actual_s varies at fixed offers. Costs are in euros under the replay law. Filter to s = actual_s for the fitted results. The b0 rows relax the feedback requirement.

The separate phone_opening.csv sensitivity in Section 8.1 changes only whether week one must pay EUR 10. Run opening.py through run.py to generate four rows for the exact and shifted rules with the opening fixed or free. All use s = .90, b = .10, the same expected targets (at least 350 by week four and exactly 570 by week eight), and unrounded offers. The terminal-only profile falls short at week four in all four cases. Both fitted blocks meet their endpoints, with slack in the certificate at the join. Columns r1 through r8 are fractions of EUR 10. Subtract exact costs across opening designs for the cost of the requirement. Compare shifted and exact costs within one design for the cost of simplification. Round only after subtraction. The free opening is a model sensitivity, not an observation of household behavior.

In phone_shape.csv the s = .90 response is multiplied by exp(perturb (r-.5)(r-1)), preserving both anchors. Only refit_immediate changes its schedule with the perturbation. Frozen schedules retain the unperturbed offers. All signed errors equal achieved volume minus target. These examples are model calculations and supply no field estimates.

## 4. Precision checks

construction.csv records each of the 54 fixed-volume replays from sharp.py. The columns shifted, exact and gap are fractions of the opening pool. Retention is shifted/exact and relative_error compares retention to the theoretical limit for the specified distance. The example in S3 uses gamma = 1, lam = .08, rho = 1 and d = 6.

cent_offers.csv reports the six nearest-cent schedules and one local variant. The field source names the unrounded plan. The posted amounts in cent1 through cent8 are integer cents. The certificate, expected counts and cost are recomputed after rounding, without refitting. The compulsory first week is excluded from the adjacent-pair test. For s = .90 the local check in cents.py enumerates all 2,187 adjustments by at most one cent per free week around the rounded shifted plan. Among those meeting the feedback requirement, the early minimum and the relaxed final interval [570, 570.10], it selects the least expensive. The tolerance is illustrative. This row is excluded from comparisons at equal volume.

## 5. Decision checks

The campaign.csv rows use unrounded offers for s = actual_s = .90. The early and joint columns give probabilities of reaching at least 350 by week four and of also reaching at least 570 by week eight, respectively. Both are unconditional probabilities. The calculation assumes independent owners. The script compares weekly binomial convolutions with a recursion over individual contacts. For the two-segment rule it checks the three excess factors against a separate decimal implementation. Bound and retention refer to unspent funds, with EUR 5,700 available at 570 returns.

The band_audit.csv rows compare variable-band pooling against a direct univariate minimization with a mandatory middle reward. See Supplement S2. The final target determines the last offer from the first. The test checks the extremes of feedback directly and minimizes cost over all interval endpoints and stationary points. The same script, diagnostics.py, verifies the ordered-shift counterexample with rational arithmetic.

For the response comparison in Section 8.1 and S5.4 use response_stress.csv. Both schedules keep the offers fitted at 90% uptake for EUR 10. The baseline and fixed_eur5 scenarios match phone.csv at actual_s of .90 and .80, respectively. The uniform scenario instead scales every baseline probability by 8/9. The exponent is unchanged and the EUR 5 probability falls from .57 to .5066667. The field late is the expected number of returns in weeks five through eight. The certificate uses normalized participation and omits the common compulsory opening. No offers are rounded or refitted for this comparison.
