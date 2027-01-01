# Superpolynomial and Superlinear Lower Bounds for Unrestricted Unlifted DAG Cutting Planes

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)  
December 31, 2026 (revised January 1, 2027) · Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Manuscript source](main.tex) · [PDF](main.pdf) · [Verification program](verify.py) · [Citation metadata](CITATION.cff) · [Zenodo record for all versions](https://doi.org/10.5281/zenodo.25844388)

## What counts as a line?

A rounding node may use any upper bound valid on the real relaxation defined by its premises and the input constraints. It rounds the bound down for a linear form with integral coefficients in the input variables. A rounding is effective if it removes a point of that relaxation. The proof may reuse lines, use arbitrarily large coefficients and have arbitrary depth. Inferences justified solely by Boolean validity are outside this model.

## Bounds

Each entry counts only effective rounds whose normals have at least $\epsilon n$ nonzero coefficients, for some positive constant depending on the fixed parameters. Any number of smaller lines is allowed.

| Input | Lower bound | Proof in the source |
| --- | --- | --- |
| Random $k$-CNF, fixed $k\ge 4$ and $2(1-2^{-k})^\alpha\le 1$ | $n^{\Omega(\log n/\log\log n)}$ | Main theorem and Sections 1–8, 22 |
| Clausal Tseitin contradiction of odd total charge on a loopless $14$-regular graph as below | $\Omega(n^{2.115}/\log^{49}n)$, hence $\Omega(n^{2.11})$ | Strengthened bound for Theorem 2, Sections 9–21 |
| Random $3$-CNF, fixed $\alpha\ge 5$ | $\Omega(n^{3/2}/\log^{3/2}n)$ | Theorem 3 and its extension in Section 22 |

For the graph bound, $n$ counts edges. Every set of $s\le R$ vertices must span at most $4s$ edges for some $R=\Theta(n)$. This includes explicit Lubotzky–Phillips–Sarnak graphs. Parallel edges are separate variables.

For random formulas, $n$ counts variables. Each of the $\lceil\alpha n\rceil$ clauses independently draws a uniform $k$-set and independent fair signs. With high probability the formulas in the table are unsatisfiable and obey the indicated bounds. Examples include $11n$ clauses at width four and $22n$ at width five. Counting locally maximal solutions also covers every fixed $\alpha\ge 21/2$ at width four. The length bounds alone hold with high probability over the supports for **all signings** at every fixed positive density. Satisfiable signings have no refutation.

## Reading the proof

The introduction gives a four-variable example where a point violates a cut despite having an integral score. The first cut excluding the point must have a nonintegral score. The proof preserves a violation while making the scores on possible first cuts integral.

- Sections 1–8 use a common sampling law for all widths at least four. Weighting residuals allows $\Theta(\log n/\log\log n)$ successive comparisons. Theorem 1 records a weaker explicit consequence.
- Sections 9–13 bound rank between first exclusions for parity systems. Sections 14–21 count a second set of intervals inside each graph interval.
- Section 22 transfers a polynomial score estimate through adaptive local assignments for triples. Section 23 describes the scope of the proof and the finite checks.
- Appendices A and B study sparse changes to normals and longer derivations. With at most $\exp(n^\beta)$ effective large-support rounds, Proposition 25 gives rank $\Omega(n/\log n)$ in each of many disjoint intervals. The parity case allows $0<\beta<1$ and the triple case allows $0<\beta<1/2$. Under the parity hypotheses, errors on at most $\lfloor u\rfloor$ coordinates per row require $\Omega_C(n/(u\log n))$ common generators of norm at most $n^C$ on the specified rows, for $\log(2n)\le u\le n^\beta$.

## Reproducing the checks

Run the program from this directory with Python 3.8 or later and assertions enabled.

```sh
python3 -I -B -W error verify.py
```

The program uses the Python standard library. It compares parameter choices and tables with `main.tex`, checks exponent arithmetic and density endpoints, and tests the weighted residual identity, local moment budgets and truncated polynomial on finite examples. It also enumerates local extensions, tests changes of mask and rank, and compares both adaptive query orders on two small systems. Integer and rational checks are exact. Numerical probes of transforms, integrals and moments have explicit tolerances. The uniform estimates, limiting arguments and lower bounds over arbitrary refutations are proved in the manuscript.

## License

The manuscript, program and documentation are distributed under [Creative Commons Attribution 4.0 International](LICENSE).

## AI Disclosure

Qian Peng and Peiwei Wu conceived the research program, shaped the framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
