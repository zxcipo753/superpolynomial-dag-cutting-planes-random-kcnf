# Superpolynomial and Superlinear Lower Bounds for Unrestricted Unlifted DAG Cutting Planes

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)  
31 December 2026 · Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Read the manuscript](main.pdf) · [LaTeX source](main.tex) · [Verification program](verify.py) · [Citation metadata](CITATION.cff) · [Zenodo record for all versions](https://doi.org/10.5281/zenodo.25844388)

## Results

The three theorems count effective rounding steps in a directed acyclic graph. The proof uses the input variables alone. Lines may have arbitrarily large coefficients and may be reused without restriction. Before rounding, any real upper bound valid on the current real relaxation is allowed. The rounded linear form has integral coefficients. Inferences justified solely by Boolean validity are outside this model.

| Theorem | Input | Lower bound |
| --- | --- | --- |
| 1 | Random $k$-CNF for each fixed $k\ge 4$ with $\lceil\alpha n\rceil$ clauses | More than $n^{\lfloor\log\log(2n)/10\rfloor/1000}=n^{\Omega(\log\log n)}$ effective lines |
| 2 | Clausal Tseitin contradiction of odd total charge on an explicit $14$-regular Lubotzky–Phillips–Sarnak graph with $n$ edges | $\Omega(n^{2.105}/\log^{20}n)$ effective lines |
| 3 | Random $3$-CNF with $8n$ clauses | $\Omega(n^{3/2}/\log^{3/2}n)$ effective lines, each with linear support |

In the random models, $n$ counts variables. Each clause independently chooses a uniform set of distinct variables and independent fair signs. Both random bounds hold with high probability. Theorem 1 assumes a fixed density satisfying $2(1-2^{-k})^\alpha<1$. Examples include $16n$ clauses at width four and $32n$ at width five. Theorem 2 also applies to any loopless $14$-regular family in which every set of $s\le R$ vertices spans at most $4s$ edges for some $R=\Theta(n)$.

## Reading the proof

A fractional point first excluded by a rounded inequality must have a nonintegral score on that line. The four-variable example on page 1 illustrates the role of “first”. The theorem statements are on page 2.

- Sections 1–8 narrow a list of possible first violations while preserving integer scores on earlier directions. Section 5 treats separation across coefficient scales. Section 8 handles the dependence introduced at width four.
- Sections 9–13 give the rank argument for parity constraints. Sections 14–21 apply it to Tseitin formulas and count a second set of intervals inside each outer interval.
- Section 22 uses local parity laws and polynomial moments for width three. Section 23 describes the limits of the results and the scope of the program. The appendices treat sparse changes to normals and longer derivations.

## Reproducing the checks

Run the following commands from this directory. The first checks the seven distributed files against the manifest. Run it before recompiling, since PDF metadata can vary between builds.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -I -B -W error verify.py
```

The program uses only the Python standard library (Python 3.8 or later). It runs deterministic finite checks with assertions enabled. Integer and rational identities are exact. Examples involving integrals, transforms and moments use explicit numerical tolerances. The asymptotic estimates and the universal claims about proofs are established analytically in the manuscript.

Examples include all 8,128 pairs of 128 translates with a nonzero final fitting error, nonempty two-layer neighborhoods on paths with 4 through 18 vertices, and conditional covariances for a chain of three pairs and a singleton. The parity checks compare the folded Fourier integrand with direct summation and test both orders of adaptive requests on local laws for an inconsistent triple system.

The source includes its bibliography. To rebuild offline with Tectonic and a populated TeX cache, run

```sh
tectonic --only-cached main.tex
```

## Lean 4 formalization

The accompanying release archive `superpolynomial-dag-cutting-planes-random-kcnf-lean4-v101.tar.gz` formalizes selected components of the manuscript under the namespace `Cuts`, using Lean 4.35.0 and Mathlib. Among the twenty-five numbered results, Lemmas 5, 10, and 17 have standalone proofs; Lemmas 6, 7, 9, 15, and 23 have finite-form proofs with explicit quantitative hypotheses; Theorems 1–3, 14, and 24 and Lemmas 13, 20, and 21 are proved as conditional reductions; and selected supporting steps are proved for the remaining statements. Unconditional line lower bounds for Theorems 1–3 are not proved in this archive; `SCOPE.md` records each statement's status and remaining inputs.

Because the archive unpacks directly into the current directory, extract it into a fresh subdirectory before checking its checksums and stored source and archive audits:

```sh
mkdir -p lean4 && tar -xzf superpolynomial-dag-cutting-planes-random-kcnf-lean4-v101.tar.gz -C lean4 && (cd lean4 && shasum -a 256 -c SHA256SUMS && python3 -W error -IB audit.py check && python3 -W error -IBO audit.py check && python3 -W error -IB audit.py archive && python3 -W error -IBO audit.py archive)
```

Running `bash replay.sh` inside a working copy reproduces a full Lean 4.35.0 kernel and Nanoda check from source.

## License

The manuscript, program and documentation are distributed under [Creative Commons Attribution 4.0 International](LICENSE).
