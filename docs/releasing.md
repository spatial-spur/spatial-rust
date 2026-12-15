# Build and validate a matched set

Build from a single source revision. The version in the Python and R
distribution metadata identifies the frontends. The Rust core reports the
methods version and provider. Record release filenames, SHA-256 hashes,
and the revision with the manifest script.

```sh
python scripts/release_manifest.py dist/*.whl dist/*.tar.gz dist/r/*.tar.gz dist/stata/*.zip
```

The ordinary Python wheel installs the native extension with the frontend.
Build Linux wheels using a manylinux build image and audit the wheel tag and
external dependencies. Build the Windows and macOS wheels on their named
targets. The source archive includes the entire locked Cargo workspace.
Verify that it can build a wheel with the lock enforced.

The R archive uses a two-member workspace with the same dependency versions.
It filters and vendors locked registry sources with `cargo-vendor-filterer`,
compresses them, and tests the result with an empty Cargo cache and network
disabled. The archive must stay below the 5 MB CRAN source budget.
Pull requests and tag builds run the installed package tests on R-release
and R-devel on Linux. Both must pass before publication. Only R-release
produces the archive for distribution.

Install test artifacts from a working directory outside all source
checkouts. Use SCPC and SPUR with `backend="rust"` or `backend(rust)`.
The Python suite lives under `tests/python`. R installs run
`r/spatialSpur/tests/installed.R`. Licensed Stata runs use
`tests/stata/installed.do PACKAGE_DIRECTORY EMPTY_PLUS_DIRECTORY`.
The Stata executable must load the plugin and pass those tests before a
bundle is advertised for its target.

For each new estimator combination, compare the same fitted rows with an
equivalent explicit regression. Keep all nuisance indicators and instruments
in the reference design. Check coefficients, standard errors, t statistics,
p-values, critical values and both confidence limits. The shared WLS case
uses OLS with every column and the outcome scaled by the square root of
the weight to check the precision benchmark.

Run shared draw, Chetty, and historical verification after installing the
three artifacts. The Python process uses the installed package, and the R
process inherits its installed library.

```sh
python tests/parity/run.py --work "/tmp/spatial-spur-parity" \
  --stata-package "$PWD/dist/stata" --chetty
```

The optional `--historical-reference` flag compares coefficients and standard
errors with the archived authors’ MATLAB output and reports differences in
interval endpoints and decisions. The analytic infinite-decay endpoint can
change the reported cutoffs relative to finite-grid author arithmetic.

Verification outside the installed hosts also uses the Rust provider suites
and the independent small-matrix NumPy/SciPy reference. Compare exact and
Nyström results with recorded landmarks and seeds, especially on designs
with sparse regressors. Use representative local timing and peak memory
measurements for exact SCPC, approximate SCPC, local transforms, the
combined workflow, and half-life.

## Automated tag release & one-line install channels

Pushing a `vX.Y.Z` tag triggers `.github/workflows/release.yaml`, which:

1. Verifies the tag matches all four crate `Cargo.toml` files and
   `r/spatialSpur/DESCRIPTION`.
2. Builds all five Python ABI3 wheels, the Python sdist, the vendored offline R
   source tarball (`< 5 MB`, `R CMD check --as-cran`), and the Stata bundles for
   macOS (ARM64 and Intel), Windows x64 (untested in Stata), and Linux x86-64
   (untested in Stata).
3. Publishes all assets plus `manifest.json` (from `scripts/release_manifest.py`)
   to the GitHub Release.
4. Updates the `r-dist` branch with the self-contained vendored `spatialSpur`
   package so R-universe can build macOS and Windows binaries without needing
   the parent Rust workspace.
5. Generates the static PEP 503 Python wheel index (`scripts/build_python_index.py`)
   and the multi-platform Stata `net install` site (`scripts/build_stata_site.py`,
   using `G MACARM64`/`G OSX.ARM64`/`G MACINTEL64`/`G OSX.X8664` + `h spatial_spur.plugin`),
   uploads them as the `pages-bundle` workflow artifact, and pushes them to
   `spatial-spur/spatial-spur.github.io` (`wheels/` and `stata/`) when the
   `PAGES_DEPLOY_TOKEN` repository secret is configured.
6. Requires a read-only `verify-publication` job to pass. It checks the public
   manifest and every GitHub download against the build, then checks the
   Python indexes and every Stata site file against `pages-bundle`. R-universe
   must serve the new `r-dist` commit and matching downloads from the source
   and R-release indexes for Linux, macOS and Windows on x86-64 and ARM64.

Without a Pages token, deploy the bundle manually as described below while
verification runs. The job allows two hours for publication. A reported
failure of the matching R source or a required R-release binary stops the
check immediately and includes the build link when available. After fixing
a publication issue, rerun only `verify-publication` to avoid overwriting
the release or changing the R commit. To check locally, unpack the workflow's
`pages-bundle` (including `manifest.json`) and run
`python3 scripts/verify_publication.py /path/to/pages-bundle R_DIST_COMMIT`.

One-time external setup:

- **R-universe**: install the R-universe GitHub App on `spatial-spur` and create
  `spatial-spur/spatial-spur.r-universe.dev` with a `packages.json` entry:
  `[{"package": "spatialSpur", "url": "https://github.com/spatial-spur/spatial-rust", "branch": "r-dist"}]`.
- **GitHub Pages auto-deploy**: add a fine-grained PAT with `Contents: Write` on
  `spatial-spur/spatial-spur.github.io` as repository secret `PAGES_DEPLOY_TOKEN`
  (or copy `.nojekyll`, `wheels/`, and `stata/` from the `pages-bundle` artifact
  into `spatial-spur.github.io` manually—`.nojekyll` is required so GitHub Pages
  serves `_spatial_spur.ado`). Note that `wheels/` indexes the latest published
  release tag.
