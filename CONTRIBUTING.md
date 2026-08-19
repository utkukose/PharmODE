# Contributing to PharmODE

Bug reports, corrections and additions are welcome.

## Reporting a problem

Open an issue with the concentration–time data, the dose and route, the call
you made, and what you expected. Pharmacokinetic bugs are often data-specific:
a fit that looks fine on one profile can be wrong on another, so a reproducible
example matters more than a description.

If a fitted parameter looks implausible, say so even if the goodness-of-fit
statistics are good. That combination is exactly how the absorption–elimination
identifiability bug was found, and R² did not reveal it.

## Development setup

```bash
git clone https://github.com/utkukose/pharmode
cd pharmode
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
pytest tests/ -m "not slow" -q
```

## Pull requests

- Add a test that fails before your change and passes after it.
- Keep the fast suite fast; mark anything over a few seconds with
  `@pytest.mark.slow`.
- Code, comments and output strings are in English.
- Run `pytest tests/ -m "not slow"` before opening the request.

## Scope

PharmODE identifies and explains compartmental PK/PD models. It is not a
population modelling package: hierarchical estimation across subjects is out
of scope, and `pharmode.population` only rescales parameters for individual
covariates.

## Validation

Changes to the estimation path should be checked against
`examples/validate_independent.py`, which compares the fit with an analytical
solution and a non-compartmental calculation on real data. Report the
agreement table in the pull request.
