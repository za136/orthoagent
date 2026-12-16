# Lessons (written by `rsi lesson`; promote the general ones into skills)

- 2026-12-16 (it-0001): An eval iteration that adds cases the code misses must declare them as an exact known-gaps set in the tests (an xfail that can only shrink); any other test asserting a perfect score (here a CLI plumbing test) must check plumbing, not coverage, or the done-check turns red and the judge reverts. → skill `rsi-loop`
