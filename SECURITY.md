# Security policy

## Supported versions

Fixes go into the latest release on PyPI and the `main` branch. Older releases are not patched.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Use GitHub's private reporting instead: on the repository page, **Security → Report a
vulnerability** (<https://github.com/SebastianBoehler/difo/security/advisories/new>). If that is
not possible, write to s.boehler@student.uni-tuebingen.de.

Include what is affected, how to reproduce it and what an attacker gains. You will get an
answer within a week. Once a fix is released the advisory is published and you are credited,
unless you prefer otherwise.

## What to keep in mind when using difo

difo is a numerical library. It opens no network connections and runs no code from its inputs.
Two places load files and trust them:

* **The native kernel.** The package loads the shared library that was built with it
  (`_native_kernel-*` next to the Python modules) through `ctypes`. Anyone who can write to the
  installed package directory can run code in your process, as with any Python package.
* **The optional cache.** `enable_startup_caches()` and `enable_compilation_cache()` store
  compiled programs and pickled reference results in the cache directory (`difo.cache_dir()`)
  and load them back. Point the cache only at a directory that you alone can write to.
