# Migrating from differometor

difo keeps Differometor's API, so existing code moves by changing the import:

```python
import difo as df            # was: import differometor as df
from difo import setups      # was: from differometor import setups
```

`Setup`, `setups`, `run`, `run_setups`, `run_build_step`, `run_simulation_step` and `simulate`
take the same arguments and return the same shapes. Results differ from Differometor's where
its model departs from Finesse ([accuracy.md](accuracy.md)). To speed up code that must keep
importing `differometor`, call `difo.patch_differometor()`.
